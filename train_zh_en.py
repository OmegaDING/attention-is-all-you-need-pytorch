"""Train, evaluate, or run the repository Transformer for Chinese-to-English translation."""

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

from prepare_zh_en import BOS, EOS, INDEX_DTYPE, PAD, TOKEN_DTYPE, normalize_chinese
from transformer.Models import Transformer, get_pad_mask, get_subsequent_mask
from transformer.Optim import ScheduledOptim


class ParallelDataset(Dataset):
    def __init__(self, directory, split, count):
        self.directory = directory
        self.split = split
        self.count = count
        self.index = self.tokens = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self.index is None:
            self.index = np.memmap(
                self.directory / f"{self.split}.index", mode="r", dtype=INDEX_DTYPE,
                shape=(self.count, 3),
            )
            self.tokens = np.memmap(self.directory / f"{self.split}.tokens", mode="r", dtype=TOKEN_DTYPE)
        start, middle, end = self.index[index]
        source = torch.from_numpy(self.tokens[start:middle].astype(np.int64))
        target = torch.from_numpy(self.tokens[middle:end].astype(np.int64))
        return source, target


def collate_pairs(examples):
    sources, targets = zip(*examples)
    return (
        pad_sequence(sources, batch_first=True, padding_value=PAD),
        pad_sequence(targets, batch_first=True, padding_value=PAD),
    )


class TrainingBatches:
    """Shuffle within disk-local blocks and give each rank one batch per step."""

    def __init__(self, size, batch_size, rank, world_size, seed):
        self.size = size
        self.batch_size = batch_size
        self.global_batch = batch_size * world_size
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.start_batch = 0
        self.steps = size // self.global_batch

    def __len__(self):
        return self.steps - self.start_batch

    def __iter__(self):
        batches_per_block = 64
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        blocks = (self.steps + batches_per_block - 1) // batches_per_block
        skipped = self.start_batch
        for block in torch.randperm(blocks, generator=generator).tolist():
            start_step = block * batches_per_block
            steps = min(batches_per_block, self.steps - start_step)
            start_index = start_step * self.global_batch
            block_generator = torch.Generator().manual_seed(self.seed + self.epoch * blocks + block)
            samples = min(batches_per_block * self.global_batch, self.size - start_index)
            order = torch.randperm(samples, generator=block_generator)
            for step in range(min(skipped, steps), steps):
                offset = step * self.global_batch + self.rank * self.batch_size
                yield (order[offset:offset + self.batch_size] + start_index).tolist()
            skipped = max(0, skipped - steps)


def model_for(config):
    width = config["d_model"]
    return Transformer(
        config["vocab_size"], config["vocab_size"], PAD, PAD,
        d_word_vec=width, d_model=width, d_inner=4 * width,
        n_layers=config["layers"], n_head=config["heads"],
        d_k=width // config["heads"], d_v=width // config["heads"],
        dropout=config["dropout"], n_position=config["max_length"],
        scale_emb_or_prj="emb",
    )


def get_loader(dataset, args, device, **sampling):
    return DataLoader(
        dataset, num_workers=args.workers, collate_fn=collate_pairs,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        multiprocessing_context="spawn" if args.workers else None, **sampling,
    )


def forward_batch(model, batch, device, bf16, smoothing=0.0):
    source, target = (tensor.to(device, non_blocking=True) for tensor in batch)
    gold = target[:, 1:].reshape(-1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(source, target[:, :-1])
        loss = F.cross_entropy(logits, gold, ignore_index=PAD, reduction="sum", label_smoothing=smoothing)
    return logits, gold, loss


def sum_across_ranks(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


@torch.inference_mode()
def evaluate(model, loader, device, bf16):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in loader:
        logits, gold, loss = forward_batch(model, batch, device, bf16)
        valid = gold.ne(PAD)
        totals += torch.stack((loss, (logits.argmax(dim=-1).eq(gold) & valid).sum(), valid.sum()))
    loss, correct, tokens = sum_across_ranks(totals).tolist()
    return loss / tokens, correct / tokens


def report_eval(split, step, loss, accuracy):
    logging.info("%s step=%d loss=%.4f perplexity=%.3f token_accuracy=%.2f%%",
                 split, step, loss, math.exp(min(loss, 100)), 100 * accuracy)


def save_checkpoint(output, filename, checkpoint):
    path = output / filename
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    logging.info("Saved %s at step %d", path, checkpoint["step"])


def train(args, device, rank, world_size):
    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    config = {name: getattr(args, name) for name in ("d_model", "layers", "heads", "dropout")}
    config.update(vocab_size=metadata["vocab_size"], max_length=metadata["max_length"])
    batch_config = {name: getattr(args, name) for name in ("batch_size", "seed", "warmup", "lr_mul", "bf16")}
    batch_config["world_size"] = world_size
    batches = TrainingBatches(metadata["counts"]["train"], args.batch_size, rank, world_size, args.seed)
    if not len(batches):
        raise ValueError("Training split is smaller than the global batch; reduce --batch-size.")
    train_loader = get_loader(
        ParallelDataset(args.data_dir, "train", metadata["counts"]["train"]), args, device, batch_sampler=batches,
    )
    val_dataset = ParallelDataset(args.data_dir, "valid", metadata["counts"]["valid"])
    val_loader = get_loader(
        Subset(val_dataset, range(rank, len(val_dataset), world_size)),
        args, device, batch_size=args.batch_size,
    )

    torch.manual_seed(args.seed + rank)
    model = model_for(config).to(device)
    adam = torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
    optimizer = ScheduledOptim(adam, args.lr_mul, args.d_model, args.warmup)
    step = 0
    best = math.inf
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (checkpoint["config"], checkpoint["batch_config"], checkpoint["dataset_id"]) != (
            config, batch_config, metadata["dataset_id"],
        ):
            raise ValueError("Resume requires the same prepared data, model, optimizer and batch settings.")
        model.load_state_dict(checkpoint["model"])
        adam.load_state_dict(checkpoint["optimizer"])
        step = optimizer.n_steps = checkpoint["step"]
        del checkpoint

    limit = args.epochs * batches.steps
    if args.max_steps is not None:
        limit = min(limit, args.max_steps)
    if step >= limit:
        raise ValueError(f"Checkpoint step {step} already reached the requested step limit {limit}.")
    if world_size > 1:
        model_ddp = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False,
        )
    else:
        model_ddp = model

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        logging.info("Starting at step %d, stopping at %d, %d steps/epoch, global batch=%d",
                     step, limit, batches.steps, batches.global_batch)
    running = torch.zeros(2, device=device, dtype=torch.float64)
    while step < limit:
        batches.epoch, batches.start_batch = divmod(step, batches.steps)
        model_ddp.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits, gold, loss = forward_batch(model_ddp, batch, device, args.bf16, smoothing=0.1)
            del logits
            local_tokens = gold.ne(PAD).sum()
            global_tokens = sum_across_ranks(local_tokens.clone())
            # DDP averages gradients across ranks, so divide by the global token count.
            (loss * (world_size / global_tokens)).backward()
            optimizer.step_and_update_lr()
            step += 1
            running += torch.stack((loss.detach(), local_tokens))
            if step % args.log_every == 0 or step == limit:
                total_loss, tokens = sum_across_ranks(running).tolist()
                if rank == 0:
                    logging.info("train step=%d epoch=%d smoothed_loss=%.4f lr=%.6g",
                                 step, batches.epoch + 1, total_loss / tokens, adam.param_groups[0]["lr"])
                running.zero_()
            if step % args.save_every == 0 or step == limit:
                val_loss, accuracy = evaluate(model, val_loader, device, args.bf16)
                if rank == 0:
                    report_eval("valid", step, val_loss, accuracy)
                    checkpoint = {
                        "step": step, "config": config, "batch_config": batch_config,
                        "dataset_id": metadata["dataset_id"], "tokenizer_sha256": metadata["tokenizer_sha256"],
                        "model": model.state_dict(), "optimizer": adam.state_dict(),
                    }
                    save_checkpoint(args.output_dir, "latest.pt", checkpoint)
                    if val_loss < best:
                        best = val_loss
                        save_checkpoint(args.output_dir, "best.pt", checkpoint)
                model_ddp.train()
            if step == limit:
                break


@torch.inference_mode()
def translate(model, tokenizer, text, device, max_length):
    source = tokenizer.encode(normalize_chinese(text), add_bos=True, add_eos=True)
    if len(source) > max_length:
        raise ValueError(f"Source has {len(source)} tokens; model limit is {max_length}.")
    source = torch.tensor([source], device=device)
    source_mask = get_pad_mask(source, PAD)
    memory, *_ = model.encoder(source, source_mask)
    target = torch.full((1, max_length), BOS, device=device)
    length = 1
    for length in range(1, max_length):
        prefix = target[:, :length]
        decoded, *_ = model.decoder(prefix, get_subsequent_mask(prefix), memory, source_mask)
        logits = model.trg_word_prj(decoded[:, -1])
        logits[:, [PAD, BOS]] = -torch.inf
        token = logits.argmax(dim=-1).item()
        if token == EOS:
            break
        target[0, length] = token
    else:
        length = max_length
    return tokenizer.decode(target[0, 1:length].tolist())


def test_or_translate(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = model_for(config).to(device)
    model.load_state_dict(checkpoint["model"])
    step = checkpoint["step"]
    tokenizer_hash = checkpoint["tokenizer_sha256"]
    del checkpoint
    if args.command == "evaluate":
        metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata["tokenizer_sha256"] != tokenizer_hash or metadata["max_length"] > config["max_length"]:
            raise ValueError("Evaluation data must use the checkpoint tokenizer and fit its positional table.")
        data = ParallelDataset(args.data_dir, args.split, metadata["counts"][args.split])
        loader = get_loader(data, args, device, batch_size=args.batch_size)
        report_eval(args.split, step, *evaluate(model, loader, device, bf16=False))
    else:
        if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != tokenizer_hash:
            raise ValueError("Tokenizer does not match this checkpoint.")
        tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
        model.eval()
        output = translate(model, tokenizer, args.text, device, config["max_length"])
        logging.info("Translation: %s", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--data-dir", required=True, type=Path)
    trainer.add_argument("--output-dir", required=True, type=Path)
    trainer.add_argument("--resume", type=Path)
    trainer.add_argument("--epochs", type=int, default=1)
    trainer.add_argument("--max-steps", type=int)
    trainer.add_argument("--d-model", type=int, default=512)
    trainer.add_argument("--layers", type=int, default=6)
    trainer.add_argument("--heads", type=int, default=8)
    trainer.add_argument("--dropout", type=float, default=0.1)
    trainer.add_argument("--warmup", type=int, default=4000)
    trainer.add_argument("--lr-mul", type=float, default=1.0)
    trainer.add_argument("--seed", type=int, default=42)
    trainer.add_argument("--save-every", type=int, default=5000)
    trainer.add_argument("--log-every", type=int, default=100)
    trainer.add_argument("--bf16", action="store_true")

    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--data-dir", required=True, type=Path)
    evaluator.add_argument("--split", choices=("valid", "test"), default="test")
    translator = commands.add_parser("translate")
    translator.add_argument("--tokenizer", required=True, type=Path)
    translator.add_argument("--text", required=True)
    for command in (evaluator, translator):
        command.add_argument("--checkpoint", required=True, type=Path)
    for command in (trainer, evaluator, translator):
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for command in (trainer, evaluator):
        command.add_argument("--batch-size", type=int, default=32, help="Sentences per GPU/process")
        command.add_argument("--workers", type=int, default=0, help="DataLoader workers per process")
    args = parser.parse_args()

    if args.command != "translate" and (args.batch_size < 1 or args.workers < 0):
        parser.error("Batch size must be positive and worker count nonnegative.")
    if args.command == "train":
        positive = (args.epochs, args.d_model, args.layers, args.heads, args.warmup, args.save_every, args.log_every)
        if min(positive) < 1 or args.d_model % args.heads:
            parser.error("Use positive training settings and a model width divisible by the number of heads.")
        if not 0 <= args.dropout < 1 or not args.lr_mul > 0 or args.seed < 0:
            parser.error("Use dropout in [0, 1), a positive learning-rate multiplier and a nonnegative seed.")
        if args.max_steps is not None and args.max_steps < 1:
            parser.error("--max-steps must be positive.")
        if args.output_dir.exists():
            parser.error(f"Use a new output directory: {args.output_dir}")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and args.command != "train":
        parser.error("Run evaluation and translation with one process.")
    device = torch.device("cpu")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; check the PyTorch installation or use --device cpu.")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    if args.command == "train" and args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--bf16 requires a CUDA GPU with bfloat16 support.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        if args.command == "train":
            train(args, device, rank, world_size)
        else:
            test_or_translate(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
