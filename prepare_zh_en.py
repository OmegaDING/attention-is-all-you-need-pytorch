"""Prepare a UTF-8 Chinese-English CSV for train_zh_en.py."""

import argparse
import csv
import hashlib
import json
import logging
import random
import re
import tempfile
import uuid
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np
import sentencepiece as spm

PAD, UNK, BOS, EOS = range(4)
SPLITS = ("train", "valid", "test")
TOKEN_DTYPE = np.dtype("<u2")
INDEX_DTYPE = np.dtype("<i8")
HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]"
HAN_SPACE = re.compile(rf"(?<={HAN}) | (?={HAN})")


def normalize_chinese(text):
    return HAN_SPACE.sub("", " ".join(text.split()))


def read_pairs(args):
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if next(reader, None) != ["0", "1"]:
            raise ValueError("Expected CSV header 0,1 (Chinese, English).")
        for row in islice(reader, args.max_rows):
            if len(row) != 2:
                raise ValueError(f"Expected two columns at CSV line {reader.line_num}.")
            source = normalize_chinese(row[0])
            target = " ".join(row[1].split())
            if not source or not target:
                yield None
                continue
            digest = hashlib.blake2b(source.encode("utf-8"), digest_size=8).digest()
            fraction = int.from_bytes(digest, "big") / 2**64
            if fraction < args.valid_fraction:
                split = "valid"
            elif fraction < args.valid_fraction + args.test_fraction:
                split = "test"
            else:
                split = "train"
            yield split, source, target


def learn_tokenizer(args, output):
    rng = random.Random(args.seed)
    sample = []
    seen = 0
    for index, pair in enumerate(read_pairs(args), 1):
        if index % 1_000_000 == 0:
            logging.info("Tokenizer sampling: %s CSV rows scanned", f"{index:,}")
        if pair is None or pair[0] != "train":
            continue
        source, target = pair[1:]
        if max(len(source.encode("utf-8")), len(target.encode("utf-8"))) > 2048:
            continue
        seen += 1
        if len(sample) < args.tokenizer_pairs:
            sample.append((source, target))
        else:
            slot = rng.randrange(seen)
            if slot < len(sample):
                sample[slot] = (source, target)
    if not sample:
        raise ValueError("No training pairs available for tokenizer training.")
    logging.info("Learning shared BPE from %s training pairs", f"{len(sample):,}")
    with output.open("wb") as model:
        spm.SentencePieceTrainer.train(
            sentence_iterator=(sentence for pair in sample for sentence in pair),
            model_writer=model, model_type="bpe", vocab_size=args.vocab_size,
            pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
            character_coverage=0.9995, byte_fallback=True, hard_vocab_limit=False,
            num_threads=args.threads, minloglevel=2,
        )


def write_splits(args, output, tokenizer):
    counts = dict.fromkeys(SPLITS, 0)
    offsets = dict.fromkeys(SPLITS, 0)
    empty = too_long = rows = 0
    pairs = iter(read_pairs(args))
    with ExitStack() as stack:
        token_files = {s: stack.enter_context((output / f"{s}.tokens").open("wb")) for s in SPLITS}
        index_files = {s: stack.enter_context((output / f"{s}.index").open("wb")) for s in SPLITS}
        while batch := list(islice(pairs, 4096)):
            rows += len(batch)
            usable = [pair for pair in batch if pair is not None]
            empty += len(batch) - len(usable)
            encoded = tokenizer.encode(
                [text for _, src, trg in usable for text in (src, trg)],
                num_threads=args.threads, add_bos=True, add_eos=True,
            )
            tokens = {s: [] for s in SPLITS}
            indexes = {s: [] for s in SPLITS}
            for (split, _, _), source, target in zip(usable, encoded[::2], encoded[1::2]):
                if max(len(source), len(target)) > args.max_length:
                    too_long += 1
                    continue
                start = offsets[split]
                middle = start + len(source)
                end = middle + len(target)
                tokens[split].extend(source)
                tokens[split].extend(target)
                indexes[split].append((start, middle, end))
                offsets[split] = end
                counts[split] += 1
            for split in SPLITS:
                np.asarray(tokens[split], dtype=TOKEN_DTYPE).tofile(token_files[split])
                np.asarray(indexes[split], dtype=INDEX_DTYPE).tofile(index_files[split])
            if rows // 1_000_000 != (rows - len(batch)) // 1_000_000:
                logging.info("Encoded %s CSV rows (retained %s)", f"{rows:,}", f"{sum(counts.values()):,}")
    if not all(counts.values()):
        raise ValueError(f"All three splits need at least one usable pair. Counts: {counts}")
    return {"rows": rows, "empty": empty, "too_long": too_long, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-length", type=int, default=128, help="Maximum tokens per side, including BOS/EOS")
    parser.add_argument("--tokenizer-pairs", type=int, default=200_000)
    parser.add_argument("--valid-fraction", type=float, default=0.001)
    parser.add_argument("--test-fraction", type=float, default=0.001)
    parser.add_argument("--max-rows", type=int, help="Only read the first N data rows for a smoke run")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 300 <= args.vocab_size <= 65536 or args.max_length < 3:
        parser.error("Use --vocab-size 300..65536 and --max-length >= 3.")
    if min(args.valid_fraction, args.test_fraction) <= 0 or not args.valid_fraction + args.test_fraction < 1:
        parser.error("Validation/test fractions must be positive and sum to less than one.")
    if min(args.threads, args.tokenizer_pairs) < 1 or (args.max_rows is not None and args.max_rows < 1):
        parser.error("Thread, tokenizer-pair and row limits must be positive.")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.info("Reading %s", args.csv)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent, prefix=".zh_en-") as temporary:
        output = Path(temporary)
        tokenizer_path = output / "tokenizer.model"
        learn_tokenizer(args, tokenizer_path)
        tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        metadata = write_splits(args, output, tokenizer)
        metadata.update(
            dataset_id=uuid.uuid4().hex, max_length=args.max_length, vocab_size=tokenizer.vocab_size(),
            tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        )
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        output.rename(args.output_dir)
    logging.info("Prepared %s: %s", args.output_dir, metadata)


if __name__ == "__main__":
    main()
