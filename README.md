# Attention is all you need: A Pytorch Implementation

This is a PyTorch implementation of the Transformer model in "[Attention is All You Need](https://arxiv.org/abs/1706.03762)" (Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin, arxiv, 2017). 


A novel sequence to sequence framework utilizes the **self-attention mechanism**, instead of Convolution operation or Recurrent structure, and achieve the state-of-the-art performance on **WMT 2014 English-to-German translation task**. (2017/06/12)

> The official Tensorflow Implementation can be found in: [tensorflow/tensor2tensor](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py).

> To learn more about self-attention mechanism, you could read "[A Structured Self-attentive Sentence Embedding](https://arxiv.org/abs/1703.03130)".

<p align="center">
<img src="http://imgur.com/1krF2R6.png" width="250">
</p>


The project support training and translation with trained model now.

Note that this project is still a work in progress.

**BPE related parts are not yet fully tested.**


If there is any suggestion or error, feel free to fire an issue to let me know. :)


# Usage

## 自定义中英 CSV：中译英

这条训练流程复用仓库的 Transformer encoder–decoder 和 warmup 学习率调度器。从随机初始化训练，用共享的 SentencePiece BPE 词表。

### 1. 在 Linux GPU 服务器准备环境

在仓库根目录运行。以下使用 Python 3.11 和 PyTorch 2.7.1 的 CUDA 12.6 wheel。先用 `nvidia-smi` 确认服务器驱动支持所选 CUDA 版本。

```bash
nvidia-smi
conda create -n transformer-zhen python=3.11 -y
conda activate transformer-zhen
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-zh-en.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
```

有现成的 Python 3.11 也可以用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate` 代替 Conda 两行。其他驱动可按官方安装表选择匹配的 wheel。[PyTorch 官方安装表](https://pytorch.org/get-started/previous-versions/)

### 2. 指定 CSV 路径并预处理

CSV 使用 UTF-8，表头为 `0,1`，第 1 列为中文，第 2 列为英文。数据位置变化时，修改 `CSV` 即可。训练读取 `--data-dir` 下的预处理文件，预处理完成后不再读取原 CSV。

```bash
CSV="/home/jovyan/wxy-ceph-sh/dingkunyuan/data/EasyLLM/wmt_zh_en_training_corpus.csv"
DATA_DIR="$PWD/zh_en_smoke"

python prepare_zh_en.py --csv "$CSV" --output-dir "$DATA_DIR" \
  --max-rows 20000 --valid-fraction 0.02 --test-fraction 0.02 \
  --vocab-size 8000 --threads 8
```

上面的命令读取前 20,000 条数据行，适合先验证流程。处理全量时，换一个输出目录并省略小样本参数：

```bash
DATA_DIR="$PWD/zh_en_full"
python prepare_zh_en.py --csv "$CSV" --output-dir "$DATA_DIR" --threads 8
```

全量预处理扫描 CSV 两遍。按规范化中文句子的哈希分到训练、验证和测试集，默认验证集和测试集各约 0.1%。分词器只在训练集上拟合。脚本跳过空句对及任意一边超过 `--max-length` 的句对，默认上限为 128 个 token，包含 BOS 和 EOS。生成的二进制数据和索引由训练进程按需读取。处理大语料时，`DATA_DIR` 可设为服务器上有足够空间的本地盘目录。

### 3. 单机单卡或单机多卡训练

下面两组命令任选一组。保持 `DATA_DIR` 指向第 2 步要使用的目录。命令用宽度 256、4 层的 Transformer 跑至多 500 步，并且至多训练 1 个 epoch。GPU 编号按服务器实际分配调整。

**单机单卡**

```bash
RUN_DIR="$PWD/zh_en_1gpu"
CUDA_VISIBLE_DEVICES=0 python train_zh_en.py train \
  --data-dir "$DATA_DIR" --output-dir "$RUN_DIR" \
  --d-model 256 --layers 4 --heads 4 --batch-size 32 \
  --max-steps 500 --warmup 200 --save-every 100 --log-every 20
```

**单机四卡**

```bash
RUN_DIR="$PWD/zh_en_4gpu"
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 \
  --master-addr=127.0.0.1 --master-port=29500 train_zh_en.py train \
  --data-dir "$DATA_DIR" --output-dir "$RUN_DIR" \
  --d-model 256 --layers 4 --heads 4 --batch-size 8 \
  --max-steps 500 --warmup 200 --save-every 100 --log-every 20
```

`--batch-size` 是每卡句对数，两例的全局 batch 都是 32。多卡使用 DDP/NCCL，`--nproc-per-node` 与可见 GPU 数量一致。如果端口 29500 已被占用，可换一个空闲的本地端口。支持 BF16 的 GPU 可加 `--bf16`，显存不足时可调小每卡 batch。确认数据加载是瓶颈后，可用 `--workers 2` 为每个训练进程启动两个加载子进程。

正式训练可去掉 `--max-steps`，用 `--epochs` 指定轮数，并去掉模型尺寸覆盖参数来使用默认的 512 宽度、每侧 6 层和 8 个注意力头。训练按 `--save-every` 步和结束时做验证，写入滚动的 `latest.pt`，并在验证损失改善时更新 `best.pt`。续训时沿用原数据、模型、优化器和 batch 参数，加 `--resume 上次输出目录/latest.pt`，指定新输出目录，并提高总步数或 epoch 上限。续训恢复模型、Adam、warmup 步数和数据位置，新目录的最佳验证损失从续训后开始记录。

### 4. 测试和翻译

```bash
CUDA_VISIBLE_DEVICES=0 python train_zh_en.py evaluate \
  --data-dir "$DATA_DIR" --checkpoint "$RUN_DIR/best.pt" --split test

CUDA_VISIBLE_DEVICES=0 python train_zh_en.py translate \
  --checkpoint "$RUN_DIR/best.pt" --tokenizer "$DATA_DIR/tokenizer.model" \
  --text '这是一条用于测试的中文句子。'
```

评估报告测试集的 token 交叉熵、perplexity 和准确率。单句翻译使用贪心解码，输出会保留训练语料中的部分英文分词空格。这两个命令也可加 `--device cpu`。

## WMT'16 Multimodal Translation: de-en

An example of training for the WMT'16 Multimodal Translation task (http://www.statmt.org/wmt16/multimodal-task.html).

### 0) Download the spacy language model.
```bash
# conda install -c conda-forge spacy 
python -m spacy download en
python -m spacy download de
```

### 1) Preprocess the data with torchtext and spacy.
```bash
python preprocess.py -lang_src de -lang_trg en -share_vocab -save_data m30k_deen_shr.pkl
```

### 2) Train the model
```bash
python train.py -data_pkl m30k_deen_shr.pkl -log m30k_deen_shr -embs_share_weight -proj_share_weight -label_smoothing -output_dir output -b 256 -warmup 128000 -epoch 400
```

### 3) Test the model
```bash
python translate.py -data_pkl m30k_deen_shr.pkl -model trained.chkpt -output prediction.txt
```

## [(WIP)] WMT'17 Multimodal Translation: de-en w/ BPE 
### 1) Download and preprocess the data with bpe:

> Since the interfaces is not unified, you need to switch the main function call from `main_wo_bpe` to `main`.

```bash
python preprocess.py -raw_dir /tmp/raw_deen -data_dir ./bpe_deen -save_data bpe_vocab.pkl -codes codes.txt -prefix deen
```

### 2) Train the model
```bash
python train.py -data_pkl ./bpe_deen/bpe_vocab.pkl -train_path ./bpe_deen/deen-train -val_path ./bpe_deen/deen-val -log deen_bpe -embs_share_weight -proj_share_weight -label_smoothing -output_dir output -b 256 -warmup 128000 -epoch 400
```

### 3) Test the model (not ready)
- TODO:
	- Load vocabulary.
	- Perform decoding after the translation.
---
# Performance
## Training

<p align="center">
<img src="https://i.imgur.com/S2EVtJx.png" width="400">
<img src="https://i.imgur.com/IZQmUKO.png" width="400">
</p>

- Parameter settings:
  - batch size 256 
  - warmup step 4000 
  - epoch 200 
  - lr_mul 0.5
  - label smoothing 
  - do not apply BPE and shared vocabulary
  - target embedding / pre-softmax linear layer weight sharing. 
 
  
## Testing 
- coming soon.
---
# TODO
  - Evaluation on the generated text.
  - Attention weight plot.
---
# Acknowledgement
- The byte pair encoding parts are borrowed from [subword-nmt](https://github.com/rsennrich/subword-nmt/).
- The project structure, some scripts and the dataset preprocessing steps are heavily borrowed from [OpenNMT/OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py).
- Thanks for the suggestions from @srush, @iamalbert, @Zessay, @JulesGM, @ZiJianZhao, and @huanghoujing.
