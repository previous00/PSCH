# Prompt Semantic Compensation Hashing (PSCH)

Official PyTorch implementation of **Prompt Semantic Compensation Hashing for
Cross-Modal Retrieval**.

PSCH combines caption-derived prompt refinement, hash-guided latent semantic
compensation, and multi-view semantic ranking for image--text retrieval.

## Repository structure

```text
PSCH/
├── main/              # dataset loading utilities
├── model/             # CLIP backbone, PCTR, and HLSC
├── train/             # training and evaluation pipeline
├── utils/             # configuration, metrics, logging, and MSRL
├── main.py
└── requirements.txt
```

Datasets, prompt caches, pretrained weights, and experiment outputs are
intentionally excluded from this repository.

## Installation

```bash
pip install -r requirements.txt
```

Install the PyTorch build matching your CUDA version when the default package
is not appropriate for your system.

## Data preparation

Place the external files under ignored local directories:

```text
dataset/
├── flickr25k/{caption.mat,index.mat,label.mat}
├── nuswide/{caption.txt,index.mat,label.mat}
└── coco/{caption.mat,index.mat,label.mat}

pseudo_label/
├── 25k/prompt_texts.npy
├── nuswide/prompt_texts.npy
└── coco/prompt_texts.npy
```

The index files must contain image paths accessible from the training machine.
Download the pretrained OpenAI CLIP ViT-B/32 checkpoint separately.

## Training

Example for 64-bit MIRFlickr-25K:

```bash
python main.py \
  --is-train \
  --dataset flickr25k \
  --output-dim 64 \
  --num-views 6 \
  --data-root ./dataset \
  --prompt-root ./pseudo_label \
  --clip-path /path/to/ViT-B-32.pt \
  --save-dir ./result/flickr25k/64-bit \
  --device 0
```

Dataset-specific query, training, and class-count defaults are selected
automatically. Run `python main.py --help` for all options.

## Evaluation

Omit `--is-train` and provide a checkpoint:

```bash
python main.py \
  --dataset flickr25k \
  --output-dim 64 \
  --data-root ./dataset \
  --prompt-root ./pseudo_label \
  --clip-path /path/to/ViT-B-32.pt \
  --pretrained /path/to/model.pth \
  --save-dir ./result/flickr25k/64-bit-test \
  --device 0
```

Full query and retrieval codes can be large and are not saved by default. Add
`--save-embeddings` only when `.mat` outputs are required.

## Reproducibility notes

- The released configuration uses six latent compensated views.
- The visual CLIP branch is frozen; the text branch and PSCH modules are
  optimized during training.
- Raw datasets, generated prompts, pretrained weights, and experiment results
  should remain outside version control.
