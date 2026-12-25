# GPT from Scratch

A character-level autoregressive language model built from
scratch using Python and PyTorch, progressively developing
from a baseline bigram model towards a GPT-style Transformer.

## Overview

This project explores the fundamental architecture behind
large language models by implementing and training their
core components, including tokenization, embeddings,
self-attention and text generation.

The model is trained on the Tiny Shakespeare dataset.

## Implementation Progress

- [x] Character-level tokenizer
- [x] Training and validation data pipeline
- [x] Baseline bigram language model
- [x] Cross-entropy loss and training loop
- [x] Autoregressive text generation
- [x] Self-attention mechanism
- [ ] Multi-head self-attention
- [ ] Feed-forward network
- [ ] Residual connections
- [ ] Layer normalization
- [ ] Full Transformer architecture
- [ ] Model evaluation and benchmarking

## Repository Structure

```text
gpt-from-scratch/
├── data/          # Dataset and preprocessing
├── pytorch.py    # Familiarisation with pytorch
├── train.py      # Model development and training
├── .gitignore
└── README.md
```

## Technologies

- Python
- PyTorch

## Getting Started

Install dependencies:

```bash
pip install torch
```

Run the training script:

```bash
python train.py
```

## Acknowledgements

Very Much Inspired by Andrej Karpathy's *Let's build GPT: from
scratch, in code, spelled out* 