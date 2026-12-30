# mini-GPT

A decoder-only GPT language model built from scratch in PyTorch and trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) for short story generation.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch numpy datasets tqdm