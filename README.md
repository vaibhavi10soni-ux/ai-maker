# made by mexicon ai coming soon 

big big there is no limits for making your gpt it can be as large all you want and dataset url you can chnage as you want 
# ~1M Parameter Character-Level GPT Trainer (CPU Edition')

A standalone, beginner-friendly PyTorch implementation of a decoder-only Transformer (~1M parameters) inspired by Andrej Karpathy's `nanoGPT`, complete with training, checkpoint saving/loading, and an interactive CLI chat/sampling loop.

## Features
- **Decoder-Only Transformer (`llm4.py`):** Pre-norm blocks (`LayerNorm`, `CausalSelfAttention`, `GELU` `MLP`), causal attention mask, weight tying (`wte.weight = lm_head.weight`), and scaled residual initialization.
- **Training & Scheduling:** Cosine learning-rate decay with linear warmup, gradient accumulation, gradient clipping, train/val loss estimation, and automatic best-checkpoint saving.
- **Interactive CLI Menu:** Train a new model from scratch or load an existing checkpoint to generate text with custom `max_new_tokens`, `temperature`, and `top_k`.

## Requirements
- Python 3.9+
- `torch`
- `numpy`

Install dependencies:
```bash
pip install torch numpy
