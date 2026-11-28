
import os
import sys
import math
import time
import json
import urllib.request
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "input.txt")
DEFAULT_CHECKPOINT = "gpt_1m.pt"


@dataclass
class GPTConfig:
    """Hyper-parameters for the ~1M parameter GPT."""

    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 5
    n_head: int = 8
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = True


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        mask = mask.view(1, 1, config.block_size, config.block_size)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Decoder-only Transformer language model."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying between token embedding and output projection.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2 * n_layer).
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = False) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block size {self.config.block_size}"
        )

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas=(0.9, 0.95), device_type: str = "cpu"):
        decay, no_decay = [], []
        for pn, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused_available = "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        extra = {"fused": True} if (fused_available and device_type == "cuda") else {}
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **extra)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int = None) -> torch.Tensor:
        """Autoregressively sample tokens from the model."""
        for _ in range(max_new_tokens):
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size:]
            )
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def download_dataset() -> str:
    """Download (once) and return the tiny-shakespeare corpus as text."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print(f"Saved dataset to {DATA_PATH}")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return f.read()


def build_tokenizer(text: str):
    """Build a character-level vocabulary from the corpus."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos


def encode(text: str, stoi: dict) -> np.ndarray:
    return np.array([stoi[ch] for ch in text], dtype=np.uint16)


def decode(ids, itos: dict) -> str:
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    return "".join(itos[int(i)] for i in ids)


def get_batch(data: np.ndarray, block_size: int, batch_size: int):
    """Sample a random batch of (input, target) sequences."""
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError("Dataset is too small for the configured block_size.")
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(data[i: i + block_size].astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(data[i + 1: i + 1 + block_size].astype(np.int64)) for i in ix]
    )
    return x, y


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------

def get_lr(it: int, warmup_iters: int, max_iters: int,
           max_lr: float, min_lr: float) -> float:
    if it < warmup_iters:
        return max_lr * (it + 1) / max(1, warmup_iters)
    if it >= max_iters:
        return min_lr
    ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model: GPT, train_data: np.ndarray, val_data: np.ndarray,
                  block_size: int, batch_size: int, eval_iters: int) -> dict:
    model.eval()
    out = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(path: str, model: GPT, stoi: dict, itos: dict) -> None:
    payload = {
        "model": model.state_dict(),
        "config": asdict(model.config),
        "stoi": stoi,
        "itos": itos,
    }
    torch.save(payload, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")

    config = GPTConfig(**ckpt["config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["stoi"], ckpt["itos"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(config: GPTConfig,
          max_iters: int = 2000,
          batch_size: int = 32,
          grad_accum_steps: int = 1,
          learning_rate: float = 3e-3,
          min_lr: float = 3e-4,
          warmup_iters: int = 100,
          weight_decay: float = 0.1,
          grad_clip: float = 1.0,
          eval_interval: int = 100,
          eval_iters: int = 20,
          seed: int = 1337,
          checkpoint_path: str = DEFAULT_CHECKPOINT) -> GPT:
    """Train a fresh model from scratch and save a checkpoint."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    print("Preparing dataset ...")
    text = download_dataset()
    stoi, itos = build_tokenizer(text)
    config.vocab_size = len(stoi)

    data = encode(text, stoi)
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    print(f"Corpus: {len(text):,} chars | vocab: {config.vocab_size}")
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    model = GPT(config)
    n_params = model.get_num_params()
    print(f"Model parameters: {n_params:,} (~{n_params / 1e6:.2f}M)")

    optimizer = model.configure_optimizers(
        weight_decay=weight_decay,
        learning_rate=learning_rate,
        betas=(0.9, 0.95),
        device_type="cpu",
    )

    model.train()
    t0 = time.time()
    best_val = float("inf")

    for it in range(max_iters):
        lr = get_lr(it, warmup_iters, max_iters, learning_rate, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % eval_interval == 0 or it == max_iters - 1:
            losses = estimate_loss(
                model, train_data, val_data,
                config.block_size, batch_size, eval_iters,
            )
            elapsed = time.time() - t0
            print(
                f"iter {it:5d} | train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | lr {lr:.2e} | {elapsed:6.1f}s"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(checkpoint_path, model, stoi, itos)

        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum_steps):
            x, y = get_batch(train_data, config.block_size, batch_size)
            _, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    save_checkpoint(checkpoint_path, model, stoi, itos)
    print(f"Training complete in {time.time() - t0:.1f}s | best val loss {best_val:.4f}")
    return model


# ---------------------------------------------------------------------------
# Interactive chat
# ---------------------------------------------------------------------------

def chat(checkpoint_path: str = DEFAULT_CHECKPOINT) -> None:
    """Load a checkpoint and interactively generate text."""
    try:
        model, stoi, itos = load_checkpoint(checkpoint_path)
    except (FileNotFoundError, KeyError) as exc:
        print(f"Could not load checkpoint: {exc}")
        return

    print(f"Loaded model from {checkpoint_path}")
    print(f"Parameters: {model.get_num_params():,}")
    print("Type a prompt and press Enter. Type 'exit' to return to the menu.\n")

    while True:
        try:
            prompt = input("prompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if prompt.strip().lower() in ("exit", "quit"):
            break
        if prompt == "":
            continue

        # Filter out characters the model has never seen.
        prompt = "".join(ch for ch in prompt if ch in stoi)
        if prompt == "":
            print("(prompt contained no known characters)")
            continue

        try:
            max_tokens = int(input("max new tokens [200]> ") or "200")
        except ValueError:
            max_tokens = 200
        try:
            temperature = float(input("temperature [0.8]> ") or "0.8")
        except ValueError:
            temperature = 0.8
        try:
            top_k = int(input("top_k [40]> ") or "40")
        except ValueError:
            top_k = 40

        idx = torch.tensor([encode(prompt, stoi).astype(np.int64)], dtype=torch.long)
        out = model.generate(
            idx,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        print("\n" + decode(out[0], itos) + "\n")


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------

def prompt_int(label: str, default: int) -> int:
    try:
        raw = input(f"{label} [{default}]> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"Invalid value, using default {default}.")
        return default


def prompt_float(label: str, default: float) -> float:
    try:
        raw = input(f"{label} [{default}]> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"Invalid value, using default {default}.")
        return default


def prompt_str(label: str, default: str) -> str:
    try:
        raw = input(f"{label} [{default}]> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return raw if raw else default


def train_new_model() -> None:
    print("\n--- Train a new ~1M parameter GPT ---")
    max_iters = prompt_int("Training iterations", 2000)
    batch_size = prompt_int("Batch size", 32)
    grad_accum = prompt_int("Gradient accumulation steps", 1)
    learning_rate = prompt_float("Learning rate", 3e-3)
    block_size = prompt_int("Context length (block size)", 256)
    n_layer = prompt_int("Number of layers", 5)
    n_head = prompt_int("Number of attention heads", 8)
    n_embd = prompt_int("Embedding dimension", 128)
    checkpoint_path = prompt_str("Checkpoint path", DEFAULT_CHECKPOINT)

    config = GPTConfig(
        vocab_size=65,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.0,
        bias=True,
    )

    train(
        config,
        max_iters=max_iters,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        learning_rate=learning_rate,
        checkpoint_path=checkpoint_path,
    )


def interactive() -> None:
    print("=" * 60)
    print("  ~1M Parameter GPT - CPU Edition")
    print("=" * 60)

    while True:
        print("\nMenu")
        print("  1) Train a new model")
        print("  2) Chat with a loaded model")
        print("  3) Exit")
        try:
            choice = input("Select an option [1-3]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if choice == "1":
            train_new_model()
        elif choice == "2":
            checkpoint_path = prompt_str("Checkpoint path", DEFAULT_CHECKPOINT)
            chat(checkpoint_path)
        elif choice == "3" or choice.lower() in ("exit", "quit", "q"):
            break
        else:
            print("Invalid option, please choose 1, 2, or 3.")

    print("Goodbye.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    interactive()


if __name__ == "__main__":
    main()
