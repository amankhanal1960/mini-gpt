import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd=128, context_length=64, dropout=0.1):
        super().__init__()
        self.n_embd = n_embd
        self.context_length = context_length

        # 3 spearate learnable matrices W_Q, W_K, W_V
        # Each takes (B,T,C) -> (B,T,C)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)

        # Causal mask: lower-traingular matrix of 1s of shape(T,T)
        mask = torch.tril(torch.ones(context_length, context_length))
        # if nn.Linear its trained, here registered as buffer so it moves to GPU with the model but isnt trained
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # computing the attention scores: (B,T,C) @ (B,C,T) -> (B,T,T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(C)

        # mask out future tokens with -inf (slice :T, :T in case T < context_length)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))

        # softmax turns scores into probs
        weights = F.softmax(scores, dim=-1)  # (B,T,T)
        weights = self.attn_dropout(weights)

        # Message passing: weighted sum of value vector
        # (B,T,T) @ (B,T,C) -> (B,T,C)
        out = weights @ v

        return out


if __name__ == "__main__":
    attn = CausalSelfAttention(n_embd=128, context_length=64, dropout=0.1)
    dummy_x = torch.randn(32, 64, 128)
    out = attn(dummy_x)

    print("Input shape: ", tuple(dummy_x.shape))
    print("Output shape: ", tuple(out.shape))

    with torch.no_grad():
        q = attn.query(dummy_x)
        k = attn.key(dummy_x)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(128)
        scores = scores.masked_fill(attn.mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        future_weights = torch.triu(weights[0], diagonal=1)
        print("Max future weight (should be 0.0):", future_weights.max().item())
        print("Row 0 sum (should be 1.0):", round(weights[0, 0].sum().item(), 4))
