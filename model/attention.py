import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, n_embd=128, n_head=4, context_length=64, dropout=0.1):
        super().__init__()

        assert n_embd % n_head == 0

        self.n_embd = n_embd
        self.context_length = context_length
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # 3 spearate learnable matrices W_Q, W_K, W_V
        # Each takes (B,T,C) -> (B,T,C)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        # combine information from all heads
        self.proj = nn.Linear(n_embd, n_embd)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: lower-traingular matrix of 1s of shape(T,T)
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        # if nn.Linear its trained, here registered as buffer so it moves to GPU with the model but isnt trained
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # split embedding dimensions into the attention head
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # shape: [B, n_head, T, head_dim]

        # computing the attention scores
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # shape: [b, n_head, T, T]

        # mask out future tokens with -inf (slice :T, :T in case T < context_length)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))

        # softmax turns scores into probs
        weights = F.softmax(scores, dim=-1)  # (B,T,T)
        weights = self.attn_dropout(weights)

        # Message passing: weighted sum of value vector
        # (B,T,T) @ (B,T,C) -> (B,T,C)
        out = weights @ v

        # combining all the heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.proj(out)
        out = self.resid_dropout(out)

        return out


if __name__ == "__main__":
    attn = MultiHeadCausalSelfAttention(n_embd=128, context_length=64, dropout=0.1)
    x = torch.randn(32, 64, 128)
    out = attn(x)

    print("Input shape: ", tuple(x.shape))
    print("Output shape: ", tuple(out.shape))
