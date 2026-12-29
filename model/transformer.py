import torch
import torch.nn as nn
from model.attention import MultiHeadCausalSelfAttention


class MLP(nn.Module):
    def __init__(self, n_embd=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd=128, n_head=4, context_length=64, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadCausalSelfAttention(
            n_embd=n_embd, n_head=n_head, context_length=context_length, dropout=dropout
        )
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd=n_embd, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))

        return x


if __name__ == "__main__":
    block = TransformerBlock(n_embd=128, context_length=64, dropout=0.1)
    dummy_x = torch.randn(32, 64, 128)
    out = block(dummy_x)

    print("Input shape: ", tuple(dummy_x.shape))
    print("Output shape: ", tuple(out.shape))
