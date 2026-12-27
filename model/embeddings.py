import torch
import torch.nn as nn


class GPTEmbeddings(nn.Module):
    def __init__(self, vocab_size=2048, context_length=64, n_embd=128, dropout=0.1):
        super().__init__()
        self.context_length = context_length

        # token lookup table (2048, 128)
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        # position lookup table (64, 128)
        self.pos_emb = nn.Embedding(context_length, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, idx):
        # idx shape: (B, T)
        B, T = idx.shape
        assert T <= self.context_length, f"Sequence length {T} > {self.context_length}"

        # generates tensor([0, 1, 2, ...,63])so self.pos_emb knows which rows to look up
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        # look at both the table and add them together
        tok = self.token_emb(idx)  # (B, T=64, n_embd)
        pos = self.pos_emb(pos)  # (T=64, n_embd)
        x = self.drop(tok + pos)  # (B,T,n_embd)

        return x


if __name__ == "__main__":
    emb = GPTEmbeddings(vocab_size=2048, context_length=64, n_embd=128, dropout=0.1)
    dummy_x = torch.randint(0, 2048, (32, 64))
    out = emb(dummy_x)
    print("Input shape:", tuple(dummy_x.shape))
    print("Output shape:", tuple(out.shape))
