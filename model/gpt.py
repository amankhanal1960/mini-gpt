from sympy import N
import torch
import torch.nn as nn

from model.embeddings import GPTEmbeddings
from model.transformer import TransformerBlock


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size=2048,
        context_length=64,
        n_embd=128,
        n_head=4,
        n_layer=2,
        dropout=0.1,
    ):
        super().__init__()

        self.context_length = context_length

        # token and positional embeddings
        self.embeddings = GPTEmbeddings(
            vocab_size=vocab_size,
            context_length=context_length,
            n_embd=n_embd,
            dropout=dropout,
        )

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd=n_embd,
                    n_head=n_head,
                    context_length=context_length,
                    dropout=dropout,
                )
                for _ in range(n_layer)
            ]
        )

        # final normalization
        self.ln_f = nn.LayerNorm(n_embd)

        # predict the vocabualry logits
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape

        assert T <= self.context_length

        # Embeddings
        x = self.embeddings(idx)

        # Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.ln_f(x)

        # Vocabulary predictions
        logits = self.lm_head(x)

        return logits


if __name__ == "__main__":

    model = GPTLanguageModel()

    dummy_idx = torch.randint(0, 2048, (32, 64))
    logits = model(dummy_idx)

    print("Input:", dummy_idx.shape)
    print("Output:", logits.shape)
    print("NaN:", torch.isnan(logits).any().item())

    total_params = sum(p.numel() for p in model.parameters())

    print("Parameters:", total_params)
