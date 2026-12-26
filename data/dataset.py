import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class GPTDataset(Dataset):
    def __init__(self, token_stream, context_length=64, stride=64):
        self.token_stream = token_stream
        self.context_length = context_length
        self.stride = stride

        if len(token_stream) <= context_length:
            self.num_windows = 0
        else:
            # windows = [(N - L - 1) / S] + 1
            self.num_windows = (len(token_stream) - context_length - 1) // stride + 1

    def __len__(self):
        return self.num_windows

    def __getitem__(self, idx):
        start = idx * self.stride
        # [0:64] -> 0 to 63(start is included but stop is excluded)
        x = self.token_stream[start : start + self.context_length]
        # [1:65] -> 1 to 64 (same start is included stop is excluded)
        y = self.token_stream[start + 1 : start + self.context_length + 1]
        return torch.from_numpy(x).long(), torch.from_numpy(y).long()


if __name__ == "__main__":
    context_length = 64
    stride = 64
    batch_size = 32

    train_stream = np.fromfile("data/processed/train.bin", dtype=np.uint16).astype(
        np.int64
    )
    val_stream = np.fromfile("data/processed/val.bin", dtype=np.uint16).astype(np.int64)

    # both of these are instance of the class
    train_ds = GPTDataset(train_stream, context_length=context_length, stride=stride)
    val_ds = GPTDataset(val_stream, context_length=context_length, stride=stride)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=True
    )

    for x, y in train_loader:
        print(x.shape, y.shape)
        break
    print(f"Train windows: {len(train_ds):,} | Val windows: {len(val_ds):,}")
    print(f"x: {tuple(x.shape)} {x.dtype} | y: {tuple(y.shape)} {y.dtype}")
    print("Shift check:", torch.equal(y[:, :-1], x[:, 1:]))
