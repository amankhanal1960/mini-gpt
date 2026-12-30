# %%

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from model.gpt import GPTLanguageModel
from data.dataset import create_dataloaders
from tqdm import tqdm

batch_size = 16
context_length = 128
num_epochs = 10
max_steps = 75_000
eval_interval = 1000
eval_batches = 100
log_interval = 200
max_grad_norm = 1.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader = create_dataloaders(
    context_length=context_length, stride=context_length, batch_size=batch_size
)

model_config = {
    "vocab_size": 2048,
    "context_length": context_length,
    "n_embd": 256,
    "n_head": 8,
    "n_layer": 6,
    "dropout": 0.1,
}
model = GPTLanguageModel(**model_config).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

checkpoint_dir = Path("checkpoints/gpt_3")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

total_params = sum(p.numel() for p in model.parameters())

print(f"Parameters: {total_params:,}")


@torch.no_grad()
def estimate_loss(loader, max_batches=eval_batches):
    # model.eval() => train(false)
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch_idx, (x, y) in enumerate(loader):
        if batch_idx >= max_batches:
            break
        x = x.to(device)  # moves tensors to GPU
        y = y.to(device)

        logits = model(x)  # forward pass

        B, T, V = logits.shape  # (32, 64, 2048)

        loss = criterion(
            logits.reshape(B * T, V), y.reshape(B * T)
        )  # flattens all token to B*T (2048 tokens, 2048 scores) rows so CE computes a single mean loss

        # multiply the single mean by tokens and add it to the total loss from previous batch
        total_loss += loss.item() * y.numel()
        # adds the token count
        total_tokens += y.numel()

    model.train()
    # a single loss for a token
    return total_loss / total_tokens


best_val_loss = float("inf")
global_step = 0
last_val_loss = None
with tqdm(
    total=max_steps,
    desc="Training GPT",
    unit="step",
    dynamic_ncols=True,
    colour="green",
) as pbar:

    for epoch in range(1, num_epochs + 1):

        model.train()

        running_loss = 0.0
        running_batches = 0
        last_train_loss = None

        for batch_idx, (x, y) in enumerate(train_loader):

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            B, T, V = logits.shape

            loss = criterion(logits.reshape(B * T, V), y.reshape(B * T))

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            global_step += 1

            running_loss += loss.item()
            running_batches += 1

            # Update training progress information
            if global_step % log_interval == 0:

                last_train_loss = running_loss / running_batches

                running_loss = 0.0
                running_batches = 0

                pbar.set_postfix(
                    train_loss=f"{last_train_loss:.4f}",
                    val_loss=(
                        f"{last_val_loss:.4f}"
                        if last_val_loss is not None
                        else "pending"
                    ),
                )

            # Validation
            if global_step % eval_interval == 0:

                last_val_loss = estimate_loss(val_loader, max_batches=eval_batches)

                pbar.set_postfix(
                    train_loss=(
                        f"{last_train_loss:.4f}"
                        if last_train_loss is not None
                        else f"{loss.item():.4f}"
                    ),
                    val_loss=f"{last_val_loss:.4f}",
                )

                if last_val_loss < best_val_loss:

                    best_val_loss = last_val_loss

                    torch.save(
                        {
                            "epoch": epoch,
                            "step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "val_loss": last_val_loss,
                            "model_config": model_config,
                        },
                        checkpoint_dir / "best.pt",
                    )

                    tqdm.write(f"New best validation loss: {best_val_loss:.4f}")

            pbar.update(1)

            if global_step >= max_steps:
                break

        # Epoch-end evaluation
        val_loss = estimate_loss(val_loader, max_batches=100)

        torch.save(
            {
                "epoch": epoch,
                "step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "model_config": model_config,
            },
            checkpoint_dir / "last.pt",
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "model_config": model_config,
                },
                checkpoint_dir / "best.pt",
            )

        tqdm.write(
            f"Epoch {epoch} | "
            f"Train loss: {last_train_loss} | "
            f"Validation loss: {val_loss:.4f} | "
            f"Best: {best_val_loss:.4f}"
        )

        if global_step >= max_steps:
            break

print("\nTraining completed!")
print(f"Best validation loss: {best_val_loss:.4f}")
