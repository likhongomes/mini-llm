import math
from pathlib import Path
from dataclasses import asdict

import torch

from config import (
    GPTConfig,
    get_device,
    batch_size,
    learning_rate,
    max_iters,
    eval_interval,
    eval_iters,
    seed
)

from tokenizer import Tokenizer
from transformer import GPT


torch.manual_seed(seed)

device = get_device()

print(f"Training device: {device}")

# Load dataset
text = Path("data/input.txt").read_text(
    encoding="utf-8"
)

# Build tokenizer
tokenizer = Tokenizer(text)

config = GPTConfig(
    vocab_size=tokenizer.vocab_size
)

print(f"Dataset size: {len(text):,} characters")
print(f"Vocabulary size: {config.vocab_size}")

# Convert dataset into token IDs
data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# 90% training, 10% validation
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

if min(len(train_data), len(val_data)) <= config.block_size:
    raise ValueError("Dataset is too small for context window")


def get_batch(split_name):
    dataset = (
        train_data
        if split_name == "train"
        else val_data
    )

    indices = torch.randint(
        0,
        len(dataset) - config.block_size,
        (batch_size,)
    )

    x = torch.stack([
        dataset[i:i + config.block_size]
        for i in indices
    ])

    y = torch.stack([
        dataset[i + 1:i + config.block_size + 1]
        for i in indices
    ])

    return x.to(device), y.to(device)


# Initialize model
model = GPT(config).to(device)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Model parameters: {parameters:,}")


# Initialize optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.01
)


# Evaluate training and validation loss
@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split_name in ["train", "val"]:
        losses = []

        for _ in range(eval_iters):
            x, y = get_batch(split_name)

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split_name] = sum(losses) / len(losses)

    model.train()

    return results


checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(exist_ok=True)

best_val_loss = float("inf")


# Training loop
for step in range(1, max_iters + 1):

    # Get training batch
    x, y = get_batch("train")

    # Forward propagation
    logits, loss = model(x, y)

    # Clear previous gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update weights
    optimizer.step()

    if step == 1 or step % eval_interval == 0 or step == max_iters:

        losses = estimate_loss()

        perplexity = math.exp(losses["val"])

        print(
            f"Step {step:5d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {losses['val']:.4f} | "
            f"Perplexity: {perplexity:.2f}"
        )

        # Save best model
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": asdict(config),
                "characters": tokenizer.characters,
                "step": step,
                "val_loss": best_val_loss
            }

            torch.save(
                checkpoint,
                checkpoint_dir / "best_model.pt"
            )

            print("Saved new best model")


print("Training complete")