import math
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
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
# Load processed dataset

DATA_DIR = Path("data/processed")

with open(
    DATA_DIR / "tokenizer.json",
    "r",
    encoding="utf-8"
) as file:

    characters = json.load(file)


tokenizer = Tokenizer(characters)

config = GPTConfig(
    vocab_size=tokenizer.vocab_size
)


# Memory-map training data
train_data = np.memmap(
    DATA_DIR / "train.bin",
    dtype=np.uint16,
    mode="r"
)

# Memory-map validation data
val_data = np.memmap(
    DATA_DIR / "validation.bin",
    dtype=np.uint16,
    mode="r"
)


print(f"Training tokens: {len(train_data):,}")
print(f"Validation tokens: {len(val_data):,}")
print(f"Vocabulary size: {tokenizer.vocab_size}")


def get_batch(split_name, generator=None):

    dataset = (
        train_data
        if split_name == "train"
        else val_data
    )

    indices = torch.randint(
        0,
        len(dataset) - config.block_size,
        (batch_size,),
        generator=generator
    )

    batch = np.stack([
        dataset[i:i + config.block_size + 1]
        for i in indices.tolist()
    ])

    batch = torch.from_numpy(
        batch.astype(np.int64)
    )

    x = batch[:, :-1]
    y = batch[:, 1:]

    return x.to(device), y.to(device)

def get_validation_batches():

    generator = torch.Generator()
    generator.manual_seed(42)

    for _ in range(eval_iters):

        yield get_batch(
            "val",
            generator=generator
        )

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


warmup_steps = 250

warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=0.01,
    end_factor=1.0,
    total_iters=warmup_steps
)

cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max_iters - warmup_steps,
    eta_min=3e-5
)

scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[warmup, cosine],
    milestones=[warmup_steps]
)

# Evaluate training and validation loss
@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    # Evaluate training loss
    train_losses = []

    for _ in range(eval_iters):
        x, y = get_batch("train")

        _, loss = model(x, y)

        train_losses.append(loss.item())

    results["train"] = sum(train_losses) / len(train_losses)

    # Evaluate validation loss using fixed batches
    val_losses = []

    for x, y in get_validation_batches():

        _, loss = model(x, y)

        val_losses.append(loss.item())

    results["val"] = sum(val_losses) / len(val_losses)

    model.train()

    return results


checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(exist_ok=True)

# Early stopping configuration
patience = 5
min_delta = 0.005

best_val_loss = float("inf")
reference_loss = float("inf")

counter = 0


# Training loop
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

    # NEW: Record learning rate used for this step
    current_lr = optimizer.param_groups[0]["lr"]

    # Update model weights
    optimizer.step()

    # NEW: Update learning rate for next step
    scheduler.step()

    # Evaluate model
    if (
        step == 1
        or step % eval_interval == 0
        or step == max_iters
    ):

        losses = estimate_loss()

        val_loss = losses["val"]
        perplexity = math.exp(val_loss)

        print(
            f"Step {step:5d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Perplexity: {perplexity:.2f} | "
            f"LR: {current_lr:.8f}"
        )

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),

                # NEW: Save scheduler state
                "scheduler_state_dict": scheduler.state_dict(),

                "config": asdict(config),
                "characters": tokenizer.characters,
                "step": step,
                "val_loss": best_val_loss
            }

            # NEW: Save as V2 to preserve your original model
            torch.save(
                checkpoint,
                checkpoint_dir / "best_model_v2.pt"
            )

            print("Saved new best model")

        # NEW: Early stopping logic
        if val_loss < reference_loss - min_delta:

            reference_loss = val_loss
            counter = 0

        else:

            counter += 1

            print(
                f"Early stopping counter: "
                f"{counter}/{patience}"
            )

        if counter >= patience:

            print(f"Early stopping at step {step}")
            break


print("Training complete")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best perplexity: {math.exp(best_val_loss):.2f}")