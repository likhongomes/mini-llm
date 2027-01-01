import math
import time

from pathlib import Path
from dataclasses import asdict
from datetime import timedelta

import numpy as np
import torch

from tokenizers import Tokenizer
from model import GPT

from config import (
    GPTConfig,
    get_device,
    batch_size,
    epochs,
    seed,
    learning_rate,
    min_learning_rate,
    warmup_steps,
    weight_decay,
    eval_interval,
    eval_iters,
    checkpoint_interval,
    resume,
    max_grad_norm
)


# ==========================================
# Initialization
# ==========================================

torch.manual_seed(seed)

device = get_device()

print(f"Training device: {device}")


DATA_DIR = Path("data/processed_v4")

CHECKPOINT_DIR = Path("checkpoints/v5")

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model_v5.pt"


# ==========================================
# Load tokenizer
# ==========================================

tokenizer = Tokenizer.from_file(
    str(DATA_DIR / "tokenizer.json")
)

config = GPTConfig(
    vocab_size=tokenizer.get_vocab_size()
)


# ==========================================
# Load memory-mapped datasets
# ==========================================

train_data = np.memmap(
    DATA_DIR / "train.bin",
    dtype=np.uint16,
    mode="r"
)

val_data = np.memmap(
    DATA_DIR / "validation.bin",
    dtype=np.uint16,
    mode="r"
)


print(f"Training tokens: {len(train_data):,}")

print(f"Validation tokens: {len(val_data):,}")

print(f"Vocabulary size: {config.vocab_size:,}")


if min(len(train_data), len(val_data)) <= config.block_size:
    raise ValueError("Dataset is too small")


# ==========================================
# Calculate training steps
# ==========================================

tokens_per_step = batch_size * config.block_size

num_blocks = (
    len(train_data) - 1
) // config.block_size

remaining_tokens = (
    len(train_data) - 1
) % config.block_size

full_block_steps = math.ceil(
    num_blocks / batch_size
)

# Include the final partial sequence, if present
steps_per_epoch = full_block_steps + int(
    remaining_tokens > 0
)

max_iters = steps_per_epoch * epochs


print(f"Batch size: {batch_size}")

print(f"Context window: {config.block_size}")

print(f"Tokens per full step: {tokens_per_step:,}")

print(f"Total complete blocks: {num_blocks:,}")

print(f"Steps per epoch: {steps_per_epoch:,}")

print(f"Total epochs: {epochs}")

print(f"Total training steps: {max_iters:,}")


if max_iters <= warmup_steps:
    raise ValueError(
        "Total training steps must exceed warmup steps"
    )


# ==========================================
# Generate shuffled indices for each epoch
# ==========================================

def get_epoch_indices(epoch):

    generator = torch.Generator()

    generator.manual_seed(seed + epoch)

    return torch.randperm(
        num_blocks,
        generator=generator
    )


# ==========================================
# Get training batch
# ==========================================

def get_train_batch(indices):

    offsets = indices.numpy() * config.block_size

    batch = np.stack([
        train_data[
            offset:offset + config.block_size + 1
        ]
        for offset in offsets
    ])

    batch = torch.from_numpy(
        batch.astype(np.int64)
    )

    x = batch[:, :-1]
    y = batch[:, 1:]

    return x.to(device), y.to(device)


# ==========================================
# Get final partial training sequence
# ==========================================

def get_remaining_batch():

    offset = num_blocks * config.block_size

    batch = torch.from_numpy(
        train_data[offset:].astype(np.int64)
    ).unsqueeze(0)

    x = batch[:, :-1]
    y = batch[:, 1:]

    return x.to(device), y.to(device)


# ==========================================
# Evaluate training and validation loss
# ==========================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split, dataset in [
        ("train", train_data),
        ("val", val_data)
    ]:

        generator = torch.Generator()

        generator.manual_seed(seed)

        losses = []

        for _ in range(eval_iters):

            indices = torch.randint(
                0,
                len(dataset) - config.block_size,
                (batch_size,),
                generator=generator
            )

            batch = np.stack([
                dataset[
                    i:i + config.block_size + 1
                ]
                for i in indices.tolist()
            ])

            batch = torch.from_numpy(
                batch.astype(np.int64)
            )

            x = batch[:, :-1].to(device)

            y = batch[:, 1:].to(device)

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# ==========================================
# Initialize model
# ==========================================

model = GPT(config).to(device)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Model parameters: {parameters:,}")


# ==========================================
# Initialize optimizer
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)


# ==========================================
# Learning rate scheduler
# ==========================================

warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=0.01,
    end_factor=1.0,
    total_iters=warmup_steps
)

cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max_iters - warmup_steps,
    eta_min=min_learning_rate
)

scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[warmup, cosine],
    milestones=[warmup_steps]
)


# ==========================================
# Training configuration for resume checks
# ==========================================

run_config = {
    "epochs": epochs,
    "batch_size": batch_size,
    "seed": seed,
    "learning_rate": learning_rate,
    "min_learning_rate": min_learning_rate,
    "warmup_steps": warmup_steps,
    "weight_decay": weight_decay,
    "max_grad_norm": max_grad_norm,
    "max_iters": max_iters,
    "training_tokens": len(train_data),
    "validation_tokens": len(val_data)
}


# ==========================================
# Save checkpoint
# ==========================================

def save_checkpoint(
    path,
    step,
    best_val_loss,
    latest_val_loss
):

    checkpoint = {
        "step": step,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "config": asdict(config),

        "run_config": run_config,

        "tokenizer": tokenizer.to_str(),

        "tokenizer_type": "byte-level-bpe",

        "val_loss": latest_val_loss,

        "best_val_loss": best_val_loss,

        "max_iters": max_iters,

        "rng_state": torch.get_rng_state()
    }

    if device == "mps":

        checkpoint["mps_rng_state"] = (
            torch.mps.get_rng_state()
        )

    elif device == "cuda":

        checkpoint["cuda_rng_state"] = (
            torch.cuda.get_rng_state()
        )

    # Atomic checkpoint replacement
    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(path)


# ==========================================
# Resume previous training
# ==========================================

start_step = 0

best_val_loss = float("inf")

latest_val_loss = float("inf")


if resume and LATEST_CHECKPOINT.exists():

    print("\nLoading previous checkpoint...")

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    if (
        checkpoint["run_config"] != run_config
        or checkpoint["config"] != asdict(config)
        or checkpoint["tokenizer"] != tokenizer.to_str()
    ):

        raise ValueError(
            "Checkpoint configuration does not match "
            "the current training configuration."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_step = checkpoint["step"]

    best_val_loss = checkpoint["best_val_loss"]

    latest_val_loss = checkpoint["val_loss"]

    torch.set_rng_state(
        checkpoint["rng_state"]
    )

    if (
        device == "mps"
        and "mps_rng_state" in checkpoint
    ):

        torch.mps.set_rng_state(
            checkpoint["mps_rng_state"]
        )

    elif (
        device == "cuda"
        and "cuda_rng_state" in checkpoint
    ):

        torch.cuda.set_rng_state(
            checkpoint["cuda_rng_state"]
        )

    del checkpoint

    print(f"Resuming from step: {start_step:,}")

    print(f"Best validation loss: {best_val_loss:.4f}")

else:

    print("\nStarting V5 training from scratch.")


# ==========================================
# Training loop
# ==========================================

start_time = time.perf_counter()

step = start_step

session_tokens = 0

model.train()


for epoch in range(
    start_step // steps_per_epoch,
    epochs
):

    print(f"\nEpoch {epoch + 1}/{epochs}")

    shuffled_indices = get_epoch_indices(epoch)

    first_batch = (
        start_step % steps_per_epoch
        if epoch == start_step // steps_per_epoch
        else 0
    )

    for batch_idx in range(
        first_batch,
        steps_per_epoch
    ):

        # ----------------------------------
        # Load training batch
        # ----------------------------------

        if batch_idx < full_block_steps:

            start = batch_idx * batch_size

            end = start + batch_size

            indices = shuffled_indices[start:end]

            x, y = get_train_batch(indices)

        else:

            x, y = get_remaining_batch()

        # ----------------------------------
        # Forward propagation
        # ----------------------------------

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, y)

        # ----------------------------------
        # Backpropagation
        # ----------------------------------

        loss.backward()

        # ----------------------------------
        # Gradient clipping
        # ----------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
            error_if_nonfinite=True
        )

        # ----------------------------------
        # Update model weights
        # ----------------------------------

        current_lr = optimizer.param_groups[0]["lr"]

        optimizer.step()

        scheduler.step()

        step += 1

        session_tokens += y.numel()

        # ----------------------------------
        # Evaluation
        # ----------------------------------

        if (
            step == 1
            or step % eval_interval == 0
            or step == max_iters
            or step % steps_per_epoch == 0
        ):

            losses = estimate_loss()

            train_loss = losses["train"]

            latest_val_loss = losses["val"]

            perplexity = math.exp(
                latest_val_loss
            )

            # ----------------------------------
            # Performance monitoring
            # ----------------------------------

            elapsed = (
                time.perf_counter() - start_time
            )

            completed_steps = step - start_step

            steps_per_second = (
                completed_steps / elapsed
            )

            tokens_per_second = (
                session_tokens / elapsed
            )

            remaining_steps = max_iters - step

            eta_seconds = (
                remaining_steps / steps_per_second
            )

            eta = timedelta(
                seconds=int(eta_seconds)
            )

            progress = (
                step / max_iters
            ) * 100

            epoch_progress = (
                (batch_idx + 1) / steps_per_epoch
            ) * 100

            print(
                f"\nEpoch: {epoch + 1}/{epochs} | "
                f"Step: {step:,}/{max_iters:,}"
            )

            print(
                f"Progress: {progress:.2f}% | "
                f"Epoch progress: {epoch_progress:.2f}%"
            )

            print(
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {latest_val_loss:.4f} | "
                f"Perplexity: {perplexity:.2f}"
            )

            print(
                f"LR: {current_lr:.8f} | "
                f"Tokens/s: {tokens_per_second:,.0f} | "
                f"ETA: {eta}"
            )

            # ----------------------------------
            # Save best model
            # ----------------------------------

            if latest_val_loss < best_val_loss:

                best_val_loss = latest_val_loss

                save_checkpoint(
                    BEST_CHECKPOINT,
                    step,
                    best_val_loss,
                    latest_val_loss
                )

                print("Saved new best model")

            # ----------------------------------
            # Save latest resumable checkpoint
            # ----------------------------------

            save_checkpoint(
                LATEST_CHECKPOINT,
                step,
                best_val_loss,
                latest_val_loss
            )

        # ----------------------------------
        # Save periodic checkpoint
        # ----------------------------------

        if step % checkpoint_interval == 0:

            save_checkpoint(
                CHECKPOINT_DIR / f"step_{step}.pt",
                step,
                best_val_loss,
                latest_val_loss
            )

            print(
                f"Saved periodic checkpoint: {step:,}"
            )


# ==========================================
# Training complete
# ==========================================

total_time = timedelta(
    seconds=int(
        time.perf_counter() - start_time
    )
)

print("\n===================================")
print("Training complete")
print("===================================")

print(f"Total epochs: {epochs}")

print(f"Total steps: {step:,}")

print(f"Best validation loss: {best_val_loss:.4f}")

print(f"Best perplexity: {math.exp(best_val_loss):.2f}")

print(f"Current session duration: {total_time}")

print(f"Best model saved at: {BEST_CHECKPOINT}")