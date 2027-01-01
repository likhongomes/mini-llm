from dataclasses import dataclass
import torch


@dataclass
class GPTConfig:
    vocab_size: int = 0
    block_size: int = 256
    n_embd: int = 256
    n_head: int = 8
    n_layer: int = 6
    dropout: float = 0.1


# Training configuration
batch_size = 16
epochs = 1
seed = 42

# Learning rate configuration
learning_rate = 3e-4
min_learning_rate = 3e-5
warmup_steps = 2000
weight_decay = 0.01

# Evaluation configuration
eval_interval = 1000
eval_iters = 30

# Checkpoint configuration
checkpoint_interval = 5000
resume = True

# Gradient clipping
max_grad_norm = 1.0


def get_device():

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"