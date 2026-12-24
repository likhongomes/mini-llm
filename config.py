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


batch_size = 16
learning_rate = 3e-4
max_iters = 5000

eval_interval = 250
eval_iters = 30

seed = 42


def get_device():
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"