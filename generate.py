from pathlib import Path

import torch

from tokenizers import Tokenizer

from config import GPTConfig, get_device
from model import GPT


# ==========================================
# Configuration
# ==========================================

device = get_device()

CHECKPOINT_PATH = Path(
    "checkpoints/v5/best_model_v5.pt"
)

TEMPERATURE = 0.8

TOP_K = 40

MAX_NEW_TOKENS = 300


# ==========================================
# Load checkpoint
# ==========================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)


# ==========================================
# Load configuration
# ==========================================

config = GPTConfig(
    **checkpoint["config"]
)


# ==========================================
# Load tokenizer
# ==========================================

tokenizer = Tokenizer.from_str(
    checkpoint["tokenizer"]
)

bos_id = tokenizer.token_to_id("<bos>")

eos_id = tokenizer.token_to_id("<eos>")


# ==========================================
# Load model
# ==========================================

model = GPT(config)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)

model.eval()


parameters = sum(
    p.numel()
    for p in model.parameters()
)


print("===================================")
print("Mini GPT V5")
print("===================================")

print(f"Model loaded on: {device}")

print(f"Training step: {checkpoint['step']:,}")

print(f"Validation loss: {checkpoint['val_loss']:.4f}")

print(f"Vocabulary size: {tokenizer.get_vocab_size():,}")

print(f"Model parameters: {parameters:,}")

print(f"Context window: {config.block_size}")

print(f"Temperature: {TEMPERATURE}")

print(f"Top K: {TOP_K}")

print("===================================")


del checkpoint


# ==========================================
# Generate text
# ==========================================

@torch.inference_mode()
def generate_story(
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_k=TOP_K
):

    tokens = [
        bos_id,
        *tokenizer.encode(prompt).ids
    ]

    context = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    for _ in range(max_new_tokens):

        context = model.generate(
            context,
            max_new_tokens=1,
            temperature=temperature,
            top_k=top_k
        )

        next_token = context[0, -1].item()

        if next_token == eos_id:
            break

    return tokenizer.decode(
        context[0].tolist(),
        skip_special_tokens=True
    )


# ==========================================
# Interactive inference
# ==========================================

while True:

    try:

        prompt = input("\nEnter prompt: ")

        if prompt.lower() in ("exit", "quit"):
            break

        print("\nGenerated story:\n")

        response = generate_story(prompt)

        print(response)

        print("\n-----------------------------------")

    except (KeyboardInterrupt, EOFError):

        print("\nExiting...")

        break