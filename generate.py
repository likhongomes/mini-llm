import torch

from tokenizers import Tokenizer

from config import GPTConfig, get_device
from model import GPT


device = get_device()

checkpoint = torch.load(
    "checkpoints/best_model_v4.pt",
    map_location="cpu",
    weights_only=True
)

config = GPTConfig(
    **checkpoint["config"]
)

tokenizer = Tokenizer.from_str(
    checkpoint["tokenizer"]
)

model = GPT(config)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

bos_id = tokenizer.token_to_id("<bos>")
eos_id = tokenizer.token_to_id("<eos>")

print(f"Model loaded on {device}")
print(f"Training step: {checkpoint['step']}")
print(f"Validation loss: {checkpoint['val_loss']:.4f}")
print(f"Vocabulary: {tokenizer.get_vocab_size():,}")


@torch.inference_mode()
def generate_story(prompt, max_new_tokens=200):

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
            temperature=0.8,
            top_k=40
        )

        next_token = context[0, -1].item()

        if next_token == eos_id:
            break

    return tokenizer.decode(
        context[0].tolist(),
        skip_special_tokens=True
    )


while True:

    prompt = input("\nEnter prompt: ")

    if prompt.lower() == "exit":
        break

    print("\nGenerated story:\n")

    print(generate_story(prompt))