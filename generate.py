import torch

from config import GPTConfig, get_device
from tokenizer import Tokenizer
from transformer import GPT


device = get_device()

checkpoint = torch.load(
    "checkpoints/best_model_v2.pt",
    map_location="cpu",
    weights_only=True
)

config = GPTConfig(
    **checkpoint["config"]
)

tokenizer = Tokenizer(
    checkpoint["characters"]
)

model = GPT(config)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

print(f"Model loaded on {device}")
print(f"Training step: {checkpoint['step']}")
print(f"Validation loss: {checkpoint['val_loss']:.4f}")

while True:
    prompt = input("\nEnter prompt: ")

    if prompt.lower() == "exit":
        break

    if not prompt:
        continue

    try:
        tokens = tokenizer.encode(prompt)
    except ValueError as error:
        print(error)
        continue

    context = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    output = model.generate(
        context,
        max_new_tokens=300,
        temperature=0.8,
        top_k=40
    )

    result = tokenizer.decode(
        output[0].tolist()
    )

    print("\nGenerated text:\n")
    print(result)