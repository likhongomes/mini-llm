import numpy as np

from tokenizers import Tokenizer

from train_tokenizer import (
    DATA_DIR,
    OUTPUT_DIR,
    TRAIN_LIMIT,
    VAL_LIMIT,
    read_stories
)


tokenizer = Tokenizer.from_file(
    str(OUTPUT_DIR / "tokenizer.json")
)

train_files = sorted(
    DATA_DIR.rglob("train-*.parquet")
)

val_files = sorted(
    DATA_DIR.rglob("validation-*.parquet")
)

bos_id = tokenizer.token_to_id("<bos>")
eos_id = tokenizer.token_to_id("<eos>")

if tokenizer.get_vocab_size() > 65536:
    raise ValueError("Vocabulary exceeds uint16 capacity")


def process_dataset(files, limit, filename):

    total_tokens = 0
    total_chars = 0
    total_stories = 0

    with open(OUTPUT_DIR / filename, "wb") as file:

        for story in read_stories(files, limit):

            encoded = tokenizer.encode(story)

            tokens = [
                bos_id,
                *encoded.ids,
                eos_id
            ]

            token_array = np.asarray(
                tokens,
                dtype=np.uint16
            )

            file.write(token_array.tobytes())

            total_tokens += len(tokens)
            total_chars += len(story)
            total_stories += 1

            if total_stories % 5000 == 0:

                print(
                    f"Stories: {total_stories:,} | "
                    f"Tokens: {total_tokens:,}"
                )

    if total_tokens == 0:
        raise ValueError("No tokens generated")

    print(f"\nCompleted: {filename}")
    print(f"Stories: {total_stories:,}")
    print(f"Characters: {total_chars:,}")
    print(f"BPE tokens: {total_tokens:,}")

    print(
        f"Characters per token: "
        f"{total_chars / total_tokens:.2f}"
    )

    print(
        f"File size: "
        f"{total_tokens * 2 / 1e6:.2f} MB\n"
    )


process_dataset(
    train_files,
    TRAIN_LIMIT,
    "train.bin"
)

process_dataset(
    val_files,
    VAL_LIMIT,
    "validation.bin"
)

print("Data preparation complete.")