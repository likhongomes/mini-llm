import json
import unicodedata

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tokenizer import Tokenizer


DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_LIMIT = 20_000_000
VAL_LIMIT = 1_000_000

BATCH_SIZE = 1000


train_files = sorted(
    DATA_DIR.rglob("train-*.parquet")
)

val_files = sorted(
    DATA_DIR.rglob("validation-*.parquet")
)

if not train_files or not val_files:
    raise FileNotFoundError(
        "Training or validation Parquet files missing"
    )


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)

    replacements = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "—": "-",
        "–": "-",
        "…": "...",
        "\r": ""
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text.strip()


def read_stories(files, limit):

    limit_per_file = limit // len(files)

    for file in files:

        parquet = pq.ParquetFile(file)

        total_chars = 0

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["text"]
        ):

            stories = batch.column(0).to_pylist()

            for story in stories:

                if not story:
                    continue

                story = clean_text(story)

                if len(story) < 100:
                    continue

                story += "\n\n"

                yield story

                total_chars += len(story)

                if total_chars >= limit_per_file:
                    break

            if total_chars >= limit_per_file:
                break


# Step 1: Build vocabulary from training data

print("Building vocabulary...")

characters = set()

for story in read_stories(train_files, TRAIN_LIMIT):
    characters.update(story)

# Reserve a character for previously unseen symbols
characters.add("\uFFFD")

tokenizer = Tokenizer(characters)

print(f"Vocabulary size: {tokenizer.vocab_size}")

if tokenizer.vocab_size > 65536:
    raise ValueError("Vocabulary exceeds uint16 capacity")


# Step 2: Save tokenizer

with open(
    OUTPUT_DIR / "tokenizer.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        tokenizer.characters,
        file,
        ensure_ascii=False
    )


# Step 3: Encode and save documents

def process_dataset(files, limit, output_name):

    total_tokens = 0
    total_stories = 0
    unknown_count = 0

    unknown_id = tokenizer.stoi["\uFFFD"]

    with open(OUTPUT_DIR / output_name, "wb") as file:

        for story in read_stories(files, limit):

            tokens = [
                tokenizer.stoi.get(char, unknown_id)
                for char in story
            ]

            unknown_count += tokens.count(unknown_id)

            token_array = np.asarray(
                tokens,
                dtype=np.uint16
            )

            file.write(token_array.tobytes())

            total_tokens += len(tokens)
            total_stories += 1

            if total_stories % 5000 == 0:
                print(
                    f"Stories: {total_stories:,} | "
                    f"Tokens: {total_tokens:,}"
                )

    print(f"\nCompleted: {output_name}")
    print(f"Total stories: {total_stories:,}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Unknown tokens: {unknown_count:,}")
    print(f"Size: {total_tokens * 2 / 1e6:.2f} MB\n")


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