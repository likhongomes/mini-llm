from pathlib import Path

import unicodedata
import pyarrow.parquet as pq

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "processed_v4"

TRAIN_LIMIT = None #20_000_000
VAL_LIMIT = None #1_000_000

VOCAB_SIZE = 4096
BATCH_SIZE = 1000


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


def read_stories(files, limit=None):

    if not files:
        raise FileNotFoundError("No Parquet files found")

    limit_per_file = (
        limit // len(files)
        if limit is not None
        else None
    )

    for file in files:

        print(f"Reading {file.name}")

        parquet = pq.ParquetFile(file)

        total_chars = 0

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["text"]
        ):

            for story in batch.column(0).to_pylist():

                if not story:
                    continue

                story = clean_text(story)

                if len(story) < 100:
                    continue

                story += "\n\n"

                yield story

                total_chars += len(story)

                if (
                    limit_per_file is not None
                    and total_chars >= limit_per_file
                ):
                    break

            if (
                limit_per_file is not None
                and total_chars >= limit_per_file
            ):
                break


def train_tokenizer():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_files = sorted(
        DATA_DIR.rglob("train-*.parquet")
    )

    tokenizer = Tokenizer(
        BPE(unk_token="<unk>")
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
        special_tokens=[
            "<pad>",
            "<unk>",
            "<bos>",
            "<eos>"
        ]
    )

    print("Training BPE tokenizer...")

    tokenizer.train_from_iterator(
        read_stories(train_files, TRAIN_LIMIT),
        trainer=trainer
    )

    tokenizer.save(
        str(OUTPUT_DIR / "tokenizer.json")
    )

    print(
        f"Vocabulary size: {tokenizer.get_vocab_size():,}"
    )

    # Test tokenizer
    sentence = "Once upon a time, there was a little girl."

    encoded = tokenizer.encode(sentence)

    print("\nOriginal:", sentence)
    print("Tokens:", encoded.tokens)
    print("Token IDs:", encoded.ids)
    print("Characters:", len(sentence))
    print("BPE tokens:", len(encoded.ids))

    decoded = tokenizer.decode(encoded.ids)

    print("Decoded:", decoded)

    assert decoded == sentence

    print("\nTokenizer trained successfully!")


if __name__ == "__main__":
    train_tokenizer()