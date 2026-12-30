class Tokenizer:
    def __init__(self, characters):
        self.characters = sorted(set(characters))

        self.stoi = {
            char: i
            for i, char in enumerate(self.characters)
        }

        self.itos = {
            i: char
            for i, char in enumerate(self.characters)
        }

        self.vocab_size = len(self.characters)

    def encode(self, text):
        unknown = set(text) - set(self.characters)

        if unknown:
            raise ValueError(
                f"Unknown characters: {unknown}"
            )

        return [self.stoi[char] for char in text]

    def decode(self, tokens):
        return "".join(
            self.itos[token] for token in tokens
        )