import mlflow
import pandas as pd
import torch

from tokenizers import Tokenizer

from config import GPTConfig
from model import GPT


class MiniGPTWrapper(mlflow.pyfunc.PythonModel):

    # ==========================================
    # Load model and tokenizer
    # ==========================================

    def load_context(self, context):

        if torch.cuda.is_available():
            self.device = "cuda"

        elif torch.backends.mps.is_available():
            self.device = "mps"

        else:
            self.device = "cpu"

        checkpoint = torch.load(
            context.artifacts["checkpoint"],
            map_location="cpu",
            weights_only=True
        )

        self.config = GPTConfig(
            **checkpoint["config"]
        )

        self.tokenizer = Tokenizer.from_str(
            checkpoint["tokenizer"]
        )

        self.model = GPT(self.config)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)

        self.model.eval()

        self.bos_id = self.tokenizer.token_to_id(
            "<bos>"
        )

        self.eos_id = self.tokenizer.token_to_id(
            "<eos>"
        )

        if self.bos_id is None or self.eos_id is None:
            raise ValueError("Missing BOS or EOS token")

    # ==========================================
    # Generate text
    # ==========================================

    @torch.inference_mode()
    def generate_story(
        self,
        prompt,
        max_new_tokens=150,
        temperature=0.8,
        top_k=40
    ):

        tokens = [
            self.bos_id,
            *self.tokenizer.encode(prompt).ids
        ]

        context = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=self.device
        )

        for _ in range(max_new_tokens):

            context = self.model.generate(
                context,
                max_new_tokens=1,
                temperature=temperature,
                top_k=top_k
            )

            next_token = context[0, -1].item()

            if next_token == self.eos_id:
                break

        return self.tokenizer.decode(
            context[0].tolist(),
            skip_special_tokens=True
        )

    # ==========================================
    # MLflow prediction interface
    # ==========================================

    def predict(self, context, model_input, params=None):

        if not isinstance(model_input, pd.DataFrame):

            raise TypeError(
                "Expected a pandas DataFrame"
            )

        if "prompt" not in model_input.columns:

            raise ValueError(
                "Input must contain a prompt column"
            )

        results = []

        for prompt in model_input["prompt"]:

            if not isinstance(prompt, str):

                raise ValueError(
                    "Each prompt must be a string"
                )

            story = self.generate_story(prompt)

            results.append(story)

        return pd.DataFrame({
            "generated_story": results
        })


# Define the MLflow model
mlflow.models.set_model(MiniGPTWrapper())