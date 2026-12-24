import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        # Query, Key and Value projections
        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd
        )

        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd
        )

        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        # Prevent tokens from attending to future tokens
        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )

        attention = attention.transpose(
            1, 2
        ).contiguous().reshape(B, T, C)

        return self.resid_dropout(
            self.proj(attention)
        )


class FeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.n_embd,
                4 * config.n_embd
            ),

            nn.GELU(),

            nn.Linear(
                4 * config.n_embd,
                config.n_embd
            ),

            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

        self.attention = CausalSelfAttention(config)
        self.ffn = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))

        return x


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

        self.position_embedding = nn.Embedding(
            config.block_size,
            config.n_embd
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(config)
                for _ in range(config.n_layer)
            ]
        )

        self.ln_final = nn.LayerNorm(config.n_embd)

        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False
        )

        self.apply(self._init_weights)

        # Share input and output embedding weights
        self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if isinstance(module, nn.Linear):
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        if T > self.config.block_size:
            raise ValueError("Context window exceeded")

        positions = torch.arange(
            T,
            device=idx.device
        )

        token_embeddings = self.token_embedding(idx)

        position_embeddings = self.position_embedding(
            positions
        )

        x = self.dropout(
            token_embeddings + position_embeddings
        )

        x = self.blocks(x)

        x = self.ln_final(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens=200,
        temperature=0.8,
        top_k=40
    ):
        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        for _ in range(max_new_tokens):

            context = idx[:, -self.config.block_size:]

            logits, _ = self(context)

            # Only predict the next token
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                if top_k < 1:
                    raise ValueError("top_k must be positive")

                values, _ = torch.topk(
                    logits,
                    min(top_k, logits.size(-1))
                )

                logits = logits.masked_fill(
                    logits < values[:, [-1]],
                    float("-inf")
                )

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx