"""Compact PyTorch 2.15 Multi-Task Transformer for Python/PyTorch error triage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import DOMAINS, ROOT_CAUSES, TOOL_PROBES


@dataclass
class ModelConfig:
    """Architecture hyperparameters for `TriageTransformer`."""

    vocab_size: int
    num_ngram_buckets: int = 4096
    max_len: int = 160
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 320
    dropout: float = 0.25
    token_dropout: float = 0.15
    num_causes: int = len(ROOT_CAUSES)
    num_domains: int = len(DOMAINS)
    num_probes: int = len(TOOL_PROBES)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w_in = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(self.drop(F.silu(gate) * up))


class TransformerEncoderBlock(nn.Module):
    """Pre-RMSNorm Transformer block using PyTorch scaled dot-product attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Bool mask of shape (B, 1, 1, S): True means keep, False means mask out.
        sdpa_mask = attn_mask[:, None, None, :]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.drop1(self.proj(attn_out))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class AttentionPooling(nn.Module):
    """Masked additive attention pooling that also exposes token importances."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.scorer(x).squeeze(-1)
        scores = scores.masked_fill(~attn_mask, -1e4)
        weights = F.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return pooled, weights


class TriageTransformer(nn.Module):
    """Dual subword + char-ngram multi-task Transformer for error triage."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
        self.ngram_emb = nn.EmbeddingBag(config.num_ngram_buckets, config.d_model, mode="mean")
        self.pos_emb = nn.Embedding(config.max_len, config.d_model)
        self.emb_norm = nn.RMSNorm(config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(config.d_model)
        self.pooling = AttentionPooling(config.d_model)

        self.cause_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.num_causes),
        )
        self.domain_head = nn.Linear(config.d_model, config.num_domains)
        self.probe_head = nn.Linear(config.d_model, config.num_probes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        flat_ngrams: torch.Tensor,
        ngram_offsets: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)

        tok_vec = self.token_emb(token_ids)
        ngram_vec = self.ngram_emb(flat_ngrams, ngram_offsets).view(bsz, seq_len, self.config.d_model)
        pos_vec = self.pos_emb(positions)

        x = (tok_vec + ngram_vec + pos_vec) * attention_mask.unsqueeze(-1).to(tok_vec.dtype)
        if self.training and self.config.token_dropout > 0.0:
            keep = (torch.rand((bsz, seq_len, 1), device=x.device) >= self.config.token_dropout).to(x.dtype)
            x = x * keep / (1.0 - self.config.token_dropout)
        x = self.emb_drop(self.emb_norm(x))

        for block in self.blocks:
            x = block(x, attention_mask)

        x = self.final_norm(x)
        pooled, attn_weights = self.pooling(x, attention_mask)

        return {
            "cause_logits": self.cause_head(pooled),
            "domain_logits": self.domain_head(pooled),
            "probe_logits": self.probe_head(pooled),
            "attn_weights": attn_weights,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
