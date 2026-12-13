"""Dual subword-token + character-trigram tokenizer for tracebacks and queries."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any
import zlib

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
NL_TOKEN = "<nl>"
NUM_TOKEN = "<num>"

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]")


def _split_identifier(tok: str) -> list[str]:
    """Split camelCase and snake_case identifiers into lowercase sub-pieces."""
    if not tok or not (tok[0].isalpha() or tok[0] == "_"):
        return [tok]
    # Insert boundary between lowercase/digit and uppercase, then split on underscores.
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok)
    camel = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", camel)
    parts = [p.lower() for p in camel.split("_") if p]
    return parts if parts else [tok.lower()]


def tokenize_text(text: str) -> list[str]:
    """Tokenize multiline Python tracebacks, code snippets, and queries."""
    tokens: list[str] = []
    for line_idx, line in enumerate(text.splitlines()):
        if line_idx > 0:
            tokens.append(NL_TOKEN)
        for raw in _TOKEN_RE.findall(line):
            if raw.isdigit():
                # Keep small integer literals (e.g. dimension hints like 2, 3, 32) or normalize large ints.
                tokens.append(raw if len(raw) <= 2 else NUM_TOKEN)
            elif raw[0].isalpha() or raw[0] == "_":
                parts = _split_identifier(raw)
                # Keep the full lower token when single-piece, or emit sub-parts for long identifiers.
                if len(parts) == 1:
                    tokens.append(parts[0])
                else:
                    tokens.extend(parts)
            else:
                tokens.append(raw)
    return tokens if tokens else [UNK_TOKEN]


def char_trigram_hashes(token: str, num_buckets: int, max_ngrams: int = 12) -> list[int]:
    """Deterministically hash character 3-grams into [1, num_buckets - 1] (0 reserved for pad)."""
    if token in (PAD_TOKEN, UNK_TOKEN, NL_TOKEN, NUM_TOKEN):
        bucket = 1 + (zlib.crc32(token.encode("utf-8")) % (num_buckets - 1))
        return [bucket]
    padded = f"<{token}>"
    if len(padded) <= 3:
        grams = [padded]
    else:
        grams = [padded[i : i + 3] for i in range(len(padded) - 2)]
    grams = grams[:max_ngrams]
    return [1 + (zlib.crc32(g.encode("utf-8")) % (num_buckets - 1)) for g in grams]


class DualTokenizer:
    """Vocabulary + character-trigram tokenizer serializable into checkpoints."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        max_len: int = 160,
        num_ngram_buckets: int = 4096,
    ) -> None:
        if vocab is None:
            vocab = {
                PAD_TOKEN: 0,
                UNK_TOKEN: 1,
                NL_TOKEN: 2,
                NUM_TOKEN: 3,
            }
        self.vocab = vocab
        self.inv_vocab = {idx: tok for tok, idx in vocab.items()}
        self.max_len = max_len
        self.num_ngram_buckets = num_ngram_buckets

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def fit(
        cls,
        texts: list[str],
        max_vocab: int = 4096,
        min_freq: int = 2,
        max_len: int = 160,
        num_ngram_buckets: int = 4096,
    ) -> "DualTokenizer":
        """Build token vocabulary strictly from training texts."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize_text(text))

        vocab: dict[str, int] = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            NL_TOKEN: 2,
            NUM_TOKEN: 3,
        }
        for tok, freq in counts.most_common():
            if freq < min_freq or tok in vocab:
                continue
            if len(vocab) >= max_vocab:
                break
            vocab[tok] = len(vocab)
        return cls(vocab=vocab, max_len=max_len, num_ngram_buckets=num_ngram_buckets)

    def encode(self, text: str) -> tuple[list[int], list[list[int]], list[str]]:
        """Encode text into token IDs, per-token trigram bucket lists, and raw display tokens."""
        raw_tokens = tokenize_text(text)
        if len(raw_tokens) > self.max_len:
            head_len = min(32, self.max_len // 4)
            tail_len = self.max_len - head_len
            raw_tokens = raw_tokens[:head_len] + raw_tokens[-tail_len:]
        unk_id = self.vocab[UNK_TOKEN]
        token_ids = [self.vocab.get(tok, unk_id) for tok in raw_tokens]
        ngram_lists = [char_trigram_hashes(tok, self.num_ngram_buckets) for tok in raw_tokens]
        return token_ids, ngram_lists, raw_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab,
            "max_len": self.max_len,
            "num_ngram_buckets": self.num_ngram_buckets,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DualTokenizer":
        return cls(
            vocab=dict(payload["vocab"]),
            max_len=int(payload["max_len"]),
            num_ngram_buckets=int(payload["num_ngram_buckets"]),
        )
