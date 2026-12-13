"""Inference wrapper for trained PyTrace TriageTransformer checkpoint."""

from __future__ import annotations

from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F

from .dataset import collate_batch
from .model import ModelConfig, TriageTransformer
from .schema import DOMAINS, ROOT_CAUSES, TOOL_PROBES, TriageResult
from .tokenizer import DualTokenizer, NL_TOKEN, PAD_TOKEN, UNK_TOKEN

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "triage_transformer.pt"

_PATH_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|json|ya?ml|toml|txt))(?::(\d+))?")


def extract_file_paths(text: str) -> list[str]:
    """Extract unique workspace/code filenames or paths referenced in an error or query."""
    found: list[str] = []
    for match in _PATH_RE.finditer(text):
        path_str = match.group(1)
        if "/site-packages/" in path_str or "/lib/python" in path_str:
            continue
        item = f"{path_str}:{match.group(2)}" if match.group(2) else path_str
        if item not in found:
            found.append(item)
    return found


class TriagePredictor:
    """Loads the trained PyTorch 2.15 checkpoint and predicts root cause, domain, and probes."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
        device: str | None = None,
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. Run `.venv/bin/python -m pytrace.train` first."
            )

        if device is not None:
            self.device = torch.device(device)
        elif torch.accelerator.is_available():
            self.device = torch.accelerator.current_accelerator()
        else:
            self.device = torch.device("cpu")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.tokenizer = DualTokenizer.from_dict(ckpt["tokenizer"])
        self.config = ModelConfig.from_dict(ckpt["model_config"])
        self.model = TriageTransformer(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.best_val_macro_f1 = float(ckpt.get("best_val_macro_f1", 0.0))

    @torch.no_grad()
    def predict(self, text: str, probe_threshold: float = 0.45) -> TriageResult:
        """Run neural triage on a traceback, code snippet, or natural-language bug report."""
        start = time.perf_counter()
        tids, ngrams, raw_tokens = self.tokenizer.encode(text)
        batch = collate_batch(
            [
                {
                    "token_ids": tids,
                    "ngram_lists": ngrams,
                    "cause_idx": 0,
                    "domain_idx": 0,
                    "probe_vec": [0.0] * len(TOOL_PROBES),
                }
            ],
            max_len=self.tokenizer.max_len,
        )

        out = self.model(
            batch["token_ids"].to(self.device),
            batch["flat_ngrams"].to(self.device),
            batch["ngram_offsets"].to(self.device),
            batch["attention_mask"].to(self.device),
        )
        if self.device.type != "cpu" and torch.accelerator.is_available():
            torch.accelerator.synchronize()
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        cause_probs = F.softmax(out["cause_logits"][0], dim=-1).cpu().tolist()
        domain_probs = F.softmax(out["domain_logits"][0], dim=-1).cpu().tolist()
        probe_probs = torch.sigmoid(out["probe_logits"][0]).cpu().tolist()
        attn_weights = out["attn_weights"][0].cpu().tolist()

        cause_ranked = sorted(zip(ROOT_CAUSES, cause_probs), key=lambda kv: kv[1], reverse=True)
        domain_ranked = sorted(zip(DOMAINS, domain_probs), key=lambda kv: kv[1], reverse=True)
        probe_ranked = sorted(zip(TOOL_PROBES, probe_probs), key=lambda kv: kv[1], reverse=True)

        selected_probes = [(name, round(prob, 3)) for name, prob in probe_ranked if prob >= probe_threshold]
        if not selected_probes:
            selected_probes = [(probe_ranked[0][0], round(probe_ranked[0][1], 3))]

        # Aggregate attention weight per unique readable token (excluding punctuation/special tokens)
        token_scores: dict[str, float] = {}
        for tok, w in zip(raw_tokens, attn_weights[: len(raw_tokens)]):
            if tok in (PAD_TOKEN, UNK_TOKEN, NL_TOKEN) or (len(tok) == 1 and not tok.isalnum()):
                continue
            token_scores[tok] = token_scores.get(tok, 0.0) + float(w)
        top_tokens = sorted(token_scores.items(), key=lambda kv: kv[1], reverse=True)[:8]

        return TriageResult(
            root_cause=cause_ranked[0][0],
            root_cause_confidence=round(cause_ranked[0][1], 4),
            top_causes=[(name, round(p, 4)) for name, p in cause_ranked[:3]],
            domain=domain_ranked[0][0],
            domain_confidence=round(domain_ranked[0][1], 4),
            recommended_probes=selected_probes,
            attention_highlights=[(tok, round(score, 4)) for tok, score in top_tokens],
            extracted_paths=extract_file_paths(text),
            latency_ms=latency_ms,
            device=str(self.device),
        )
