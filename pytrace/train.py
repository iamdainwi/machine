"""Train, evaluate, and benchmark TriageTransformer on Apple Silicon MPS / PyTorch 2.15."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import (
    TriageDataset,
    build_datasets,
    collate_batch,
    keyword_baseline_predict,
)
from .model import ModelConfig, TriageTransformer
from .schema import DOMAINS, ROOT_CAUSE_TO_IDX, ROOT_CAUSES, TOOL_PROBES
from .tokenizer import DualTokenizer

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def select_device(preferred: str | None = None) -> torch.device:
    """Select preferred PyTorch 2.15 accelerator (MPS on Apple Silicon) or CPU."""
    if preferred:
        return torch.device(preferred)
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type != "cpu" and torch.accelerator.is_available():
        torch.accelerator.synchronize()


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class F1, and confusion matrix in NumPy."""
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for idx, name in enumerate(class_names):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[idx, :].sum()),
        }

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_multilabel_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    preds = (y_prob >= threshold).astype(np.int64)
    targets = y_true.astype(np.int64)
    tp = float(((preds == 1) & (targets == 1)).sum())
    fp = float(((preds == 1) & (targets == 0)).sum())
    fn = float(((preds == 0) & (targets == 1)).sum())
    denom = 2 * tp + fp + fn
    return round((2 * tp / denom) if denom > 0 else 0.0, 4)


@torch.no_grad()
def evaluate_loader(
    model: TriageTransformer,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_examples = 0

    cause_trues, cause_preds = [], []
    domain_trues, domain_preds = [], []
    probe_trues, probe_probs = [], []

    for batch in loader:
        bsz = batch["cause_targets"].size(0)
        token_ids = batch["token_ids"].to(device)
        flat_ngrams = batch["flat_ngrams"].to(device)
        ngram_offsets = batch["ngram_offsets"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        cause_targets = batch["cause_targets"].to(device)
        domain_targets = batch["domain_targets"].to(device)
        probe_targets = batch["probe_targets"].to(device)

        out = model(token_ids, flat_ngrams, ngram_offsets, attention_mask)
        cause_loss = F.cross_entropy(out["cause_logits"], cause_targets, label_smoothing=0.05)
        domain_loss = F.cross_entropy(out["domain_logits"], domain_targets, label_smoothing=0.05)
        probe_loss = F.binary_cross_entropy_with_logits(out["probe_logits"], probe_targets)
        loss = cause_loss + 0.35 * domain_loss + 0.50 * probe_loss

        total_loss += float(loss.item()) * bsz
        total_examples += bsz

        cause_trues.append(cause_targets.cpu().numpy())
        cause_preds.append(out["cause_logits"].argmax(dim=-1).cpu().numpy())
        domain_trues.append(domain_targets.cpu().numpy())
        domain_preds.append(out["domain_logits"].argmax(dim=-1).cpu().numpy())
        probe_trues.append(probe_targets.cpu().numpy())
        probe_probs.append(torch.sigmoid(out["probe_logits"]).cpu().numpy())

    c_true = np.concatenate(cause_trues)
    c_pred = np.concatenate(cause_preds)
    d_true = np.concatenate(domain_trues)
    d_pred = np.concatenate(domain_preds)
    p_true = np.concatenate(probe_trues)
    p_prob = np.concatenate(probe_probs)

    cause_metrics = compute_multiclass_metrics(c_true, c_pred, ROOT_CAUSES)
    domain_metrics = compute_multiclass_metrics(d_true, d_pred, DOMAINS)
    probe_micro_f1 = compute_multilabel_f1(p_true, p_prob)

    return {
        "loss": round(total_loss / max(1, total_examples), 4),
        "cause": cause_metrics,
        "domain": domain_metrics,
        "probe_micro_f1": probe_micro_f1,
    }


@torch.no_grad()
def benchmark_inference_latency(
    model: TriageTransformer,
    tokenizer: DualTokenizer,
    sample_texts: list[str],
    device: torch.device,
    runs: int = 30,
) -> float:
    """Measure average single-query inference latency in milliseconds."""
    model.eval()
    model_on_dev = model.to(device)
    encoded = [tokenizer.encode(t) for t in sample_texts[:10]]
    batches = [
        collate_batch(
            [{"token_ids": tids, "ngram_lists": ngs, "cause_idx": 0, "domain_idx": 0, "probe_vec": [0.0] * len(TOOL_PROBES)}],
            max_len=tokenizer.max_len,
        )
        for tids, ngs, _ in encoded
    ]

    # Warmup
    for b in batches[:3]:
        model_on_dev(
            b["token_ids"].to(device),
            b["flat_ngrams"].to(device),
            b["ngram_offsets"].to(device),
            b["attention_mask"].to(device),
        )
    sync_device(device)

    start = time.perf_counter()
    for i in range(runs):
        b = batches[i % len(batches)]
        model_on_dev(
            b["token_ids"].to(device),
            b["flat_ngrams"].to(device),
            b["ngram_offsets"].to(device),
            b["attention_mask"].to(device),
        )
    sync_device(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / runs, 3)


def save_training_plots(
    history: list[dict[str, float]],
    test_cm: np.ndarray,
    model_test_acc: float,
    model_test_f1: float,
    baseline_test_acc: float,
    baseline_test_f1: float,
    output_path: Path,
) -> None:
    """Generate a 3-panel diagnostic figure: curves, confusion matrix, and baseline comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    epochs = [h["epoch"] for h in history]

    # Panel 1: Loss and Validation Macro-F1
    ax0 = axes[0]
    ax0.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", color="#2563eb", lw=2)
    ax0.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", color="#f97316", lw=2)
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Multi-Task Loss")
    ax0.set_title("Training & Validation Loss")
    ax0.grid(alpha=0.25)
    ax0_twin = ax0.twinx()
    ax0_twin.plot(epochs, [h["val_macro_f1"] for h in history], label="Val Macro-F1", color="#16a34a", lw=2, ls="--")
    ax0_twin.set_ylabel("Val Macro-F1")
    ax0_twin.set_ylim(0.0, 1.05)
    lines1, labels1 = ax0.get_legend_handles_labels()
    lines2, labels2 = ax0_twin.get_legend_handles_labels()
    ax0.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    # Panel 2: Test Confusion Matrix
    ax1 = axes[1]
    im = ax1.imshow(test_cm, cmap="Blues")
    short_names = [c.replace("_or_", "/").replace("_", "\n") for c in ROOT_CAUSES]
    ax1.set_xticks(range(len(ROOT_CAUSES)))
    ax1.set_yticks(range(len(ROOT_CAUSES)))
    ax1.set_xticklabels(short_names, fontsize=6.5, rotation=35, ha="right")
    ax1.set_yticklabels(short_names, fontsize=6.5)
    ax1.set_title("Held-Out Test Confusion Matrix")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")
    for r in range(test_cm.shape[0]):
        for c in range(test_cm.shape[1]):
            val = int(test_cm[r, c])
            if val > 0:
                ax1.text(
                    c, r, str(val),
                    ha="center", va="center",
                    color="white" if val > test_cm.max() * 0.5 else "black",
                    fontsize=7,
                )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Panel 3: Held-Out Test Comparison vs Keyword Baseline
    ax2 = axes[2]
    labels = ["Accuracy", "Macro-F1"]
    x = np.arange(len(labels))
    width = 0.34
    ax2.bar(x - width / 2, [baseline_test_acc, baseline_test_f1], width, label="Keyword Baseline", color="#94a3b8")
    ax2.bar(x + width / 2, [model_test_acc, model_test_f1], width, label="TriageTransformer (MPS)", color="#2563eb")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Score")
    ax2.set_title("Unseen-Template Test Comparison")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)
    for bar in ax2.patches:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def train_and_evaluate(
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 4e-4,
    seed: int = 42,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    preferred_device: str | None = None,
) -> dict[str, Any]:
    """Train TriageTransformer on MPS/CPU, save best checkpoint, and run full test eval."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device(preferred_device)
    if device.type == "mps":
        torch.mps.manual_seed(seed)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_samples, val_samples, test_samples = build_datasets(seed=seed)

    tokenizer = DualTokenizer.fit(
        [s.text for s in train_samples],
        max_vocab=4096,
        min_freq=2,
        max_len=160,
        num_ngram_buckets=4096,
    )

    train_ds = TriageDataset(train_samples, tokenizer)
    val_ds = TriageDataset(val_samples, tokenizer)
    test_ds = TriageDataset(test_samples, tokenizer)

    collate_fn = partial(collate_batch, max_len=tokenizer.max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        num_ngram_buckets=tokenizer.num_ngram_buckets,
        max_len=tokenizer.max_len,
    )
    model = TriageTransformer(config).to(device)
    param_count = model.count_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_f1 = -1.0
    best_epoch = 0
    ckpt_path = artifacts_dir / "triage_transformer.pt"
    history: list[dict[str, float]] = []

    train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            bsz = batch["cause_targets"].size(0)
            token_ids = batch["token_ids"].to(device)
            flat_ngrams = batch["flat_ngrams"].to(device)
            ngram_offsets = batch["ngram_offsets"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            cause_targets = batch["cause_targets"].to(device)
            domain_targets = batch["domain_targets"].to(device)
            probe_targets = batch["probe_targets"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(token_ids, flat_ngrams, ngram_offsets, attention_mask)
            cause_loss = F.cross_entropy(out["cause_logits"], cause_targets, label_smoothing=0.05)
            domain_loss = F.cross_entropy(out["domain_logits"], domain_targets, label_smoothing=0.05)
            probe_loss = F.binary_cross_entropy_with_logits(out["probe_logits"], probe_targets)
            loss = cause_loss + 0.35 * domain_loss + 0.50 * probe_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item()) * bsz
            seen += bsz

        val_metrics = evaluate_loader(model, val_loader, device)
        train_loss = round(running_loss / max(1, seen), 4)
        val_f1 = val_metrics["cause"]["macro_f1"]
        val_acc = val_metrics["cause"]["accuracy"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "val_domain_acc": val_metrics["domain"]["accuracy"],
                "val_probe_f1": val_metrics["probe_micro_f1"],
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model_config": config.to_dict(),
                    "tokenizer": tokenizer.to_dict(),
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                },
                ckpt_path,
            )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}"
        )

    sync_device(device)
    train_seconds = round(time.perf_counter() - train_start, 2)

    # Load best checkpoint and evaluate on held-out unseen-template test set
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_model = TriageTransformer(ModelConfig.from_dict(ckpt["model_config"])).to(device)
    best_model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_loader(best_model, test_loader, device)

    # Baseline comparison on exact same test samples
    base_true = np.array([ROOT_CAUSE_TO_IDX[s.cause] for s in test_samples], dtype=np.int64)
    base_pred = np.array([ROOT_CAUSE_TO_IDX[keyword_baseline_predict(s.text)] for s in test_samples], dtype=np.int64)
    baseline_metrics = compute_multiclass_metrics(base_true, base_pred, ROOT_CAUSES)

    mps_latency_ms = benchmark_inference_latency(best_model, tokenizer, [s.text for s in test_samples], device)
    cpu_latency_ms = benchmark_inference_latency(best_model, tokenizer, [s.text for s in test_samples], torch.device("cpu"))

    plots_path = artifacts_dir / "training_curves.png"
    save_training_plots(
        history=history,
        test_cm=np.array(test_metrics["cause"]["confusion_matrix"], dtype=np.int64),
        model_test_acc=test_metrics["cause"]["accuracy"],
        model_test_f1=test_metrics["cause"]["macro_f1"],
        baseline_test_acc=baseline_metrics["accuracy"],
        baseline_test_f1=baseline_metrics["macro_f1"],
        output_path=plots_path,
    )

    report = {
        "pytorch_version": torch.__version__,
        "device": str(device),
        "parameters": param_count,
        "vocab_size": tokenizer.vocab_size,
        "dataset_sizes": {"train": len(train_samples), "val": len(val_samples), "test": len(test_samples)},
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "keyword_baseline_test": {
            "accuracy": baseline_metrics["accuracy"],
            "macro_f1": baseline_metrics["macro_f1"],
        },
        "latency_ms": {str(device): mps_latency_ms, "cpu": cpu_latency_ms},
        "checkpoint_path": str(ckpt_path),
        "plots_path": str(plots_path),
        "history": history,
    }
    report_path = artifacts_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTrace TriageTransformer on PyTorch 2.15 MPS.")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="Optional device override (mps or cpu)")
    args = parser.parse_args()

    report = train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        preferred_device=args.device,
    )
    print("\n=== Held-Out Test Summary ===")
    print(f"Device: {report['device']} | Params: {report['parameters']:,} | Train time: {report['train_seconds']}s")
    print(
        f"TriageTransformer -> Cause Acc: {report['test_metrics']['cause']['accuracy']:.4f}, "
        f"Macro-F1: {report['test_metrics']['cause']['macro_f1']:.4f}, "
        f"Domain Acc: {report['test_metrics']['domain']['accuracy']:.4f}, "
        f"Probe F1: {report['test_metrics']['probe_micro_f1']:.4f}"
    )
    print(
        f"Keyword Baseline  -> Cause Acc: {report['keyword_baseline_test']['accuracy']:.4f}, "
        f"Macro-F1: {report['keyword_baseline_test']['macro_f1']:.4f}"
    )
    print(f"Latency (ms/query): {report['latency_ms']}")
    print(f"Saved checkpoint: {report['checkpoint_path']}")
    print(f"Saved plot: {report['plots_path']}")


if __name__ == "__main__":
    main()
