import csv
import torch
from pathlib import Path
from typing import Optional
from torch.utils.data import DataLoader
from config import Config
from data import MyDataset, get_transforms, list_samples
from model import load_model
from train_eval import run_test


BEST_MACRO_NAME = "best_model.pth"
BEST_LOSS_NAME = "best_loss_model.pth"


def parse_seed_from_name(name: str) -> Optional[int]:
    if "_s" not in name:
        return None
    try:
        return int(name.split("_s")[-1])
    except ValueError:
        return None


def build_test_loader(cfg: Config) -> DataLoader:
    _, eval_tf = get_transforms(cfg)
    test_paths, test_labels = list_samples(cfg.test_root, cfg.num_classes)
    dataset = MyDataset(test_paths, test_labels, eval_tf)

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader


def evaluate_checkpoint(checkpoint_path: Path, cfg: Config, device: torch.device):
    model = load_model(
        checkpoint_path=str(checkpoint_path),
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        device=device,
    )

    loader = build_test_loader(cfg)
    class_names = [str(i) for i in range(cfg.num_classes)]
    metrics = run_test(model, loader, device, class_names)

    return {
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "accuracy": float(metrics["accuracy"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "per_class_rows": metrics["per_class_rows"],
    }


def experiment_matches(exp_name: str, include_prefixes: list[str]) -> bool:
    if not include_prefixes:
        return True
    return any(exp_name.startswith(prefix) for prefix in include_prefixes)


def main():
    outputs_root = Path("outputs")
    out_csv = Path("checkpoint_comparison.csv")
    out_per_class_csv = Path("checkpoint_comparison_per_class.csv")

    include_prefixes = [
        "G0_c5_base_",
        "G1_c5_dup_all_",
    ]

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    per_class_rows = []

    for exp_dir in sorted(outputs_root.iterdir()):
        if not exp_dir.is_dir():
            continue

        exp_name = exp_dir.name
        if not experiment_matches(exp_name, include_prefixes):
            continue

        best_macro_ckpt = exp_dir / BEST_MACRO_NAME
        best_loss_ckpt = exp_dir / BEST_LOSS_NAME

        if not best_macro_ckpt.exists() or not best_loss_ckpt.exists():
            print(f"Skipping {exp_name}: missing checkpoint(s)")
            continue

        print(f"Evaluating {exp_name}")
        seed = parse_seed_from_name(exp_name)

        try:
            macro_metrics = evaluate_checkpoint(best_macro_ckpt, cfg, device)
            loss_metrics = evaluate_checkpoint(best_loss_ckpt, cfg, device)
        except Exception as e:
            print(f"Failed on {exp_name}: {e}")
            continue

        row = {
            "experiment": exp_name,
            "seed": seed,
            "macro_ckpt_macro_f1": macro_metrics["macro_f1"],
            "macro_ckpt_weighted_f1": macro_metrics["weighted_f1"],
            "macro_ckpt_accuracy": macro_metrics["accuracy"],
            "macro_ckpt_balanced_accuracy": macro_metrics["balanced_accuracy"],
            "loss_ckpt_macro_f1": loss_metrics["macro_f1"],
            "loss_ckpt_weighted_f1": loss_metrics["weighted_f1"],
            "loss_ckpt_accuracy": loss_metrics["accuracy"],
            "loss_ckpt_balanced_accuracy": loss_metrics["balanced_accuracy"],
            "delta_macro_f1": macro_metrics["macro_f1"] - loss_metrics["macro_f1"],
            "delta_weighted_f1": macro_metrics["weighted_f1"] - loss_metrics["weighted_f1"],
            "delta_accuracy": macro_metrics["accuracy"] - loss_metrics["accuracy"],
            "delta_balanced_accuracy": macro_metrics["balanced_accuracy"] - loss_metrics["balanced_accuracy"],
            "winner_macro_f1": (
                "best_macro"
                if macro_metrics["macro_f1"] > loss_metrics["macro_f1"]
                else "best_loss"
                if macro_metrics["macro_f1"] < loss_metrics["macro_f1"]
                else "tie"
            ),
        }
        rows.append(row)

        macro_per_class = {r["class"]: r for r in macro_metrics["per_class_rows"]}
        loss_per_class = {r["class"]: r for r in loss_metrics["per_class_rows"]}

        for cls_name in sorted(macro_per_class.keys(), key=lambda x: int(x)):
            m = macro_per_class[cls_name]
            l = loss_per_class[cls_name]
            per_class_rows.append({
                "experiment": exp_name,
                "seed": seed,
                "class": cls_name,
                "macro_ckpt_f1": float(m["f1"]),
                "macro_ckpt_precision": float(m["precision"]),
                "macro_ckpt_recall": float(m["recall"]),
                "loss_ckpt_f1": float(l["f1"]),
                "loss_ckpt_precision": float(l["precision"]),
                "loss_ckpt_recall": float(l["recall"]),
                "delta_f1": float(m["f1"]) - float(l["f1"]),
                "delta_precision": float(m["precision"]) - float(l["precision"]),
                "delta_recall": float(m["recall"]) - float(l["recall"]),
            })

    if not rows:
        print("No rows collected.")
        return

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(out_per_class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)

    print(f"Saved {out_csv}")
    print(f"Saved {out_per_class_csv}")

    macro_wins = sum(r["winner_macro_f1"] == "best_macro" for r in rows)
    loss_wins = sum(r["winner_macro_f1"] == "best_loss" for r in rows)
    ties = sum(r["winner_macro_f1"] == "tie" for r in rows)

    avg_delta_macro = sum(r["delta_macro_f1"] for r in rows) / len(rows)
    avg_delta_weighted = sum(r["delta_weighted_f1"] for r in rows) / len(rows)
    avg_delta_acc = sum(r["delta_accuracy"] for r in rows) / len(rows)

    print("\nSummary")
    print("-------")
    print(f"Runs evaluated: {len(rows)}")
    print(f"best_macro wins (test macro F1): {macro_wins}")
    print(f"best_loss wins  (test macro F1): {loss_wins}")
    print(f"ties: {ties}")
    print(f"avg delta macro F1 (best_macro - best_loss): {avg_delta_macro:.6f}")
    print(f"avg delta weighted F1 (best_macro - best_loss): {avg_delta_weighted:.6f}")
    print(f"avg delta accuracy (best_macro - best_loss): {avg_delta_acc:.6f}")


if __name__ == "__main__":
    main()