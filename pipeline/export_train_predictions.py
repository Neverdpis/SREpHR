import csv
import numpy as np
import torch
from collections import Counter
from pathlib import Path
from torch.utils.data import DataLoader
from config import Config
from data import MyDataset, get_transforms, build_base_split
from model import load_model


CHECKPOINT_PATH = "outputs/A_core_no_over_s42/best_model.pth"
OUT_DIR = Path("outputs/train_group_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    rows = []

    for inputs, labels, paths in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)

        probs_np = probs.cpu().numpy()
        confs_np = confs.cpu().numpy()
        preds_np = preds.cpu().numpy()
        labels_np = labels.cpu().numpy()

        for i, path in enumerate(paths):
            row = {
                "path": path,
                "true_label": int(labels_np[i]),
                "pred_label": int(preds_np[i]),
                "correct": int(preds_np[i] == labels_np[i]),
                "confidence": float(confs_np[i]),
            }
            for c in range(probs_np.shape[1]):
                row[f"prob_{c}"] = float(probs_np[i, c])
            rows.append(row)

    return rows


def assign_groups(rows, num_classes=7):
    class_to_confs = {c: [] for c in range(num_classes)}
    for row in rows:
        class_to_confs[row["true_label"]].append(row["confidence"])

    class_medians = {
        c: float(np.median(class_to_confs[c])) if len(class_to_confs[c]) > 0 else 0.0
        for c in range(num_classes)
    }

    for c in range(num_classes):
        class_rows = [r for r in rows if r["true_label"] == c]
        confs = np.array([r["confidence"] for r in class_rows], dtype=float)

        if len(confs) > 1:
            order = confs.argsort().argsort()
            percentiles = order / (len(confs) - 1)
        else:
            percentiles = np.array([0.5] * len(class_rows))

        for row, pct in zip(class_rows, percentiles):
            thr = class_medians[c]
            correct = bool(row["correct"])
            high = row["confidence"] >= thr

            if correct and high:
                group = "CH"
            elif correct and not high:
                group = "CL"
            elif (not correct) and high:
                group = "IH"
            else:
                group = "IL"

            row["group"] = group
            row["class_conf_median"] = thr
            row["class_conf_percentile"] = float(pct)

    return rows


def build_class_group_summary(rows, num_classes=7):
    summary = []

    for c in range(num_classes):
        class_rows = [r for r in rows if r["true_label"] == c]
        n = len(class_rows)
        counts = Counter(r["group"] for r in class_rows)

        correct_confs = [r["confidence"] for r in class_rows if r["correct"] == 1]
        incorrect_confs = [r["confidence"] for r in class_rows if r["correct"] == 0]

        summary.append({
            "class": c,
            "n": n,
            "CH_count": counts.get("CH", 0),
            "CL_count": counts.get("CL", 0),
            "IH_count": counts.get("IH", 0),
            "IL_count": counts.get("IL", 0),
            "CH_pct": counts.get("CH", 0) / n if n else 0.0,
            "CL_pct": counts.get("CL", 0) / n if n else 0.0,
            "IH_pct": counts.get("IH", 0) / n if n else 0.0,
            "IL_pct": counts.get("IL", 0) / n if n else 0.0,
            "mean_conf_correct": float(np.mean(correct_confs)) if correct_confs else 0.0,
            "mean_conf_incorrect": float(np.mean(incorrect_confs)) if incorrect_confs else 0.0,
        })

    return summary


def save_rows_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, eval_tf = get_transforms(cfg)

    X_train, X_val, y_train, y_val = build_base_split(cfg)

    ds_train_eval = MyDataset(X_train, y_train, eval_tf)
    train_loader = DataLoader(
        ds_train_eval,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = load_model(
        checkpoint_path=CHECKPOINT_PATH,
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        device=device,
    )

    rows = collect_predictions(model, train_loader, device)
    save_rows_csv(rows, OUT_DIR / "train_predictions_raw.csv")

    rows = assign_groups(rows, num_classes=cfg.num_classes)
    save_rows_csv(rows, OUT_DIR / "train_predictions_grouped.csv")

    summary = build_class_group_summary(rows, num_classes=cfg.num_classes)
    save_rows_csv(summary, OUT_DIR / "class_group_summary.csv")

    print("Saved:")
    print(OUT_DIR / "train_predictions_raw.csv")
    print(OUT_DIR / "train_predictions_grouped.csv")
    print(OUT_DIR / "class_group_summary.csv")


if __name__ == "__main__":
    main()