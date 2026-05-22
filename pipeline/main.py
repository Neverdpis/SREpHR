import csv
import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from dataclasses import asdict
from typing import Dict, List
from sklearn.utils.class_weight import compute_class_weight
from config import build_argparser, Config, str2bool
from data import build_datasets, make_train_loader, make_eval_loader
from model import REPHNS2Model
from train_eval import train_one_epoch, validate_one_epoch, run_test
from utils import set_seed, TeeLogger, save_json, save_csv_rows, ensure_dir


def compute_class_weights(y_train: List[int], num_classes: int) -> Dict[int, float]:
    classes = np.arange(num_classes)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return dict(zip(classes.tolist(), class_weights.tolist()))


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], path: str):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_history(history: Dict[str, List[float]], path: str):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.legend()
    plt.title("Accuracy")

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    min_delta_f1 = 1e-4
    min_delta_loss = 1e-4

    cfg = Config()
    args = build_argparser().parse_known_args()[0]

    for field in [
        "train_root",
        "test_root",
        "output_dir",
        "experiment_name",
        "seed",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "num_workers",
        "hidden_dim",
        "dropout",
        "virtual_epoch_fraction",
        "oversampling_mode",
        "oversampling_alpha",
        "oversampling_cap",
        "virtual_val_fraction",
        "augment_class5_mode",
        "augment_class5_count",
        "generated_class5_root",
        "mixed_generated_fraction",
        "random_erasing_p",
        "duplicate_class5_pool_file",
    ]:
        value = getattr(args, field)
        if value is not None:
            setattr(cfg, field, value)

    for bool_field in [
        "use_virtual_epochs",
        "use_class_weights",
        "use_oversampling",
        "use_virtual_val",
        "use_random_erasing",
    ]:
        parsed = str2bool(getattr(args, bool_field))
        if parsed is not None:
            setattr(cfg, bool_field, parsed)

    set_seed(cfg.seed)

    exp_dir = os.path.join(cfg.output_dir, cfg.experiment_name)
    ensure_dir(exp_dir)
    logger = TeeLogger(os.path.join(exp_dir, "log.txt"))
    save_json(asdict(cfg), os.path.join(exp_dir, "config.json"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = [str(i) for i in range(cfg.num_classes)]

    logger.log(f"Device: {device}")
    logger.log("Model: InceptionResnetV1, pretrained=vggface2")
    logger.log(f"Virtual epochs enabled: {cfg.use_virtual_epochs}")
    if cfg.use_virtual_epochs:
        logger.log(f"Virtual epoch fraction: {cfg.virtual_epoch_fraction:.3f}")

    ds_train, ds_val, ds_test, y_train, split_info = build_datasets(cfg, logger)
    save_json(split_info, os.path.join(exp_dir, "split_info.json"))

    val_loader, _ = make_eval_loader(
        ds_val,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        use_fraction=cfg.use_virtual_val,
        fraction=cfg.virtual_val_fraction,
    )
    test_loader, _ = make_eval_loader(
        ds_test,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        use_fraction=False,
        fraction=1.0,
    )

    model = REPHNS2Model(
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        backbone_pretrained="vggface2",
    ).to(device)

    class_weights_tensor = None
    if cfg.use_class_weights:
        logger.log("Computing class weights...")
        class_weights = compute_class_weights(y_train, cfg.num_classes)
        class_weights_tensor = torch.tensor(
            [class_weights[i] for i in range(cfg.num_classes)],
            dtype=torch.float32,
            device=device,
        )
        logger.log("Class weights ready")
        logger.log(f"Class weights: {class_weights}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    best_path = os.path.join(exp_dir, "best_model.pth")
    final_path = os.path.join(exp_dir, "final_model.pth")
    best_loss_path = os.path.join(exp_dir, "best_loss_model.pth")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_macro_f1 = float("-inf")
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        logger.log(f"Epoch {epoch}/{cfg.epochs}: building train loader...")
        train_loader, subset_size = make_train_loader(ds_train, cfg)
        logger.log(f"Epoch {epoch}/{cfg.epochs}: loader ready, effective_train_size={subset_size}, batches={len(train_loader)}")
        logger.log(f"Epoch {epoch}/{cfg.epochs}: starting training...")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, cfg.epochs, cfg.print_every
        )

        logger.log(f"Epoch {epoch}/{cfg.epochs}: training finished, starting validation...")

        val_loss, val_acc, val_macro_f1 = validate_one_epoch(
            model, val_loader, criterion, device, epoch, cfg.epochs, max(cfg.print_every // 2, 1)
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)

        logger.log(
            f"Epoch {epoch}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f}"
        )

        improved_f1 = val_macro_f1 > best_macro_f1 + min_delta_f1
        improved_loss = val_loss < best_val_loss - min_delta_loss

        if improved_f1:
            best_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), best_path)
            logger.log(f"Saved new best model at epoch {epoch}")

        if improved_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_loss_path)
            logger.log(f"Saved new best loss model at epoch {epoch}")

        if improved_f1 or improved_loss:
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= cfg.early_stopping_patience:
            logger.log("Early stopping triggered")
            break

    torch.save(model.state_dict(), final_path)
    save_json(history, os.path.join(exp_dir, "history.json"))
    save_json(
        {
            "best_macro_f1": best_macro_f1,
            "best_val_loss": best_val_loss,
        },
        os.path.join(exp_dir, "best_metrics.json"),
    )
    with open(os.path.join(exp_dir, f"history_{cfg.experiment_name}.pkl"), "wb") as f:
        pickle.dump(history, f)
    plot_history(history, os.path.join(exp_dir, "training_curves.png"))

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = run_test(model, test_loader, device, class_names)

    save_json(test_metrics, os.path.join(exp_dir, "test_metrics.json"))
    save_csv_rows(test_metrics["per_class_rows"], os.path.join(exp_dir, "per_class_metrics.csv"))
    plot_confusion_matrix(test_metrics["confusion_matrix"], class_names, os.path.join(exp_dir, "confusion_matrix.png"))

    logger.log(f"Test macro_f1: {test_metrics['macro_f1']:.4f}")
    logger.log(f"Test weighted_f1: {test_metrics['weighted_f1']:.4f}")
    logger.log(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    logger.log(f"Test balanced_accuracy: {test_metrics['balanced_accuracy']:.4f}")

    summary_row = {
        "experiment_name": cfg.experiment_name,
        "model_name": "InceptionResnetV1_vggface2",
        "split": cfg.split,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "use_virtual_epochs": cfg.use_virtual_epochs,
        "virtual_epoch_fraction": cfg.virtual_epoch_fraction if cfg.use_virtual_epochs else "",
        "use_oversampling": cfg.use_oversampling,
        "use_class_weights": cfg.use_class_weights,
        "macro_f1": round(float(test_metrics["macro_f1"]), 6),
        "weighted_f1": round(float(test_metrics["weighted_f1"]), 6),
        "accuracy": round(float(test_metrics["accuracy"]), 6),
        "balanced_accuracy": round(float(test_metrics["balanced_accuracy"]), 6),
    }

    summary_csv = os.path.join(cfg.output_dir, "fc_summary.csv")
    rows = []
    if os.path.exists(summary_csv):
        with open(summary_csv, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("experiment_name") != cfg.experiment_name]
    rows.append(summary_row)
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.log(f"Finished. Outputs saved to: {exp_dir}")
    logger.close()


if __name__ == "__main__":
    main()

"""
TRAIN_ROOT=./data/separated_dataset \
TEST_ROOT=./data/separated_test_dataset \
GEN_C5=./data/generated_class5_glasses \
OUT_ROOT=./outputs \
NUM_WORKERS=8 \
bash run_experiments.sh all
"""

"""
bash run_experiments.sh core
bash run_experiments.sh lr
bash run_experiments.sh dropout
bash run_experiments.sh fc
bash run_experiments.sh class5
bash run_experiments.sh erasing
bash run_experiments.sh all
bash run_experiments.sh class5_groups
"""

