import torch
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from config import Config
from data import MyDataset, get_transforms, list_samples
from model import load_model
from train_eval import run_test


def build_argparser():
    p = argparse.ArgumentParser(description="Evaluate a FER checkpoint on a labeled test set.")
    p.add_argument("--checkpoint", "--checkpoint_path", dest="checkpoint", required=True)
    p.add_argument("--test_root", default="data/separated_test_dataset")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--device", default=None)
    return p


def main():
    args = build_argparser().parse_args()
    cfg = Config()
    cfg.test_root = args.test_root
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.hidden_dim = args.hidden_dim
    cfg.dropout = args.dropout

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, eval_tf = get_transforms(cfg)
    test_paths, test_labels = list_samples(cfg.test_root, cfg.num_classes)
    ds_test = MyDataset(test_paths, test_labels, eval_tf)
    loader = DataLoader(
        ds_test,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = load_model(
        checkpoint_path=args.checkpoint,
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        device=device,
        strict=False,
    )

    class_names = [str(i) for i in range(cfg.num_classes)]
    metrics = run_test(model, loader, device, class_names)

    print(f"Checkpoint: {Path(args.checkpoint)}")
    print(f"Test root: {Path(args.test_root)}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.6f}")
    print(metrics["classification_report"])
    print(metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
