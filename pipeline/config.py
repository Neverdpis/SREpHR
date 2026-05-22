from dataclasses import dataclass
import argparse
from typing import Optional


@dataclass
class Config:
    train_root: str = "data/separated_dataset"
    test_root: str = "data/separated_test_dataset"
    output_dir: str = "outputs"
    experiment_name: str = "default_experiment"

    num_classes: int = 7
    image_size: int = 224
    batch_size: int = 512
    num_workers: int = 8
    seed: int = 42

    split: float = 0.2
    stratify: bool = True

    learning_rate: float = 5e-6
    weight_decay: float = 1e-4
    epochs: int = 40
    use_amp: bool = True

    use_class_weights: bool = True
    use_oversampling: bool = True
    train_sampler: str = "shuffle"  # "shuffle" / "weighted"

    use_virtual_val: bool = False
    virtual_val_fraction: float = 0.2

    oversampling_mode: str = "sqrt"
    oversampling_alpha: float = 0.5
    oversampling_cap: int | None = 6

    hidden_dim: int = 256
    dropout: float = 0.5

    use_virtual_epochs: bool = True
    virtual_epoch_fraction: float = 0.1

    early_stopping_patience: int = 8
    print_every: int = 10_000_000_000

    augment_mode: str = "none"
    augment_classes: str = ""
    augment_count: int = 0

    generated_roots: str = ""
    generated_other_roots: str = ""
    mixed_generated_fraction: float = 0.5

    generated_source_mode: str = "single_generated"
    generated_fraction: float = 0.5
    other_fraction: float = 0.25

    duplicate_pool_files: str = ""

    paired_generated_roots: str = ""
    paired_generated_prob: float = 0.25

    group_csv: str | None = None
    group_names: str = "all"  # "all", "CH", "CL", "IH", "IL"

    augment_class5_mode: str = "none"
    augment_class5_count: int = 0
    generated_class5_root: str = "data/generated_class5_glasses"
    mixed_generated_fraction_class5_alias: float | None = None
    duplicate_class5_pool_file: str | None = None

    generated_class5_other_root: str = "data/emotion_repaint5"
    class5_source_mode: str = "single_generated"
    class5_generated_fraction: float = 0.5
    class5_other_fraction: float = 0.25

    paired_class5_generated_root: str = "data/glassesclass5whole"
    paired_class5_generated_prob: float = 0.25

    use_random_erasing: bool = False
    random_erasing_p: float = 0.25


def str2bool(v: Optional[str]) -> Optional[bool]:
    if v is None:
        return None
    v = v.lower()
    if v in {"1", "true", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse bool: {v}")


def build_argparser():
    p = argparse.ArgumentParser(description="Using InceptionResnetV1/VGGFace2")
    p.add_argument("--train_root", type=str, default=None)
    p.add_argument("--test_root", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--experiment_name", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--use_virtual_epochs", type=str, default=None)
    p.add_argument("--virtual_epoch_fraction", type=float, default=None)
    p.add_argument("--use_class_weights", type=str, default=None)
    p.add_argument("--use_oversampling", type=str, default=None)
    p.add_argument("--train_sampler", type=str, choices=["shuffle", "weighted"], default=None)
    p.add_argument("--oversampling_mode", type=str, default=None)
    p.add_argument("--oversampling_alpha", type=float, default=None)
    p.add_argument("--oversampling_cap", type=int, default=None)
    p.add_argument("--use_virtual_val", type=str, default=None)
    p.add_argument("--virtual_val_fraction", type=float, default=None)
    p.add_argument("--augment_mode", type=str, default=None)
    p.add_argument("--augment_classes", type=str, default=None)
    p.add_argument("--augment_count", type=int, default=None)
    p.add_argument("--generated_roots", type=str, default=None)
    p.add_argument("--generated_other_roots", type=str, default=None)
    p.add_argument("--mixed_generated_fraction", type=float, default=None)
    p.add_argument("--generated_source_mode", type=str, default=None)
    p.add_argument("--generated_fraction", type=float, default=None)
    p.add_argument("--other_fraction", type=float, default=None)
    p.add_argument("--duplicate_pool_files", type=str, default=None)
    p.add_argument("--paired_generated_roots", type=str, default=None)
    p.add_argument("--paired_generated_prob", type=float, default=None)
    p.add_argument("--group_csv", type=str, default=None)
    p.add_argument("--group_names", type=str, default=None)
    p.add_argument("--augment_class5_mode", type=str, default=None)
    p.add_argument("--augment_class5_count", type=int, default=None)
    p.add_argument("--generated_class5_root", type=str, default=None)
    p.add_argument("--duplicate_class5_pool_file", type=str, default=None)
    p.add_argument("--generated_class5_other_root", type=str, default=None)
    p.add_argument("--class5_source_mode", type=str, default=None)
    p.add_argument("--class5_generated_fraction", type=float, default=None)
    p.add_argument("--class5_other_fraction", type=float, default=None)
    p.add_argument("--paired_class5_generated_root", type=str, default=None)
    p.add_argument("--paired_class5_generated_prob", type=float, default=None)
    p.add_argument("--use_random_erasing", type=str, default=None)
    p.add_argument("--random_erasing_p", type=float, default=None)
    return p
