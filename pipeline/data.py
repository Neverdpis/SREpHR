import math
import os
import random
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


class MyDataset(Dataset):
    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, label, path


def list_samples(image_folder: str, num_classes: int):
    image_paths = []
    labels = []

    for emotion in range(num_classes):
        cls_dir = os.path.join(image_folder, str(emotion))
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")

        for filename in os.listdir(cls_dir):
            src_path = os.path.join(cls_dir, filename)
            if os.path.isfile(src_path):
                image_paths.append(src_path)
                labels.append(emotion)

    return image_paths, labels


def over_sample(image_paths, labels, mult):
    copied_image_paths = []
    copied_labels = []

    for index in range(len(image_paths)):
        for _ in range(mult[labels[index]] - 1):
            copied_image_paths.append(image_paths[index])
            copied_labels.append(labels[index])

    image_paths = list(image_paths) + copied_image_paths
    labels = list(labels) + copied_labels

    return image_paths, labels


def get_normalization_stats():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return mean, std


def get_transforms(cfg):
    mean, std = get_normalization_stats()

    train_ops = [
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomRotation(degrees=7),
        transforms.RandomAffine(degrees=5, translate=(0.1, 0.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]

    if cfg.use_random_erasing:
        train_ops.append(
            transforms.RandomErasing(
                p=cfg.random_erasing_p,
                scale=(0.02, 0.10),
                ratio=(0.5, 1.8),
                value="random",
            )
        )

    train_tf = transforms.Compose(train_ops)

    eval_tf = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_tf, eval_tf


def compute_counts_from_labels(labels, num_classes):
    counts = [0] * num_classes
    for y in labels:
        counts[y] += 1
    return counts


def compute_oversample_multipliers(
    counts,
    mode="sqrt",
    alpha=0.5,
    max_cap=None,
):
    if mode == "none":
        return tuple([1] * len(counts))

    majority = max(counts)

    if mode == "median":
        sorted_counts = sorted(counts)
        target = sorted_counts[len(sorted_counts) // 2]

    multipliers = []
    for c in counts:
        if c <= 0:
            raise ValueError("Class count must be > 0 for oversampling.")

        if mode == "full":
            m = math.ceil(majority / c)
        elif mode == "fraction":
            target = alpha * majority
            m = math.ceil(target / c)
        elif mode == "sqrt":
            m = math.ceil((majority / c) ** 0.5)
        elif mode == "median":
            m = math.ceil(target / c)
        else:
            raise ValueError(f"Unknown oversampling mode: {mode}")

        m = max(1, m)

        if max_cap is not None:
            m = min(max_cap, m)

        multipliers.append(m)

    return tuple(multipliers)


def build_datasets(cfg, logger):
    train_tf, eval_tf = get_transforms(cfg)

    image_paths, labels = list_samples(cfg.train_root, cfg.num_classes)
    stratify_labels = labels if cfg.stratify else None

    X_train, X_val, y_train, y_val = train_test_split(
        image_paths,
        labels,
        test_size=cfg.split,
        random_state=cfg.seed,
        stratify=stratify_labels,
    )

    if cfg.augment_class5_mode == "duplicate_pool" and cfg.augment_class5_count > 0:
        X_train, y_train = add_duplicate_class_samples_from_pool(
            X_train,
            y_train,
            pool_file=cfg.duplicate_class5_pool_file,
            target_class=5,
            extra_count=cfg.augment_class5_count,
            seed=cfg.seed,
        )

    elif cfg.augment_class5_mode == "duplicate" and cfg.augment_class5_count > 0:
        X_train, y_train = add_duplicate_class_samples(
            X_train,
            y_train,
            target_class=5,
            extra_count=cfg.augment_class5_count,
            seed=cfg.seed,
        )

    elif cfg.augment_class5_mode == "generated" and cfg.augment_class5_count > 0:
        X_train, y_train = add_generated_class_samples(
            X_train,
            y_train,
            generated_root=cfg.generated_class5_root,
            target_class=5,
            extra_count=cfg.augment_class5_count,
            seed=cfg.seed,
        )

    elif cfg.augment_class5_mode == "mixed" and cfg.augment_class5_count > 0:
        X_train, y_train = add_mixed_class5_samples(
            X_train,
            y_train,
            generated_root=cfg.generated_class5_root,
            extra_count=cfg.augment_class5_count,
            generated_fraction=cfg.mixed_generated_fraction,
            target_class=5,
            seed=cfg.seed,
        )

    logger.log(f"Class-5 augmentation mode: {cfg.augment_class5_mode}")
    logger.log(f"Class-5 augmentation count: {cfg.augment_class5_count}")

    if cfg.augment_class5_mode in {"generated", "mixed"}:
        logger.log(f"Generated class-5 root: {cfg.generated_class5_root}")

    train_split_counts = compute_counts_from_labels(y_train, cfg.num_classes)
    computed_multipliers = None

    class5_original_count = train_split_counts[5]
    class5_multiplier = 1
    class5_extra_needed = 0

    if cfg.use_oversampling:
        computed_multipliers = compute_oversample_multipliers(
            counts=train_split_counts,
            mode=cfg.oversampling_mode,
            alpha=cfg.oversampling_alpha,
            max_cap=cfg.oversampling_cap,
        )

        class5_multiplier = computed_multipliers[5]
        class5_extra_needed = class5_original_count * (class5_multiplier - 1)

        effective_multipliers = list(computed_multipliers)

        if cfg.augment_class5_mode in {"duplicate_pool_ratio", "duplicate_uniform_ratio"}:
            effective_multipliers[5] = 1

        X_train, y_train = over_sample(X_train, y_train, tuple(effective_multipliers))

    if cfg.augment_class5_mode == "duplicate_uniform_ratio" and class5_extra_needed > 0:
        X_train, y_train = add_duplicate_class_samples(
            X_train,
            y_train,
            target_class=5,
            extra_count=class5_extra_needed,
            seed=cfg.seed,
        )

    elif cfg.augment_class5_mode == "duplicate_pool_ratio" and class5_extra_needed > 0:
        X_train, y_train = add_duplicate_class_samples_from_pool(
            X_train,
            y_train,
            pool_file=cfg.duplicate_class5_pool_file,
            target_class=5,
            extra_count=class5_extra_needed,
            seed=cfg.seed,
        )

    test_paths, test_labels = list_samples(cfg.test_root, cfg.num_classes)

    ds_train = MyDataset(X_train, y_train, train_tf)
    ds_val = MyDataset(X_val, y_val, eval_tf)
    ds_test = MyDataset(test_paths, test_labels, eval_tf)

    logger.log(f"Train size: {len(ds_train)}")
    logger.log(f"Val size: {len(ds_val)}")
    logger.log(f"Test size: {len(ds_test)}")

    logger.log(f"Train split counts before oversampling: {train_split_counts}")
    if computed_multipliers is not None:
        logger.log(f"Computed oversampling multipliers: {computed_multipliers}")

    logger.log(f"Class-5 original count: {class5_original_count}")
    logger.log(f"Class-5 baseline multiplier: {class5_multiplier}")
    logger.log(f"Class-5 extra needed for ratio-matched duplication: {class5_extra_needed}")

    split_info = {
        "X_train_size": len(X_train),
        "X_val_size": len(X_val),
        "test_size": len(test_paths),
        "train_class_counts_before_oversampling": train_split_counts,
        "computed_oversampling_multipliers": computed_multipliers,
        "val_class_counts": np.bincount(y_val, minlength=cfg.num_classes),
        "test_class_counts": np.bincount(test_labels, minlength=cfg.num_classes),
    }

    return ds_train, ds_val, ds_test, y_train, split_info


def make_train_loader(ds_train, cfg):
    if cfg.use_virtual_epochs:
        target_size = max(1, int(len(ds_train) * cfg.virtual_epoch_fraction))
        indices = random.sample(range(len(ds_train)), target_size)
        subset = Subset(ds_train, indices)
        loader = DataLoader(
            subset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(cfg.num_workers > 0),
            prefetch_factor=4 if cfg.num_workers > 0 else None,
        )
        return loader, target_size

    loader = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=4 if cfg.num_workers > 0 else None,
    )
    return loader, len(ds_train)

def make_eval_loader(dataset, batch_size, num_workers, use_fraction=False, fraction=1.0):
    if use_fraction:
        target_size = max(1, int(len(dataset) * fraction))
        indices = random.sample(range(len(dataset)), target_size)
        dataset = Subset(dataset, indices)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return loader, len(dataset)

def list_image_files(root):
    root = Path(root)
    allowed_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [
        str(p) for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in allowed_exts
    ]

def add_duplicate_class_samples(X_train, y_train, target_class=5, extra_count=1000, seed=42):
    rng = random.Random(seed)

    class_indices = [i for i, y in enumerate(y_train) if y == target_class]
    if not class_indices:
        raise ValueError(f"No samples found for class {target_class} in training split.")

    chosen_indices = [rng.choice(class_indices) for _ in range(extra_count)]

    extra_paths = [X_train[i] for i in chosen_indices]
    extra_labels = [target_class] * extra_count

    return list(X_train) + extra_paths, list(y_train) + extra_labels

def add_generated_class_samples(
    X_train,
    y_train,
    generated_root,
    target_class=5,
    extra_count=1000,
    seed=42,
):
    rng = random.Random(seed)

    generated_paths = list_image_files(generated_root)
    if len(generated_paths) == 0:
        raise ValueError(f"No generated images found in: {generated_root}")

    if len(generated_paths) >= extra_count:
        chosen_paths = rng.sample(generated_paths, extra_count)
    else:
        chosen_paths = [rng.choice(generated_paths) for _ in range(extra_count)]

    extra_labels = [target_class] * extra_count
    return list(X_train) + chosen_paths, list(y_train) + extra_labels

def add_mixed_class5_samples(
    X_train,
    y_train,
    generated_root,
    extra_count=1000,
    generated_fraction=0.5,
    target_class=5,
    seed=42,
):
    gen_count = int(round(extra_count * generated_fraction))
    dup_count = extra_count - gen_count

    X_train, y_train = add_duplicate_class_samples(
        X_train, y_train,
        target_class=target_class,
        extra_count=dup_count,
        seed=seed,
    )

    X_train, y_train = add_generated_class_samples(
        X_train, y_train,
        generated_root=generated_root,
        target_class=target_class,
        extra_count=gen_count,
        seed=seed,
    )

    return X_train, y_train

def build_base_split(cfg):
    image_paths, labels = list_samples(cfg.train_root, cfg.num_classes)
    stratify_labels = labels if cfg.stratify else None

    X_train, X_val, y_train, y_val = train_test_split(
        image_paths,
        labels,
        test_size=cfg.split,
        random_state=cfg.seed,
        stratify=stratify_labels,
    )

    return X_train, X_val, y_train, y_val

def add_duplicate_class_samples_from_pool(
    X_train,
    y_train,
    pool_file,
    target_class=5,
    extra_count=1000,
    seed=42,
):
    from pathlib import Path

    rng = random.Random(seed)

    with open(pool_file, "r", encoding="utf-8") as f:
        allowed = {str(Path(line.strip()).resolve()) for line in f if line.strip()}

    pool_paths = [
        path
        for path, y in zip(X_train, y_train)
        if y == target_class and str(Path(path).resolve()) in allowed
    ]

    print(f"[duplicate_pool] pool file: {pool_file}")
    print(f"[duplicate_pool] allowed paths in file: {len(allowed)}")
    print(f"[duplicate_pool] matching paths in current split: {len(pool_paths)}")

    if not pool_paths:
        sample_allowed = list(sorted(allowed))[:5]
        sample_train = [str(Path(p).resolve()) for p, y in zip(X_train, y_train) if y == target_class][:5]
        raise ValueError(
            f"No matching training samples found from pool file: {pool_file}\\n"
            f"sample allowed: {sample_allowed}\\n"
            f"sample train: {sample_train}"
        )

    chosen_paths = [rng.choice(pool_paths) for _ in range(extra_count)]
    extra_labels = [target_class] * extra_count

    return list(X_train) + chosen_paths, list(y_train) + extra_labels