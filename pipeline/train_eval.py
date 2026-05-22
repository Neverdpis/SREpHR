import torch
from typing import Dict, List
from sklearn.metrics import (f1_score,
                             classification_report,
                             accuracy_score,
                             balanced_accuracy_score,
                             confusion_matrix,
                             precision_recall_fscore_support)
from tqdm import tqdm

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, total_epochs, print_every=20):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Train {epoch}/{total_epochs}", leave=False)
    for batch_idx, (inputs, labels, _) in enumerate(pbar, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = outputs.argmax(dim=1)
        running_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        avg_loss = running_loss / max(total, 1)
        avg_acc = correct / max(total, 1)
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, epoch, total_epochs, print_every=10):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(loader, desc=f"Val {epoch}/{total_epochs}", leave=False)
    for batch_idx, (inputs, labels, _) in enumerate(pbar, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        running_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

        avg_loss = running_loss / max(total, 1)
        avg_acc = correct / max(total, 1)
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return running_loss / max(total, 1), correct / max(total, 1), macro_f1


@torch.no_grad()
def run_test(model, loader, device, class_names: List[str]) -> Dict:
    model.eval()
    all_preds = []
    all_labels = []

    for inputs, labels, _ in tqdm(loader, desc="Test", leave=False):
        inputs = inputs.to(device)
        outputs = model(inputs)
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    per_class_rows = []
    for i, name in enumerate(class_names):
        per_class_rows.append({
            "class": name,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        })

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "per_class_rows": per_class_rows,
    }
