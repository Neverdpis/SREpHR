import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from data import (
    MyDataset,
    get_normalization_stats,
    get_transforms,
    list_samples,
)
from model import load_model


def build_argparser():
    p = argparse.ArgumentParser(description="Interpretability analysis REPHNS2 model")
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--test_root", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--method", type=str, choices=["gradcam", "occlusion"], default="gradcam")
    p.add_argument("--mode", type=str, choices=["basic", "targeted", "aggregate"], default="basic")
    p.add_argument("--max_samples", type=int, default=8)
    p.add_argument("--max_per_pair", type=int, default=6)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--target_pairs", type=str, default="[[5,6],[6,0],[4,3],[3,4],[0,2]]")
    # aggregate
    p.add_argument("--group_by", type=str, choices=["class", "confidence", "class_confidence"], default="class")
    p.add_argument("--only_correct", type=str, choices=["true", "false"], default="true")
    p.add_argument("--focus_class", type=int, default=None)
    p.add_argument("--confidence_bins", type=int, default=3)
    p.add_argument("--min_group_size", type=int, default=20)

    return p


def denormalize_image(img_tensor, mean, std):
    img = img_tensor.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * std[c] + mean[c]
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    all_paths = []
    for inputs, labels_batch, paths_batch in loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs_batch = torch.softmax(outputs, dim=1)
        preds_batch = probs_batch.argmax(dim=1)
        all_probs.append(probs_batch.cpu())
        all_preds.append(preds_batch.cpu())
        all_labels.append(labels_batch.cpu())
        all_paths.extend(paths_batch)

    probs = torch.cat(all_probs)
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)

    return {"probs": probs, "preds": preds, "labels": labels, "paths": all_paths}


def build_prediction_rows(pred_data):
    probs = pred_data["probs"].numpy()
    preds = pred_data["preds"].numpy()
    labels = pred_data["labels"].numpy()
    paths = pred_data["paths"]
    rows = []
    for i in range(len(paths)):
        prob_vec = probs[i]
        pred_cls = int(preds[i])
        true_cls = int(labels[i])
        rows.append({"idx": i, "path": paths[i], "true": true_cls, "pred": pred_cls, "confidence": float(prob_vec[pred_cls]), "correct": bool(true_cls == pred_cls)})
    return rows


def assign_confidence_bins(rows, num_bins=3):
    if len(rows) == 0:
        return rows

    confs = np.array([r["confidence"] for r in rows], dtype=np.float32)
    qs = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(confs, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    if num_bins == 3:
        names = ["low", "mid", "high"]
    else:
        names = [f"bin{i}" for i in range(num_bins)]

    for r in rows:
        c = r["confidence"]
        assigned = False
        for i in range(num_bins):
            if edges[i] <= c < edges[i + 1]:
                r["conf_bin"] = names[i]
                assigned = True
                break
        if not assigned:
            r["conf_bin"] = names[-1]

    return rows


def group_rows(rows, group_by="class", focus_class=None):
    groups = defaultdict(list)
    for r in rows:
        if focus_class is not None and r["true"] != focus_class:
            continue
        if group_by == "class":
            key = f"class_{r['true']}"
        elif group_by == "confidence":
            key = f"conf_{r['conf_bin']}"
        elif group_by == "class_confidence":
            key = f"class_{r['true']}_conf_{r['conf_bin']}"
        else:
            raise ValueError(f"Unknown group_by: {group_by}")

        groups[key].append(r)

    return groups


def select_top_confusion_examples(y_true, y_pred, conf, target_pairs, max_per_pair=1):
    selected = []
    for true_cls, pred_cls in target_pairs:
        idxs = np.where((y_true == true_cls) & (y_pred == pred_cls))[0]
        if len(idxs) == 0:
            print(f"No samples for pair {true_cls} -> {pred_cls}")
            continue

        idxs = idxs[np.argsort(-conf[idxs])]
        idxs = idxs[:max_per_pair]

        for idx in idxs:
            selected.append((true_cls, pred_cls, int(idx)))

    return selected


class GradCAM:
    def __init__(self, model, target_module):
        self.model = model
        self.target_module = target_module
        self.activations = None
        self.gradients = None
        self.forward_hook = target_module.register_forward_hook(self._forward_hook)
        self.backward_hook = target_module.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, x, class_idx=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[:, class_idx].sum()
        score.backward()
        acts = self.activations
        grads = self.gradients
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam_np = cam.detach().cpu().numpy()
        self.activations = None
        self.gradients = None

        return cam_np, class_idx

    def close(self):
        self.forward_hook.remove()
        self.backward_hook.remove()


def get_last_conv_layer(module):
    last_conv = None
    last_name = None
    for name, m in module.named_modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
            last_name = name
    if last_conv is None:
        raise ValueError("No Conv2d layer found for Grad-CAM target.")
    print("Using Grad-CAM target layer:", last_name)
    return last_conv


@torch.no_grad()
def compute_occlusion_heatmap(model, x, pred_class, patch=16, stride=8):
    probs = torch.softmax(model(x), dim=1)
    base_score = float(probs[0, pred_class].item())
    _, _, h, w = x.shape
    heat = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for r in range(0, h - patch + 1, stride):
        for c in range(0, w - patch + 1, stride):
            x_occ = x.clone()
            x_occ[:, :, r:r + patch, c:c + patch] = 0.0
            occ_probs = torch.softmax(model(x_occ), dim=1)
            occ_score = float(occ_probs[0, pred_class].item())
            drop = base_score - occ_score
            heat[r:r + patch, c:c + patch] += drop
            count[r:r + patch, c:c + patch] += 1

    heat = heat / np.maximum(count, 1e-8)
    heat = heat - heat.min()
    if heat.max() > 0:
        heat = heat / heat.max()

    return heat, base_score


def normalize_heatmap(heat):
    heat = heat.astype(np.float32)
    heat -= heat.min()
    if heat.max() > 0:
        heat /= heat.max()
    return heat


def compute_single_map(method, model, dataset, idx, device, pred_class, patch=16, stride=8, gradcam_obj=None):
    img, label, path = dataset[idx]
    x = img.unsqueeze(0).to(device)
    if method == "gradcam":
        heat, _ = gradcam_obj.generate(x, class_idx=pred_class)
    elif method == "occlusion":
        heat, _ = compute_occlusion_heatmap(model, x, pred_class, patch=patch, stride=stride)
    else:
        raise ValueError(f"Unknown method: {method}")

    heat = normalize_heatmap(heat)
    return heat, img, label, path


def save_heatmap_triplet(rgb, heat, heat_file, overlay_file, panel_file, title_left="", title_right=""):
    plt.figure(figsize=(4, 4))
    plt.imshow(heat, cmap="jet")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(heat_file, dpi=180)
    plt.close()
    plt.figure(figsize=(4, 4))
    plt.imshow(rgb)
    plt.imshow(heat, cmap="jet", alpha=0.45)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(overlay_file, dpi=180)
    plt.close()
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(rgb)
    plt.title(title_left)
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.imshow(heat, cmap="jet")
    plt.title("Heatmap")
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.imshow(rgb)
    plt.imshow(heat, cmap="jet", alpha=0.45)
    plt.title(title_right)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(panel_file, dpi=180)
    plt.close()


def run_basic_gradcam(model, dataset, device, classes, mean, std, out_dir, max_samples=8):
    os.makedirs(out_dir, exist_ok=True)
    target_layer = get_last_conv_layer(model.backbone)
    gradcam = GradCAM(model, target_layer)
    rows = []
    for i in range(min(max_samples, len(dataset))):
        img, label, path = dataset[i]
        x = img.unsqueeze(0).to(device)
        try:
            cam, pred = gradcam.generate(x)
        except Exception as e:
            print(f"Grad-CAM failed for sample {i}: {e}")
            continue

        rgb = denormalize_image(img, mean, std)
        base_name = f"gradcam_{i:03d}"
        orig_file = os.path.join(out_dir, f"{base_name}_orig.png")
        heat_file = os.path.join(out_dir, f"{base_name}_heat.png")
        overlay_file = os.path.join(out_dir, f"{base_name}_overlay.png")
        panel_file = os.path.join(out_dir, f"{base_name}_panel.png")
        plt.figure(figsize=(4, 4))
        plt.imshow(rgb)
        plt.title(f"True: {classes[label]}")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(orig_file, dpi=160)
        plt.close()
        save_heatmap_triplet(rgb=rgb, heat=cam, heat_file=heat_file, overlay_file=overlay_file, panel_file=panel_file, title_left=f"True: {classes[label]}", title_right=f"Pred: {classes[pred]}")
        rows.append({"source_path": path, "true_label": classes[label], "pred_label": classes[pred], "orig_path": orig_file, "heatmap_path": heat_file, "overlay_path": overlay_file, "panel_path": panel_file})

    gradcam.close()
    out_json = os.path.join(out_dir, "gradcam.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"gradcam": rows}, f, indent=2)

    print("Saved basic Grad-CAM outputs to:", out_dir)


def run_targeted_gradcam(model, dataset, loader, device, classes, mean, std, out_dir, target_pairs, max_per_pair=6):
    os.makedirs(out_dir, exist_ok=True)
    pred_data = collect_predictions(model, loader, device)
    probs = pred_data["probs"]
    preds = pred_data["preds"]
    labels = pred_data["labels"]
    y_true = labels.numpy()
    y_pred = preds.numpy()
    conf = probs.numpy().max(axis=1)
    target_layer = get_last_conv_layer(model.backbone)
    gradcam = GradCAM(model, target_layer)
    rows = []
    for true_cls, pred_cls in target_pairs:
        pair_dir = os.path.join(out_dir, f"{true_cls}_to_{pred_cls}")
        os.makedirs(pair_dir, exist_ok=True)
        idxs = np.where((y_true == true_cls) & (y_pred == pred_cls))[0]
        idxs = idxs[np.argsort(-conf[idxs])]
        idxs = idxs[:max_per_pair]
        print(f"Pair {true_cls} -> {pred_cls}: {len(idxs)} samples")
        for rank, idx in enumerate(idxs):
            img, label, path = dataset[idx]
            x = img.unsqueeze(0).to(device)
            try:
                cam, _ = gradcam.generate(x, class_idx=pred_cls)
            except Exception as e:
                print(f"Grad-CAM failed for idx {idx}: {e}")
                continue

            rgb = denormalize_image(img, mean, std)
            base_name = f"{true_cls}_to_{pred_cls}_{rank:03d}"
            orig_file = os.path.join(pair_dir, f"{base_name}_orig.png")
            heat_file = os.path.join(pair_dir, f"{base_name}_heat.png")
            overlay_file = os.path.join(pair_dir, f"{base_name}_overlay.png")
            panel_file = os.path.join(pair_dir, f"{base_name}_panel.png")
            plt.figure(figsize=(4, 4))
            plt.imshow(rgb)
            plt.title(f"True: {classes[true_cls]}")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(orig_file, dpi=160)
            plt.close()
            save_heatmap_triplet(rgb=rgb, heat=cam, heat_file=heat_file, overlay_file=overlay_file, panel_file=panel_file, title_left=f"True: {classes[true_cls]}", title_right=f"Pred: {classes[pred_cls]} | conf={conf[idx]:.3f}")
            rows.append({"source_path": path, "true_label": classes[true_cls], "pred_label": classes[pred_cls], "confidence": float(conf[idx]), "orig_path": orig_file, "heatmap_path": heat_file, "overlay_path": overlay_file, "panel_path": panel_file})

    gradcam.close()
    out_json = os.path.join(out_dir, "targeted_gradcam.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"targeted_gradcam": rows}, f, indent=2)

    print("Saved targeted Grad-CAM outputs to:", out_dir)


def run_targeted_occlusion(model, dataset, loader, device, classes, mean, std, out_dir, target_pairs, patch=16, stride=8):
    os.makedirs(out_dir, exist_ok=True)
    pred_data = collect_predictions(model, loader, device)
    probs = pred_data["probs"]
    preds = pred_data["preds"]
    labels = pred_data["labels"]
    y_true = labels.numpy()
    y_pred = preds.numpy()
    conf = probs.numpy().max(axis=1)
    selected_examples = select_top_confusion_examples(y_true=y_true, y_pred=y_pred, conf=conf, target_pairs=target_pairs, max_per_pair=1)
    print("Selected examples:")
    for item in selected_examples:
        print(item)

    rows = []
    for true_cls, pred_cls, idx in selected_examples:
        img, _, path = dataset[idx]
        x = img.unsqueeze(0).to(device)
        heat, base_score = compute_occlusion_heatmap(model=model, x=x, pred_class=pred_cls, patch=patch, stride=stride)
        rgb = denormalize_image(img, mean, std)
        out_file = os.path.join(out_dir, f"{true_cls}_to_{pred_cls}_{idx}.png")
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(rgb)
        plt.title(f"True: {classes[true_cls]}")
        plt.axis("off")
        plt.subplot(1, 3, 2)
        plt.imshow(rgb)
        plt.imshow(heat, alpha=0.45)
        plt.title(f"Pred: {classes[pred_cls]} | conf={base_score:.3f}")
        plt.axis("off")
        plt.subplot(1, 3, 3)
        plt.imshow(heat, cmap="hot")
        plt.title("Occlusion importance")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_file, dpi=180)
        plt.close()
        rows.append({"source_path": path, "true_label": classes[true_cls], "pred_label": classes[pred_cls], "confidence": float(base_score), "figure_path": out_file})

    out_json = os.path.join(out_dir, "targeted_occlusion.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"targeted_occlusion": rows}, f, indent=2)

    print("Saved targeted occlusion outputs to:", out_dir)


def aggregate_maps_for_groups(method, model, dataset, device, mean, std, groups, out_dir, patch=16, stride=8, min_group_size=20):
    os.makedirs(out_dir, exist_ok=True)
    gradcam_obj = None
    if method == "gradcam":
        target_layer = get_last_conv_layer(model.backbone)
        gradcam_obj = GradCAM(model, target_layer)

    summary = []
    try:
        for group_name, group_rows in groups.items():
            if len(group_rows) < min_group_size:
                print(f"Skipping {group_name}: only {len(group_rows)} samples")
                continue

            group_dir = os.path.join(out_dir, group_name)
            os.makedirs(group_dir, exist_ok=True)
            heatmaps = []
            rgbs = []
            confidences = []
            for r in group_rows:
                heat, img, _, _ = compute_single_map(method=method, model=model, dataset=dataset, idx=r["idx"], device=device, pred_class=r["pred"], patch=patch, stride=stride, gradcam_obj=gradcam_obj)
                rgb = denormalize_image(img, mean, std)
                heatmaps.append(heat)
                rgbs.append(rgb)
                confidences.append(r["confidence"])

                del heat, img, rgb
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            avg_heat = np.mean(np.stack(heatmaps, axis=0), axis=0)
            avg_rgb = np.mean(np.stack(rgbs, axis=0), axis=0)
            avg_heat = normalize_heatmap(avg_heat)

            avg_face_path = os.path.join(group_dir, "avg_face.png")
            heat_path = os.path.join(group_dir, "avg_heat.png")
            overlay_path = os.path.join(group_dir, "avg_overlay.png")

            plt.figure(figsize=(4, 4))
            plt.imshow(avg_rgb)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(avg_face_path, dpi=180)
            plt.close()

            plt.figure(figsize=(4, 4))
            plt.imshow(avg_heat, cmap="jet")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(heat_path, dpi=180)
            plt.close()

            plt.figure(figsize=(4, 4))
            plt.imshow(avg_rgb)
            plt.imshow(avg_heat, cmap="jet", alpha=0.45)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(overlay_path, dpi=180)
            plt.close()

            meta = {
                "group": group_name,
                "count": len(group_rows),
                "mean_confidence": float(np.mean(confidences)),
                "members": [r["path"] for r in group_rows],
            }

            with open(os.path.join(group_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            summary.append(meta)

        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    finally:
        if gradcam_obj is not None:
            gradcam_obj.close()

    print("Saved aggregate outputs to:", out_dir)


def main():
    args = build_argparser().parse_args()

    cfg = Config()

    if args.test_root is not None:
        cfg.test_root = args.test_root

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = [str(i) for i in range(cfg.num_classes)]

    _, eval_tf = get_transforms(cfg)
    mean, std = get_normalization_stats()

    test_paths, test_labels = list_samples(cfg.test_root, cfg.num_classes)
    dataset = MyDataset(test_paths, test_labels, eval_tf)

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = load_model(
        checkpoint_path=args.checkpoint_path,
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        device=device,
    )

    target_pairs = [tuple(x) for x in json.loads(args.target_pairs)]

    if args.output_dir is not None:
        out_dir = args.output_dir
    else:
        base_dir = os.path.dirname(args.checkpoint_path)
        if args.method == "gradcam" and args.mode == "basic":
            out_dir = os.path.join(base_dir, "analysis", "gradcam")
        elif args.method == "gradcam" and args.mode == "targeted":
            out_dir = os.path.join(base_dir, "analysis", "gradcam_confusions")
        elif args.method == "occlusion" and args.mode == "targeted":
            out_dir = os.path.join(base_dir, "analysis", "occlusion_targeted")
        elif args.method == "gradcam" and args.mode == "aggregate":
            out_dir = os.path.join(base_dir, "analysis", f"gradcam_aggregate_{args.group_by}")
        elif args.method == "occlusion" and args.mode == "aggregate":
            out_dir = os.path.join(base_dir, "analysis", f"occlusion_aggregate_{args.group_by}")
        else:
            out_dir = os.path.join(base_dir, "analysis", f"{args.method}_{args.mode}")

    if args.method == "gradcam" and args.mode == "basic":
        run_basic_gradcam(
            model=model,
            dataset=dataset,
            device=device,
            classes=classes,
            mean=mean,
            std=std,
            out_dir=out_dir,
            max_samples=args.max_samples,
        )

    elif args.method == "gradcam" and args.mode == "targeted":
        run_targeted_gradcam(
            model=model,
            dataset=dataset,
            loader=loader,
            device=device,
            classes=classes,
            mean=mean,
            std=std,
            out_dir=out_dir,
            target_pairs=target_pairs,
            max_per_pair=args.max_per_pair,
        )

    elif args.method == "occlusion" and args.mode == "targeted":
        run_targeted_occlusion(
            model=model,
            dataset=dataset,
            loader=loader,
            device=device,
            classes=classes,
            mean=mean,
            std=std,
            out_dir=out_dir,
            target_pairs=target_pairs,
            patch=args.patch,
            stride=args.stride,
        )

    elif args.mode == "aggregate":
        pred_data = collect_predictions(model, loader, device)
        rows = build_prediction_rows(pred_data)

        if args.only_correct == "true":
            rows = [r for r in rows if r["correct"]]

        if args.group_by in {"confidence", "class_confidence"}:
            rows = assign_confidence_bins(rows, num_bins=args.confidence_bins)

        groups = group_rows(rows, group_by=args.group_by, focus_class=args.focus_class)

        aggregate_maps_for_groups(
            method=args.method,
            model=model,
            dataset=dataset,
            device=device,
            mean=mean,
            std=std,
            groups=groups,
            out_dir=out_dir,
            patch=args.patch,
            stride=args.stride,
            min_group_size=args.min_group_size,
        )

    else:
        raise ValueError(
            f"Unsupported combination: method={args.method}, mode={args.mode}."
        )


if __name__ == "__main__":
    main()

"""
python analysis.py \
  --checkpoint_path /kaggle/working/outputs/bc_replication_inceptionresnetv1/best_model.pth \
  --method gradcam \
  --mode basic
  
python analysis.py \
  --checkpoint_path /kaggle/working/outputs/bc_replication_inceptionresnetv1/best_model.pth \
  --method gradcam \
  --mode targeted
  
python analysis.py \
  --checkpoint_path /kaggle/working/outputs/bc_replication_inceptionresnetv1/best_model.pth \
  --method occlusion \
  --mode targeted \
  --patch 16 \
  --stride 8

python analysis.py \
  --checkpoint_path /kaggle/working/outputs/bc_replication_inceptionresnetv1/best_model.pth \
  --method occlusion \
  --mode targeted \
  --target_pairs "[[0,2],[6,0],[3,4],[5,6]]"


#######

python analysis.py \
  --checkpoint_path outputs/G1_c5_dup_all_ratio_s42/best_model.pth \
  --method gradcam \
  --mode basic
  
python analysis.py \
  --checkpoint_path outputs/G1_c5_dup_all_ratio_s42/best_model.pth \
  --method gradcam \
  --mode targeted
  
python analysis.py \
  --checkpoint_path outputs/G1_c5_dup_all_ratio_s42/best_model.pth \
  --method occlusion \
  --mode targeted \
  --patch 16 \
  --stride 8

python analysis.py \
  --checkpoint_path outputs/G1_c5_dup_all_ratio_s42/best_model.pth \
  --method occlusion \
  --mode targeted \
  --target_pairs "[[0,2],[6,0],[3,4],[5,6]]"


#########################
best so far

python analysis.py \
  --checkpoint_path outputs/G1_c5_dup_all_ratio_s42/best_model.pth \
  --method gradcam \
  --mode aggregate \
  --group_by class \
  --only_correct true

####
best baseline

python analysis.py \
  --checkpoint_path outputs/A_core_sqrt_cap6_s42/best_model.pth \
  --method gradcam \
  --mode aggregate \
  --group_by class \
  --only_correct true

by confidence baseline

CUDA_VISIBLE_DEVICES="" python analysis.py \
  --checkpoint_path outputs/A_core_sqrt_cap6_s42/best_model.pth \
  --method gradcam \
  --mode aggregate \
  --group_by class_confidence \
  --only_correct true \
  --focus_class 5 \
  --confidence_bins 3

by confidence best so far

CUDA_VISIBLE_DEVICES="" python analysis.py \
  --checkpoint_path outputs/G1_c5_dup_all_ratio_s42/best_model.pth \
  --method gradcam \
  --mode aggregate \
  --group_by class_confidence \
  --only_correct true \
  --focus_class 5 \
  --confidence_bins 3
  
"""
