"""
RGBT Tracking Transformer — 完整训练 + 消融实验
一次运行完成 4 组实验:
  1. Full Model        (gate + centerness)
  2. w/o Gate Fusion   (去掉门控融合，用简单拼接)
  3. w/o Centerness    (去掉中心度分支，只用分类分数)
  4. Baseline          (两个都去掉)

训练完成后输出:
  - 每组实验的训练曲线 (PNG)
  - 消融对比曲线 (PNG)
  - 消融指标汇总 (ablation_results.txt)
  - 每组实验的详细 CSV 指标
"""

import csv
import json
import logging
import os
import random
import re
import time
from contextlib import nullcontext

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from model import (
    FEATURE_DIM,
    SEARCH_FEAT,
    SEARCH_SIZE,
    TEMPLATE_SIZE,
    NUM_SEARCH_TOKENS,
    RGBT_Tracking_Transformer,
)

# ==========================================
# 超参数
# ==========================================
DATASET_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rgbt234")
BATCH_SIZE = 16
NUM_WORKERS = 8
NUM_EPOCHS = 60
LEARNING_RATE = 1e-4
BACKBONE_LR_SCALE = 0.1
WARMUP_EPOCHS = 5
FREEZE_BACKBONE_EPOCHS = 5
OUTPUT_ROOT = "runs"
EPS = 1e-6
PREFETCH_FACTOR = 4
TEMPLATE_CONTEXT = 2.0
SEARCH_CONTEXT = 4.0
MAX_FRAME_GAP = 50
TRAIN_SPLIT_RATIO = 0.8

torch.backends.cudnn.benchmark = True

ABLATION_CONFIGS = [
    {"name": "Full_Model",       "use_gate": True,  "use_centerness": True},
    {"name": "wo_Gate_Fusion",   "use_gate": False, "use_centerness": True},
    {"name": "wo_Centerness",    "use_gate": True,  "use_centerness": False},
    {"name": "Baseline",         "use_gate": False, "use_centerness": False},
]


# ==========================================
# 1. 数据工具 (复用 train.py 的逻辑)
# ==========================================
def crop_region(image, bbox_xywh, context_factor, output_size):
    ih, iw = image.shape[:2]
    x, y, w, h = bbox_xywh
    cx, cy = x + w / 2.0, y + h / 2.0
    crop_size = max(max(w, h) * context_factor, 1.0)
    x1 = int(round(cx - crop_size / 2))
    y1 = int(round(cy - crop_size / 2))
    x2 = int(round(cx + crop_size / 2))
    y2 = int(round(cy + crop_size / 2))
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - iw), max(0, y2 - ih)
    crop = image[max(0, y1):min(ih, y2), max(0, x1):min(iw, x2)].copy()
    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        mv = image.mean(axis=(0, 1)).astype(np.uint8)
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r,
                                  cv2.BORDER_CONSTANT, value=mv.tolist())
    crop = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return crop, (cx, cy, crop_size)


def parse_gt(path):
    boxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"[,\s\t]+", line)
            try:
                vals = [float(v) for v in parts[:4]]
            except ValueError:
                vals = [0.0, 0.0, 0.0, 0.0]
            boxes.append(tuple(vals))
    return boxes


def find_sequences(root):
    seqs = []
    for name in sorted(os.listdir(root)):
        seq_dir = os.path.join(root, name)
        if not os.path.isdir(seq_dir):
            continue
        vis_dir = os.path.join(seq_dir, "visible")
        inf_dir = os.path.join(seq_dir, "infrared")
        if not os.path.isdir(vis_dir) or not os.path.isdir(inf_dir):
            continue
        gt_path = None
        for c in ["visible.txt", "infrared.txt", "init.txt"]:
            p = os.path.join(seq_dir, c)
            if os.path.isfile(p):
                gt_path = p
                break
        if gt_path is None:
            continue
        exts = (".jpg", ".png", ".bmp")
        vis_imgs = sorted([f for f in os.listdir(vis_dir) if f.lower().endswith(exts)])
        inf_imgs = sorted([f for f in os.listdir(inf_dir) if f.lower().endswith(exts)])
        if not vis_imgs:
            continue
        gt_boxes = parse_gt(gt_path)
        n = min(len(vis_imgs), len(inf_imgs), len(gt_boxes))
        if n < 2:
            continue
        seqs.append({
            "name": name, "vis_dir": vis_dir, "inf_dir": inf_dir,
            "vis_imgs": vis_imgs[:n], "inf_imgs": inf_imgs[:n], "gt": gt_boxes[:n],
        })
    return seqs


class RGBT234Dataset(Dataset):
    def __init__(self, sequences, transform=None, is_train=True):
        self.sequences = sequences
        self.transform = transform
        self.is_train = is_train
        self.samples = []
        for si, seq in enumerate(sequences):
            for fi in range(len(seq["gt"])):
                if seq["gt"][fi][2] > 0 and seq["gt"][fi][3] > 0:
                    self.samples.append((si, fi))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        si, search_fi = self.samples[idx]
        seq = self.sequences[si]
        n_frames = len(seq["gt"])

        if self.is_train and random.random() > 0.5:
            lo = max(0, search_fi - MAX_FRAME_GAP)
            hi = min(n_frames - 1, search_fi + MAX_FRAME_GAP)
            cands = [i for i in range(lo, hi + 1) if i != search_fi and seq["gt"][i][2] > 0]
            template_fi = random.choice(cands) if cands else 0
        else:
            template_fi = 0

        t_bbox, s_bbox = seq["gt"][template_fi], seq["gt"][search_fi]
        t_rgb = cv2.imread(os.path.join(seq["vis_dir"], seq["vis_imgs"][template_fi]))
        t_inf = cv2.imread(os.path.join(seq["inf_dir"], seq["inf_imgs"][template_fi]))
        s_rgb = cv2.imread(os.path.join(seq["vis_dir"], seq["vis_imgs"][search_fi]))
        s_inf = cv2.imread(os.path.join(seq["inf_dir"], seq["inf_imgs"][search_fi]))
        if t_rgb is None or t_inf is None or s_rgb is None or s_inf is None:
            return self.__getitem__((idx + 1) % len(self))

        t_rgb = cv2.cvtColor(t_rgb, cv2.COLOR_BGR2RGB)
        t_inf = cv2.cvtColor(t_inf, cv2.COLOR_BGR2RGB)
        s_rgb = cv2.cvtColor(s_rgb, cv2.COLOR_BGR2RGB)
        s_inf = cv2.cvtColor(s_inf, cv2.COLOR_BGR2RGB)

        sc = SEARCH_CONTEXT
        sx, sy = 0.0, 0.0
        if self.is_train:
            sc *= random.uniform(0.9, 1.1)
            ms = s_bbox[2] * 0.3
            sx, sy = random.uniform(-ms, ms), random.uniform(-ms, ms)
        s_bbox_j = (s_bbox[0] + sx, s_bbox[1] + sy, s_bbox[2], s_bbox[3])

        tc_rgb, _ = crop_region(t_rgb, t_bbox, TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        tc_inf, _ = crop_region(t_inf, t_bbox, TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        sc_rgb, sp = crop_region(s_rgb, s_bbox_j, sc, SEARCH_SIZE)
        sc_inf, _ = crop_region(s_inf, s_bbox_j, sc, SEARCH_SIZE)

        ccx, ccy, csz = sp
        tcx = (s_bbox[0] + s_bbox[2] / 2.0 - (ccx - csz / 2)) / csz
        tcy = (s_bbox[1] + s_bbox[3] / 2.0 - (ccy - csz / 2)) / csz
        tw, th = s_bbox[2] / csz, s_bbox[3] / csz

        if self.is_train and random.random() > 0.5:
            tc_rgb = np.ascontiguousarray(tc_rgb[:, ::-1])
            tc_inf = np.ascontiguousarray(tc_inf[:, ::-1])
            sc_rgb = np.ascontiguousarray(sc_rgb[:, ::-1])
            sc_inf = np.ascontiguousarray(sc_inf[:, ::-1])
            tcx = 1.0 - tcx

        if tcx < 0 or tcx > 1 or tcy < 0 or tcy > 1:
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            tc_rgb = self.transform(tc_rgb)
            tc_inf = self.transform(tc_inf)
            sc_rgb = self.transform(sc_rgb)
            sc_inf = self.transform(sc_inf)

        gx = min(int(tcx * SEARCH_FEAT), SEARCH_FEAT - 1)
        gy = min(int(tcy * SEARCH_FEAT), SEARCH_FEAT - 1)
        slot = gy * SEARCH_FEAT + gx
        cls_t = torch.zeros(NUM_SEARCH_TOKENS, dtype=torch.float32)
        box_t = torch.zeros(NUM_SEARCH_TOKENS, 4, dtype=torch.float32)
        cls_t[slot] = 1.0
        box_t[slot] = torch.tensor([tcx, tcy, tw, th], dtype=torch.float32)
        return tc_rgb, tc_inf, sc_rgb, sc_inf, box_t, cls_t


# ==========================================
# 2. 损失函数
# ==========================================
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()


def box_iou_and_giou(b1, b2):
    b1_x1, b1_y1 = b1[:, 0] - b1[:, 2] / 2, b1[:, 1] - b1[:, 3] / 2
    b1_x2, b1_y2 = b1[:, 0] + b1[:, 2] / 2, b1[:, 1] + b1[:, 3] / 2
    b2_x1, b2_y1 = b2[:, 0] - b2[:, 2] / 2, b2[:, 1] - b2[:, 3] / 2
    b2_x2, b2_y2 = b2[:, 0] + b2[:, 2] / 2, b2[:, 1] + b2[:, 3] / 2
    ix1, iy1 = torch.max(b1_x1, b2_x1), torch.max(b1_y1, b2_y1)
    ix2, iy2 = torch.min(b1_x2, b2_x2), torch.min(b1_y2, b2_y2)
    inter = torch.clamp(ix2 - ix1, min=0) * torch.clamp(iy2 - iy1, min=0)
    a1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    a2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = a1 + a2 - inter + 1e-6
    iou = inter / union
    cx1, cy1 = torch.min(b1_x1, b2_x1), torch.min(b1_y1, b2_y1)
    cx2, cy2 = torch.max(b1_x2, b2_x2), torch.max(b1_y2, b2_y2)
    ca = torch.clamp(cx2 - cx1, min=0) * torch.clamp(cy2 - cy1, min=0) + 1e-6
    return iou, iou - (ca - union) / ca


def compute_centerness_targets(targets, mask):
    rx = (targets[..., 0] * SEARCH_FEAT) - torch.floor(targets[..., 0] * SEARCH_FEAT)
    ry = (targets[..., 1] * SEARCH_FEAT) - torch.floor(targets[..., 1] * SEARCH_FEAT)
    cx = torch.clamp(1.0 - 2.0 * torch.abs(rx - 0.5), 0, 1)
    cy = torch.clamp(1.0 - 2.0 * torch.abs(ry - 0.5), 0, 1)
    return torch.sqrt(torch.clamp(cx * cy, 0, 1)) * mask


def compute_loss(outputs, box_target, cls_mask, use_centerness=True):
    cls_loss = focal_loss(outputs["cls_logits"], cls_mask)
    if use_centerness:
        ct = compute_centerness_targets(box_target, cls_mask)
        center_loss = nn.functional.binary_cross_entropy_with_logits(
            outputs["centerness_logits"], ct)
    else:
        center_loss = torch.tensor(0.0, device=outputs["boxes"].device)
    pos = cls_mask > 0.5
    if pos.sum() > 0:
        pb, gb = outputs["boxes"][pos], box_target[pos]
        l1 = nn.functional.l1_loss(pb, gb)
        _, giou = box_iou_and_giou(pb, gb)
        box_loss = l1 * 2.0 + (1.0 - giou).mean() * 5.0
    else:
        box_loss = torch.tensor(0.0, device=outputs["boxes"].device)
    total = box_loss + cls_loss * 10.0 + center_loss * 2.0
    return total, {
        "total": total.item(), "box": box_loss.item(),
        "cls": cls_loss.item(), "ctr": center_loss.item(),
    }


def compute_iou(outputs, targets, mask):
    p, t, m = outputs["boxes"].view(-1, 4), targets.view(-1, 4), mask.view(-1)
    v = m > 0.5
    if not v.any():
        return 0.0
    iou, _ = box_iou_and_giou(p[v], t[v])
    return iou.mean().item()


# ==========================================
# 3. 单组实验训练函数
# ==========================================
def get_amp_ctx(device):
    return torch.amp.autocast(device_type="cuda") if device.type == "cuda" else nullcontext()


def train_one_experiment(config, train_loader, val_loader, device, run_root):
    name = config["name"]
    use_gate = config["use_gate"]
    use_ctr = config["use_centerness"]
    exp_dir = os.path.join(run_root, name)
    os.makedirs(exp_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(os.path.join(exp_dir, "train.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    model = RGBT_Tracking_Transformer(
        pretrained_backbone=True, use_gate=use_gate, use_centerness=use_ctr
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    bb_params = list(model.backbone_rgb.parameters()) + list(model.backbone_thermal.parameters())
    bb_ids = {id(p) for p in bb_params}
    other = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": LEARNING_RATE * BACKBONE_LR_SCALE},
        {"params": other, "lr": LEARNING_RATE},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for p in bb_params:
        p.requires_grad = False

    logger.info("=" * 50)
    logger.info("实验: %s | gate=%s centerness=%s", name, use_gate, use_ctr)
    logger.info("=" * 50)

    csv_path = os.path.join(exp_dir, "metrics.csv")
    history = {"epoch": []}
    best_iou = 0.0

    for epoch in range(NUM_EPOCHS):
        if epoch == FREEZE_BACKBONE_EPOCHS:
            for p in bb_params:
                p.requires_grad = True
        if epoch < WARMUP_EPOCHS:
            wf = (epoch + 1) / WARMUP_EPOCHS
            optimizer.param_groups[0]["lr"] = LEARNING_RATE * BACKBONE_LR_SCALE * wf
            optimizer.param_groups[1]["lr"] = LEARNING_RATE * wf

        model.train()
        s = {"loss": 0, "box": 0, "cls": 0, "ctr": 0, "iou": 0, "gate": 0, "qual": 0, "n": 0}
        t0 = time.time()
        bar = tqdm(train_loader, desc=f"[{name}] Train {epoch+1:02d}/{NUM_EPOCHS}", leave=False)
        for tr, ti, sr, si, bt, cm in bar:
            if device.type == "cuda":
                tr = tr.to(device, non_blocking=True, memory_format=torch.channels_last)
                ti = ti.to(device, non_blocking=True, memory_format=torch.channels_last)
                sr = sr.to(device, non_blocking=True, memory_format=torch.channels_last)
                si = si.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                tr, ti, sr, si = tr.to(device), ti.to(device), sr.to(device), si.to(device)
            bt, cm = bt.to(device, non_blocking=True), cm.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with get_amp_ctx(device):
                out = model(tr, ti, sr, si)
                loss, items = compute_loss(out, bt, cm, use_centerness=use_ctr)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            s["loss"] += items["total"]; s["box"] += items["box"]
            s["cls"] += items["cls"]; s["ctr"] += items["ctr"]
            s["iou"] += compute_iou(out, bt, cm)
            s["gate"] += out["gate_strength"].mean().item()
            s["qual"] += out["quality_scores"].mean().item()
            s["n"] += 1
            bar.set_postfix(loss=f"{items['total']:.3f}")

        if epoch >= WARMUP_EPOCHS:
            scheduler.step()

        n = max(s["n"], 1)
        tm = {k: s[k] / n for k in ["loss", "box", "cls", "ctr", "iou", "gate", "qual"]}

        # --- Val ---
        model.eval()
        v = {"loss": 0, "box": 0, "cls": 0, "ctr": 0, "iou": 0, "gate": 0, "qual": 0, "n": 0}
        with torch.no_grad():
            vbar = tqdm(val_loader, desc=f"[{name}] Val   {epoch+1:02d}/{NUM_EPOCHS}", leave=False)
            for tr, ti, sr, si, bt, cm in vbar:
                if device.type == "cuda":
                    tr = tr.to(device, non_blocking=True, memory_format=torch.channels_last)
                    ti = ti.to(device, non_blocking=True, memory_format=torch.channels_last)
                    sr = sr.to(device, non_blocking=True, memory_format=torch.channels_last)
                    si = si.to(device, non_blocking=True, memory_format=torch.channels_last)
                else:
                    tr, ti, sr, si = tr.to(device), ti.to(device), sr.to(device), si.to(device)
                bt, cm = bt.to(device, non_blocking=True), cm.to(device, non_blocking=True)
                with get_amp_ctx(device):
                    out = model(tr, ti, sr, si)
                    _, items = compute_loss(out, bt, cm, use_centerness=use_ctr)
                v["loss"] += items["total"]; v["box"] += items["box"]
                v["cls"] += items["cls"]; v["ctr"] += items["ctr"]
                v["iou"] += compute_iou(out, bt, cm)
                v["gate"] += out["gate_strength"].mean().item()
                v["qual"] += out["quality_scores"].mean().item()
                v["n"] += 1

        vn = max(v["n"], 1)
        vm = {k: v[k] / vn for k in ["loss", "box", "cls", "ctr", "iou", "gate", "qual"]}
        elapsed = time.time() - t0

        row = {"epoch": epoch + 1, "lr": optimizer.param_groups[1]["lr"], "time": elapsed}
        for k in ["loss", "box", "cls", "ctr", "iou", "gate", "qual"]:
            row[f"train_{k}"] = tm[k]
            row[f"val_{k}"] = vm[k]

        exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                w.writeheader()
            w.writerow(row)
        for k, val in row.items():
            history.setdefault(k, []).append(val)

        logger.info(
            "Epoch %02d/%02d %.0fs | Train L=%.3f IoU=%.3f | Val L=%.3f IoU=%.3f",
            epoch + 1, NUM_EPOCHS, elapsed, tm["loss"], tm["iou"], vm["loss"], vm["iou"])

        torch.save(model.state_dict(), os.path.join(exp_dir, "latest.pth"))
        if vm["iou"] > best_iou:
            best_iou = vm["iou"]
            torch.save(model.state_dict(), os.path.join(exp_dir, "best.pth"))
            logger.info("Best model saved, Val IoU=%.4f", best_iou)

    with open(os.path.join(exp_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    _save_single_curves(history, exp_dir, name)
    logger.info("实验 [%s] 完成, Best Val IoU=%.4f", name, best_iou)
    return {"name": name, "best_val_iou": best_iou, "history": history}


def _save_single_curves(history, exp_dir, name):
    epochs = history["epoch"]
    plt.figure(figsize=(14, 8))
    plt.suptitle(name, fontsize=14)
    plt.subplot(2, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train"); plt.plot(epochs, history["val_loss"], label="Val")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Total Loss")
    plt.subplot(2, 2, 2)
    plt.plot(epochs, history["train_iou"], label="Train"); plt.plot(epochs, history["val_iou"], label="Val")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("IoU")
    plt.subplot(2, 2, 3)
    plt.plot(epochs, history["train_box"], label="Train Box"); plt.plot(epochs, history["val_box"], label="Val Box")
    plt.plot(epochs, history["train_cls"], label="Train Cls"); plt.plot(epochs, history["val_cls"], label="Val Cls")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Loss Components")
    plt.subplot(2, 2, 4)
    plt.plot(epochs, history["train_gate"], label="Train Gate"); plt.plot(epochs, history["val_gate"], label="Val Gate")
    plt.plot(epochs, history["train_qual"], label="Train Qual"); plt.plot(epochs, history["val_qual"], label="Val Qual")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Gate & Quality")
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, "training_curves.png"), dpi=200)
    plt.close()


def save_ablation_comparison(all_results, run_root):
    plt.figure(figsize=(16, 10))
    plt.suptitle("Ablation Study Comparison", fontsize=15)

    plt.subplot(2, 2, 1)
    for r in all_results:
        h = r["history"]
        plt.plot(h["epoch"], h["val_loss"], label=r["name"])
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Val Loss"); plt.xlabel("Epoch")

    plt.subplot(2, 2, 2)
    for r in all_results:
        h = r["history"]
        plt.plot(h["epoch"], h["val_iou"], label=r["name"])
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Val IoU"); plt.xlabel("Epoch")

    plt.subplot(2, 2, 3)
    for r in all_results:
        h = r["history"]
        plt.plot(h["epoch"], h["val_box"], label=r["name"])
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Val Box Loss"); plt.xlabel("Epoch")

    plt.subplot(2, 2, 4)
    names = [r["name"] for r in all_results]
    ious = [r["best_val_iou"] for r in all_results]
    colors = ["#4CAF50", "#FF9800", "#2196F3", "#9E9E9E"]
    bars = plt.bar(names, ious, color=colors[:len(names)])
    for bar, v in zip(bars, ious):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{v:.4f}", ha="center", fontsize=10)
    plt.grid(True, alpha=0.3, axis="y"); plt.title("Best Val IoU"); plt.ylabel("IoU")

    plt.tight_layout()
    plt.savefig(os.path.join(run_root, "ablation_comparison.png"), dpi=200)
    plt.close()


def save_ablation_txt(all_results, run_root):
    path = os.path.join(run_root, "ablation_results.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("RGBT Tracking Transformer — 消融实验结果\n")
        f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据集: RGBT234 ({DATASET_ROOT})\n")
        f.write(f"训练轮数: {NUM_EPOCHS}  批大小: {BATCH_SIZE}  学习率: {LEARNING_RATE}\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"{'实验名称':<25} {'Gate融合':<10} {'Centerness':<12} {'Best Val IoU':<15}\n")
        f.write("-" * 62 + "\n")
        for r in all_results:
            cfg = [c for c in ABLATION_CONFIGS if c["name"] == r["name"]][0]
            g = "Yes" if cfg["use_gate"] else "No"
            c = "Yes" if cfg["use_centerness"] else "No"
            f.write(f"{r['name']:<25} {g:<10} {c:<12} {r['best_val_iou']:<15.4f}\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("消融分析\n")
        f.write("=" * 70 + "\n\n")

        res_map = {r["name"]: r["best_val_iou"] for r in all_results}
        full = res_map.get("Full_Model", 0)
        wo_gate = res_map.get("wo_Gate_Fusion", 0)
        wo_ctr = res_map.get("wo_Centerness", 0)
        base = res_map.get("Baseline", 0)

        f.write(f"Full Model IoU:                {full:.4f}\n")
        f.write(f"去掉 Gate Fusion 后 IoU:       {wo_gate:.4f}  (下降 {full - wo_gate:+.4f})\n")
        f.write(f"去掉 Centerness 后 IoU:        {wo_ctr:.4f}  (下降 {full - wo_ctr:+.4f})\n")
        f.write(f"Baseline (两个都去掉) IoU:     {base:.4f}  (下降 {full - base:+.4f})\n\n")

        f.write("Gate 融合贡献:      %.4f (Full - wo_Gate)\n" % (full - wo_gate))
        f.write("Centerness 贡献:    %.4f (Full - wo_Centerness)\n" % (full - wo_ctr))
        f.write("两者联合贡献:       %.4f (Full - Baseline)\n" % (full - base))

        f.write("\n\n")
        f.write("=" * 70 + "\n")
        f.write("各实验最终 5 轮指标\n")
        f.write("=" * 70 + "\n\n")
        for r in all_results:
            h = r["history"]
            f.write(f"--- {r['name']} ---\n")
            f.write(f"{'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} {'Train IoU':<12} {'Val IoU':<12}\n")
            for i in range(-5, 0):
                if abs(i) <= len(h["epoch"]):
                    f.write(f"{h['epoch'][i]:<8} {h['train_loss'][i]:<12.4f} "
                            f"{h['val_loss'][i]:<12.4f} {h['train_iou'][i]:<12.4f} "
                            f"{h['val_iou'][i]:<12.4f}\n")
            f.write("\n")

    print(f"消融结果已保存: {path}")


# ==========================================
# 4. 主函数
# ==========================================
def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    all_seqs = find_sequences(DATASET_ROOT)
    assert len(all_seqs) > 0, f"未找到序列: {DATASET_ROOT}"
    print(f"找到 {len(all_seqs)} 个有效序列")

    random.seed(42)
    random.shuffle(all_seqs)
    split = int(len(all_seqs) * TRAIN_SPLIT_RATIO)
    train_seqs, val_seqs = all_seqs[:split], all_seqs[split:]
    print(f"训练: {len(train_seqs)} 序列, 验证: {len(val_seqs)} 序列")

    train_ds = RGBT234Dataset(train_seqs, transform=transform, is_train=True)
    val_ds = RGBT234Dataset(val_seqs, transform=transform, is_train=False)

    lkw = {
        "batch_size": BATCH_SIZE, "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": NUM_WORKERS > 0,
    }
    if NUM_WORKERS > 0:
        lkw["prefetch_factor"] = PREFETCH_FACTOR
    train_loader = DataLoader(train_ds, shuffle=True, **lkw)
    val_loader = DataLoader(val_ds, shuffle=False, **lkw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_root = os.path.join(OUTPUT_ROOT, f"ablation_{ts}")
    os.makedirs(run_root, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"消融实验启动 — 共 {len(ABLATION_CONFIGS)} 组")
    print(f"输出目录: {run_root}")
    print(f"{'='*60}\n")

    all_results = []
    for i, cfg in enumerate(ABLATION_CONFIGS):
        print(f"\n>>> [{i+1}/{len(ABLATION_CONFIGS)}] 开始实验: {cfg['name']}")
        result = train_one_experiment(cfg, train_loader, val_loader, device, run_root)
        all_results.append(result)
        print(f">>> [{i+1}/{len(ABLATION_CONFIGS)}] 完成: {cfg['name']} | Best IoU={result['best_val_iou']:.4f}\n")

    save_ablation_comparison(all_results, run_root)
    save_ablation_txt(all_results, run_root)

    with open(os.path.join(run_root, "all_results.json"), "w") as f:
        serializable = []
        for r in all_results:
            serializable.append({"name": r["name"], "best_val_iou": r["best_val_iou"]})
        json.dump(serializable, f, indent=2)

    print(f"\n{'='*60}")
    print("所有消融实验完成!")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['name']:<25} Best Val IoU = {r['best_val_iou']:.4f}")
    print(f"\n结果目录: {run_root}")
    print(f"  ablation_results.txt    — 消融指标汇总")
    print(f"  ablation_comparison.png — 对比曲线图")
    print(f"  各子目录/training_curves.png — 单组训练曲线")


if __name__ == "__main__":
    main()
