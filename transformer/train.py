import csv
import json
import logging
import math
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

DATASET_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rgbt234")
BATCH_SIZE = 16
NUM_WORKERS = 8
NUM_EPOCHS = 60
LEARNING_RATE = 1e-4
BACKBONE_LR_SCALE = 0.1
WARMUP_EPOCHS = 5
FREEZE_BACKBONE_EPOCHS = 5
OUTPUT_ROOT = "runs"
SCORE_THRESHOLD = 0.5
EPS = 1e-6
PREFETCH_FACTOR = 4
TEMPLATE_CONTEXT = 2.0
SEARCH_CONTEXT = 4.0
MAX_FRAME_GAP = 50
TRAIN_SPLIT_RATIO = 0.8

torch.backends.cudnn.benchmark = True

# ==========================================
# 1. 裁剪工具
# ==========================================
def crop_region(image, bbox_xywh, context_factor, output_size):
    """
    从图像中裁剪目标区域，带上下文填充。
    bbox_xywh: (x, y, w, h) 左上角格式，像素坐标
    返回: (裁剪后的图像 HWC uint8, crop_params=(cx, cy, crop_size))
    """
    ih, iw = image.shape[:2]
    x, y, w, h = bbox_xywh
    cx = x + w / 2.0
    cy = y + h / 2.0
    crop_size = max(w, h) * context_factor
    crop_size = max(crop_size, 1.0)

    x1 = int(round(cx - crop_size / 2))
    y1 = int(round(cy - crop_size / 2))
    x2 = int(round(cx + crop_size / 2))
    y2 = int(round(cy + crop_size / 2))

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - iw)
    pad_bottom = max(0, y2 - ih)

    x1c = max(0, x1)
    y1c = max(0, y1)
    x2c = min(iw, x2)
    y2c = min(ih, y2)

    crop = image[y1c:y2c, x1c:x2c].copy()
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        mean_val = image.mean(axis=(0, 1)).astype(np.uint8)
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=mean_val.tolist(),
        )

    crop = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return crop, (cx, cy, crop_size)


def parse_gt(gt_path):
    boxes = []
    with open(gt_path, "r", encoding="utf-8") as f:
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
        for candidate in ["visible.txt", "infrared.txt", "init.txt"]:
            p = os.path.join(seq_dir, candidate)
            if os.path.isfile(p):
                gt_path = p
                break
        if gt_path is None:
            continue
        vis_imgs = sorted(
            [f for f in os.listdir(vis_dir) if f.lower().endswith((".jpg", ".png", ".bmp"))]
        )
        inf_imgs = sorted(
            [f for f in os.listdir(inf_dir) if f.lower().endswith((".jpg", ".png", ".bmp"))]
        )
        if len(vis_imgs) == 0:
            continue
        gt_boxes = parse_gt(gt_path)
        n_frames = min(len(vis_imgs), len(inf_imgs), len(gt_boxes))
        if n_frames < 2:
            continue
        seqs.append({
            "name": name,
            "vis_dir": vis_dir,
            "inf_dir": inf_dir,
            "vis_imgs": vis_imgs[:n_frames],
            "inf_imgs": inf_imgs[:n_frames],
            "gt": gt_boxes[:n_frames],
        })
    return seqs


# ==========================================
# 2. 数据集
# ==========================================
class RGBT234Dataset(Dataset):
    def __init__(self, sequences, transform=None, is_train=True):
        self.sequences = sequences
        self.transform = transform
        self.is_train = is_train
        self.samples = []
        for si, seq in enumerate(sequences):
            for fi in range(len(seq["gt"])):
                bx = seq["gt"][fi]
                if bx[2] <= 0 or bx[3] <= 0:
                    continue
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
            candidates = [i for i in range(lo, hi + 1) if i != search_fi and seq["gt"][i][2] > 0]
            template_fi = random.choice(candidates) if candidates else 0
        else:
            template_fi = 0

        t_bbox = seq["gt"][template_fi]
        s_bbox = seq["gt"][search_fi]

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

        search_context = SEARCH_CONTEXT
        shift_x, shift_y = 0.0, 0.0
        if self.is_train:
            search_context = SEARCH_CONTEXT * random.uniform(0.9, 1.1)
            max_shift = s_bbox[2] * 0.3
            shift_x = random.uniform(-max_shift, max_shift)
            shift_y = random.uniform(-max_shift, max_shift)

        s_bbox_jittered = (s_bbox[0] + shift_x, s_bbox[1] + shift_y, s_bbox[2], s_bbox[3])

        t_crop_rgb, _ = crop_region(t_rgb, t_bbox, TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        t_crop_inf, _ = crop_region(t_inf, t_bbox, TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        s_crop_rgb, s_params = crop_region(s_rgb, s_bbox_jittered, search_context, SEARCH_SIZE)
        s_crop_inf, _ = crop_region(s_inf, s_bbox_jittered, search_context, SEARCH_SIZE)

        crop_cx, crop_cy, crop_size = s_params
        target_cx = (s_bbox[0] + s_bbox[2] / 2.0 - (crop_cx - crop_size / 2)) / crop_size
        target_cy = (s_bbox[1] + s_bbox[3] / 2.0 - (crop_cy - crop_size / 2)) / crop_size
        target_w = s_bbox[2] / crop_size
        target_h = s_bbox[3] / crop_size

        is_flipped = False
        if self.is_train and random.random() > 0.5:
            t_crop_rgb = np.ascontiguousarray(t_crop_rgb[:, ::-1])
            t_crop_inf = np.ascontiguousarray(t_crop_inf[:, ::-1])
            s_crop_rgb = np.ascontiguousarray(s_crop_rgb[:, ::-1])
            s_crop_inf = np.ascontiguousarray(s_crop_inf[:, ::-1])
            target_cx = 1.0 - target_cx
            is_flipped = True

        if target_cx < 0 or target_cx > 1 or target_cy < 0 or target_cy > 1:
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            t_crop_rgb = self.transform(t_crop_rgb)
            t_crop_inf = self.transform(t_crop_inf)
            s_crop_rgb = self.transform(s_crop_rgb)
            s_crop_inf = self.transform(s_crop_inf)

        grid_x = min(int(target_cx * SEARCH_FEAT), SEARCH_FEAT - 1)
        grid_y = min(int(target_cy * SEARCH_FEAT), SEARCH_FEAT - 1)
        slot_idx = grid_y * SEARCH_FEAT + grid_x

        cls_target = torch.zeros(NUM_SEARCH_TOKENS, dtype=torch.float32)
        box_target = torch.zeros(NUM_SEARCH_TOKENS, 4, dtype=torch.float32)
        cls_target[slot_idx] = 1.0
        box_target[slot_idx] = torch.tensor(
            [target_cx, target_cy, target_w, target_h], dtype=torch.float32
        )

        return t_crop_rgb, t_crop_inf, s_crop_rgb, s_crop_inf, box_target, cls_target


# ==========================================
# 3. 损失函数
# ==========================================
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()


def box_iou_and_giou(boxes1, boxes2):
    b1_x1 = boxes1[:, 0] - boxes1[:, 2] / 2
    b1_y1 = boxes1[:, 1] - boxes1[:, 3] / 2
    b1_x2 = boxes1[:, 0] + boxes1[:, 2] / 2
    b1_y2 = boxes1[:, 1] + boxes1[:, 3] / 2
    b2_x1 = boxes2[:, 0] - boxes2[:, 2] / 2
    b2_y1 = boxes2[:, 1] - boxes2[:, 3] / 2
    b2_x2 = boxes2[:, 0] + boxes2[:, 2] / 2
    b2_y2 = boxes2[:, 1] + boxes2[:, 3] / 2

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

    a1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    a2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = a1 + a2 - inter + 1e-6
    iou = inter / union

    c_x1 = torch.min(b1_x1, b2_x1)
    c_y1 = torch.min(b1_y1, b2_y1)
    c_x2 = torch.max(b1_x2, b2_x2)
    c_y2 = torch.max(b1_y2, b2_y2)
    c_area = torch.clamp(c_x2 - c_x1, min=0) * torch.clamp(c_y2 - c_y1, min=0) + 1e-6
    giou = iou - (c_area - union) / c_area
    return iou, giou


def compute_centerness_targets(targets, mask):
    rel_x = (targets[..., 0] * SEARCH_FEAT) - torch.floor(targets[..., 0] * SEARCH_FEAT)
    rel_y = (targets[..., 1] * SEARCH_FEAT) - torch.floor(targets[..., 1] * SEARCH_FEAT)
    cx = torch.clamp(1.0 - 2.0 * torch.abs(rel_x - 0.5), min=0.0, max=1.0)
    cy = torch.clamp(1.0 - 2.0 * torch.abs(rel_y - 0.5), min=0.0, max=1.0)
    return torch.sqrt(torch.clamp(cx * cy, min=0.0, max=1.0)) * mask


def compute_loss(outputs, box_target, cls_mask):
    cls_loss = focal_loss(outputs["cls_logits"], cls_mask)
    centerness_targets = compute_centerness_targets(box_target, cls_mask)
    center_loss = nn.functional.binary_cross_entropy_with_logits(
        outputs["centerness_logits"], centerness_targets
    )
    pos = cls_mask > 0.5
    if pos.sum() > 0:
        pred_b = outputs["boxes"][pos]
        gt_b = box_target[pos]
        l1 = nn.functional.l1_loss(pred_b, gt_b, reduction="mean")
        _, giou = box_iou_and_giou(pred_b, gt_b)
        giou_loss = (1.0 - giou).mean()
        box_loss = l1 * 2.0 + giou_loss * 5.0
    else:
        box_loss = torch.tensor(0.0, device=outputs["boxes"].device)
    total = box_loss + cls_loss * 10.0 + center_loss * 2.0
    return total, {
        "total_loss": total.item(),
        "box_loss": box_loss.item(),
        "cls_loss": cls_loss.item(),
        "center_loss": center_loss.item(),
    }


def compute_masked_iou(outputs, targets, mask):
    pred = outputs["boxes"].view(-1, 4)
    tgt = targets.view(-1, 4)
    m = mask.view(-1)
    valid = m > 0.5
    if not valid.any():
        return 0.0
    iou, _ = box_iou_and_giou(pred[valid], tgt[valid])
    return iou.mean().item()


# ==========================================
# 4. 工具函数
# ==========================================
def make_run_dir():
    ts = time.strftime("%Y%m%d_%H%M%S")
    d = os.path.join(OUTPUT_ROOT, f"track_{ts}")
    os.makedirs(d, exist_ok=True)
    return d


def configure_logging(run_dir):
    logger = logging.getLogger("rgbt_track")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(os.path.join(run_dir, "train.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def append_csv(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_curves(history, run_dir):
    epochs = history["epoch"]
    plt.figure(figsize=(14, 8))
    plt.subplot(2, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Total Loss")
    plt.subplot(2, 2, 2)
    plt.plot(epochs, history["train_iou"], label="Train IoU")
    plt.plot(epochs, history["val_iou"], label="Val IoU")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("IoU")
    plt.subplot(2, 2, 3)
    plt.plot(epochs, history["train_box_loss"], label="Train Box")
    plt.plot(epochs, history["val_box_loss"], label="Val Box")
    plt.plot(epochs, history["train_cls_loss"], label="Train Cls")
    plt.plot(epochs, history["val_cls_loss"], label="Val Cls")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Loss Components")
    plt.subplot(2, 2, 4)
    plt.plot(epochs, history["train_gate"], label="Train Gate")
    plt.plot(epochs, history["val_gate"], label="Val Gate")
    plt.plot(epochs, history["train_quality"], label="Train Quality")
    plt.plot(epochs, history["val_quality"], label="Val Quality")
    plt.legend(); plt.grid(True, alpha=0.3); plt.title("Gate & Quality")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "training_curves.png"), dpi=200)
    plt.close()


def get_amp_ctx(device):
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda")
    return nullcontext()


# ==========================================
# 5. 训练主函数
# ==========================================
def train_model():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    all_seqs = find_sequences(DATASET_ROOT)
    assert len(all_seqs) > 0, f"未找到有效序列，请检查路径: {DATASET_ROOT}"
    random.seed(42)
    random.shuffle(all_seqs)
    split = int(len(all_seqs) * TRAIN_SPLIT_RATIO)
    train_seqs, val_seqs = all_seqs[:split], all_seqs[split:]

    train_ds = RGBT234Dataset(train_seqs, transform=transform, is_train=True)
    val_ds = RGBT234Dataset(val_seqs, transform=transform, is_train=False)

    loader_kw = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": NUM_WORKERS > 0,
    }
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RGBT_Tracking_Transformer().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    backbone_params = list(model.backbone_rgb.parameters()) + list(model.backbone_thermal.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": LEARNING_RATE * BACKBONE_LR_SCALE},
        {"params": other_params, "lr": LEARNING_RATE},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_dir = make_run_dir()
    logger = configure_logging(run_dir)
    csv_path = os.path.join(run_dir, "metrics.csv")
    history = {"epoch": []}

    for p in backbone_params:
        p.requires_grad = False
    logger.info("RGBT Tracking Transformer 训练启动 | 序列: train=%d val=%d", len(train_seqs), len(val_seqs))
    logger.info("Backbone 冻结前 %d 轮", FREEZE_BACKBONE_EPOCHS)

    best_val_iou = 0.0

    for epoch in range(NUM_EPOCHS):
        if epoch == FREEZE_BACKBONE_EPOCHS:
            for p in backbone_params:
                p.requires_grad = True
            logger.info("Backbone 已解冻 (lr=%.1e)", LEARNING_RATE * BACKBONE_LR_SCALE)

        if epoch < WARMUP_EPOCHS:
            warmup_factor = (epoch + 1) / WARMUP_EPOCHS
            for pg in optimizer.param_groups:
                pg["lr"] = pg.get("initial_lr", LEARNING_RATE) * warmup_factor
            optimizer.param_groups[0]["lr"] = LEARNING_RATE * BACKBONE_LR_SCALE * warmup_factor
            optimizer.param_groups[1]["lr"] = LEARNING_RATE * warmup_factor

        # --- Train ---
        model.train()
        sums = {"loss": 0, "box": 0, "cls": 0, "ctr": 0, "iou": 0, "gate": 0, "qual": 0, "n": 0}
        t0 = time.time()
        bar = tqdm(train_loader, desc=f"Train {epoch+1:02d}/{NUM_EPOCHS}", leave=False)
        for t_rgb, t_inf, s_rgb, s_inf, box_tgt, cls_mask in bar:
            if device.type == "cuda":
                t_rgb = t_rgb.to(device, non_blocking=True, memory_format=torch.channels_last)
                t_inf = t_inf.to(device, non_blocking=True, memory_format=torch.channels_last)
                s_rgb = s_rgb.to(device, non_blocking=True, memory_format=torch.channels_last)
                s_inf = s_inf.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                t_rgb, t_inf = t_rgb.to(device), t_inf.to(device)
                s_rgb, s_inf = s_rgb.to(device), s_inf.to(device)
            box_tgt = box_tgt.to(device, non_blocking=True)
            cls_mask = cls_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with get_amp_ctx(device):
                out = model(t_rgb, t_inf, s_rgb, s_inf)
                loss, items = compute_loss(out, box_tgt, cls_mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            sums["loss"] += items["total_loss"]
            sums["box"] += items["box_loss"]
            sums["cls"] += items["cls_loss"]
            sums["ctr"] += items["center_loss"]
            sums["iou"] += compute_masked_iou(out, box_tgt, cls_mask)
            sums["gate"] += out["gate_strength"].mean().item()
            sums["qual"] += out["quality_scores"].mean().item()
            sums["n"] += 1
            bar.set_postfix(loss=f"{items['total_loss']:.3f}")

        if epoch >= WARMUP_EPOCHS:
            scheduler.step()

        n = max(sums["n"], 1)
        train_m = {k: sums[k] / n for k in ["loss", "box", "cls", "ctr", "iou", "gate", "qual"]}

        # --- Val ---
        model.eval()
        vs = {"loss": 0, "box": 0, "cls": 0, "ctr": 0, "iou": 0, "gate": 0, "qual": 0, "n": 0}
        with torch.no_grad():
            vbar = tqdm(val_loader, desc=f"Val   {epoch+1:02d}/{NUM_EPOCHS}", leave=False)
            for t_rgb, t_inf, s_rgb, s_inf, box_tgt, cls_mask in vbar:
                if device.type == "cuda":
                    t_rgb = t_rgb.to(device, non_blocking=True, memory_format=torch.channels_last)
                    t_inf = t_inf.to(device, non_blocking=True, memory_format=torch.channels_last)
                    s_rgb = s_rgb.to(device, non_blocking=True, memory_format=torch.channels_last)
                    s_inf = s_inf.to(device, non_blocking=True, memory_format=torch.channels_last)
                else:
                    t_rgb, t_inf = t_rgb.to(device), t_inf.to(device)
                    s_rgb, s_inf = s_rgb.to(device), s_inf.to(device)
                box_tgt = box_tgt.to(device, non_blocking=True)
                cls_mask = cls_mask.to(device, non_blocking=True)
                with get_amp_ctx(device):
                    out = model(t_rgb, t_inf, s_rgb, s_inf)
                    _, items = compute_loss(out, box_tgt, cls_mask)
                vs["loss"] += items["total_loss"]
                vs["box"] += items["box_loss"]
                vs["cls"] += items["cls_loss"]
                vs["ctr"] += items["center_loss"]
                vs["iou"] += compute_masked_iou(out, box_tgt, cls_mask)
                vs["gate"] += out["gate_strength"].mean().item()
                vs["qual"] += out["quality_scores"].mean().item()
                vs["n"] += 1

        vn = max(vs["n"], 1)
        val_m = {k: vs[k] / vn for k in ["loss", "box", "cls", "ctr", "iou", "gate", "qual"]}
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[1]["lr"]

        row = {
            "epoch": epoch + 1, "lr": lr_now, "time": elapsed,
            "train_loss": train_m["loss"], "train_box_loss": train_m["box"],
            "train_cls_loss": train_m["cls"], "train_center_loss": train_m["ctr"],
            "train_iou": train_m["iou"], "train_gate": train_m["gate"],
            "train_quality": train_m["qual"],
            "val_loss": val_m["loss"], "val_box_loss": val_m["box"],
            "val_cls_loss": val_m["cls"], "val_center_loss": val_m["ctr"],
            "val_iou": val_m["iou"], "val_gate": val_m["gate"],
            "val_quality": val_m["qual"],
        }
        append_csv(csv_path, row)
        for k, v in row.items():
            history.setdefault(k, []).append(v)
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        save_curves(history, run_dir)

        logger.info(
            "Epoch [%02d/%02d] %.0fs LR %.1e | Train L=%.3f IoU=%.3f | Val L=%.3f IoU=%.3f",
            epoch + 1, NUM_EPOCHS, elapsed, lr_now,
            train_m["loss"], train_m["iou"], val_m["loss"], val_m["iou"],
        )

        torch.save(model.state_dict(), os.path.join(run_dir, "latest.pth"))
        if val_m["iou"] > best_val_iou:
            best_val_iou = val_m["iou"]
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
            logger.info("Best model saved, Val IoU=%.4f", best_val_iou)

    logger.info("训练完成, Best Val IoU=%.4f", best_val_iou)


if __name__ == "__main__":
    train_model()
