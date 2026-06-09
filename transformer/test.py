import argparse
import math
import os

import cv2
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from model import (
    SEARCH_FEAT,
    SEARCH_SIZE,
    TEMPLATE_SIZE,
    RGBT_Tracking_Transformer,
)
from train import crop_region, find_sequences, parse_gt

TEMPLATE_CONTEXT = 2.0
SEARCH_CONTEXT = 4.0
WINDOW_INFLUENCE = 0.4
SIZE_LR = 0.4
SCORE_THRESHOLD = 0.1


def create_hanning_window(size):
    h = torch.hann_window(size)
    w2d = h.unsqueeze(1) * h.unsqueeze(0)
    return w2d / w2d.max()


class RGBTTracker:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.hanning = create_hanning_window(SEARCH_FEAT).to(device)
        self.template_rgb = None
        self.template_thermal = None
        self.last_bbox = None
        self.img_h = 0
        self.img_w = 0

    def initialize(self, rgb_frame, thermal_frame, init_bbox):
        """init_bbox: (x, y, w, h) 左上角格式"""
        self.img_h, self.img_w = rgb_frame.shape[:2]
        x, y, w, h = init_bbox
        self.last_bbox = (x + w / 2, y + h / 2, w, h)
        t_bbox_xywh = (x, y, w, h)
        t_rgb, _ = crop_region(rgb_frame, t_bbox_xywh, TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        t_thr, _ = crop_region(thermal_frame, t_bbox_xywh, TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        self.template_rgb = self.transform(cv2.cvtColor(t_rgb, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        self.template_thermal = self.transform(cv2.cvtColor(t_thr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)

    def track(self, rgb_frame, thermal_frame):
        cx, cy, w, h = self.last_bbox
        s_bbox = (cx - w / 2, cy - h / 2, w, h)

        s_rgb, s_params = crop_region(rgb_frame, s_bbox, SEARCH_CONTEXT, SEARCH_SIZE)
        s_thr, _ = crop_region(thermal_frame, s_bbox, SEARCH_CONTEXT, SEARCH_SIZE)

        s_rgb_t = self.transform(cv2.cvtColor(s_rgb, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        s_thr_t = self.transform(cv2.cvtColor(s_thr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(self.template_rgb, self.template_thermal, s_rgb_t, s_thr_t)

        scores = out["quality_scores"][0].view(SEARCH_FEAT, SEARCH_FEAT)
        penalized = scores * (1 - WINDOW_INFLUENCE) + self.hanning * WINDOW_INFLUENCE
        best_idx = penalized.view(-1).argmax().item()
        best_box = out["boxes"][0, best_idx].cpu().numpy()

        crop_cx, crop_cy, crop_size = s_params
        pred_cx = best_box[0] * crop_size + (crop_cx - crop_size / 2)
        pred_cy = best_box[1] * crop_size + (crop_cy - crop_size / 2)
        pred_w = best_box[2] * crop_size
        pred_h = best_box[3] * crop_size

        new_w = self.last_bbox[2] * (1 - SIZE_LR) + pred_w * SIZE_LR
        new_h = self.last_bbox[3] * (1 - SIZE_LR) + pred_h * SIZE_LR
        pred_cx = max(0, min(pred_cx, self.img_w))
        pred_cy = max(0, min(pred_cy, self.img_h))
        new_w = max(10, min(new_w, self.img_w))
        new_h = max(10, min(new_h, self.img_h))

        self.last_bbox = (pred_cx, pred_cy, new_w, new_h)
        return (pred_cx - new_w / 2, pred_cy - new_h / 2, new_w, new_h)


# ==========================================
# 评估指标
# ==========================================
def compute_iou_xywh(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = b1[2] * b1[3]
    a2 = b2[2] * b2[3]
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_center_dist(b1, b2):
    c1x = b1[0] + b1[2] / 2
    c1y = b1[1] + b1[3] / 2
    c2x = b2[0] + b2[2] / 2
    c2y = b2[1] + b2[3] / 2
    return math.sqrt((c1x - c2x) ** 2 + (c1y - c2y) ** 2)


def precision_curve(preds, gts, thresholds=range(0, 51)):
    dists = []
    for p, g in zip(preds, gts):
        if g[2] <= 0 and g[3] <= 0:
            continue
        dists.append(compute_center_dist(p, g))
    if not dists:
        return [0.0] * len(thresholds)
    return [sum(1 for d in dists if d <= t) / len(dists) for t in thresholds]


def success_curve(preds, gts, thresholds=np.arange(0, 1.05, 0.05)):
    ious = []
    for p, g in zip(preds, gts):
        if g[2] <= 0 and g[3] <= 0:
            continue
        ious.append(compute_iou_xywh(p, g))
    if not ious:
        return [0.0] * len(thresholds)
    return [sum(1 for v in ious if v >= t) / len(ious) for t in thresholds]


# ==========================================
# 评估主函数
# ==========================================
def evaluate(model_path, dataset_root, device_str="cuda", save_dir="eval_results"):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = RGBT_Tracking_Transformer(pretrained_backbone=False).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    seqs = find_sequences(dataset_root)
    assert len(seqs) > 0, f"未找到序列: {dataset_root}"

    os.makedirs(save_dir, exist_ok=True)
    all_pr, all_sr = [], []
    results_summary = []

    for seq in tqdm(seqs, desc="Evaluating"):
        vis_dir = seq["vis_dir"]
        inf_dir = seq["inf_dir"]
        gt = seq["gt"]
        n = len(gt)

        tracker = RGBTTracker(model, device)
        rgb0 = cv2.imread(os.path.join(vis_dir, seq["vis_imgs"][0]))
        thr0 = cv2.imread(os.path.join(inf_dir, seq["inf_imgs"][0]))
        tracker.initialize(rgb0, thr0, gt[0])
        preds = [gt[0]]

        for i in range(1, n):
            rgb_i = cv2.imread(os.path.join(vis_dir, seq["vis_imgs"][i]))
            thr_i = cv2.imread(os.path.join(inf_dir, seq["inf_imgs"][i]))
            if rgb_i is None or thr_i is None:
                preds.append(preds[-1])
                continue
            pred = tracker.track(rgb_i, thr_i)
            preds.append(pred)

        pr = precision_curve(preds, gt)
        sr = success_curve(preds, gt)
        all_pr.append(pr)
        all_sr.append(sr)

        pr20 = pr[20] if len(pr) > 20 else 0.0
        sr_auc = float(np.mean(sr))
        results_summary.append({"seq": seq["name"], "PR20": pr20, "SR_AUC": sr_auc})

        pred_path = os.path.join(save_dir, f"{seq['name']}.txt")
        with open(pred_path, "w") as f:
            for b in preds:
                f.write(f"{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f}\n")

    mean_pr = np.mean(all_pr, axis=0)
    mean_sr = np.mean(all_sr, axis=0)
    mpr = mean_pr[20] if len(mean_pr) > 20 else 0.0
    msr = float(np.mean(mean_sr))

    print(f"\n{'='*40}")
    print(f"RGBT234 评估结果")
    print(f"  MPR (20px): {mpr:.4f}")
    print(f"  MSR (AUC):  {msr:.4f}")
    print(f"  序列数:     {len(seqs)}")
    print(f"{'='*40}")

    import json
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump({
            "MPR": mpr, "MSR": msr,
            "per_sequence": results_summary,
        }, f, indent=2, ensure_ascii=False)

    return mpr, msr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RGBT234 目标追踪评估")
    parser.add_argument("--model", type=str, required=True, help="模型权重路径")
    parser.add_argument("--dataset", type=str, required=True, help="RGBT234 数据集路径")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="eval_results")
    args = parser.parse_args()
    evaluate(args.model, args.dataset, args.device, args.save_dir)
