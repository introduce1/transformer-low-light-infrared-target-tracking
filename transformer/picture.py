import os
import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import filedialog
from torchvision import transforms

from model import SEARCH_FEAT, SEARCH_SIZE, TEMPLATE_SIZE, RGBT_Tracking_Transformer
from train import crop_region

MODEL_WEIGHTS_PATH = "/root/autodl-tmp/transformer/best.pth"
TEMPLATE_CONTEXT = 2.0
SEARCH_CONTEXT = 4.0
WINDOW_INFLUENCE = 0.4
SIZE_LR = 0.4


def create_hanning(size):
    h = torch.hann_window(size)
    w = h.unsqueeze(1) * h.unsqueeze(0)
    return w / w.max()


def run_tracking():
    root = tk.Tk()
    root.withdraw()

    print("请选择序列的 visible 文件夹...")
    vis_dir = filedialog.askdirectory(title="选择 visible 文件夹")
    if not vis_dir:
        return

    seq_dir = os.path.dirname(vis_dir)
    inf_dir = os.path.join(seq_dir, "infrared")
    if not os.path.isdir(inf_dir):
        print("未找到对应的 infrared 文件夹，请手动选择...")
        inf_dir = filedialog.askdirectory(title="选择 infrared 文件夹")
        if not inf_dir:
            return

    gt_path = None
    for name in ["visible.txt", "infrared.txt", "init.txt", "groundtruth.txt"]:
        p = os.path.join(seq_dir, name)
        if os.path.isfile(p):
            gt_path = p
            break

    if gt_path is None:
        print("未找到 GT 文件，请手动框选初始目标...")
        init_bbox = None
    else:
        import re
        with open(gt_path, "r") as f:
            line = f.readline().strip()
        parts = re.split(r"[,\s\t]+", line)
        init_bbox = tuple(float(v) for v in parts[:4])

    vis_imgs = sorted([f for f in os.listdir(vis_dir) if f.lower().endswith((".jpg", ".png", ".bmp"))])
    inf_imgs = sorted([f for f in os.listdir(inf_dir) if f.lower().endswith((".jpg", ".png", ".bmp"))])
    n_frames = min(len(vis_imgs), len(inf_imgs))
    if n_frames == 0:
        print("文件夹中没有图片")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RGBT_Tracking_Transformer(pretrained_backbone=False).to(device)
    state = torch.load(MODEL_WEIGHTS_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    hanning = create_hanning(SEARCH_FEAT).to(device)

    rgb0 = cv2.imread(os.path.join(vis_dir, vis_imgs[0]))
    thr0 = cv2.imread(os.path.join(inf_dir, inf_imgs[0]))

    if init_bbox is None:
        print("请在弹出窗口中框选目标...")
        init_bbox = cv2.selectROI("Select Target", rgb0, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select Target")
        if init_bbox[2] == 0 or init_bbox[3] == 0:
            print("未选择有效区域")
            return

    x, y, w, h = init_bbox
    last_bbox = (x + w / 2, y + h / 2, w, h)
    img_h, img_w = rgb0.shape[:2]

    t_rgb_crop, _ = crop_region(rgb0, (x, y, w, h), TEMPLATE_CONTEXT, TEMPLATE_SIZE)
    t_thr_crop, _ = crop_region(thr0, (x, y, w, h), TEMPLATE_CONTEXT, TEMPLATE_SIZE)
    template_rgb = tf(cv2.cvtColor(t_rgb_crop, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
    template_thr = tf(cv2.cvtColor(t_thr_crop, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)

    print(f"开始追踪，共 {n_frames} 帧，按 Q 退出，按空格暂停...")

    for i in range(n_frames):
        rgb_frame = cv2.imread(os.path.join(vis_dir, vis_imgs[i]))
        thr_frame = cv2.imread(os.path.join(inf_dir, inf_imgs[i]))

        if i == 0:
            bx1 = int(x)
            by1 = int(y)
            bx2 = int(x + w)
            by2 = int(y + h)
        else:
            cx, cy, bw, bh = last_bbox
            s_bbox = (cx - bw / 2, cy - bh / 2, bw, bh)
            s_rgb, s_params = crop_region(rgb_frame, s_bbox, SEARCH_CONTEXT, SEARCH_SIZE)
            s_thr, _ = crop_region(thr_frame, s_bbox, SEARCH_CONTEXT, SEARCH_SIZE)

            s_rgb_t = tf(cv2.cvtColor(s_rgb, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
            s_thr_t = tf(cv2.cvtColor(s_thr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)

            with torch.no_grad():
                out = model(template_rgb, template_thr, s_rgb_t, s_thr_t)

            scores = out["quality_scores"][0].view(SEARCH_FEAT, SEARCH_FEAT)
            penalized = scores * (1 - WINDOW_INFLUENCE) + hanning * WINDOW_INFLUENCE
            best_idx = penalized.view(-1).argmax().item()
            best_box = out["boxes"][0, best_idx].cpu().numpy()

            crop_cx, crop_cy, crop_size = s_params
            pred_cx = best_box[0] * crop_size + (crop_cx - crop_size / 2)
            pred_cy = best_box[1] * crop_size + (crop_cy - crop_size / 2)
            pred_w = best_box[2] * crop_size
            pred_h = best_box[3] * crop_size

            new_w = last_bbox[2] * (1 - SIZE_LR) + pred_w * SIZE_LR
            new_h = last_bbox[3] * (1 - SIZE_LR) + pred_h * SIZE_LR
            pred_cx = max(0, min(pred_cx, img_w))
            pred_cy = max(0, min(pred_cy, img_h))
            new_w = max(10, min(new_w, img_w))
            new_h = max(10, min(new_h, img_h))

            last_bbox = (pred_cx, pred_cy, new_w, new_h)
            bx1 = int(pred_cx - new_w / 2)
            by1 = int(pred_cy - new_h / 2)
            bx2 = int(pred_cx + new_w / 2)
            by2 = int(pred_cy + new_h / 2)

        cv2.rectangle(rgb_frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
        cv2.putText(rgb_frame, f"Frame {i+1}/{n_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        scale = min(960 / rgb_frame.shape[1], 540 / rgb_frame.shape[0])
        disp = cv2.resize(rgb_frame, None, fx=scale, fy=scale)
        cv2.imshow("RGBT Tracking", disp)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            while True:
                k = cv2.waitKey(0) & 0xFF
                if k == ord(" ") or k == ord("q"):
                    break
            if k == ord("q"):
                break

    cv2.destroyAllWindows()
    print("追踪结束")


if __name__ == "__main__":
    run_tracking()
