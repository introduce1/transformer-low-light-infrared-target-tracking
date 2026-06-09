import os
import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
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


class TrackingUI:
    def __init__(self, root):
        self.root = root
        self.root.title("RGBT 目标追踪系统")
        self.root.geometry("1100x750")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.hanning = create_hanning(SEARCH_FEAT).to(self.device)

        self.vis_imgs = []
        self.inf_imgs = []
        self.vis_dir = ""
        self.inf_dir = ""
        self.frame_idx = 0
        self.n_frames = 0
        self.is_tracking = False
        self.is_paused = False
        self.template_rgb = None
        self.template_thr = None
        self.last_bbox = None
        self.img_h = 0
        self.img_w = 0
        self.init_bbox = None

        self._load_model()
        self._setup_ui()

    def _load_model(self):
        if not os.path.exists(MODEL_WEIGHTS_PATH):
            return
        self.model = RGBT_Tracking_Transformer(pretrained_backbone=False).to(self.device)
        state = torch.load(MODEL_WEIGHTS_PATH, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def _setup_ui(self):
        ctrl = tk.Frame(self.root, pady=8)
        ctrl.pack(side=tk.TOP, fill=tk.X)

        self.btn_load_seq = tk.Button(
            ctrl, text="加载序列", command=self._load_sequence,
            width=12, bg="#4CAF50", fg="white",
        )
        self.btn_load_seq.pack(side=tk.LEFT, padx=10)

        self.btn_load_video = tk.Button(
            ctrl, text="加载视频", command=self._load_video,
            width=12, bg="#2196F3", fg="white",
        )
        self.btn_load_video.pack(side=tk.LEFT, padx=5)

        self.btn_start = tk.Button(
            ctrl, text="开始追踪", command=self._start_tracking,
            width=12, bg="#FF5722", fg="white", state=tk.DISABLED,
        )
        self.btn_start.pack(side=tk.LEFT, padx=5)

        self.btn_pause = tk.Button(
            ctrl, text="暂停", command=self._pause,
            width=8, bg="#ff9800", fg="white", state=tk.DISABLED,
        )
        self.btn_pause.pack(side=tk.LEFT, padx=5)

        self.btn_resume = tk.Button(
            ctrl, text="继续", command=self._resume,
            width=8, bg="#009688", fg="white", state=tk.DISABLED,
        )
        self.btn_resume.pack(side=tk.LEFT, padx=5)

        self.btn_reset = tk.Button(
            ctrl, text="重置", command=self._reset,
            width=8, bg="#607D8B", fg="white",
        )
        self.btn_reset.pack(side=tk.LEFT, padx=5)

        self.status = tk.Label(ctrl, text="等待加载...", fg="blue")
        self.status.pack(side=tk.RIGHT, padx=15)

        self.canvas = tk.Canvas(self.root, bg="black", width=1060, height=600)
        self.canvas.pack(pady=10)

        info = tk.Frame(self.root)
        info.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        self.lbl_frame = tk.Label(info, text="帧: 0/0")
        self.lbl_frame.pack(side=tk.LEFT, padx=20)
        self.lbl_bbox = tk.Label(info, text="目标框: -")
        self.lbl_bbox.pack(side=tk.LEFT, padx=20)
        self.lbl_score = tk.Label(info, text="质量分: -")
        self.lbl_score.pack(side=tk.LEFT, padx=20)

    def _load_sequence(self):
        vis_dir = filedialog.askdirectory(title="选择 visible 文件夹")
        if not vis_dir:
            return
        seq_dir = os.path.dirname(vis_dir)
        inf_dir = os.path.join(seq_dir, "infrared")
        if not os.path.isdir(inf_dir):
            inf_dir = filedialog.askdirectory(title="选择 infrared 文件夹")
            if not inf_dir:
                return

        exts = (".jpg", ".png", ".bmp")
        self.vis_imgs = sorted([f for f in os.listdir(vis_dir) if f.lower().endswith(exts)])
        self.inf_imgs = sorted([f for f in os.listdir(inf_dir) if f.lower().endswith(exts)])
        self.vis_dir = vis_dir
        self.inf_dir = inf_dir
        self.n_frames = min(len(self.vis_imgs), len(self.inf_imgs))
        self.frame_idx = 0
        self._source_type = "sequence"
        self._cap = None

        gt_path = None
        import re
        for name in ["visible.txt", "infrared.txt", "init.txt", "groundtruth.txt"]:
            p = os.path.join(seq_dir, name)
            if os.path.isfile(p):
                gt_path = p
                break
        if gt_path:
            with open(gt_path) as f:
                line = f.readline().strip()
            parts = re.split(r"[,\s\t]+", line)
            self.init_bbox = tuple(float(v) for v in parts[:4])
            self.status.config(text=f"序列已加载 ({self.n_frames}帧), GT初始框已读取", fg="green")
        else:
            self.init_bbox = None
            self.status.config(text=f"序列已加载 ({self.n_frames}帧), 需手动框选目标", fg="orange")

        self.btn_start.config(state=tk.NORMAL)
        self._show_first_frame()

    def _load_video(self):
        path = filedialog.askopenfilename(
            title="选择 RGB-T 拼接视频", filetypes=[("Video", "*.mp4 *.avi *.mkv")]
        )
        if not path:
            return
        self._cap = cv2.VideoCapture(path)
        self.n_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_idx = 0
        self._source_type = "video"
        self.init_bbox = None
        self.status.config(text=f"视频已加载 ({self.n_frames}帧), 需手动框选目标", fg="orange")
        self.btn_start.config(state=tk.NORMAL)
        self._show_first_frame_video()

    def _read_frame(self, idx):
        if self._source_type == "sequence":
            rgb = cv2.imread(os.path.join(self.vis_dir, self.vis_imgs[idx]))
            thr = cv2.imread(os.path.join(self.inf_dir, self.inf_imgs[idx]))
            return rgb, thr
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self._cap.read()
            if not ret:
                return None, None
            h, w = frame.shape[:2]
            return frame[:, :w // 2], frame[:, w // 2:]

    def _show_first_frame(self):
        rgb = cv2.imread(os.path.join(self.vis_dir, self.vis_imgs[0]))
        if rgb is None:
            return
        self._display_frame(rgb, "第一帧 (等待开始追踪)")

    def _show_first_frame_video(self):
        rgb, _ = self._read_frame(0)
        if rgb is not None:
            self._display_frame(rgb, "第一帧 (等待开始追踪)")

    def _display_frame(self, frame, text=None):
        disp = frame.copy()
        if text:
            cv2.putText(disp, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(disp_rgb)
        cw, ch = 1060, 600
        scale = min(cw / img.width, ch / img.height)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(img)
        self.canvas.create_image(cw // 2, ch // 2, image=self._tk_img, anchor=tk.CENTER)

    def _start_tracking(self):
        if self.model is None:
            messagebox.showerror("错误", f"模型未加载，请检查路径:\n{MODEL_WEIGHTS_PATH}")
            return

        rgb0, thr0 = self._read_frame(0)
        if rgb0 is None:
            messagebox.showerror("错误", "无法读取第一帧")
            return

        self.img_h, self.img_w = rgb0.shape[:2]

        if self.init_bbox is None:
            cv2.namedWindow("Select Target")
            bbox = cv2.selectROI("Select Target", rgb0, fromCenter=False, showCrosshair=True)
            cv2.destroyWindow("Select Target")
            if bbox[2] == 0 or bbox[3] == 0:
                messagebox.showwarning("提示", "未选择有效区域")
                return
            self.init_bbox = bbox

        x, y, w, h = self.init_bbox
        self.last_bbox = (x + w / 2, y + h / 2, w, h)

        t_rgb, _ = crop_region(rgb0, (x, y, w, h), TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        t_thr, _ = crop_region(thr0, (x, y, w, h), TEMPLATE_CONTEXT, TEMPLATE_SIZE)
        self.template_rgb = self.transform(
            cv2.cvtColor(t_rgb, cv2.COLOR_BGR2RGB)
        ).unsqueeze(0).to(self.device)
        self.template_thr = self.transform(
            cv2.cvtColor(t_thr, cv2.COLOR_BGR2RGB)
        ).unsqueeze(0).to(self.device)

        self.frame_idx = 0
        self.is_tracking = True
        self.is_paused = False
        self.btn_start.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.DISABLED)
        self.status.config(text="追踪中...", fg="red")
        self._process_frame()

    def _process_frame(self):
        if not self.is_tracking:
            return
        if self.is_paused:
            self.root.after(50, self._process_frame)
            return
        if self.frame_idx >= self.n_frames:
            self._finish()
            return

        rgb, thr = self._read_frame(self.frame_idx)
        if rgb is None or thr is None:
            self.frame_idx += 1
            self.root.after(1, self._process_frame)
            return

        score_val = 0.0
        if self.frame_idx == 0:
            x, y, w, h = self.init_bbox
            bx1, by1 = int(x), int(y)
            bx2, by2 = int(x + w), int(y + h)
        else:
            cx, cy, bw, bh = self.last_bbox
            s_bbox = (cx - bw / 2, cy - bh / 2, bw, bh)
            s_rgb, s_params = crop_region(rgb, s_bbox, SEARCH_CONTEXT, SEARCH_SIZE)
            s_thr, _ = crop_region(thr, s_bbox, SEARCH_CONTEXT, SEARCH_SIZE)

            s_rgb_t = self.transform(
                cv2.cvtColor(s_rgb, cv2.COLOR_BGR2RGB)
            ).unsqueeze(0).to(self.device)
            s_thr_t = self.transform(
                cv2.cvtColor(s_thr, cv2.COLOR_BGR2RGB)
            ).unsqueeze(0).to(self.device)

            with torch.no_grad():
                out = self.model(self.template_rgb, self.template_thr, s_rgb_t, s_thr_t)

            scores = out["quality_scores"][0].view(SEARCH_FEAT, SEARCH_FEAT)
            penalized = scores * (1 - WINDOW_INFLUENCE) + self.hanning * WINDOW_INFLUENCE
            best_idx = penalized.view(-1).argmax().item()
            score_val = scores.view(-1)[best_idx].item()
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
            bx1 = int(pred_cx - new_w / 2)
            by1 = int(pred_cy - new_h / 2)
            bx2 = int(pred_cx + new_w / 2)
            by2 = int(pred_cy + new_h / 2)

        cv2.rectangle(rgb, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
        self._display_frame(rgb)
        self.lbl_frame.config(text=f"帧: {self.frame_idx + 1}/{self.n_frames}")
        self.lbl_bbox.config(text=f"目标框: ({bx1},{by1})-({bx2},{by2})")
        self.lbl_score.config(text=f"质量分: {score_val:.3f}")

        self.frame_idx += 1
        self.root.after(10, self._process_frame)

    def _pause(self):
        self.is_paused = True
        self.btn_pause.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.NORMAL)
        self.status.config(text="已暂停", fg="#ff9800")

    def _resume(self):
        self.is_paused = False
        self.btn_pause.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.DISABLED)
        self.status.config(text="追踪中...", fg="red")

    def _finish(self):
        self.is_tracking = False
        self.btn_pause.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        self.btn_start.config(state=tk.NORMAL)
        self.status.config(text="追踪完成", fg="black")
        messagebox.showinfo("提示", "追踪结束")

    def _reset(self):
        self.is_tracking = False
        self.is_paused = False
        self.frame_idx = 0
        self.init_bbox = None
        self.last_bbox = None
        self.template_rgb = None
        self.template_thr = None
        self.btn_start.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        self.status.config(text="已重置", fg="blue")
        self.lbl_frame.config(text="帧: 0/0")
        self.lbl_bbox.config(text="目标框: -")
        self.lbl_score.config(text="质量分: -")
        self.canvas.delete("all")
        if hasattr(self, "_cap") and self._cap is not None:
            self._cap.release()
            self._cap = None


if __name__ == "__main__":
    root = tk.Tk()
    app = TrackingUI(root)
    root.mainloop()
