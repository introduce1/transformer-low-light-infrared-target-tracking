"""
均匀删减 RGBT234 数据集 50%：每个序列隔一帧删一帧，GT 同步删行。
保留偶数索引帧 (0, 2, 4, ...)，删除奇数索引帧 (1, 3, 5, ...)。
"""
import os
import re

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rgbt234")


def thin_sequence(seq_dir):
    vis_dir = os.path.join(seq_dir, "visible")
    inf_dir = os.path.join(seq_dir, "infrared")
    if not os.path.isdir(vis_dir) or not os.path.isdir(inf_dir):
        return 0

    exts = (".jpg", ".png", ".bmp")
    vis_imgs = sorted([f for f in os.listdir(vis_dir) if f.lower().endswith(exts)])
    inf_imgs = sorted([f for f in os.listdir(inf_dir) if f.lower().endswith(exts)])

    gt_path = None
    for name in ["visible.txt", "infrared.txt", "init.txt"]:
        p = os.path.join(seq_dir, name)
        if os.path.isfile(p):
            gt_path = p
            break

    gt_lines = []
    if gt_path:
        with open(gt_path, "r", encoding="utf-8") as f:
            gt_lines = f.readlines()

    n = min(len(vis_imgs), len(inf_imgs))
    if gt_lines:
        n = min(n, len(gt_lines))

    deleted = 0
    keep_gt = []
    for i in range(n):
        if i % 2 == 0:
            if i < len(gt_lines):
                keep_gt.append(gt_lines[i])
        else:
            vp = os.path.join(vis_dir, vis_imgs[i])
            ip = os.path.join(inf_dir, inf_imgs[i])
            if os.path.exists(vp):
                os.remove(vp)
            if i < len(inf_imgs):
                if os.path.exists(ip):
                    os.remove(ip)
            deleted += 1

    if gt_path and keep_gt:
        with open(gt_path, "w", encoding="utf-8") as f:
            f.writelines(keep_gt)
        for other in ["visible.txt", "infrared.txt"]:
            op = os.path.join(seq_dir, other)
            if os.path.isfile(op) and op != gt_path:
                with open(op, "r", encoding="utf-8") as f:
                    olines = f.readlines()
                kept = [olines[i] for i in range(0, min(n, len(olines)), 2)]
                with open(op, "w", encoding="utf-8") as f:
                    f.writelines(kept)

    return deleted


def main():
    seqs = sorted([d for d in os.listdir(DATASET) if os.path.isdir(os.path.join(DATASET, d))])
    total_del = 0
    for seq_name in seqs:
        d = thin_sequence(os.path.join(DATASET, seq_name))
        total_del += d
    print(f"完成: {len(seqs)} 个序列, 共删除 {total_del} 帧")


if __name__ == "__main__":
    main()
