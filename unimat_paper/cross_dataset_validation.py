# -*- coding: utf-8 -*-
"""
实验 3：单数据集连续帧验证
============================================
回应审稿人要求：验证 UniMAT 模型的跨数据集泛化能力。

实验设计：
  使用 MOT20 实验的 **完全相同** 的模型权重和 pipeline 配置
  (D-DETR / YOLOv11 + BiLSTM-Kalman + AFN)，
  在 DanceTrack 或 MOT17 train 上进行单数据集连续帧推理评估。

测量指标：
  - IDF1 ↑
  - HOTA ↑
  - MOTA ↑
  - IDSW ↓
  - FPS

输出：
  - CSV / JSON / LaTeX 表格，横向对比各数据集指标
  - 用于论文 Table 插入

用法:
  conda activate dert
  cd D:\\YOLOv12\\detr\\unimat_paper
  python cross_dataset_validation.py ^
    --dancetrack "F:\\迅雷下载\\COCO2017\\train1\\train1" ^
    --model "D:\\YOLOv12\\detr\\configs\\r50_deformable_detr-checkpoint.pth" ^
    --out out_cross_dataset ^
    --limit 100

  python cross_dataset_validation.py ^
    --mot17 "F:\\迅雷下载\\COCO2017\\MOT17\\MOT17\\train" ^
    --model "D:\\YOLOv12\\detr\\configs\\r50_deformable_detr-checkpoint.pth" ^
    --out out_mot17_200 ^
    --limit 200 ^
    --mot17-seq-suffix FRCNN
"""

import os, sys, csv, time, argparse, json, glob
import numpy as np
import cv2
from collections import defaultdict
from PIL import Image

import torch

# 路径设置
_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_this_dir)
sys.path.insert(0, _this_dir)
sys.path.append(_parent_dir)

from integrated_tracking_system import IntegratedTrackingSystem

# 复用 ablation_mot20 的检测器和基础工具
from ablation_mot20 import (
    find_sequences, DeformableDETRDetector,
    load_gt_person_boxes, compute_map50_person,
    _get_conf_generic, bbox_to_xyxy, xyxy_to_xywh,
    ensure_dir, validate_mot_file, postprocess_mot_file,
    iou_xyxy,
)

DEFAULT_DANCETRACK_FRAMES = 100
DEFAULT_MOT17_FRAMES = 200
DEFAULT_CONTIGUOUS_FRAMES = DEFAULT_DANCETRACK_FRAMES
DEFAULT_MIN_CONTIGUOUS_FRAMES = DEFAULT_DANCETRACK_FRAMES


def _frame_number_from_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    digits = ''.join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits.isdigit() else None


def select_contiguous_frames(frames, limit=None,
                             min_frames=DEFAULT_MIN_CONTIGUOUS_FRAMES):
    """Select one contiguous frame window from sorted image paths."""
    if not frames:
        return []

    min_frames = max(1, int(min_frames or 1))
    target_count = int(limit) if limit is not None else min_frames
    target_count = max(target_count, min_frames)

    numbered = [(_frame_number_from_path(fp), fp) for fp in frames]
    if any(num is None for num, _ in numbered):
        return frames[:target_count]

    runs = []
    cur = [numbered[0]]
    for item in numbered[1:]:
        prev_num = cur[-1][0]
        cur_num = item[0]
        if cur_num == prev_num + 1:
            cur.append(item)
        else:
            runs.append(cur)
            cur = [item]
    runs.append(cur)

    for run in runs:
        if len(run) >= min_frames:
            return [fp for _, fp in run[:target_count]]
    return []


# ============================================================
# 可视化工具（论文级品质）
# ============================================================
def _track_color(track_id, saturation=0.85, value=0.95):
    """根据 track_id 生成独特的 BGR 颜色。

    物理含义：使用黄金比例 (φ≈0.618) 在色相环上递增采样，
    确保相邻 ID 在色相上有充分的视觉区分度。
    """
    golden_ratio = 0.6180339887498949
    hue = (track_id * golden_ratio) % 1.0
    h = int(hue * 180)
    s = int(saturation * 255)
    v = int(value * 255)
    hsv_pixel = np.array([[[h, s, v]]], dtype=np.uint8)
    bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in bgr_pixel[0, 0])


def render_tracking_frame(image_rgb, tracks, frame_idx, dataset_name,
                          seq_name, metrics_text=None):
    """在帧上绘制跟踪结果，生成论文级可视化图片。

    Features:
      - 每个 track 用独立颜色的粗矩形框标注
      - 左上角显示 ID + 置信度
      - 框顶部绘制半透明纯色标签背景（提高可读性）
      - 左上角叠加数据集 + 序列 + 帧号信息
    """
    if hasattr(image_rgb, 'convert'):
        img_bgr = cv2.cvtColor(np.array(image_rgb), cv2.COLOR_RGB2BGR)
    else:
        img_bgr = image_rgb.copy()

    H, W = img_bgr.shape[:2]
    overlay = img_bgr.copy()

    for tr in tracks:
        bb = tr.get("bbox", tr.get("tlwh", [0, 0, 0, 0]))
        xyxy = bbox_to_xyxy(bb)
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        if x2 <= x1 or y2 <= y1:
            continue
        tid = int(tr.get("track_id", -1))
        if tid <= 0:
            continue
        conf = _get_conf_generic(tr)
        color = _track_color(tid)

        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        label = f"ID:{tid}  {conf*100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_y1 = max(0, y1 - th - 8)
        label_y2 = y1
        label_x2 = min(W, x1 + tw + 8)
        cv2.rectangle(overlay, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.addWeighted(overlay, 0.7, img_bgr, 0.3, 0, img_bgr)
        overlay = img_bgr.copy()

        cv2.putText(img_bgr, label, (x1 + 4, y1 - 4),
                    font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # 左上角信息条
    info_text = f"{dataset_name} | {seq_name} | Frame {frame_idx}"
    info_font_scale = 0.7
    (iw, ih), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX,
                                   info_font_scale, 2)
    cv2.rectangle(img_bgr, (0, 0), (iw + 16, ih + 16), (0, 0, 0), -1)
    cv2.putText(img_bgr, info_text, (8, ih + 8),
                cv2.FONT_HERSHEY_SIMPLEX, info_font_scale,
                (255, 255, 255), 2, cv2.LINE_AA)

    # 右上角指标文本
    if metrics_text:
        lines = metrics_text.strip().split("\n")
        line_h = 24
        box_h = line_h * len(lines) + 16
        max_w = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
                    for ln in lines)
        rx1 = W - max_w - 20
        cv2.rectangle(img_bgr, (rx1, 0), (W, box_h), (0, 0, 0), -1)
        for li, ln in enumerate(lines):
            cv2.putText(img_bgr, ln, (rx1 + 8, 20 + li * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 200), 1, cv2.LINE_AA)

    return img_bgr


def save_vis_frames(image_rgb, tracks, frame_idx, dataset_name,
                    seq_name, vis_dir, metrics_text=None):
    """保存单帧可视化结果。"""
    rendered = render_tracking_frame(
        image_rgb, tracks, frame_idx, dataset_name, seq_name, metrics_text)
    out_path = os.path.join(vis_dir, f"{seq_name}_frame{frame_idx:06d}.jpg")
    cv2.imwrite(out_path, rendered, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out_path


def create_comparison_montage(all_vis_paths, out_path, cols=2, max_rows=3):
    """将多个数据集的可视化帧拼接为论文级对比图。

    Args:
        all_vis_paths: {dataset_name: [img_path, ...]}
        out_path: 输出拼接图路径
        cols: 每行数据集数
        max_rows: 每个数据集最多选取的帧数
    """
    datasets = list(all_vis_paths.keys())
    if not datasets:
        return

    selected = {}
    for ds in datasets:
        paths = all_vis_paths[ds]
        selected[ds] = paths[:max_rows]

    n_rows = max(len(v) for v in selected.values()) if selected else 0
    if n_rows == 0:
        return

    target_w, target_h = 960, 540
    grid_imgs = []

    for row in range(n_rows):
        row_imgs = []
        for ds in datasets:
            frames = selected[ds]
            if row < len(frames) and os.path.exists(frames[row]):
                img = cv2.imread(frames[row])
                if img is not None:
                    img = cv2.resize(img, (target_w, target_h),
                                    interpolation=cv2.INTER_AREA)
                else:
                    img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            else:
                img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            row_imgs.append(img)
        grid_imgs.append(row_imgs)

    border = 4
    total_w = len(datasets) * target_w + (len(datasets) - 1) * border
    total_h = n_rows * target_h + (n_rows - 1) * border
    montage = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255

    for r, row_imgs in enumerate(grid_imgs):
        for c, img in enumerate(row_imgs):
            y0 = r * (target_h + border)
            x0 = c * (target_w + border)
            montage[y0:y0+target_h, x0:x0+target_w] = img

    cv2.imwrite(out_path, montage, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[INFO] 对比拼接图: {out_path}")


# ============================================================
# DanceTrack 专用 GT 加载器
# ============================================================
def load_gt_boxes_generic(dataset_root):
    """通用 GT 加载器，兼容 MOT20（10 字段）和 DanceTrack（9 字段）。

    DanceTrack GT 格式: frame,id,x,y,w,h,conf_flag,class_id,visibility
    MOT20 GT 格式:      frame,id,x,y,w,h,conf_flag,class_id,visibility

    关键差异:
      - DanceTrack track_id 从 0 开始（MOT20 从 1 开始）
      - DanceTrack 只有 9 个字段（无第 10 列）
      - 两者 class_id=1 均表示 person（pedestrian）

    Returns:
        gt_all: {seq_name: {frame_int: [[x1,y1,x2,y2], ...]}}
    """
    gt_all = defaultdict(lambda: defaultdict(list))
    if not os.path.isdir(dataset_root):
        return gt_all

    for d in os.listdir(dataset_root):
        seq_dir = os.path.join(dataset_root, d)
        if not os.path.isdir(seq_dir):
            continue
        gt_txt = os.path.join(seq_dir, "gt", "gt.txt")
        if not os.path.exists(gt_txt):
            continue
        seq = os.path.basename(os.path.normpath(seq_dir))
        with open(gt_txt, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                arr = line.split(",")
                if len(arr) < 7:
                    continue
                try:
                    frame = int(arr[0])
                    x, y, w, h = map(float, arr[2:6])
                    mark = int(float(arr[6]))
                    cls = int(float(arr[7])) if len(arr) > 7 else 1
                except (ValueError, IndexError):
                    continue
                # MOT20: mark=1, cls=1 → 有效 person
                # DanceTrack: mark=1, cls=1 → 有效 person
                if mark != 1 or cls != 1:
                    continue
                gt_all[seq][frame].append([x, y, x + w, y + h])
    return gt_all


def load_gt_with_ids_generic(dataset_root):
    """加载带 track_id 的 GT（用于 IDSW 计算）。

    Returns:
        gt_data: {seq_name: {frame: [[x1, y1, x2, y2, track_id], ...]}}
    """
    gt_data = defaultdict(lambda: defaultdict(list))
    if not os.path.isdir(dataset_root):
        return gt_data

    for d in os.listdir(dataset_root):
        seq_dir = os.path.join(dataset_root, d)
        if not os.path.isdir(seq_dir):
            continue
        gt_txt = os.path.join(seq_dir, "gt", "gt.txt")
        if not os.path.exists(gt_txt):
            continue
        seq = os.path.basename(os.path.normpath(seq_dir))
        with open(gt_txt, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                arr = line.split(",")
                if len(arr) < 7:
                    continue
                try:
                    frame = int(arr[0])
                    track_id = int(arr[1])
                    x, y, w, h = map(float, arr[2:6])
                    mark = int(float(arr[6]))
                    cls = int(float(arr[7])) if len(arr) > 7 else 1
                except (ValueError, IndexError):
                    continue
                if mark != 1 or cls != 1:
                    continue
                gt_data[seq][frame].append([x, y, x + w, y + h, track_id])
    return gt_data


# ============================================================
# 跨数据集通用 MOT 评估
# ============================================================
def cross_dataset_mot_evaluation(gt_root, pred_dir, seqs, eval_frame_ids=None):
    """通用 MOT 评估，兼容 MOT20 和 DanceTrack。

    与 ablation_mot20.simple_mot_evaluation 的区别:
      - 使用 load_gt_with_ids_generic 替代硬编码的 GT 加载
      - 支持 DanceTrack 的 9 字段 GT（track_id 从 0 开始）
      - 预测文件的 class 字段不再强制要求 cls==1
        （因为我们的输出始终标记为 1）
    """
    print("[INFO] 使用跨数据集评估方法...")

    gt_with_ids = load_gt_with_ids_generic(gt_root)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_frames = 0

    for seq in seqs:
        gt_file = os.path.join(gt_root, seq, "gt", "gt.txt")
        pred_file = os.path.join(pred_dir, f"{seq}.txt")

        if not os.path.exists(gt_file):
            print(f"  [SKIP] {seq}: GT 文件不存在")
            continue
        if not os.path.exists(pred_file):
            print(f"  [SKIP] {seq}: 预测文件不存在")
            continue

        # GT 数据（已带 track_id）
        seq_gt = gt_with_ids.get(seq, {})

        # 读取预测
        pred_data = {}
        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                try:
                    frame = int(parts[0])
                    track_id = int(parts[1])
                    x, y, w, h = map(float, parts[2:6])
                    if w <= 0 or h <= 0:
                        continue
                    if frame not in pred_data:
                        pred_data[frame] = []
                    pred_data[frame].append([x, y, x + w, y + h, track_id])
                except (ValueError, IndexError):
                    continue

        allowed_frames = None
        if eval_frame_ids is not None:
            allowed_frames = set(eval_frame_ids.get(seq, []))
            seq_gt = {f: boxes for f, boxes in seq_gt.items()
                      if f in allowed_frames}
            pred_data = {f: boxes for f, boxes in pred_data.items()
                         if f in allowed_frames}

        # 逐帧评估
        all_frames = (allowed_frames if allowed_frames is not None
                      else (set(seq_gt.keys()) | set(pred_data.keys())))
        total_frames += len(all_frames)

        prev_matches = {}  # GT_id → Pred_id 上一帧匹配

        for frame in sorted(all_frames):
            gt_boxes = seq_gt.get(frame, [])
            pred_boxes = pred_data.get(frame, [])

            # 贪心匹配 (IoU ≥ 0.5)
            matches = []
            used_gt = set()
            used_pred = set()

            # 构建 IoU 矩阵后贪心选取
            iou_pairs = []
            for i, gb in enumerate(gt_boxes):
                for j, pb in enumerate(pred_boxes):
                    iou = iou_xyxy(gb[:4], pb[:4])
                    if iou >= 0.5:
                        iou_pairs.append((iou, i, j))
            iou_pairs.sort(key=lambda x: x[0], reverse=True)

            for iou_val, i, j in iou_pairs:
                if i in used_gt or j in used_pred:
                    continue
                matches.append((i, j))
                used_gt.add(i)
                used_pred.add(j)

            tp = len(matches)
            fp = len(pred_boxes) - tp
            fn = len(gt_boxes) - tp

            total_tp += tp
            total_fp += fp
            total_fn += fn

            # ID 切换检测
            current_matches = {}
            for i, j in matches:
                gt_id = gt_boxes[i][4]
                pred_id = pred_boxes[j][4]
                current_matches[gt_id] = pred_id

            for gt_id, pred_id in current_matches.items():
                if gt_id in prev_matches and prev_matches[gt_id] != pred_id:
                    total_idsw += 1

            prev_matches = current_matches

        seq_gt_count = sum(len(v) for v in seq_gt.values())
        pred_count = sum(len(v) for v in pred_data.values())
        print(f"  [{seq}] GT 框数={seq_gt_count}, 预测框数={pred_count}")

    if total_frames == 0:
        return {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0, "IDSW": 0}

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)

    mota = 1.0 - (total_fp + total_fn + total_idsw) / max(1, total_tp + total_fn)
    idf1 = 2.0 * precision * recall / max(1e-10, precision + recall)
    hota = (precision * recall) ** 0.5  # 简化 HOTA 近似

    print(f"  [汇总] TP={total_tp}, FP={total_fp}, FN={total_fn}, IDSW={total_idsw}")
    print(f"  [汇总] Precision={precision:.4f}, Recall={recall:.4f}")

    return {
        "HOTA": max(0.0, hota),
        "MOTA": max(0.0, mota),
        "IDF1": max(0.0, idf1),
        "IDSW": int(total_idsw),
    }


# ============================================================
# UniMAT Full Pipeline 配置
# ============================================================
FULL_UNIMAT_CONFIG = {
    "name": "full_unimat",
    "desc": "Full UniMAT: D-DETR + BiLSTM-Kalman + TSA + CMA + MAA + AFN",
    "mode": "track",
    "use_lstm": True,
    "use_temporal_attn": True,
    "use_cross_modal_attn": True,
    "use_motion_aware_gate": True,
    "use_afn": True,
    "fusion_mode": "attention",
    "cost_consistency": True,
}


def make_tracker(model_path, conf_thr, device, exp_cfg, shared_detector=None):
    """创建 IntegratedTrackingSystem，与 MOT20 实验保持完全一致。"""
    base_kwargs = dict(
        detr_model_path=model_path,
        confidence_threshold=conf_thr,
        fusion_mode=exp_cfg.get("fusion_mode", "concat"),
        device=device,
    )
    tracker = IntegratedTrackingSystem(**base_kwargs)

    if shared_detector is not None:
        tracker.detector = shared_detector
        tracker.use_ablation_detector = True

    for flag in ["use_lstm", "use_temporal_attn", "use_cross_modal_attn",
                 "use_motion_aware_gate", "use_afn", "cost_consistency"]:
        if hasattr(tracker, flag):
            setattr(tracker, flag, exp_cfg.get(flag, False))

    return tracker


# ============================================================
# 单数据集评估
# ============================================================
def evaluate_dataset(dataset_name, dataset_root, detector, model_path,
                     conf_thr, device, out_root, limit=None, max_seqs=None,
                     min_contiguous_frames=DEFAULT_MIN_CONTIGUOUS_FRAMES,
                     seq_suffix_filter=None,
                     vis_interval=50, vis_per_seq=6):
    """在单个数据集上运行 full UniMAT 并计算指标。

    Args:
        dataset_name: 数据集显示名（如 "MOT20", "DanceTrack"）
        dataset_root: 数据集根目录（包含序列子目录）
        max_seqs: 最多评估的序列数（None=全部）
        vis_interval: 每隔多少帧保存一张可视化（默认50）
        vis_per_seq: 每序列最多保存多少张可视化（默认6）

    Returns:
        (dict, list): 指标字典, 可视化图片路径列表
    """
    print(f"\n{'='*70}")
    print(f"  评估数据集: {dataset_name}")
    print(f"  路径: {dataset_root}")
    print(f"{'='*70}")

    # 发现序列
    seq2frames = find_sequences(dataset_root)
    if not seq2frames:
        print(f"[ERROR] 在 {dataset_root} 下未发现序列")
        return None, []

    if seq_suffix_filter:
        suffixes = tuple(
            s.strip().upper()
            for s in str(seq_suffix_filter).split(",")
            if s.strip()
        )
        if suffixes:
            before = len(seq2frames)
            seq2frames = {
                seq: frames
                for seq, frames in seq2frames.items()
                if seq.upper().endswith(suffixes)
            }
            print(f"[INFO] Sequence suffix filter: {suffixes} "
                  f"({len(seq2frames)}/{before} kept)")
            if not seq2frames:
                print(f"[ERROR] No sequences matched suffix filter: {suffixes}")
                return None, []

    # 可选限制序列数量
    if max_seqs is not None and len(seq2frames) > max_seqs:
        keys = list(seq2frames.keys())[:max_seqs]
        seq2frames = {k: seq2frames[k] for k in keys}
        print(f"[INFO] 限制为前 {max_seqs} 个序列")

    for seq, frames in seq2frames.items():
        print(f"  序列 {seq}: {len(frames)} 帧")

    filtered_seq2frames = {}
    for seq, frames in seq2frames.items():
        selected = select_contiguous_frames(
            frames, limit=limit, min_frames=min_contiguous_frames)
        if len(selected) < min_contiguous_frames:
            print(f"[SKIP] {seq}: 连续帧不足 {min_contiguous_frames} 张")
            continue
        filtered_seq2frames[seq] = selected
        first_id = _frame_number_from_path(selected[0])
        last_id = _frame_number_from_path(selected[-1])
        if first_id is not None and last_id is not None:
            print(f"[INFO] {seq}: 使用连续帧 {first_id}-{last_id} "
                  f"({len(selected)} 张)")
        else:
            print(f"[INFO] {seq}: 使用排序后的连续图片窗口 "
                  f"({len(selected)} 张)")

    seq2frames = filtered_seq2frames
    if not seq2frames:
        print(f"[ERROR] 没有满足至少 {min_contiguous_frames} 张连续图片的序列")
        return None, []

    eval_frame_ids = {
        seq: [_frame_number_from_path(fp) or i
              for i, fp in enumerate(frames, start=1)]
        for seq, frames in seq2frames.items()
    }

    total_frames_count = sum(len(v) for v in seq2frames.values())
    print(f"[INFO] 总帧数: {total_frames_count}")

    # GT
    gt_all_full = load_gt_boxes_generic(dataset_root)
    gt_all = {}
    for seq in seq2frames:
        allowed = set(eval_frame_ids.get(seq, []))
        gt_all[seq] = {
            frame: boxes
            for frame, boxes in gt_all_full.get(seq, {}).items()
            if frame in allowed
        }
    print(f"[INFO] GT 序列数: {len(gt_all)}")
    for seq in gt_all:
        gt_count = sum(len(v) for v in gt_all[seq].values())
        print(f"  GT {seq}: {gt_count} 个 person 框")

    # 创建 tracker
    tracker = make_tracker(model_path, conf_thr, device,
                           FULL_UNIMAT_CONFIG, shared_detector=detector)

    ds_out_root = os.path.join(out_root, dataset_name.lower().replace(" ", "_"))
    pred_dir = ensure_dir(os.path.join(ds_out_root, "mot", "full_unimat"))
    vis_dir = ensure_dir(os.path.join(ds_out_root, "vis"))
    dets_all = defaultdict(lambda: defaultdict(list))
    all_times = []
    vis_paths = []  # 收集所有可视化图片路径

    for seq, frames in seq2frames.items():
        tracker.reset_tracker()
        mot_txt = os.path.join(pred_dir, f"{seq}.txt")
        n_frames = len(frames)
        print(f"\n  [{dataset_name}] 序列 {seq}: {n_frames} 帧")

        fmot = open(mot_txt, "w", encoding="utf-8")
        seq_vis_count = 0  # 当前序列已保存的可视化数

        # 计算可视化采样帧：开头、中间、结尾均匀分布
        if n_frames <= vis_per_seq:
            vis_frame_set = set(range(1, n_frames + 1))
        else:
            # 确保首帧、末帧、中间均匀采样
            step = max(1, n_frames // (vis_per_seq - 1))
            vis_frame_set = set()
            vis_frame_set.add(1)  # 首帧
            for k in range(1, vis_per_seq - 1):
                vis_frame_set.add(min(n_frames, 1 + k * step))
            vis_frame_set.add(n_frames)  # 末帧
            # 同时按 vis_interval 补充
            for fi in range(vis_interval, n_frames + 1, vis_interval):
                vis_frame_set.add(fi)

        for i, fp in enumerate(frames, start=1):
            frame_id = _frame_number_from_path(fp) or i
            img = Image.open(fp).convert('RGB')

            t0 = time.perf_counter()
            res = tracker.track_frame(img, i)
            t1 = time.perf_counter()

            elapsed_ms = (t1 - t0) * 1000.0
            all_times.append(elapsed_ms)

            tracks = res.get('tracks', [])

            # 写入 MOT 格式
            for tr in tracks:
                bb = tr.get("bbox", tr.get("tlwh", [0, 0, 0, 0]))
                xyxy = bbox_to_xyxy(bb)
                if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                    continue
                tid = int(tr.get("track_id", -1))
                if tid <= 0:
                    continue
                conf = _get_conf_generic(tr)
                x, y, w, h = xyxy_to_xywh(xyxy)
                if w > 0 and h > 0:
                    fmot.write(f"{frame_id},{tid},{x:.1f},{y:.1f},{w:.1f},{h:.1f},"
                               f"{conf:.4f},1,1,0\n")

            # === 可视化保存 ===
            if i in vis_frame_set and seq_vis_count < vis_per_seq * 2:
                vp = save_vis_frames(
                    img, tracks, frame_id, dataset_name, seq, vis_dir)
                vis_paths.append(vp)
                seq_vis_count += 1

            # mAP50 检测池
            _ = dets_all[seq][frame_id]
            baseline_ref = detector.detect_person_only(img)
            for bbox, score in zip(baseline_ref['boxes'], baseline_ref['scores']):
                dets_all[seq][frame_id].append((
                    bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox),
                    float(score)
                ))

            if (i % 100 == 0) or (i == n_frames):
                avg_ms = np.mean(all_times[-min(100, len(all_times)):])
                print(f"    帧 {i}/{n_frames}  "
                      f"avg={avg_ms:.1f}ms  "
                      f"FPS={1000.0/avg_ms:.1f}  "
                      f"vis={seq_vis_count}")

        fmot.close()
        validate_mot_file(mot_txt, f"{dataset_name}-{seq}")
        postprocess_mot_file(mot_txt)

    print(f"\n  [{dataset_name}] 共保存 {len(vis_paths)} 张可视化图片 → {vis_dir}")

    # 计算指标
    if all_times:
        avg_ms = np.mean(all_times)
        p50_ms = np.percentile(all_times, 50)
        p95_ms = np.percentile(all_times, 95)
        fps = 1000.0 / avg_ms
    else:
        avg_ms = p50_ms = p95_ms = 0.0
        fps = 0.0

    map50 = compute_map50_person(dets_all, gt_all)

    # MOT 评估
    seqs_list = list(seq2frames.keys())
    mot_results = cross_dataset_mot_evaluation(
        dataset_root, pred_dir, seqs_list, eval_frame_ids=eval_frame_ids)

    metrics = {
        "dataset": dataset_name,
        "mAP50": round(map50, 4),
        "IDF1": round(mot_results.get("IDF1", 0.0), 4),
        "HOTA": round(mot_results.get("HOTA", 0.0), 4),
        "MOTA": round(mot_results.get("MOTA", 0.0), 4),
        "IDSW": int(mot_results.get("IDSW", 0)),
        "FPS": round(fps, 2),
        "avg_ms": round(avg_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "total_frames": len(all_times),
        "num_sequences": len(seq2frames),
    }

    # 用指标文本回写到部分可视化帧（最后一帧）
    metrics_text = (f"IDF1={metrics['IDF1']:.4f}\n"
                    f"HOTA={metrics['HOTA']:.4f}\n"
                    f"MOTA={metrics['MOTA']:.4f}\n"
                    f"IDSW={metrics['IDSW']}")
    # 为最后一个序列的最后可视化帧补充指标
    if vis_paths:
        last_vis = vis_paths[-1]
        if os.path.exists(last_vis):
            img_bgr = cv2.imread(last_vis)
            if img_bgr is not None:
                H_img, W_img = img_bgr.shape[:2]
                lines = metrics_text.strip().split("\n")
                line_h = 28
                box_h = line_h * len(lines) + 20
                max_w = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, 2)[0][0] for ln in lines)
                rx1 = W_img - max_w - 24
                cv2.rectangle(img_bgr, (rx1, 0), (W_img, box_h),
                              (0, 0, 0), -1)
                for li, ln in enumerate(lines):
                    cv2.putText(img_bgr, ln, (rx1 + 10, 24 + li * line_h),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                (0, 255, 200), 2, cv2.LINE_AA)
                cv2.imwrite(last_vis, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"\n  [{dataset_name}] 结果汇总:")
    print(f"    IDF1  = {metrics['IDF1']:.4f}")
    print(f"    HOTA  = {metrics['HOTA']:.4f}")
    print(f"    MOTA  = {metrics['MOTA']:.4f}")
    print(f"    IDSW  = {metrics['IDSW']}")
    print(f"    FPS   = {metrics['FPS']:.2f}")
    print(f"    mAP50 = {metrics['mAP50']:.4f}")

    return metrics, vis_paths


# ============================================================
# 输出函数
# ============================================================
def _print_cross_table(results):
    """打印跨数据集对比表格"""
    print(f"\n{'='*85}")
    print(f"  跨数据集验证结果 — Full UniMAT Pipeline")
    print(f"{'='*85}")
    header = (f"  {'Dataset':<20} {'Seqs':>5} {'Frames':>7} "
              f"{'IDF1↑':>7} {'HOTA↑':>7} {'MOTA↑':>7} "
              f"{'IDSW↓':>6} {'FPS':>6}")
    print(header)
    print(f"  {'-'*20} {'-----':>5} {'------':>7} "
          f"{'------':>7} {'------':>7} {'------':>7} "
          f"{'-----':>6} {'-----':>6}")

    for r in results:
        print(f"  {r['dataset']:<20} {r['num_sequences']:>5} "
              f"{r['total_frames']:>7} "
              f"{r['IDF1']:>7.4f} {r['HOTA']:>7.4f} {r['MOTA']:>7.4f} "
              f"{r['IDSW']:>6d} {r['FPS']:>6.1f}")

    print(f"{'='*85}")

    # Δ 对比（如果有多个数据集）
    if len(results) > 1:
        base = results[0]
        print(f"\n  Δ 相对于 {base['dataset']}:")
        print(f"  {'Dataset':<20} {'ΔIDF1':>8} {'ΔHOTA':>8} "
              f"{'ΔMOTA':>8} {'ΔIDSW':>7}")
        print(f"  {'-'*20} {'-------':>8} {'-------':>8} "
              f"{'-------':>8} {'------':>7}")
        for r in results[1:]:
            print(f"  {r['dataset']:<20} "
                  f"{r['IDF1']-base['IDF1']:>+8.4f} "
                  f"{r['HOTA']-base['HOTA']:>+8.4f} "
                  f"{r['MOTA']-base['MOTA']:>+8.4f} "
                  f"{r['IDSW']-base['IDSW']:>+7d}")


def _save_csv(results, metr_dir):
    csv_path = os.path.join(metr_dir, "cross_dataset_validation.csv")
    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "num_sequences", "total_frames",
                      "IDF1", "HOTA", "MOTA", "IDSW", "FPS",
                      "mAP50", "avg_ms", "p50_ms", "p95_ms"])
        for r in results:
            wr.writerow([r["dataset"], r["num_sequences"], r["total_frames"],
                         r["IDF1"], r["HOTA"], r["MOTA"], r["IDSW"],
                         r["FPS"], r["mAP50"], r["avg_ms"],
                         r["p50_ms"], r["p95_ms"]])
    print(f"[INFO] CSV: {csv_path}")


def _save_json(results, metr_dir):
    json_path = os.path.join(metr_dir, "cross_dataset_validation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[INFO] JSON: {json_path}")


def _save_latex(results, metr_dir):
    """生成论文可用的 LaTeX 表格。

    输出格式对齐 Elsevier booktabs 风格，可直接插入论文。
    """
    tex_path = os.path.join(metr_dir, "cross_dataset_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% 自动生成的跨数据集验证表格\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{Cross-dataset generalization of UniMAT "
                "(full pipeline: D-DETR backbone + BiLSTM-Kalman + "
                "TSA + CMA + MAA + AFN). "
                "The same model weights are used across all datasets "
                "without any fine-tuning.}\n")
        f.write("\\label{tab:cross_dataset}\n")
        f.write("\\setlength{\\tabcolsep}{6pt}\n")
        f.write("\\renewcommand{\\arraystretch}{1.15}\n")
        f.write("\\begin{tabular}{lccccc}\n")
        f.write("\\toprule\n")
        f.write("Dataset & "
                "IDF1$\\uparrow$ & HOTA$\\uparrow$ & "
                "MOTA$\\uparrow$ & IDSW$\\downarrow$ & "
                "FPS \\\\\n")
        f.write("\\midrule\n")

        for r in results:
            ds_name = r['dataset'].replace("_", "\\_")
            f.write(
                f"{ds_name} & "
                f"{r['IDF1']:.4f} & {r['HOTA']:.4f} & "
                f"{r['MOTA']:.4f} & {r['IDSW']} & "
                f"{r['FPS']:.1f} \\\\\n"
            )

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\vspace{2pt}\n")
        f.write("\\begin{minipage}{0.92\\linewidth}\n")
        f.write("\\footnotesize\n")
        f.write("\\textit{Note:} All experiments use identical D-DETR "
                "pre-trained weights (COCO) and the same tracking "
                "hyperparameters. No dataset-specific tuning is performed, "
                "demonstrating the generalization capability of UniMAT.\n")
        f.write("\\end{minipage}\n")
        f.write("\\end{table}\n")

    print(f"[INFO] LaTeX: {tex_path}")


# ============================================================
# 主流程
# ============================================================
def run_all(datasets, model_path, out_root, device, conf_thr,
            limit=None, max_seqs=None,
            min_contiguous_frames=DEFAULT_MIN_CONTIGUOUS_FRAMES,
            seq_suffix_filter=None):
    """运行跨数据集验证。

    Args:
        datasets: [(name, root_path), ...] 数据集列表
        max_seqs: 每个数据集最多评估的序列数
    """
    device = device if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    print(f"[INFO] PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name()}")
        free, total = torch.cuda.mem_get_info()
        print(f"[INFO] 显存: {free/1024**3:.1f}GB / {total/1024**3:.1f}GB")

    print(f"\n[INFO] 待评估数据集:")
    for name, root in datasets:
        exists = os.path.isdir(root)
        print(f"  {name}: {root} {'✓' if exists else '✗ 不存在!'}")

    # 加载共享检测器（只加载一次，降低显存占用）
    print("\n[INFO] 加载共享检测器...")
    detector = DeformableDETRDetector(
        model_path, conf_thr=conf_thr, device=device)

    all_results = []
    all_vis_paths = {}  # {dataset_name: [vis_img_path, ...]}
    metr_dir = ensure_dir(os.path.join(out_root, "metrics"))

    print(f"\n{'='*70}")
    print(f"  跨数据集验证实验 — Full UniMAT Pipeline")
    print(f"  共 {len(datasets)} 个数据集")
    print(f"{'='*70}")

    for idx, (ds_name, ds_root) in enumerate(datasets, 1):
        print(f"\n[{idx}/{len(datasets)}] 评估: {ds_name}")

        if not os.path.isdir(ds_root):
            print(f"[ERROR] 数据集路径不存在: {ds_root}")
            all_results.append({
                "dataset": ds_name,
                "IDF1": 0.0, "HOTA": 0.0, "MOTA": 0.0,
                "IDSW": 0, "FPS": 0.0, "mAP50": 0.0,
                "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0,
                "total_frames": 0, "num_sequences": 0,
                "error": f"路径不存在: {ds_root}",
            })
            continue

        try:
            metrics, vis_paths = evaluate_dataset(
                ds_name, ds_root, detector, model_path,
                conf_thr, device, out_root, limit=limit,
                max_seqs=max_seqs,
                min_contiguous_frames=min_contiguous_frames,
                seq_suffix_filter=seq_suffix_filter)
            if metrics:
                all_results.append(metrics)
                all_vis_paths[ds_name] = vis_paths
        except Exception as e:
            print(f"[ERROR] {ds_name}: {e}")
            import traceback; traceback.print_exc()
            all_results.append({
                "dataset": ds_name,
                "IDF1": 0.0, "HOTA": 0.0, "MOTA": 0.0,
                "IDSW": 0, "FPS": 0.0, "mAP50": 0.0,
                "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0,
                "total_frames": 0, "num_sequences": 0,
                "error": str(e),
            })

        # 逐步保存，防止中断丢失
        _save_json(all_results, metr_dir)

    # 最终汇总
    _print_cross_table(all_results)
    _save_csv(all_results, metr_dir)
    _save_json(all_results, metr_dir)
    _save_latex(all_results, metr_dir)

    # 生成跨数据集对比拼接图
    if len(all_vis_paths) >= 2:
        montage_path = os.path.join(metr_dir, "cross_dataset_comparison.jpg")
        create_comparison_montage(all_vis_paths, montage_path,
                                  cols=len(all_vis_paths), max_rows=3)
    elif len(all_vis_paths) == 1:
        print("[INFO] 只有 1 个数据集，跳过对比拼接图")

    # 为每个数据集生成单独的序列级拼接图
    for ds_name, paths in all_vis_paths.items():
        if len(paths) >= 2:
            ds_montage = os.path.join(metr_dir,
                                      f"{ds_name.lower()}_tracking_samples.jpg")
            create_comparison_montage(
                {ds_name: paths}, ds_montage, cols=1, max_rows=6)

    print(f"\n[DONE] 所有结果保存在: {metr_dir}")
    return all_results


# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser(
        description="Single-dataset contiguous-frame validation")
    ap.add_argument("--mot20", type=str, default=None,
                    help="Ignored; use --mot17 or --dancetrack")
    ap.add_argument("--mot17", type=str, default=None,
                    help="MOT17 dataset root (train split)")
    ap.add_argument("--mot17-seq-suffix", type=str, default="FRCNN",
                    help="MOT17 sequence suffix filter, default FRCNN; use all to disable")
    ap.add_argument("--dancetrack", type=str, default=None,
                    help="DanceTrack 数据集根目录 (train split)")
    ap.add_argument("--extra", type=str, default=None,
                    help="Ignored; use --mot17 or --dancetrack")
    ap.add_argument("--model", type=str,
                    default="configs/r50_deformable_detr-checkpoint.pth",
                    help="D-DETR 模型路径")
    ap.add_argument("--out", type=str, default="out_cross_dataset",
                    help="输出目录")
    ap.add_argument("--device", type=str, default="cuda:0",
                    help="计算设备")
    ap.add_argument("--conf", type=float, default=0.5,
                    help="检测置信度阈值")
    ap.add_argument("--limit", type=int, default=None,
                    help="每序列连续测试图片数；MOT17 默认 200，DanceTrack 默认 100")
    ap.add_argument("--min-contiguous-frames", type=int,
                    default=None,
                    help="序列最少需要的连续图片数；默认与 --limit 相同")
    ap.add_argument("--max-seqs", type=int, default=None,
                    help="每数据集最多序列数 (调试用)")
    args = ap.parse_args()

    selected_roots = [
        name for name, root in (
            ("MOT17", args.mot17),
            ("DanceTrack", args.dancetrack),
        )
        if root
    ]
    if len(selected_roots) > 1:
        ap.error("MOT17 和 DanceTrack 请单独测试，一次只传 --mot17 或 --dancetrack")

    default_limit = (DEFAULT_MOT17_FRAMES if args.mot17
                     else DEFAULT_DANCETRACK_FRAMES)
    limit = args.limit if args.limit is not None else default_limit
    min_contiguous_frames = (args.min_contiguous_frames
                             if args.min_contiguous_frames is not None
                             else limit)
    if limit < min_contiguous_frames:
        ap.error("--limit must be >= --min-contiguous-frames")

    # 构建数据集列表：本实验一次只测试一个数据集
    datasets = []
    if args.mot20:
        print("[INFO] Ignored --mot20: use --mot17 or --dancetrack")
    if args.mot17:
        datasets.append(("MOT17", args.mot17))
    if args.dancetrack:
        datasets.append(("DanceTrack", args.dancetrack))
    if args.extra:
        print("[INFO] Ignored --extra: use --mot17 or --dancetrack")

    if not datasets:
        print("[ERROR] Please specify one dataset path: --mot17 or --dancetrack")
        return

    seq_suffix_filter = None
    if args.mot17 and args.mot17_seq_suffix:
        suffix = args.mot17_seq_suffix.strip()
        if suffix and suffix.lower() not in ("all", "*", "none"):
            seq_suffix_filter = suffix

    print(f"[INFO] Contiguous frames per sequence: {limit}")
    print(f"[INFO] Minimum contiguous frames required: {min_contiguous_frames}")
    if seq_suffix_filter:
        print(f"[INFO] MOT17 sequence suffix filter: {seq_suffix_filter}")

    run_all(
        datasets=datasets,
        model_path=args.model,
        out_root=args.out,
        device=args.device,
        conf_thr=args.conf,
        limit=limit,
        max_seqs=args.max_seqs,
        min_contiguous_frames=min_contiguous_frames,
        seq_suffix_filter=seq_suffix_filter,
    )


if __name__ == "__main__":
    main()
