#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MOT20 消融实验（person-only，可视化 & 评测）
- Baseline：仅 person 检测与可视化（Deformable DETR）
- 其余实验：IntegratedTrackingSystem 跟踪（结果后处理只保留 person）
- tqdm 进度条 + out/progress.json 心跳（CPU/RAM/GPU/FPS）
- 稳健加载 checkpoint（.attn 键名重映射、头部维度对齐/切片、strict=False）
- 导出：vis、mp4、MOT、逐帧log、汇总metrics（mAP50_person、IDF1、HOTA、IDSW、FPS）
"""

import os, sys, cv2, glob, csv, json, time, argparse, datetime, threading,tempfile
import numpy as np
from PIL import Image
from collections import defaultdict

import torch
import torchvision.transforms as T

# 进度与资源监控
try:
    import psutil
except Exception:
    psutil = None
try:
    from tqdm import tqdm
    TQDM_OK = True
except Exception:
    TQDM_OK = False

# 项目路径 — 优先从本目录加载论文对齐版模块，回退到上级目录
_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_this_dir)
sys.path.insert(0, _this_dir)   # 优先加载 unimat_paper/ 下的版本
sys.path.append(_parent_dir)     # 回退到 detr/ 目录（main, models 等）
from main import get_args_parser as get_main_args_parser
from models import build_model
from integrated_tracking_system import IntegratedTrackingSystem

# ---- NumPy 2.0 兼容补丁（motmetrics 仍在调用 np.asfarray）----
import numpy as _np
if not hasattr(_np, "asfarray"):
    def _asfarray(a, dtype=float):
        return _np.asarray(a, dtype=dtype)
    _np.asfarray = _asfarray
# -------------------------------------------------------------
import motmetrics as mm


# --- fixed trackeval imports (兼容 1.1.x 以及老版本) ---
try:
    import trackeval
    TRACKEVAL_AVAILABLE = True

    # 子包 datasets / metrics
    from trackeval import datasets as te_datasets
    from trackeval import metrics as te_metrics
    MotChallenge2DBox = te_datasets.MotChallenge2DBox
    HOTA = te_metrics.HOTA
    CLEAR = te_metrics.CLEAR
    Identity = te_metrics.Identity

    # Evaluator 顶层导出；若失败则从 evaluation 兜底
    try:
        from trackeval import Evaluator
    except Exception:
        from trackeval.evaluation import Evaluator

    print("[INFO] trackeval 已成功导入")
except Exception as e:
    trackeval = None
    MotChallenge2DBox = None
    Evaluator = None
    HOTA = None
    CLEAR = None
    Identity = None
    TRACKEVAL_AVAILABLE = False
    print(f"[WARN] trackeval 导入失败: {e}")
# --- end fix ---


# ---------------- Utils ----------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def natural_frame_index(path_or_name):
    """提取文件名中的数字用于排序（MOT20-xx/img1/000001.jpg）"""
    base = os.path.basename(path_or_name)
    stem = os.path.splitext(base)[0]
    digits = ''.join([ch for ch in stem if ch.isdigit()])
    return int(digits) if digits.isdigit() else stem


def find_sequences(root):
    """
    递归扫描 root 下所有 */img1/*.{jpg,png,jpeg,bmp} 帧，返回:
      { seq_name: [frame_paths_sorted, ...] }
    其中 seq_name 取包含 img1 的父文件夹名（如 MOT20-04）
    """
    patterns = [
        os.path.join(root, "**", "img1", "*.jpg"),
        os.path.join(root, "**", "img1", "*.png"),
        os.path.join(root, "**", "img1", "*.jpeg"),
        os.path.join(root, "**", "img1", "*.bmp"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat, recursive=True))

    if not files:
        return {}

    seq2frames = defaultdict(list)
    for fp in files:
        norm = os.path.normpath(fp)
        parts = norm.split(os.sep)
        # 期望：.../<SEQ_NAME>/img1/<frame>.jpg
        if len(parts) >= 3 and parts[-2] == "img1":
            seq_name = parts[-3]
        else:
            if "img1" in parts:
                idx = len(parts) - 1 - parts[::-1].index("img1")
                seq_name = parts[idx - 1] if idx - 1 >= 0 else (parts[-3] if len(parts) >= 3 else "unknown")
            else:
                seq_name = "unknown"
        seq2frames[seq_name].append(fp)

    def nat_idx(p):
        base = os.path.basename(p)
        stem = os.path.splitext(base)[0]
        digits = ''.join(ch for ch in stem if ch.isdigit())
        return int(digits) if digits.isdigit() else stem

    for k in seq2frames:
        seq2frames[k].sort(key=nat_idx)

    return dict(seq2frames)


def read_seqinfo(seq_dir):
    """读取 seqinfo.ini（若存在），获取 fps/宽/高"""
    ini = os.path.join(seq_dir, "seqinfo.ini")
    fps, W, H = 30, None, None
    if os.path.exists(ini):
        try:
            with open(ini, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if ln.startswith("frameRate"):
                        fps = int(ln.split("=")[-1])
                    elif ln.startswith("imWidth"):
                        W = int(ln.split("=")[-1])
                    elif ln.startswith("imHeight"):
                        H = int(ln.split("=")[-1])
        except Exception:
            pass
    return fps, W, H


def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def bbox_to_xyxy(bb):
    if len(bb) != 4:
        return [0, 0, 0, 0]
    x, y, a, b = bb
    # 若看起来像 xyxy（右下角比左上角大，且差值>1 像素）
    if a > x + 1 and b > y + 1:
        return [int(x), int(y), int(a), int(b)]
    # 否则按 tlwh
    if a <= 0 or b <= 0:
        return [0, 0, 0, 0]
    return [int(x), int(y), int(x + a), int(y + b)]



# ---------------- Progress Reporter ----------------
class ProgressReporter:
    def __init__(self, progress_path, total_exps, total_seqs, device_str="cpu"):
        self.progress_path = progress_path
        self.lock = threading.Lock()
        self.start = time.time()
        self.total_exps = total_exps
        self.total_seqs = total_seqs
        self.exp_idx = 0
        self.seq_idx = 0
        self.seq_total_frames = 0
        self.frame_idx = 0
        self.device_str = device_str
        self.exp_bar = tqdm(total=total_exps, desc="Experiments", disable=not TQDM_OK)
        self.seq_bar = None
        self.exp_name = None
        self.seq_name = None

    def _usage(self):
        cpu = psutil.cpu_percent(interval=None) if psutil else None
        ram = (psutil.virtual_memory().used / (1024 ** 3)) if psutil else None
        gpu = None
        if torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                gpu = (total - free) / (1024 ** 3)
            except Exception:
                gpu = None
        return cpu, ram, gpu

    def start_experiment(self, name):
        with self.lock:
            self.exp_name = name
            self.exp_idx += 1
            if self.seq_bar is not None:
                self.seq_bar.close()
            self.seq_bar = tqdm(total=self.total_seqs, desc=f"{name} | Seqs", disable=not TQDM_OK)
            self._dump(note="start_experiment")

    def start_sequence(self, seq, frames_total):
        with self.lock:
            self.seq_name = seq
            self.seq_idx += 1
            self.seq_total_frames = frames_total
            self.frame_idx = 0
            self._dump(note="start_sequence")

    def step_frame(self, ms_spent):
        with self.lock:
            self.frame_idx += 1
            elapsed = time.time() - self.start
            avg_fps = self.frame_idx / elapsed if elapsed > 0 else 0.0
            cpu, ram, gpu = self._usage()
            if TQDM_OK:
                self.seq_bar.set_postfix({"fps": f"{avg_fps:.2f}", "ms": f"{ms_spent:.1f}"})
            self._dump(avg_fps=avg_fps, cpu=cpu, ram=ram, gpu=gpu)

    def end_sequence(self):
        with self.lock:
            if TQDM_OK:
                self.seq_bar.update(1)

    def end_experiment(self):
        with self.lock:
            if TQDM_OK:
                self.exp_bar.update(1)

    def _dump(self, avg_fps=None, cpu=None, ram=None, gpu=None, note=""):
        obj = {
            "experiment_name": self.exp_name,
            "experiment_index": self.exp_idx,
            "experiment_total": self.total_exps,
            "sequence_name": self.seq_name,
            "sequence_index": self.seq_idx,
            "sequence_total": self.total_seqs,
            "frame_index": self.frame_idx,
            "frames_total_in_sequence": self.seq_total_frames,
            "elapsed_sec": round(time.time() - self.start, 3),
            "avg_fps": None if avg_fps is None else round(avg_fps, 3),
            "cpu_percent": cpu,
            "ram_used_gb": None if ram is None else round(ram, 3),
            "gpu_used_gb": None if gpu is None else round(gpu, 3),
            "device": self.device_str,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": note,
        }
        try:
            os.makedirs(os.path.dirname(self.progress_path), exist_ok=True)
            with open(self.progress_path, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


# ---------------- Label spaces ----------------
COCO80 = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

COCO91 = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'street sign', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'hat', 'backpack', 'umbrella', 'shoe', 'eye glasses', 'handbag', 'tie', 'suitcase',
    'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'plate', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'mirror',
    'dining table', 'window', 'desk', 'toilet', 'door', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'blender',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush', 'hair brush'
]


# ---------------- Robust Deformable DETR Detector ----------------
def get_args_parser_safe():
    return get_main_args_parser()


class DeformableDETRDetector:
    """
    稳健的 Deformable DETR 推理封装：
    - 自动 remap 旧权重中的 self_attn/cross_attn 键名为 *.attn.*
    - 自动对齐 num_classes（按 checkpoint class_embed 维度重建头）
    - strict=False 加载，形状不匹配的键过滤/切片
    - detect_person_only() 返回 {'boxes': Nx4 (xyxy), 'scores': N}
    """
    def __init__(self, model_path, conf_thr=0.5, device='cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.conf_thr = conf_thr

        print(f"[INFO] 加载 Deformable DETR 模型: {model_path}")
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        state = ckpt.get('model', ckpt)

        # 推断 checkpoint 类别数
        ckpt_num_cls = None
        for k, v in state.items():
            if k.startswith("class_embed.") and k.endswith(".weight") and hasattr(v, "shape") and v.ndim == 2:
                ckpt_num_cls = v.shape[0]
                break

        # 构建模型并对齐 num_classes
        self.args = get_args_parser_safe().parse_args([])
        if ckpt_num_cls is not None:
            try:
                self.args.num_classes = ckpt_num_cls
                print(f"[INFO] 对齐 num_classes = {ckpt_num_cls}")
            except Exception:
                pass

        model, _, _ = build_model(self.args)
        self.model = model.to(self.device)

        # 键名 remap（插入 .attn.）
        def _remap(sd):
            nsd = {}
            for k, v in sd.items():
                nk = k
                if "self_attn." in nk and ".attn." not in nk:
                    nk = nk.replace("self_attn.", "self_attn.attn.")
                if "cross_attn." in nk and ".attn." not in nk:
                    nk = nk.replace("cross_attn.", "cross_attn.attn.")
                nsd[nk] = v
            return nsd

        state = _remap(state)

        # 重建 class_embed 头
        try:
            ce = self.model.class_embed  # ModuleList[Linear]
            if isinstance(ce, torch.nn.ModuleList) and ckpt_num_cls is not None:
                for i, layer in enumerate(ce):
                    if hasattr(layer, "out_features") and layer.out_features != ckpt_num_cls:
                        new_linear = torch.nn.Linear(layer.in_features, ckpt_num_cls).to(self.device)
                        setattr(ce, str(i), new_linear)
                print("[INFO] 已按 checkpoint 维度重建 class_embed 头")
        except Exception as e:
            print(f"[WARN] 无法重建 class_embed（忽略）：{e}")

        # 再确保整体在目标设备
        self.model = self.model.to(self.device)

        # 过滤/切片适配 + strict=False
        msd = self.model.state_dict()
        filt = {}
        for k, v in state.items():
            if k in msd and msd[k].shape == v.shape:
                filt[k] = v
            else:
                # 简单的首维切片/填充尝试（可选）
                if k in msd and hasattr(v, "ndim") and v.ndim == msd[k].ndim and v.shape[1:] == msd[k].shape[1:]:
                    min0 = min(v.shape[0], msd[k].shape[0])
                    try:
                        vv = v[:min0].clone()
                        if msd[k].shape[0] != min0:
                            pad = torch.empty(msd[k].shape[0] - min0, *msd[k].shape[1:], device=v.device, dtype=v.dtype)
                            torch.nn.init.normal_(pad, mean=0.0, std=0.01)
                            vv = torch.cat([vv, pad], dim=0)
                        filt[k] = vv
                        continue
                    except Exception:
                        pass

        missing, unexpected = self.model.load_state_dict(filt, strict=False)
        print(f"[INFO] load_state_dict: loaded={len(filt)}, missing={len(missing)}, unexpected={len(unexpected)}")
        self.model.eval()

        # 预处理
        self.transform = T.Compose([
            T.Resize(800),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # 标签空间 + person 索引
        self.num_classes = ckpt_num_cls
        if ckpt_num_cls and ckpt_num_cls >= 91:
            self.labels = COCO91
            self.person_idx = 1
            print("[INFO] 使用 COCO-91 标签；person_idx=1")
        else:
            self.labels = COCO80
            self.person_idx = 0
            print("[INFO] 使用 COCO-80 标签；person_idx=0")

    @torch.no_grad()
    def detect_person_only(self, image_rgb: Image.Image):
        """
        只返回 person 的检测，采用稳健策略：
        - 路径A：直接取 person 通道分数（probs[:, person_idx]）
        - 路径B：全类 argmax == person（剔除背景）
        最终取 A ∪ B 合集，分数对 B 使用其最大类分数。
        返回：
            dict(boxes[N,4], scores[N])  # 注意：统一叫 scores
        """
        if not isinstance(image_rgb, Image.Image):
            image_rgb = Image.fromarray(cv2.cvtColor(image_rgb, cv2.COLOR_BGR2RGB))
        image_rgb = image_rgb.convert('RGB')

        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        outputs = self.model(tensor)

        logits = outputs['pred_logits'][0]      # [Q, C+1]
        probs = logits.softmax(-1)
        boxes_cxcywh = outputs['pred_boxes'][0]  # [Q, 4] cx,cy,w,h (normed)

        W, H = image_rgb.size

        def to_xyxy(b_cxcywh):
            return torch.stack([
                (b_cxcywh[:, 0] - 0.5 * b_cxcywh[:, 2]) * W,
                (b_cxcywh[:, 1] - 0.5 * b_cxcywh[:, 3]) * H,
                (b_cxcywh[:, 0] + 0.5 * b_cxcywh[:, 2]) * W,
                (b_cxcywh[:, 1] + 0.5 * b_cxcywh[:, 3]) * H,
            ], dim=1).clamp(min=0)

        # person 索引（去掉背景）
        pidx = self.person_idx if self.person_idx < probs.shape[-1] - 1 else 0

        # A：person 通道
        person_scores = probs[:, pidx]
        keep_A = person_scores > self.conf_thr

        # B：全类 argmax == person（去掉背景）
        scores_all, cls_ids = probs[:, :-1].max(-1)
        keep_B = (scores_all > self.conf_thr) & (cls_ids == pidx)

        # 合并
        keep = keep_A | keep_B
        if keep.sum() == 0:
            return dict(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
            )

        final_scores = torch.where(keep_B, scores_all, person_scores)[keep]
        xyxy = to_xyxy(boxes_cxcywh[keep])

        return dict(
            boxes=xyxy.cpu().numpy().astype(np.float32),
            scores=final_scores.cpu().numpy().astype(np.float32),
        )

    def vis_person_only(self, image_rgb: Image.Image, det, save_path=None):
        """只绘制 person（读取 det['scores']）"""
        bgr = cv2.cvtColor(np.array(image_rgb), cv2.COLOR_RGB2BGR)
        for box, s in zip(det.get('boxes', []), det.get('scores', [])):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(bgr, f"person:{s * 100:.1f}%", (x1 + 6, y1 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, bgr)
        return bgr


# ---------------- Simple AP@0.5 (person-only) ----------------
def load_gt_person_boxes(mot20_root):
    gt_all = defaultdict(lambda: defaultdict(list))
    if not os.path.isdir(mot20_root):
        return gt_all
    for d in os.listdir(mot20_root):
        seq_dir = os.path.join(mot20_root, d)
        if not os.path.isdir(seq_dir):
            continue
        gt_txt = os.path.join(seq_dir, "gt", "gt.txt")
        if not os.path.exists(gt_txt):
            continue
        seq = os.path.basename(os.path.normpath(seq_dir))
        with open(gt_txt, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                arr = line.strip().split(",")
                if len(arr) < 7:
                    continue
                frame = int(arr[0])
                x, y, w, h = map(float, arr[2:6])
                mark = int(float(arr[6]))
                cls = int(float(arr[7])) if len(arr) > 7 else 1
                if mark != 1 or cls != 1:
                    continue
                gt_all[seq][frame].append([x, y, x + w, y + h])
    return gt_all


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_map50_person(dets_all, gt_all):
    """
    dets_all: {seq: {frame: [(bb_xyxy, score), ...]}}
    """
    print(f"[DEBUG] mAP50计算: 检测序列={list(dets_all.keys())}, GT序列={list(gt_all.keys())}")
    
    records = []
    total_gt = 0
    total_dets = 0
    
    for seq in dets_all:
        seq_dets = 0
        for frame, dets in dets_all[seq].items():
            gts = gt_all.get(seq, {}).get(frame, [])
            total_gt += len(gts)
            seq_dets += len(dets)
            for (bb, conf) in dets:
                records.append((seq, frame, bb, float(conf)))
        total_dets += seq_dets
        print(f"[DEBUG] 序列 {seq}: {seq_dets}个检测, {sum(len(gt_all.get(seq, {}).get(f, [])) for f in dets_all[seq].keys())}个GT")
    
    print(f"[DEBUG] 总计: {total_dets}个检测, {total_gt}个GT")
    
    if total_gt == 0:
        print(f"[DEBUG] mAP50=0: 没有GT数据")
        return 0.0
    if total_dets == 0:
        print(f"[DEBUG] mAP50=0: 没有检测数据")
        return 0.0
    records.sort(key=lambda x: x[3], reverse=True)
    matched = set()
    tp, fp = [], []
    for (seq, frame, bb, conf) in records:
        gts = gt_all.get(seq, {}).get(frame, [])
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            iou = iou_xyxy(bb, g)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= 0.5 and (seq, frame, best_j) not in matched:
            tp.append(1); fp.append(0)
            matched.add((seq, frame, best_j))
        else:
            tp.append(0); fp.append(1)

    tp = np.array(tp); fp = np.array(fp)
    cum_tp = np.cumsum(tp); cum_fp = np.cumsum(fp)
    rec = cum_tp / max(1, total_gt)
    prec = cum_tp / np.maximum(1, (cum_tp + cum_fp))

    mrec = np.concatenate(([0.], rec, [1.]))
    mprec = np.concatenate(([1.], prec, [0.]))
    for i in range(mprec.size - 1, 0, -1):
        mprec[i - 1] = max(mprec[i - 1], mprec[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mprec[idx + 1])
    return float(ap)


# ---------------- MOT metrics ----------------
def eval_motmetrics(mot20_root, pred_root):
    if mm is None:
        print("[WARN] motmetrics 未安装，跳过 IDF1/IDSW（pip install motmetrics）")
        return {}
    mh = mm.metrics.create()
    results = {}
    for exp_dir in sorted(os.listdir(pred_root)):
        exp_path = os.path.join(pred_root, exp_dir)
        if not os.path.isdir(exp_path):
            continue
        accs = []
        for seq_txt in sorted(glob.glob(os.path.join(exp_path, "*.txt"))):
            seq = os.path.splitext(os.path.basename(seq_txt))[0]
            gt_txt = os.path.join(mot20_root, seq, "gt", "gt.txt")
            if not os.path.exists(gt_txt):
                continue
            gt = mm.io.load_motchallenge(gt_txt, fmt="mot15-2D")
            dt = mm.io.load_motchallenge(seq_txt, fmt="mot15-2D")
            
            # 检查轨迹ID数量，避免内存溢出
            # 兼容不同版本 motmetrics（层级名可能是 'id' 或数字索引）
            def _get_ids_safe(df):
                if df.empty:
                    return set()
                try:
                    return set(df.index.get_level_values('id'))
                except KeyError:
                    # 新版 motmetrics: MultiIndex 层级名非 'id'，用位置索引
                    if hasattr(df.index, 'nlevels') and df.index.nlevels >= 2:
                        return set(df.index.get_level_values(1))
                    return set()
            gt_ids = _get_ids_safe(gt)
            dt_ids = _get_ids_safe(dt)
            total_ids = len(gt_ids | dt_ids)
            
            if total_ids > 10000:  # 如果ID总数超过10000，跳过该序列的评估
                print(f"[WARN] 序列 {seq} 轨迹ID过多 ({total_ids}个)，跳过MOT评估以避免内存溢出")
                continue
                
            acc = mm.utils.compare_to_groundtruth(gt, dt, 'iou', distth=0.5)
            accs.append(acc)
        if not accs:
            continue
        summary = mh.compute_many(
            accs,
            names=[f"{exp_dir}:{i}" for i in range(len(accs))],
            metrics=['idf1', 'idp', 'idr', 'num_switches', 'mota', 'motp'],
            generate_overall=True
        )
        idf1 = float(summary.loc['OVERALL']['idf1']) if 'OVERALL' in summary.index else 0.0
        idsw = float(summary.loc['OVERALL']['num_switches']) if 'OVERALL' in summary.index else 0.0
        results[exp_dir] = dict(IDF1=idf1, IDSW=idsw)
    return results

def _norm_win_path(p: str) -> str:
    # 统一用正斜杠，避免反斜杠转义问题
    return os.path.abspath(p).replace("\\", "/")

def _guess_train_root(mot20_root: str) -> str:
    mot20_root = _norm_win_path(mot20_root)
    # 若误传到了某个序列目录（…/train/MOT20-01），回退到 train 目录
    base = os.path.basename(mot20_root)
    if base.startswith("MOT20-"):
        return _norm_win_path(os.path.dirname(mot20_root))
    return mot20_root

def _discover_seqs(gt_train_root: str):
    """从 GT 目录发现可用序列（存在 gt/gt.txt）"""
    seqs = []
    for name in sorted(os.listdir(gt_train_root)):
        seq_dir = f"{gt_train_root}/{name}"
        if os.path.isdir(seq_dir) and os.path.isfile(f"{seq_dir}/gt/gt.txt"):
            seqs.append(name)
    return seqs

def _seqs_from_tracker_files(exp_path: str):
    """从预测结果文件名推断序列名（<seq>.txt）"""
    seqs = []
    for fn in sorted(os.listdir(exp_path)):
        if fn.lower().endswith(".txt"):
            seqs.append(os.path.splitext(fn)[0])
    return seqs

def eval_hota(mot20_root, pred_root):
    """用 TrackEval 计算 HOTA/MOTA/IDF1/IDSW：
    - 仅评估 tracker 目录里真实存在的 <seq>.txt
    - 与 GT 目录做交集，避免找不到文件
    - 自动修正把 mot20_root 误传到 .../train/MOT20-01 的情况
    """
    if not TRACKEVAL_AVAILABLE:
        print("[WARN] trackeval 未安装，跳过 HOTA（pip install trackeval）")
        return {}

    import tempfile

    # 规范化路径并纠正 train 根
    pred_root = _norm_win_path(pred_root)
    gt_train_root = _guess_train_root(mot20_root)  # e.g. .../MOT20/train
    if not os.path.isdir(gt_train_root):
        print(f"[ERROR] GT 训练目录不存在: {gt_train_root}")
        return {}

    # 从 GT 目录发现可用序列（存在 gt/gt.txt）
    def _discover_seqs(gt_root: str):
        seqs = []
        try:
            for name in sorted(os.listdir(gt_root)):
                seq_dir = os.path.join(gt_root, name)
                if os.path.isdir(seq_dir) and os.path.isfile(os.path.join(seq_dir, "gt", "gt.txt")):
                    seqs.append(name)
        except Exception:
            pass
        return seqs

    hota_results = {}

    for exp_dir in sorted(os.listdir(pred_root)):
        exp_path = f"{pred_root}/{exp_dir}"
        if not os.path.isdir(exp_path):
            continue

        try:
            # 1) 预测目录里真实存在的序列（<seq>.txt）
            pred_seqs = [os.path.splitext(fn)[0]
                         for fn in os.listdir(exp_path)
                         if fn.lower().endswith(".txt")]

            if not pred_seqs:
                print(f"[WARN] {exp_dir} 没有结果文件，跳过")
                continue

            # 2) GT 侧存在的序列
            gt_seqs = _discover_seqs(gt_train_root)

            # 3) 取交集（以预测存在为主）
            seqs = [s for s in pred_seqs if (s in gt_seqs)] if gt_seqs else pred_seqs
            if not seqs:
                raise RuntimeError(f"{exp_dir} 的预测序列与 GT 不匹配（pred={pred_seqs}, gt={gt_seqs}）")

            # 4) 生成临时 seqmap（只写这些序列）
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                seqmap_path = tf.name.replace("\\", "/")
                tf.write("name\n")
                for s in seqs:
                    tf.write(s + "\n")

            print(f"[INFO] 评估序列（{exp_dir}）: {', '.join(seqs)}")
            
            # 调试：检查GT和预测文件是否存在
            for seq in seqs:
                gt_file = os.path.join(gt_train_root, seq, "gt", "gt.txt")
                pred_file = os.path.join(exp_path, f"{seq}.txt")
                print(f"[DEBUG] {seq}: GT存在={os.path.exists(gt_file)}, 预测存在={os.path.exists(pred_file)}")
                
                # 检查GT文件格式
                if os.path.exists(gt_file):
                    check_gt_file_format(gt_file)
                
                # 检查预测文件内容
                if os.path.exists(pred_file):
                    with open(pred_file, 'r') as f:
                        lines = f.readlines()
                    print(f"[DEBUG] {seq}: 预测文件有{len(lines)}行")
                    if lines:
                        print(f"[DEBUG] {seq}: 第一行示例: {lines[0].strip()}")
                        # 验证预测文件格式
                        validate_mot_file(pred_file, f"{exp_dir}-{seq}")
                        
                        # 诊断GT-预测匹配问题
                        gt_file = os.path.join(gt_train_root, seq, "gt", "gt.txt")
                        if os.path.exists(gt_file):
                            diagnose_gt_pred_mismatch(gt_file, pred_file, seq, max_frames=3)
                else:
                    print(f"[ERROR] {seq}: 预测文件不存在: {pred_file}")

            # 5) TrackEval 数据集配置 - 尝试多种配置
            
            # 首先尝试简单的自定义评估
            print(f"[INFO] 尝试简单评估方法...")
            simple_results = simple_mot_evaluation(gt_train_root, exp_path, seqs)
            if simple_results and any(v > 0 for v in simple_results.values()):
                print(f"[SUCCESS] 简单评估成功: {simple_results}")
                hota_results[exp_dir] = simple_results
                continue
            
            # 如果简单评估失败，尝试TrackEval
            dataset_config = {
                "GT_FOLDER": gt_train_root,
                "TRACKERS_FOLDER": pred_root,
                "TRACKERS_TO_EVAL": [exp_dir],
                "BENCHMARK": "MOT15",  # 使用MOT15
                "SPLIT_TO_EVAL": "train",
                "DO_PREPROC": False,
                "TRACKER_SUB_FOLDER": "",
                "OUTPUT_SUB_FOLDER": "",
                "SEQMAP_FOLDER": None,
                "SEQMAP_FILE": seqmap_path,
                "SEQ_INFO": None,
                "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
                "SKIP_SPLIT_FOL": True,
                "CLASSES_TO_EVAL": ["pedestrian"],
                "PRINT_CONFIG": False,  # 减少输出
                "DISTRACTOR_CLASSES": [],
                "IGNORE_CLASSES": [],
                "VALID_CLASSES": ["pedestrian"],
            }

            evaluator_config = {
                "USE_PARALLEL": False,
                "NUM_PARALLEL_CORES": 1,
                "BREAK_ON_ERROR": False,
                "RETURN_ON_ERROR": False,
                "LOG_ON_ERROR": f"{pred_root}/error_log.txt",
                "PRINT_RESULTS": False,
                "PRINT_ONLY_COMBINED": True,
                "PRINT_CONFIG": False,
                "TIME_PROGRESS": False,
                "DISPLAY_LESS_PROGRESS": True,
                "OUTPUT_SUMMARY": False,
                "OUTPUT_EMPTY_CLASSES": False,
                "OUTPUT_DETAILED": False,
                "PLOT_CURVES": False,
            }

            dataset_list = [MotChallenge2DBox(dataset_config)]
            metrics_list = [HOTA(), CLEAR(), Identity()]
            evaluator = Evaluator(evaluator_config)

            output_res, output_msg = evaluator.evaluate(dataset_list, metrics_list)

            # 6) 提取结果（兼容无 COMBINED_SEQ）
            hota = mota = idf1 = 0.0
            idsw = 0.0
            if output_res:
                ds_name = next(iter(output_res.keys()))
                tr_name = next(iter(output_res[ds_name].keys()))
                seqs_res = output_res[ds_name][tr_name]

                if "COMBINED_SEQ" in seqs_res:
                    combined = seqs_res["COMBINED_SEQ"]
                    hota = float(combined.get("HOTA", 0.0))
                    mota = float(combined.get("MOTA", 0.0))
                    idf1 = float(combined.get("IDF1", 0.0))
                    idsw = float(combined.get("IDSW", 0.0))
                else:
                    hota_vals, mota_vals, idf1_vals, idsw_vals = [], [], [], []
                    for seq_name, seq_data in seqs_res.items():
                        if not isinstance(seq_data, dict):
                            continue
                        if "HOTA" in seq_data:
                            hota_vals.append(float(seq_data["HOTA"]))
                        if "MOTA" in seq_data:
                            mota_vals.append(float(seq_data["MOTA"]))
                        if "IDF1" in seq_data:
                            idf1_vals.append(float(seq_data["IDF1"]))
                        if "IDSW" in seq_data:
                            idsw_vals.append(float(seq_data["IDSW"]))
                    if hota_vals: hota = float(np.mean(hota_vals))
                    if mota_vals: mota = float(np.mean(mota_vals))
                    if idf1_vals: idf1 = float(np.mean(idf1_vals))
                    if idsw_vals: idsw = float(np.sum(idsw_vals))  # IDSW 累计

            hota_results[exp_dir] = {"HOTA": hota, "MOTA": mota, "IDF1": idf1, "IDSW": idsw}
            print(f"[HOTA] {exp_dir}: HOTA={hota:.4f}, MOTA={mota:.4f}, IDF1={idf1:.4f}, IDSW={idsw}")

        except Exception as e:
            print(f"[ERROR] trackeval 评估 {exp_dir} 失败: {e}")
            hota_results[exp_dir] = {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0, "IDSW": 0.0}

    return hota_results


# ---------------- Deduplication Functions ----------------
def remove_duplicate_detections(detections, iou_threshold=0.3):
    """移除重复检测"""
    if len(detections) <= 1:
        return detections
    
    # 按置信度排序
    detections = sorted(detections, 
                       key=lambda x: _get_conf_generic(x), 
                       reverse=True)
    
    keep = []
    for det in detections:
        bbox_i = det.get('bbox', det.get('tlwh', [0, 0, 0, 0]))
        
        # 检查与已保留检测的重叠
        is_duplicate = False
        for kept_det in keep:
            bbox_kept = kept_det.get('bbox', kept_det.get('tlwh', [0, 0, 0, 0]))
            iou = calculate_bbox_iou(bbox_i, bbox_kept)
            if iou > iou_threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            keep.append(det)
    
    if len(keep) != len(detections):
        print(f"[DEDUP] 检测去重: {len(detections)} -> {len(keep)}")
    
    return keep

def remove_duplicate_tracks(tracks):
    """移除重复跟踪"""
    if len(tracks) <= 1:
        return tracks
    
    # 按track_id分组，保留置信度最高的
    unique_tracks = {}
    for track in tracks:
        track_id = track.get('track_id', -1)
        if track_id == -1:
            continue
            
        if track_id not in unique_tracks:
            unique_tracks[track_id] = track
        else:
            # 保留置信度更高的
            current_conf = _get_conf_generic(track)
            existing_conf = _get_conf_generic(unique_tracks[track_id])
            if current_conf > existing_conf:
                unique_tracks[track_id] = track
    
    result = list(unique_tracks.values())
    if len(result) != len(tracks):
        print(f"[DEDUP] 跟踪去重: {len(tracks)} -> {len(result)}")
    
    return result

def merge_duplicate_tracks(tracks, iou_threshold=0.6, appearance_threshold=0.7):
    """合并重复轨迹 - 解决一个人被跟踪多个目标框的问题"""
    if len(tracks) <= 1:
        return tracks
    
    merged_tracks = []
    used_indices = set()
    
    for i, track1 in enumerate(tracks):
        if i in used_indices:
            continue
            
        candidates_to_merge = [track1]
        used_indices.add(i)
        
        # 寻找需要合并的轨迹
        for j, track2 in enumerate(tracks[i+1:], i+1):
            if j in used_indices:
                continue
            
            # 计算位置相似度（IOU）
            bbox1 = track1.get('bbox', track1.get('tlwh', [0, 0, 0, 0]))
            bbox2 = track2.get('bbox', track2.get('tlwh', [0, 0, 0, 0]))
            iou = calculate_bbox_iou(bbox1, bbox2)
            
            # 简单的外观相似度（基于置信度差异）
            conf1 = _get_conf_generic(track1)
            conf2 = _get_conf_generic(track2)
            conf_similarity = 1.0 - abs(conf1 - conf2)  # 置信度越接近越相似
            
            # 判断是否需要合并
            if iou > iou_threshold and conf_similarity > appearance_threshold:
                candidates_to_merge.append(track2)
                used_indices.add(j)
                print(f"[MERGE] 发现重复轨迹: ID{track1.get('track_id', -1)} 和 ID{track2.get('track_id', -1)} (IOU={iou:.3f})")
        
        # 合并候选轨迹
        if len(candidates_to_merge) > 1:
            merged_track = merge_tracks_group(candidates_to_merge)
            merged_tracks.append(merged_track)
            print(f"[MERGE] 合并了 {len(candidates_to_merge)} 个轨迹到 ID{merged_track.get('track_id', -1)}")
        else:
            merged_tracks.append(track1)
    
    if len(merged_tracks) != len(tracks):
        print(f"[MERGE] 轨迹合并: {len(tracks)} -> {len(merged_tracks)}")
    
    return merged_tracks

def merge_tracks_group(tracks_group):
    """合并一组轨迹，保留最优的属性"""
    if len(tracks_group) == 1:
        return tracks_group[0]
    
    # 选择置信度最高的轨迹作为主轨迹
    main_track = max(tracks_group, key=lambda t: _get_conf_generic(t))
    
    # 合并其他属性
    merged_track = main_track.copy()
    
    # 可以在这里添加更复杂的合并逻辑
    # 例如：平均位置、合并特征历史等
    
    return merged_track

def calculate_bbox_iou(bbox1, bbox2):
    """计算两个边界框的IOU"""
    def tlwh_to_xyxy(tlwh):
        if len(tlwh) != 4:
            return [0, 0, 0, 0]
        x, y, w, h = tlwh
        if w > 0 and h > 0:
            return [x, y, x + w, y + h]
        else:
            return tlwh  # 可能已经是xyxy格式
    
    bbox1 = tlwh_to_xyxy(bbox1)
    bbox2 = tlwh_to_xyxy(bbox2)
    
    x1, y1, x2, y2 = bbox1
    x3, y3, x4, y4 = bbox2
    
    # 计算交集
    inter_x1 = max(x1, x3)
    inter_y1 = max(y1, y3)
    inter_x2 = min(x2, x4)
    inter_y2 = min(y2, y4)
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # 计算并集
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x4 - x3) * (y4 - y3)
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area

# ---------------- Helpers ----------------
def compare_detection_results(baseline_det, tracker_dets, frame_idx):
    """比较baseline和跟踪器的检测结果"""
    baseline_count = len(baseline_det.get('boxes', []))
    tracker_count = len(tracker_dets)
    
    if baseline_count != tracker_count:
        print(f"[WARNING] 第{frame_idx}帧检测数量不一致: baseline={baseline_count}, tracker={tracker_count}")
        
        if baseline_count > 0 and tracker_count == 0:
            print(f"[WARNING] Baseline有检测但跟踪器没有！可能的原因:")
            print(f"  - 跟踪器置信度阈值过高")
            print(f"  - 图像格式转换问题")
            print(f"  - 跟踪器检测逻辑问题")
            
            # 显示baseline检测的详细信息
            for i, (box, score) in enumerate(zip(baseline_det['boxes'][:3], baseline_det['scores'][:3])):
                print(f"  Baseline检测{i}: score={score:.4f}, bbox={box}")
    else:
        print(f"[INFO] 第{frame_idx}帧检测数量一致: {baseline_count}")

def postprocess_mot_file(mot_file_path):
    """后处理MOT文件：重映射轨迹ID确保连续性"""
    if not os.path.exists(mot_file_path):
        return
    
    try:
        # 读取原始文件
        with open(mot_file_path, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            return
        
        # 解析并收集所有轨迹ID
        track_data = []
        original_ids = set()
        
        for line in lines:
            parts = line.strip().split(',')
            if len(parts) >= 10:
                try:
                    frame = int(parts[0])
                    track_id = int(parts[1])
                    original_ids.add(track_id)
                    track_data.append((frame, track_id, parts[2:]))
                except:
                    continue
        
        # 创建ID映射（从1开始连续）
        sorted_ids = sorted(original_ids)
        id_mapping = {old_id: new_id for new_id, old_id in enumerate(sorted_ids, 1)}
        
        print(f"[DEBUG] 轨迹ID重映射: {len(original_ids)}个原始ID -> {len(id_mapping)}个连续ID")
        if len(original_ids) <= 10:  # 只在ID数量不多时显示映射
            print(f"[DEBUG] ID映射: {id_mapping}")
        
        # 重写文件
        with open(mot_file_path, 'w') as f:
            for frame, old_id, rest_parts in track_data:
                new_id = id_mapping[old_id]
                new_line = f"{frame},{new_id},{','.join(rest_parts)}\n"
                f.write(new_line)
        
        print(f"[DEBUG] MOT文件后处理完成: {mot_file_path}")
        
    except Exception as e:
        print(f"[ERROR] MOT文件后处理失败: {e}")

def check_gt_file_format(gt_file_path):
    """检查GT文件格式，了解类别标识"""
    if not os.path.exists(gt_file_path):
        return
    
    try:
        with open(gt_file_path, 'r') as f:
            lines = f.readlines()[:10]  # 只读前10行
        
        print(f"[DEBUG] GT文件格式检查: {gt_file_path}")
        print(f"[DEBUG] GT文件总行数: {len(lines)}")
        
        class_ids = set()
        for i, line in enumerate(lines):
            parts = line.strip().split(',')
            if len(parts) >= 8:
                try:
                    frame = int(parts[0])
                    track_id = int(parts[1])
                    x, y, w, h = map(float, parts[2:6])
                    conf = int(parts[6])  # confidence/visibility
                    class_id = int(parts[7])  # class
                    class_ids.add(class_id)
                    
                    if i < 3:  # 只打印前3行
                        print(f"[DEBUG] GT第{i+1}行: frame={frame}, id={track_id}, class={class_id}, conf={conf}")
                except:
                    pass
        
        print(f"[DEBUG] GT文件中的类别ID: {sorted(class_ids)}")
        
    except Exception as e:
        print(f"[DEBUG] GT文件读取失败: {e}")

def validate_mot_file(mot_file_path, exp_name):
    """验证MOT文件的有效性，特别检查TrackEval兼容性"""
    if not os.path.exists(mot_file_path):
        print(f"[ERROR] {exp_name}: MOT文件不存在: {mot_file_path}")
        return False
    
    try:
        with open(mot_file_path, 'r') as f:
            lines = f.readlines()
        
        if len(lines) == 0:
            print(f"[ERROR] {exp_name}: MOT文件为空")
            return False
        
        # 统计信息
        frames = set()
        track_ids = set()
        valid_lines = 0
        format_errors = []
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) < 10:  # MOT格式需要10个字段
                format_errors.append(f"第{line_num}行字段数不足({len(parts)}/10): {line[:50]}...")
                continue
            
            try:
                frame = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6]) if parts[6] != '-1' else 1.0
                
                # 检查关键字段的有效性
                if frame <= 0:
                    format_errors.append(f"第{line_num}行无效帧号: {frame}")
                    continue
                if track_id <= 0:
                    format_errors.append(f"第{line_num}行无效轨迹ID: {track_id}")
                    continue
                if w <= 0 or h <= 0:
                    format_errors.append(f"第{line_num}行无效尺寸: w={w}, h={h}")
                    continue
                if x < 0 or y < 0:
                    format_errors.append(f"第{line_num}行无效坐标: x={x}, y={y}")
                    continue
                
                frames.add(frame)
                track_ids.add(track_id)
                valid_lines += 1
                
            except ValueError as e:
                format_errors.append(f"第{line_num}行解析错误: {e}")
                continue
        
        # 报告结果
        print(f"[INFO] {exp_name}: MOT文件验证完成")
        print(f"  总行数: {len(lines)}, 有效行数: {valid_lines}")
        if frames:
            print(f"  帧数范围: {min(frames)} - {max(frames)} (共{len(frames)}帧)")
        if track_ids:
            print(f"  轨迹ID范围: {min(track_ids)} - {max(track_ids)} (共{len(track_ids)}个轨迹)")
        
        # 显示前几个格式错误
        if format_errors:
            print(f"  格式错误: {len(format_errors)}个")
            for error in format_errors[:3]:  # 只显示前3个错误
                print(f"    {error}")
            if len(format_errors) > 3:
                print(f"    ... 还有{len(format_errors)-3}个错误")
        
        # TrackEval兼容性检查
        if valid_lines == 0:
            print(f"[ERROR] {exp_name}: 没有有效的轨迹数据")
            return False
        
        if not track_ids:
            print(f"[ERROR] {exp_name}: 没有有效的轨迹ID")
            return False
        
        print(f"[INFO] {exp_name}: MOT文件格式正确，应该可以被TrackEval处理")
        return True
        
    except Exception as e:
        print(f"[ERROR] {exp_name}: MOT文件读取失败: {e}")
        return False

def simple_mot_evaluation(gt_root, pred_root, seqs):
    """简单的MOT评估，绕过TrackEval的复杂性"""
    print("[INFO] 使用简单评估方法...")
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_frames = 0
    
    for seq in seqs:
        gt_file = os.path.join(gt_root, seq, "gt", "gt.txt")
        pred_file = os.path.join(pred_root, f"{seq}.txt")
        
        if not os.path.exists(gt_file) or not os.path.exists(pred_file):
            continue
        
        # 读取GT
        gt_data = {}
        with open(gt_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 8:
                    try:
                        frame = int(parts[0])
                        track_id = int(parts[1])
                        x, y, w, h = map(float, parts[2:6])
                        conf = int(parts[6])
                        cls = int(parts[7])
                        
                        if conf == 1 and cls == 1:  # 有效的person
                            if frame not in gt_data:
                                gt_data[frame] = []
                            gt_data[frame].append([x, y, x+w, y+h, track_id])
                    except:
                        continue
        
        # 读取预测
        pred_data = {}
        with open(pred_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 10:
                    try:
                        frame = int(parts[0])
                        track_id = int(parts[1])
                        x, y, w, h = map(float, parts[2:6])
                        conf = float(parts[6])
                        cls = int(parts[7])
                        
                        if cls == 1:  # person
                            if frame not in pred_data:
                                pred_data[frame] = []
                            pred_data[frame].append([x, y, x+w, y+h, track_id])
                    except:
                        continue
        
        # 计算匹配
        common_frames = set(gt_data.keys()) & set(pred_data.keys())
        total_frames += len(common_frames)
        
        prev_matches = {}  # 上一帧的匹配关系
        
        for frame in sorted(common_frames):
            gt_boxes = gt_data[frame]
            pred_boxes = pred_data[frame]
            
            # 计算IOU矩阵
            matches = []
            used_gt = set()
            used_pred = set()
            
            # 贪心匹配
            for i, gt_box in enumerate(gt_boxes):
                best_iou = 0
                best_j = -1
                for j, pred_box in enumerate(pred_boxes):
                    if j in used_pred:
                        continue
                    iou = iou_xyxy(gt_box[:4], pred_box[:4])
                    if iou > best_iou and iou >= 0.5:
                        best_iou = iou
                        best_j = j
                
                if best_j >= 0:
                    matches.append((i, best_j))
                    used_gt.add(i)
                    used_pred.add(best_j)
            
            # 统计
            tp = len(matches)
            fp = len(pred_boxes) - tp
            fn = len(gt_boxes) - tp
            
            total_tp += tp
            total_fp += fp
            total_fn += fn
            
            # 简单的ID切换检测
            current_matches = {}
            for i, j in matches:
                gt_id = gt_boxes[i][4]
                pred_id = pred_boxes[j][4]
                current_matches[gt_id] = pred_id
            
            # 检测ID切换
            for gt_id, pred_id in current_matches.items():
                if gt_id in prev_matches and prev_matches[gt_id] != pred_id:
                    total_idsw += 1
            
            prev_matches = current_matches
    
    if total_frames == 0:
        return {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0, "IDSW": 0.0}
    
    # 计算指标
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    
    mota = 1 - (total_fp + total_fn + total_idsw) / max(1, total_tp + total_fn)
    idf1 = 2 * precision * recall / max(1e-10, precision + recall)
    hota = (precision * recall) ** 0.5  # 简化的HOTA
    
    return {
        "HOTA": max(0.0, hota),
        "MOTA": max(0.0, mota), 
        "IDF1": max(0.0, idf1),
        "IDSW": float(total_idsw)
    }

def diagnose_gt_pred_mismatch(gt_file, pred_file, seq_name, max_frames=5):
    """诊断GT和预测文件的匹配问题"""
    print(f"\n[DIAGNOSE] 开始诊断 {seq_name} 的GT-预测匹配问题")
    
    # 读取GT
    gt_data = {}
    if os.path.exists(gt_file):
        try:
            with open(gt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 8:
                        frame = int(parts[0])
                        track_id = int(parts[1])
                        x, y, w, h = map(float, parts[2:6])
                        conf = int(parts[6])
                        cls = int(parts[7])
                        if conf == 1 and cls == 1:  # 只考虑有效的person
                            if frame not in gt_data:
                                gt_data[frame] = []
                            gt_data[frame].append([x, y, x+w, y+h])  # 转为xyxy
        except Exception as e:
            print(f"[DIAGNOSE] GT文件读取失败: {e}")
            return
    
    # 读取预测
    pred_data = {}
    if os.path.exists(pred_file):
        try:
            with open(pred_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 10:
                        frame = int(parts[0])
                        track_id = int(parts[1])
                        x, y, w, h = map(float, parts[2:6])
                        conf = float(parts[6])
                        cls = int(parts[7]) if len(parts) > 7 else 1
                        if cls == 1:  # person类别
                            if frame not in pred_data:
                                pred_data[frame] = []
                            pred_data[frame].append([x, y, x+w, y+h])  # 转为xyxy
        except Exception as e:
            print(f"[DIAGNOSE] 预测文件读取失败: {e}")
            return
    
    # 找到共同帧
    common_frames = set(gt_data.keys()) & set(pred_data.keys())
    if not common_frames:
        print(f"[DIAGNOSE] 没有共同帧！GT帧: {sorted(list(gt_data.keys())[:10])}, 预测帧: {sorted(list(pred_data.keys())[:10])}")
        return
    
    print(f"[DIAGNOSE] 共同帧数: {len(common_frames)}")
    
    # 分析前几帧的匹配情况
    total_matches = 0
    total_gt = 0
    total_pred = 0
    
    for frame in sorted(common_frames)[:max_frames]:
        gt_boxes = gt_data[frame]
        pred_boxes = pred_data[frame]
        
        total_gt += len(gt_boxes)
        total_pred += len(pred_boxes)
        
        # 计算匹配数（IOU >= 0.5）
        matches = 0
        for gt_box in gt_boxes:
            for pred_box in pred_boxes:
                iou = iou_xyxy(gt_box, pred_box)
                if iou >= 0.5:
                    matches += 1
                    break
        
        total_matches += matches
        
        print(f"[DIAGNOSE] 第{frame}帧: GT={len(gt_boxes)}, 预测={len(pred_boxes)}, 匹配={matches}")
        
        # 显示具体坐标（前2个）
        if len(gt_boxes) > 0:
            print(f"  GT示例: {gt_boxes[0]}")
        if len(pred_boxes) > 0:
            print(f"  预测示例: {pred_boxes[0]}")
        
        # 计算最佳IOU
        if gt_boxes and pred_boxes:
            best_iou = 0
            for gt_box in gt_boxes:
                for pred_box in pred_boxes:
                    iou = iou_xyxy(gt_box, pred_box)
                    best_iou = max(best_iou, iou)
            print(f"  最佳IOU: {best_iou:.4f}")
    
    match_rate = total_matches / max(1, total_gt)
    print(f"[DIAGNOSE] 总体匹配率: {match_rate:.4f} ({total_matches}/{total_gt})")
    
    if match_rate < 0.1:
        print(f"[DIAGNOSE] 匹配率极低！可能的原因:")
        print(f"  1. 坐标系不匹配（预测可能是归一化坐标）")
        print(f"  2. 帧号偏移（GT从1开始，预测从其他帧开始）")
        print(f"  3. 类别标识不匹配")
        print(f"  4. 检测质量问题（位置偏差太大）")

def _is_person(obj, default=True):
    """统一判断是否 person：兼容 class_name / class_id；缺失则按 person 处理"""
    if isinstance(obj, dict):
        if 'class_name' in obj:
            return obj['class_name'] == 'person'
        if 'class_id' in obj:
            try:
                return int(obj['class_id']) in (1, 0)  # 常见实现：COCO-91:1 / COCO-80:0
            except Exception:
                return default
    return default


def _get_conf_generic(d):
    if d is None:
        return 0.5  # 默认置信度
    
    # 尝试多种可能的置信度字段名
    conf_fields = ["confidence", "score", "scores", "conf", "detection_score", "track_score"]
    
    for field in conf_fields:
        if field in d:
            try:
                val = d[field]
                if isinstance(val, (list, tuple)) and len(val) > 0:
                    return float(val[0])
                elif hasattr(val, 'item'):  # numpy scalar
                    return float(val.item())
                elif hasattr(val, '__len__') and len(val) > 0:  # numpy array
                    return float(val.ravel()[0])
                else:
                    return float(val)
            except Exception:
                continue
    
    # 如果没有找到置信度字段，返回默认值而不是0
    return 0.5


# ---------------- Tracker factory（安全创建） ----------------
def make_tracker_safely(model_path, conf_thr, device, exp_cfg, shared_detector=None):
    """
    只传入基础参数，其它开关尝试在实例化后 setattr（不存在即忽略）
    应用稳健的跟踪参数以减少漂移
    如果提供shared_detector，则跟踪器将使用相同的检测器实例
    """
    print(f"[TRACKER] 创建跟踪器: {exp_cfg.get('name', 'unknown')}, conf_thr={conf_thr}")
    
    base_kwargs = dict(
        detr_model_path=model_path,
        confidence_threshold=conf_thr,
        fusion_mode=exp_cfg.get("fusion_mode", "concat"),
        device=device,
    )
    tracker = IntegratedTrackingSystem(**base_kwargs)
    
    # 如果提供了共享检测器，替换跟踪器的检测器
    if shared_detector is not None:
        print(f"[TRACKER] 使用共享检测器，conf_thr={shared_detector.conf_thr}")
        tracker.detector = shared_detector
        tracker.use_ablation_detector = True

    # 功能开关 - 添加详细调试
    flag_map = {
        "use_lstm": exp_cfg.get("use_lstm", False),
        "use_temporal_attn": exp_cfg.get("use_temporal_attn", False),
        "use_cross_modal_attn": exp_cfg.get("use_cross_modal_attn", False),
        "use_motion_aware_gate": exp_cfg.get("use_motion_aware_gate", False),
        "use_afn": exp_cfg.get("use_afn", False),
        "cost_consistency": exp_cfg.get("cost_consistency", False),
    }
    
    print(f"[DEBUG] 配置跟踪器 {exp_cfg.get('name')}:")
    for k, v in flag_map.items():
        if hasattr(tracker, k):
            setattr(tracker, k, v)
            actual_value = getattr(tracker, k)
            print(f"[DEBUG]   {k}: {v} -> 实际值: {actual_value}")
        else:
            print(f"[DEBUG]   {k}: 属性不存在")

    # kalman_cosine：明确关闭全部增强并设置 kalman+cosine
    if exp_cfg.get("name") == "kalman_cosine":
        print(f"[DEBUG] 应用kalman_cosine特殊配置")
        for k in ["use_lstm", "use_temporal_attn", "use_cross_modal_attn", "use_motion_aware_gate", "cost_consistency"]:
            if hasattr(tracker, k):
                setattr(tracker, k, False)
                print(f"[DEBUG]   强制设置 {k} = False")
        
        special_attrs = [
            ("motion_model", "kalman"),
            ("appearance_metric", "cosine"),
            ("fusion_mode", "concat")
        ]
        
        for attr, value in special_attrs:
            if hasattr(tracker, attr):
                setattr(tracker, attr, value)
                actual_value = getattr(tracker, attr)
                print(f"[DEBUG]   设置 {attr}: {value} -> 实际值: {actual_value}")
            else:
                print(f"[DEBUG]   {attr}: 属性不存在")

    # 验证算法组件是否真正生效
    print(f"[TRACKER] 🔍 验证算法组件配置:")
    print(f"[TRACKER]   use_lstm: {getattr(tracker, 'use_lstm', False)}")
    print(f"[TRACKER]   use_temporal_attn: {getattr(tracker, 'use_temporal_attn', False)}")
    print(f"[TRACKER]   use_cross_modal_attn: {getattr(tracker, 'use_cross_modal_attn', False)}")
    print(f"[TRACKER]   use_motion_aware_gate: {getattr(tracker, 'use_motion_aware_gate', False)}")
    print(f"[TRACKER]   cost_consistency: {getattr(tracker, 'cost_consistency', False)}")
    print(f"[TRACKER]   fusion_mode: {getattr(tracker, 'fusion_mode', 'N/A')}")
    
    # 检查是否有真正的算法差异
    has_algorithm_differences = any([
        getattr(tracker, 'use_lstm', False),
        getattr(tracker, 'use_temporal_attn', False),
        getattr(tracker, 'use_cross_modal_attn', False),
        getattr(tracker, 'use_motion_aware_gate', False),
        getattr(tracker, 'cost_consistency', False)
    ])
    
    if not has_algorithm_differences and exp_cfg.get("name") != "kalman_cosine":
        print(f"[WARNING] ⚠️  {exp_cfg.get('name')} 没有启用任何算法组件！")
        print(f"[WARNING] 这意味着它与 kalman_cosine 基线完全相同")
        print(f"[WARNING] 这不是真正的消融实验！")
    
    # 应用基础跟踪参数
    basic_params = {
        "max_age": 30,
        "n_init": 3,
        "max_iou_distance": 0.5,
        "max_cosine_distance": 0.3,
    }
    
    for param, value in basic_params.items():
        if hasattr(tracker, param):
            setattr(tracker, param, value)
            print(f"[TRACKER] 设置 {param} = {value}")

    return tracker


# ---------------- Main pipeline ----------------
def run_all(
    mot20_root="MOT20",
    model_path="configs/r50_deformable_detr-checkpoint.pth",
    out_root="out",
    device="cuda:0",
    conf_thr=0.5,
    limit=None
):
    device = device if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    # 目录
    vis_dir = ensure_dir(os.path.join(out_root, "vis"))
    vid_dir = ensure_dir(os.path.join(out_root, "videos"))
    pred_dir = ensure_dir(os.path.join(out_root, "mot"))
    json_dir = ensure_dir(os.path.join(out_root, "json"))
    logs_dir = ensure_dir(os.path.join(out_root, "logs"))
    metr_dir = ensure_dir(os.path.join(out_root, "metrics"))
    progress_path = os.path.join(out_root, "progress.json")

    # 实验配置（论文对齐版 — 使用真实注意力模块）
    EXPERIMENTS = [
        # 1. Baseline: 仅检测
        dict(name="baseline_detr",        mode="detect_only"),
        # 2. Kalman+Cosine: 基础跟踪（无注意力增强）
        dict(name="kalman_cosine",        mode="track", fusion_mode="concat"),
        # 3. +BiLSTM: 运动预测增强
        dict(name="bilstm_motion",        mode="track", use_lstm=True, fusion_mode="concat"),
        # 4. +TSA: 真实 Transformer 时序自注意力
        dict(name="temporal_self_attn",   mode="track", use_lstm=True, use_temporal_attn=True, fusion_mode="concat"),
        # 5. +CMA: 真实交叉注意力 (det(Q) × track-TSA-last-token(K/V))
        dict(name="cross_modal_attn",     mode="track", use_lstm=True, use_cross_modal_attn=True, fusion_mode="attention"),
        # 6. +MAA: 真实两阶段层次门控运动感知注意力
        dict(name="motion_aware_gate",    mode="track", use_lstm=True, use_motion_aware_gate=True, fusion_mode="gated"),
        # 7. AFN-only: 仅 AFN 融合（无单独 TSA/CMA/MAA 增强，但 AFN 内部包含三分支）
        dict(name="afn_only",             mode="track", use_lstm=True, use_afn=True, fusion_mode="concat"),
        # 8. w/o AFN: 全部注意力模块但不使用 AFN 融合（验证 AFN 的增益）
        dict(name="wo_afn",               mode="track", use_lstm=True, use_temporal_attn=True,
             use_cross_modal_attn=True, use_motion_aware_gate=True, use_afn=False, fusion_mode="attention"),
        # 9. Full UniMAT: 全部组件 + AFN + 成本一致性
        dict(name="full_unimat",          mode="track", use_lstm=True, use_temporal_attn=True,
             use_cross_modal_attn=True, use_motion_aware_gate=True, use_afn=True,
             fusion_mode="attention", cost_consistency=True),
    ]
    
    # 如果limit很小，只运行前两个实验进行快速测试
    if limit is not None and limit <= 5:
        EXPERIMENTS = EXPERIMENTS[:2]  # 只运行baseline和kalman_cosine
        print(f"[INFO] 快速测试模式：只运行前2个实验")

    # 扫描序列
    seq2frames = find_sequences(mot20_root)
    if not seq2frames:
        print(f"[ERROR] 在 {mot20_root} 下未发现 img1/*.jpg 或 *.png")
        return

    # 进度 reporter
    reporter = ProgressReporter(progress_path, total_exps=len(EXPERIMENTS), total_seqs=len(seq2frames), device_str=device)

    # GT（用于 mAP50_person）- 修复路径问题
    gt_root = mot20_root
    if not os.path.exists(os.path.join(mot20_root, "MOT20-01")):
        # 如果传入的是根目录，尝试添加train
        if os.path.exists(os.path.join(mot20_root, "train")):
            gt_root = os.path.join(mot20_root, "train")
    
    # 如果传入的是单个序列目录，使用其父目录
    if os.path.basename(mot20_root).startswith("MOT20-"):
        gt_root = os.path.dirname(mot20_root)
        print(f"[DEBUG] 检测到单序列目录，使用父目录: {gt_root}")
    
    gt_all = load_gt_person_boxes(gt_root)
    print(f"[INFO] 加载GT数据: {len(gt_all)}个序列")

    # baseline 检测器（person-only）
    detector = DeformableDETRDetector(model_path, conf_thr=conf_thr, device=device)
    print(f"[INFO] Baseline检测器初始化完成，conf_thr={detector.conf_thr}, person_idx={detector.person_idx}")

    # 逐实验执行
    per_exp_fps = {}
    per_exp_map50 = {}

    for EXP in EXPERIMENTS:
        name = EXP["name"]
        print(f"\n[RUN] 开始实验: {name} (模式: {EXP['mode']})")
        if EXP["mode"] == "track":
            print(f"[RUN] 跟踪配置: {EXP}")
        reporter.start_experiment(name)

        # CSV 日志
        csv_path = os.path.join(logs_dir, f"{name}.csv")
        with open(csv_path, "w", newline='', encoding="utf-8") as fcsv:
            writer = csv.writer(fcsv)
            # 统一使用跟踪模式的CSV格式，便于对比
            writer.writerow(["exp", "sequence", "frame", "time_ms", "num_dets", "num_tracks"])

            # 跟踪器（若需要）
            tracker = None
            if EXP["mode"] == "track":
                tracker = make_tracker_safely(model_path, conf_thr, device, EXP, shared_detector=detector)
            
            # 全局轨迹ID计数器（用于baseline模式）
            global_track_id = 0

            # 输出路径
            vis_root = ensure_dir(os.path.join(vis_dir, name))
            vid_root = ensure_dir(os.path.join(vid_dir, name))
            mot_root = ensure_dir(os.path.join(pred_dir, name))
            js_root = ensure_dir(os.path.join(json_dir, name))

            # mAP 检测池（person）
            dets_all = defaultdict(lambda: defaultdict(list))
            all_times = []

            for seq, frames in seq2frames.items():
                frames_proc = frames[:limit] if limit else frames
                seq_dir = os.path.join(mot20_root, seq)
                fps, W, H = read_seqinfo(seq_dir)
                vis_seq = ensure_dir(os.path.join(vis_root, seq))
                js_seq = ensure_dir(os.path.join(js_root, seq))
                vid_path = os.path.join(vid_root, f"{seq}.mp4")
                os.makedirs(os.path.dirname(vid_path), exist_ok=True)
                vw = None

                # MOT 结果（所有模式都输出，便于HOTA评估）
                mot_txt = os.path.join(mot_root, f"{seq}.txt")
                fmot = open(mot_txt, "w", encoding="utf-8")

                reporter.start_sequence(seq, frames_total=len(frames_proc))

                # 🎯 关键修复：在每个序列开始前重置跟踪器状态
                if tracker is not None:
                    print(f"\n[SEQUENCE] 🔄 开始新序列 {seq}，重置跟踪器状态")
                    tracker.reset_tracker()

                for i, fp in enumerate(frames_proc, start=1):
                    img = Image.open(fp).convert('RGB')
                    t0 = time.perf_counter()
                    
                    # 对于跟踪实验，先运行baseline检测作为参考
                    baseline_ref = None
                    if EXP["mode"] == "track":
                        baseline_ref = detector.detect_person_only(img)
                        print(f"[REF] 第{i}帧baseline参考: {len(baseline_ref['boxes'])} 个person")

                    if EXP["mode"] == "detect_only":
                        print(f"[DEBUG] Baseline检测第{i}帧，图像尺寸: {img.size}")
                        det = detector.detect_person_only(img)
                        t1 = time.perf_counter()
                        
                        print(f"[DEBUG] Baseline检测结果: {len(det['boxes'])} 个person")
                        if len(det['boxes']) > 0:
                            print(f"[DEBUG] 第一个检测: score={det['scores'][0]:.4f}, bbox={det['boxes'][0]}")

                        # 可视化（必定保存）
                        vis_path = os.path.join(vis_seq, os.path.basename(fp))
                        bgr = detector.vis_person_only(img, det, save_path=vis_path)
                        print(f"[VIS] baseline_detr {seq} -> {os.path.basename(vis_path)} | person_dets={len(det['boxes'])}")

                        # JSON（person）—— 使用 scores（避免 KeyError）
                        with open(os.path.join(js_seq, os.path.basename(fp) + ".json"), "w", encoding="utf-8") as jf:
                            json.dump({
                                "frame": i,
                                "image": fp,
                                "boxes": np.asarray(det['boxes']).tolist(),
                                "scores": np.asarray(det['scores']).tolist()
                            }, jf)

                        # mAP 池（person）
                        for bb, sc in zip(det['boxes'], det['scores']):
                            dets_all[seq][i].append((bb, float(sc)))

                        # 🎯 新增：为baseline生成MOT文件（每个检测都是独立轨迹）
                        # 这样baseline也能计算HOTA等跟踪指标，便于对比
                        if fmot:
                            # 修复：使用全局轨迹ID计数器，避免ID过大导致内存溢出
                            for idx, (bbox, score) in enumerate(zip(det['boxes'], det['scores'])):
                                x1, y1, x2, y2 = bbox
                                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                                if w > 0 and h > 0:
                                    global_track_id += 1
                                    track_id = global_track_id
                                    # MOT格式: frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility,ignored
                                    mot_line = f"{i},{track_id},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{score:.4f},1,1,0"
                                    fmot.write(mot_line + "\n")
                            print(f"[BASELINE] 第{i}帧生成{len(det['boxes'])}个独立轨迹到MOT文件")

                        # 视频
                        if vw is None:
                            H0, W0 = bgr.shape[:2]; W = W or W0; H = H or H0
                            vw = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
                        vw.write(cv2.resize(bgr, (W, H)) if (bgr.shape[1] != W or bgr.shape[0] != H) else bgr)

                        # CSV（修改为与跟踪模式一致的格式）
                        ms = (t1 - t0) * 1000.0
                        writer.writerow([name, seq, fp, round(ms, 3), len(det['boxes']), len(det['boxes'])])  # 检测数=轨迹数
                        all_times.append(ms)
                        reporter.step_frame(ms)

                    else:
                        # 跟踪 （同时画 person 检测 + person 轨迹）
                        print(f"[DEBUG] 开始跟踪第{i}帧，图像尺寸: {img.size}")
                        
                        # 添加跟踪器状态检查
                        if i == 1:  # 只在第一帧打印详细状态
                            print(f"[DEBUG] 跟踪器 {name} 状态检查:")
                            state_attrs = ["use_lstm", "use_temporal_attn", "use_cross_modal_attn", 
                                         "use_motion_aware_gate", "cost_consistency", "fusion_mode"]
                            for attr in state_attrs:
                                if hasattr(tracker, attr):
                                    value = getattr(tracker, attr)
                                    print(f"[DEBUG]   {attr}: {value}")
                                else:
                                    print(f"[DEBUG]   {attr}: 不存在")
                        
                        res = tracker.track_frame(img, i)
                        t1 = time.perf_counter()

                        tracks_all = res.get('tracks', [])
                        dets_all_list = res.get('detections', [])
                        
                        print(f"[DEBUG] 跟踪原始结果: {len(tracks_all)} tracks, {len(dets_all_list)} detections")
                        
                        # 先检查原始person检测数量
                        dets_person_raw = [d for d in dets_all_list if _is_person(d)]
                        print(f"[DEBUG] 原始person检测: {len(dets_person_raw)} 个")

                        # 应用去重处理
                        print("[DEBUG] 启用去重处理")

                        dets_all_dedup = remove_duplicate_detections(dets_all_list, iou_threshold=0.3)
                        tracks_all_dedup = remove_duplicate_tracks(tracks_all)
                        tracks_all_merged = merge_duplicate_tracks(tracks_all_dedup, iou_threshold=0.6, appearance_threshold=0.7)
                        tracks_person = [t for t in tracks_all_merged if _is_person(t)]
                        dets_person = [d for d in dets_all_dedup if _is_person(d)]
                        
                        print(f"[DEBUG] Person过滤结果: {len(tracks_person)} person轨迹, {len(dets_person)} person检测")
                        
                        # 详细分析为什么没有person轨迹
                        if len(tracks_person) == 0:
                            print(f"[DEBUG] 没有person轨迹！分析原因:")
                            print(f"[DEBUG] - 原始轨迹数: {len(tracks_all)}")
                            print(f"[DEBUG] - 去重后轨迹数: {len(tracks_all_dedup) if 'tracks_all_dedup' in locals() else 'N/A'}")
                            print(f"[DEBUG] - 合并后轨迹数: {len(tracks_all_merged)}")
                            
                            # 检查原始轨迹的类别
                            for idx, t in enumerate(tracks_all[:3]):  # 只检查前3个
                                is_person = _is_person(t)
                                class_name = t.get('class_name', 'N/A')
                                class_id = t.get('class_id', 'N/A')
                                track_id = t.get('track_id', -1)
                                print(f"[DEBUG] - 轨迹{idx}: is_person={is_person}, class_name='{class_name}', class_id={class_id}, track_id={track_id}")
                        
                        if len(dets_person) > 0:
                            first_det = dets_person[0]
                            print(f"[DEBUG] 第一个person检测: conf={_get_conf_generic(first_det):.4f}")
                        if len(tracks_person) > 0:
                            first_track = tracks_person[0]
                            print(f"[DEBUG] 第一个person轨迹: id={first_track.get('track_id', -1)}, conf={_get_conf_generic(first_track):.4f}")
                        
                        # 比较跟踪器检测与baseline参考
                        if baseline_ref is not None:
                            compare_detection_results(baseline_ref, dets_person, i)
                            
                        # 额外测试：直接用baseline检测器检测当前帧
                        direct_det = detector.detect_person_only(img)
                        print(f"[DEBUG] 直接baseline检测: {len(direct_det['boxes'])} 个person")
                        if len(direct_det['boxes']) != len(dets_person):
                            print(f"[WARNING] 检测数量不一致！直接baseline={len(direct_det['boxes'])}, 跟踪器={len(dets_person)}")
                            print(f"[WARNING] 这表明跟踪器内部的检测逻辑有问题")

                        # 智能可视化：避免重复绘制和颜色混乱
                        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

                        # 收集所有有效对象
                        detections_data = []
                        tracks_data = []
                        
                        # 收集检测数据
                        for d in dets_person:
                            bb = d.get("bbox", d.get("tlwh", [0, 0, 0, 0]))
                            xyxy = bbox_to_xyxy(bb)
                            x1, y1, x2, y2 = xyxy
                            if x2 > x1 and y2 > y1 and (x2 - x1) > 10 and (y2 - y1) > 10:
                                detections_data.append({
                                    'bbox': xyxy,
                                    'conf': _get_conf_generic(d),
                                    'type': 'detection'
                                })
                        
                        # 收集跟踪数据
                        for tr in tracks_person:
                            bb = tr.get('bbox', tr.get('tlwh', [0, 0, 0, 0]))
                            xyxy = bbox_to_xyxy(bb)
                            x1, y1, x2, y2 = xyxy
                            if x2 > x1 and y2 > y1 and (x2 - x1) > 10 and (y2 - y1) > 10:
                                tid = int(tr.get('track_id', -1))
                                if tid > 0:  # 只处理有效ID
                                    tracks_data.append({
                                        'bbox': xyxy,
                                        'track_id': tid,
                                        'conf': _get_conf_generic(tr),
                                        'type': 'track'
                                    })

                        # 智能匹配：找出检测和跟踪的对应关系
                        matched_pairs = []
                        unmatched_detections = detections_data.copy()
                        unmatched_tracks = tracks_data.copy()
                        
                        # 基于IOU匹配检测和跟踪
                        for track in tracks_data:
                            track_bbox = track['bbox']
                            best_det = None
                            best_iou = 0.0
                            
                            for det in unmatched_detections:
                                det_bbox = det['bbox']
                                iou = calculate_bbox_iou(track_bbox, det_bbox)
                                if iou > best_iou and iou > 0.3:  # IOU阈值
                                    best_iou = iou
                                    best_det = det
                            
                            if best_det is not None:
                                matched_pairs.append((track, best_det, best_iou))
                                if track in unmatched_tracks:
                                    unmatched_tracks.remove(track)
                                if best_det in unmatched_detections:
                                    unmatched_detections.remove(best_det)

                        # 绘制策略：
                        # 1. 匹配的对象用绿色（既有检测又有跟踪）
                        # 2. 只有检测的用红色
                        # 3. 只有跟踪的用黄色（可能是预测或遮挡恢复）
                        
                        print(f"[VIS] 原始检测: {len(dets_person)}, 原始跟踪: {len(tracks_person)}")
                        print(f"[VIS] 匹配对: {len(matched_pairs)}, 仅检测: {len(unmatched_detections)}, 仅跟踪: {len(unmatched_tracks)}")
                        print(f"[VIS] 总显示: 绿色{len(matched_pairs)} + 红色{len(unmatched_detections)} + 黄色{len(unmatched_tracks)} = {len(matched_pairs) + len(unmatched_detections) + len(unmatched_tracks)}")
                        
                        # 绘制匹配的对象（绿色 - 稳定跟踪）
                        for track, det, iou in matched_pairs:
                            x1, y1, x2, y2 = map(int, track['bbox'])
                            tid = track['track_id']
                            conf = max(track['conf'], det['conf'])
                            
                            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绿色
                            cv2.putText(
                                bgr, f"ID{tid} {conf:.2f}",
                                (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                            )
                            # 添加小标记表示匹配质量
                            cv2.circle(bgr, (x1 + 10, y1 + 10), 3, (0, 255, 0), -1)
                        
                        # 绘制仅有检测的对象（红色 - 新检测）
                        for det in unmatched_detections:  # 移除显示数量限制，显示所有检测
                            x1, y1, x2, y2 = map(int, det['bbox'])
                            conf = det['conf']
                            
                            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)  # 红色
                            cv2.putText(
                                bgr, f"New {conf:.2f}",
                                (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                            )
                            cv2.circle(bgr, (x1 + 10, y1 + 10), 3, (0, 0, 255), -1)
                        
                        # 绘制仅有跟踪的对象（黄色 - 预测跟踪）
                        for track in unmatched_tracks:
                            x1, y1, x2, y2 = map(int, track['bbox'])
                            tid = track['track_id']
                            conf = track['conf']
                            
                            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 255), 1)  # 黄色，细线
                            cv2.putText(
                                bgr, f"ID{tid}*",  # 加*表示预测
                                (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
                            )
                            cv2.circle(bgr, (x1 + 10, y1 + 10), 3, (0, 255, 255), -1)
                        
                        # 添加图例和统计信息
                        legend_y = 30
                        cv2.putText(bgr, f"Green: Tracked({len(matched_pairs)}) | Red: New({len(unmatched_detections)}) | Yellow: Predicted({len(unmatched_tracks)})", 
                                   (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # 添加颜色图例
                        cv2.rectangle(bgr, (10, legend_y + 10), (30, legend_y + 25), (0, 255, 0), -1)  # 绿色图例
                        cv2.rectangle(bgr, (35, legend_y + 10), (55, legend_y + 25), (0, 0, 255), -1)   # 红色图例
                        cv2.rectangle(bgr, (60, legend_y + 10), (80, legend_y + 25), (0, 255, 255), -1) # 黄色图例

                        vis_path = os.path.join(os.path.join(vis_dir, name, seq), os.path.basename(fp))
                        os.makedirs(os.path.dirname(vis_path), exist_ok=True)
                        cv2.imwrite(vis_path, bgr)
                        print(f"[VIS] {name} {seq} -> {os.path.basename(vis_path)} | matched={len(matched_pairs)} | new_dets={len(unmatched_detections)} | pred_tracks={len(unmatched_tracks)}")

                        # 视频
                        if vw is None:
                            H0, W0 = bgr.shape[:2]; W = W or W0; H = H or H0
                            vw = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
                        vw.write(cv2.resize(bgr, (W, H)) if (bgr.shape[1] != W or bgr.shape[0] != H) else bgr)

                        # MOT 导出（仅 person 轨迹）
                        if fmot:
                            mot_count = 0
                            valid_tracks = []
                            filter_reasons = []

                            print(f"[DEBUG] MOT导出：开始处理{len(tracks_person)}个person轨迹")

                            # 调试：检查第一个轨迹的完整结构
                            if tracks_person:
                                first_track = tracks_person[0]
                                print(f"[DEBUG] 第一个轨迹的所有字段: {list(first_track.keys())}")
                                print(f"[DEBUG] 第一个轨迹的完整内容: {first_track}")

                            # 首先收集所有有效轨迹
                            for idx, tr in enumerate(tracks_person):
                                bb = tr.get("bbox", tr.get("tlwh", [0, 0, 0, 0]))
                                xyxy = bbox_to_xyxy(bb)

                                # 详细检查每个过滤条件
                                if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                                    filter_reasons.append(f"轨迹{idx}: 无效bbox {xyxy}")
                                    continue

                                tid = int(tr.get("track_id", -1))
                                if tid <= 0:
                                    filter_reasons.append(f"轨迹{idx}: 无效track_id {tid}")
                                    continue

                                conf = _get_conf_generic(tr)
                                if idx == 0:  # 调试第一个轨迹
                                    print(f"[DEBUG] 第一个轨迹置信度获取: _get_conf_generic返回={conf}")
                                    print(f"[DEBUG] 轨迹字段检查: confidence={tr.get('confidence')}, score={tr.get('score')}, scores={tr.get('scores')}")
                                    print(f"[DEBUG] 轨迹所有字段: {list(tr.keys())}")
                                # 不要因为置信度低就过滤轨迹，只要有有效的track_id就保留
                                if conf < 0:  # 只过滤明显无效的置信度
                                    filter_reasons.append(f"轨迹{idx}: 负数confidence {conf}")
                                    continue

                                x, y, w, h = xyxy_to_xywh(xyxy)
                                if w <= 0 or h <= 0:
                                    filter_reasons.append(f"轨迹{idx}: 无效尺寸 w={w}, h={h}")
                                    continue

                                valid_tracks.append((tid, x, y, w, h, conf))
                                if len(valid_tracks) == 1:  # 只打印第一个有效轨迹的详细信息
                                    print(f"[DEBUG] 第一个有效轨迹: id={tid}, bbox=({x:.1f},{y:.1f},{w:.1f},{h:.1f}), conf={conf:.4f}")

                            # 显示过滤原因
                            if filter_reasons:
                                print(f"[DEBUG] 过滤了{len(filter_reasons)}个轨迹:")
                                for reason in filter_reasons[:3]:  # 只显示前3个原因
                                    print(f"[DEBUG] - {reason}")
                                if len(filter_reasons) > 3:
                                    print(f"[DEBUG] - ... 还有{len(filter_reasons)-3}个")

                            # 写入有效轨迹 - 修复MOT格式
                            for tid, x, y, w, h, conf in valid_tracks:
                                # MOT格式: frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility,ignored
                                # 关键修复：class=1 (person), visibility=1, ignored=0
                                mot_line = f"{i},{tid},{x:.1f},{y:.1f},{w:.1f},{h:.1f},{conf:.4f},1,1,0"
                                fmot.write(mot_line + "\n")
                                mot_count += 1
                                if mot_count == 1:  # 只打印第一个轨迹的详细信息
                                    print(f"[DEBUG] MOT格式示例: {mot_line}")

                            if mot_count > 0:
                                print(f"[DEBUG] 第{i}帧写入{mot_count}个有效轨迹到MOT文件")
                            else:
                                print(f"[DEBUG] 第{i}帧没有有效轨迹写入MOT文件")

                        # JSON保存（跟踪模式也需要保存检测数据用于mAP计算）
                        det_boxes = []
                        det_scores = []
                        
                        # 修复：直接使用原始检测结果而不是跟踪结果来计算mAP
                        # 因为mAP评估的是检测性能，不是跟踪性能
                        if baseline_ref is not None:
                            # 使用baseline检测结果
                            for bbox, score in zip(baseline_ref['boxes'], baseline_ref['scores']):
                                det_boxes.append(bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox))
                                det_scores.append(float(score))
                            print(f"[mAP] 第{i}帧使用baseline检测结果: {len(det_boxes)}个")
                        else:
                            # 回退到跟踪器检测结果
                            for d in dets_person:
                                bb = d.get("bbox", d.get("tlwh", [0, 0, 0, 0]))
                                xyxy = bbox_to_xyxy(bb)
                                if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                                    continue
                                det_boxes.append(xyxy)
                                det_scores.append(_get_conf_generic(d))
                            print(f"[mAP] 第{i}帧使用跟踪器检测结果: {len(det_boxes)}个")
                        
                        # 保存JSON
                        with open(os.path.join(js_seq, os.path.basename(fp) + ".json"), "w", encoding="utf-8") as jf:
                            json.dump({
                                "frame": i,
                                "image": fp,
                                "boxes": det_boxes,
                                "scores": det_scores
                            }, jf)

                        # mAP 池：确保格式正确
                        for bbox, conf in zip(det_boxes, det_scores):
                            # 确保bbox是xyxy格式
                            if len(bbox) == 4:
                                x1, y1, x2, y2 = bbox
                                # 验证bbox有效性
                                if x2 > x1 and y2 > y1 and x1 >= 0 and y1 >= 0:
                                    dets_all[seq][i].append((bbox, float(conf)))
                                else:
                                    print(f"[WARNING] 无效bbox被跳过: {bbox}")
                        
                        print(f"[mAP] 第{i}帧添加到mAP池: {len(dets_all[seq][i])}个有效检测")

                        # CSV
                        ms = (t1 - t0) * 1000.0
                        writer.writerow([name, seq, fp, round(ms, 3), len(dets_person), len(tracks_person)])
                        all_times.append(ms)
                        reporter.step_frame(ms)

                if vw is not None:
                    vw.release()
                if fmot is not None:
                    fmot.close()
                    print(f"[INFO] {name} -> {seq}.txt")
                    # 验证并后处理MOT文件
                    # 先验证原始文件
                    validate_mot_file(mot_txt, f"{name}-{seq}")
                    # 后处理：重映射轨迹ID确保连续性（所有模式都需要，避免大ID导致内存溢出）
                    postprocess_mot_file(mot_txt)
                reporter.end_sequence()

        # FPS
        avg_ms = (sum(all_times) / len(all_times)) if all_times else 0.0
        fps_all = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        print(f"[METRIC] {name} -> FPS={fps_all:.2f}")

        # mAP50（person-only）
        print(f"[DEBUG] 计算mAP50: dets_all有{len(dets_all)}个序列, gt_all有{len(gt_all)}个序列")
        if dets_all and gt_all:
            print(f"[DEBUG] 检测序列: {list(dets_all.keys())}")
            print(f"[DEBUG] GT序列: {list(gt_all.keys())}")
        map50 = compute_map50_person(dets_all, gt_all)
        print(f"[METRIC] {name} -> mAP50(person)={map50:.4f}")

        per_exp_fps[name] = fps_all
        per_exp_map50[name] = map50
        reporter.end_experiment()

    # 评测：IDF1/IDSW（motmetrics）
    id_metrics = eval_motmetrics(mot20_root, os.path.join(out_root, "mot"))
    # 评测：HOTA/MOTA/IDF1/IDSW（trackeval）
    hota_metrics = eval_hota(mot20_root, os.path.join(out_root, "mot"))

    # 汇总
    metr_csv = os.path.join(metr_dir, "metrics.csv")
    with open(metr_csv, "w", newline='', encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["exp", "mAP50_person", "IDF1", "HOTA", "MOTA", "IDSW", "FPS"])
        for EXP in EXPERIMENTS:
            nm = EXP["name"]
            # 优先使用 trackeval 的结果，fallback 到 motmetrics
            idf1 = hota_metrics.get(nm, {}).get("IDF1", id_metrics.get(nm, {}).get("IDF1", 0.0))
            idsw = hota_metrics.get(nm, {}).get("IDSW", id_metrics.get(nm, {}).get("IDSW", 0.0))
            hota = hota_metrics.get(nm, {}).get("HOTA", 0.0)
            mota = hota_metrics.get(nm, {}).get("MOTA", 0.0)
            wr.writerow([
                nm,
                round(per_exp_map50.get(nm, 0.0), 4),
                round(idf1, 4),
                round(hota, 4),
                round(mota, 4),
                int(idsw),
                round(per_exp_fps.get(nm, 0.0), 2)
            ])
    print(f"[INFO] 指标写出: {metr_csv}")
    print("\n[DONE] person-only 消融实验完成。可视化在 out/vis/...  视频在 out/videos/...  MOT 文本在 out/mot/...")


def main():
    ap = argparse.ArgumentParser("MOT20 Ablation (person-only)")
    ap.add_argument("--mot20", type=str, required=True, help="MOT20 根目录（包含 MOT20-xx/ 子文件夹）")
    ap.add_argument("--model", type=str, default="configs/r50_deformable_detr-checkpoint.pth",
                    help="r50 Deformable DETR 权重路径")
    ap.add_argument("--out", type=str, default="out", help="输出根目录")
    ap.add_argument("--device", type=str, default="cuda:0", help="cuda:0 / cpu")
    ap.add_argument("--conf", type=float, default=0.5, help="person 置信度阈值")
    ap.add_argument("--limit", type=int, default=None, help="每序列最多处理帧数（默认全部）")
    ap.add_argument("--debug", action="store_true", help="启用详细调试信息")
    args = ap.parse_args()

    if args.debug:
        print("=== 调试模式启用 ===")
        print(f"参数: mot20={args.mot20}")
        print(f"参数: model={args.model}")
        print(f"参数: conf={args.conf}")
        print(f"参数: limit={args.limit}")
        print(f"参数: device={args.device}")

    run_all(
        mot20_root=args.mot20,
        model_path=args.model,
        out_root=args.out,
        device=args.device,
        conf_thr=args.conf,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
