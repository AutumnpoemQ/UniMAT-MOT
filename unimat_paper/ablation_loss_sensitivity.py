# -*- coding: utf-8 -*-
"""
实验 2：辅助损失权重敏感性分析（L_TC / L_motion）
==================================================
架构：检测 → 缓存 → 训练/评估 三阶段完全分离

Phase 1: GPU 检测，预缓存所有帧的检测结果（boxes + scores）
Phase 2: CPU 训练，对每组 (λ_TC, λ_motion) 在线训练注意力模块
Phase 3: CPU 评估，使用缓存的检测结果推理并计算 IDF1/HOTA/MOTA

关键：训练/评估阶段零 CUDA 调用，从根本上避免 CUDA 兼容性问题。

用法:
  conda activate dert
  cd D:\\YOLOv12\\detr\\unimat_paper
  python ablation_loss_sensitivity.py ^
    --mot20 "F:\\迅雷下载\\COCO2017\\MOT20\\MOT20\\train" ^
    --model "D:\\YOLOv12\\detr\\configs\\r50_deformable_detr-checkpoint.pth" ^
    --out out_loss_sensitivity ^
    --epochs 3 ^
    --limit 100
"""

import os, sys, csv, time, argparse, json, copy, gc
import numpy as np
from collections import defaultdict, deque
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# 路径设置
_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_this_dir)
sys.path.insert(0, _this_dir)
sys.path.append(_parent_dir)

from joint_detection_tracking_model import (
    TemporalSelfAttention, CrossModalAttention, MotionAwareAttention,
    AttentionFusionNetwork, MotionDecomposition, MotionEncoder,
    MotionPriorRegulation, CAKalmanFilter, MotionRegressorMLP,
)
from joint_losses import (
    UncertaintyGuidedGatingLoss, EntropyRegularizationLoss,
    TemporalConsistencyLoss, MotionRegressionLoss,
)

# 评估工具（不触发 IntegratedTrackingSystem 的导入链）
from ablation_mot20 import (
    find_sequences, DeformableDETRDetector,
    load_gt_person_boxes, compute_map50_person,
    bbox_to_xyxy, xyxy_to_xywh,
    ensure_dir, validate_mot_file, postprocess_mot_file,
    simple_mot_evaluation,
)


# ============================================================
# Sweep 配置
# ============================================================
LAMBDA_TC_VALUES = [0.05, 0.1, 0.2]
LAMBDA_MOTION_VALUES = [0.01, 0.05, 0.1]
FIXED_LAMBDA_UG = 0.1
FIXED_LAMBDA_ENT = 0.01


def build_sweep_configs():
    configs = []
    for ltc in LAMBDA_TC_VALUES:
        for lm in LAMBDA_MOTION_VALUES:
            configs.append({
                "name": f"tc{ltc}_mot{lm}",
                "desc": f"λ_TC={ltc}, λ_motion={lm}",
                "lambda_ug": FIXED_LAMBDA_UG,
                "lambda_ent": FIXED_LAMBDA_ENT,
                "lambda_tc": ltc,
                "lambda_motion": lm,
            })
    return configs


# ============================================================
# Phase 1: 检测预缓存
# ============================================================
def precache_detections(detector, seq2frames, limit):
    """在 GPU 上预缓存所有帧的检测结果。

    此函数执行完后，检测器可以被释放以回收显存。
    训练和评估阶段不再调用任何 CUDA 操作。

    Returns:
        cache: {seq: [(boxes_np, scores_np, image_path), ...]}
    """
    print("\n[Phase 1] 预缓存检测结果 (GPU)...")
    cache = {}
    total_dets = 0
    total_frames = 0

    for seq, frames in seq2frames.items():
        seq_frames = frames[:limit] if limit else frames
        seq_cache = []
        t0 = time.perf_counter()

        for i, fp in enumerate(seq_frames):
            img = Image.open(fp).convert('RGB')
            with torch.no_grad():
                det = detector.detect_person_only(img)
            boxes = det.get('boxes', np.zeros((0, 4), dtype=np.float32))
            scores = det.get('scores', np.zeros(0, dtype=np.float32))
            # 确保是 numpy（CPU 内存）
            if hasattr(boxes, 'cpu'):
                boxes = boxes.cpu().numpy()
            if hasattr(scores, 'cpu'):
                scores = scores.cpu().numpy()
            seq_cache.append((boxes.copy(), scores.copy(), fp))
            total_dets += len(boxes)

        cache[seq] = seq_cache
        total_frames += len(seq_cache)
        dt = time.perf_counter() - t0
        print(f"  {seq}: {len(seq_cache)} 帧, "
              f"{total_dets} 检测, {dt:.1f}s")

    print(f"  总计: {total_frames} 帧, {total_dets} 检测")
    return cache


def extract_appearance_batch(appearance_net, image_bgr, boxes, d_model):
    """从一帧图像中提取所有检测框的外观特征（CPU）。

    Returns:
        feats: [N, D] numpy array
    """
    feats = []
    for (x1, y1, x2, y2) in boxes:
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = max(0, int(x2)), max(0, int(y2))
        if x2i <= x1i or y2i <= y1i:
            feats.append(np.zeros(d_model, dtype=np.float32))
            continue
        crop = cv2.resize(image_bgr[y1i:y2i, x1i:x2i], (64, 64))
        tensor = torch.from_numpy(crop).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        with torch.no_grad():
            f = appearance_net(tensor)
        feats.append(f.squeeze(0).detach().numpy())
    if not feats:
        return np.zeros((0, d_model), dtype=np.float32)
    return np.array(feats, dtype=np.float32)


# ============================================================
# 轻量级 Tracker
# ============================================================
class LightTrack:
    _next_id = 1

    def __init__(self, bbox_xyxy, feature, confidence):
        self.track_id = LightTrack._next_id
        LightTrack._next_id += 1
        self.bbox = list(bbox_xyxy)
        self.feature = feature  # numpy
        self.confidence = confidence
        self.hits = 1
        self.time_since_update = 0
        cx = (bbox_xyxy[0] + bbox_xyxy[2]) / 2.0
        cy = (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0
        self.mean = np.array([cx, cy, 0.0, 0.0, 0.0, 0.0])
        self.covariance = np.eye(6) * 10.0
        self.confirmed = False

    def update(self, bbox, feature, confidence):
        old_cx = (self.bbox[0] + self.bbox[2]) / 2.0
        old_cy = (self.bbox[1] + self.bbox[3]) / 2.0
        self.bbox = list(bbox)
        self.feature = feature
        self.confidence = confidence
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.mean[2] = cx - old_cx
        self.mean[3] = cy - old_cy
        self.mean[0] = cx
        self.mean[1] = cy
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= 2:
            self.confirmed = True

    def predict(self):
        self.mean[0] += self.mean[2]
        self.mean[1] += self.mean[3]
        self.time_since_update += 1


class LightTracker:
    def __init__(self, max_age=15, iou_thr=0.3):
        self.tracks = []
        self.max_age = max_age
        self.iou_thr = iou_thr
        LightTrack._next_id = 1

    def reset(self):
        self.tracks = []
        LightTrack._next_id = 1

    @staticmethod
    def _iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
        ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
        return inter / (aa + ab - inter + 1e-8)

    def update(self, boxes, features, scores):
        for t in self.tracks:
            t.predict()
        N = len(boxes)
        M = len(self.tracks)
        matched_d = set()
        matched_t = set()
        if M > 0 and N > 0:
            iou_mat = np.zeros((N, M))
            for i in range(N):
                for j in range(M):
                    iou_mat[i, j] = self._iou(boxes[i], self.tracks[j].bbox)
            for _ in range(min(N, M)):
                best = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                if iou_mat[best] < self.iou_thr:
                    break
                i, j = best
                self.tracks[j].update(boxes[i], features[i], scores[i])
                matched_d.add(i)
                matched_t.add(j)
                iou_mat[i, :] = -1
                iou_mat[:, j] = -1
        for i in range(N):
            if i not in matched_d:
                self.tracks.append(LightTrack(boxes[i], features[i], scores[i]))
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return self.tracks


# ============================================================
# 注意力模块集合（全 CPU）
# ============================================================
class AttentionModules:
    def __init__(self, d_model=512):
        self.d_model = d_model
        self.appearance_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(256, d_model), nn.ReLU(True),
            nn.Dropout(0.2), nn.Linear(d_model, d_model),
        )
        self.tsa = TemporalSelfAttention(d_model=d_model)
        self.cma = CrossModalAttention(d_model=d_model)
        self.motion_decomp = MotionDecomposition()
        self.motion_enc = MotionEncoder(input_dim=4, output_dim=128)
        self.maa = MotionAwareAttention(feat_dim=d_model, motion_enc_dim=128)
        self.afn = AttentionFusionNetwork(d_model=d_model)
        self.motion_reg = MotionPriorRegulation()
        self.motion_mlp = MotionRegressorMLP(d_model=d_model)
        self.seq_len = 10
        self.track_memory = defaultdict(lambda: deque(maxlen=10))

    def modules_list(self):
        return [self.appearance_extractor, self.tsa, self.cma,
                self.motion_enc, self.maa, self.afn, self.motion_mlp]

    def all_params(self):
        p = []
        for m in self.modules_list():
            p.extend(m.parameters())
        return p

    def train_mode(self):
        for m in self.modules_list(): m.train()

    def eval_mode(self):
        for m in self.modules_list(): m.eval()

    def save_snapshot(self):
        return {i: copy.deepcopy(m.state_dict())
                for i, m in enumerate(self.modules_list())}

    def load_snapshot(self, snap):
        for i, m in enumerate(self.modules_list()):
            m.load_state_dict(snap[i])

    def reset_memory(self):
        self.track_memory.clear()


# ============================================================
# Phase 2: 单帧训练（全 CPU，零 CUDA）
# ============================================================
def train_one_frame(mods, boxes, scores, image_path, tracker, prev_afn,
                    optimizer, lam_ug, lam_ent, lam_tc, lam_mot):
    """完全在 CPU 上的训练步骤。boxes/scores 来自预缓存。"""
    N = len(boxes)
    D = mods.d_model
    L = mods.seq_len

    if N == 0:
        tracker.update([], [], [])
        return {"total": 0.0}, prev_afn

    # 外观特征（训练用，需要梯度）
    # cv2.imread 不支持非 ASCII 路径，使用 imdecode 绕过
    img_bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        img_pil = Image.open(image_path).convert('RGB')
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # 用 no_grad 提取特征供 tracker（numpy）
    feats_np = extract_appearance_batch(
        mods.appearance_extractor, img_bgr, boxes, D)

    # 更新 tracker
    box_list = boxes.tolist() if hasattr(boxes, 'tolist') else [list(b) for b in boxes]
    score_list = scores.tolist() if hasattr(scores, 'tolist') else list(scores)
    tracker.update(box_list, feats_np, score_list)

    active = [t for t in tracker.tracks if t.confirmed]
    M = len(active)
    if M == 0:
        return {"total": 0.0}, prev_afn

    # ===== 训练前向（需要梯度） =====
    mods.train_mode()
    optimizer.zero_grad()

    # 为活跃轨迹更新记忆
    for t in active:
        mods.track_memory[t.track_id].append(
            torch.tensor(t.feature, dtype=torch.float32))

    # 提取训练用特征（需要梯度）
    det_feats = []
    for idx, t in enumerate(active):
        bb = t.bbox
        x1i, y1i = max(0, int(bb[0])), max(0, int(bb[1]))
        x2i, y2i = max(0, int(bb[2])), max(0, int(bb[3]))
        if x2i <= x1i or y2i <= y1i:
            det_feats.append(torch.zeros(D))
            continue
        crop = cv2.resize(img_bgr[y1i:y2i, x1i:x2i], (64, 64))
        t_in = torch.from_numpy(crop).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        f = mods.appearance_extractor(t_in)  # 需要梯度
        det_feats.append(f.squeeze(0))
    det_features = torch.stack(det_feats)

    # TSA
    z_T_list = []
    for t in active:
        mem = list(mods.track_memory.get(t.track_id, []))
        X = torch.zeros(1, L, D)
        mask = torch.ones(1, L, dtype=torch.bool)
        T_len = len(mem)
        for j in range(min(T_len, L)):
            X[0, L - min(T_len, L) + j] = mem[-(min(T_len, L) - j)]
            mask[0, L - min(T_len, L) + j] = False
        out = mods.tsa(X, padding_mask=mask)
        z_T_list.append(out[0, -1, :])
    z_T = torch.stack(z_T_list)

    # CMA
    z_C_raw = mods.cma(det_features.unsqueeze(0), z_T.unsqueeze(0))
    z_C = z_C_raw.squeeze(0).mean(dim=0, keepdim=True).expand(M, -1)

    # MAA
    z_M_list = []
    for idx, t in enumerate(active):
        ms = torch.tensor(t.mean[:4], dtype=torch.float32).unsqueeze(0)
        md = mods.motion_decomp(ms)
        me = mods.motion_enc(md)
        z_m = mods.maa(z_T_list[idx].unsqueeze(0), me)
        z_M_list.append(z_m.squeeze(0))
    z_M = torch.stack(z_M_list)

    # 不确定性
    u_det = 1.0 - torch.tensor([t.confidence for t in active])
    u_occ = torch.zeros(M)
    u_mot = torch.tensor([float(np.trace(t.covariance)) for t in active])
    omega = mods.motion_reg(u_occ, u_mot)
    z_M_reg = z_M * omega.unsqueeze(-1)

    # AFN
    z_AFN, gates = mods.afn(z_T, z_C, z_M_reg, u_det, u_occ, u_mot)

    # ===== 损失计算 =====
    total = torch.tensor(0.0, requires_grad=True)
    ld = {}

    l_ug = UncertaintyGuidedGatingLoss()(gates, u_det, u_occ, u_mot)
    ld['L_UG'] = l_ug.item()
    total = total + lam_ug * l_ug

    l_ent = EntropyRegularizationLoss()(gates)
    ld['L_Ent'] = l_ent.item()
    total = total + lam_ent * l_ent

    prev_f = torch.zeros_like(z_AFN)
    vmask = torch.zeros(M, dtype=torch.bool)
    ids = [t.track_id for t in active]
    for idx, tid in enumerate(ids):
        if tid in prev_afn:
            prev_f[idx] = prev_afn[tid]
            vmask[idx] = True
    if vmask.sum() > 0:
        l_tc = TemporalConsistencyLoss(0.07)(z_AFN, prev_f, vmask)
        ld['L_TC'] = l_tc.item()
        total = total + lam_tc * l_tc
    else:
        ld['L_TC'] = 0.0

    v_valid = torch.zeros(M, dtype=torch.bool)
    gt_vel = torch.zeros(M, 2)
    for idx, t in enumerate(active):
        if t.track_id in prev_afn and t.time_since_update == 0:
            v_valid[idx] = True
            gt_vel[idx, 0] = t.mean[2]
            gt_vel[idx, 1] = t.mean[3]
    if v_valid.sum() > 0:
        fd = torch.zeros(M, D)
        for idx, tid in enumerate(ids):
            if v_valid[idx] and tid in prev_afn:
                fd[idx] = z_AFN[idx] - prev_afn[tid]
        pv = mods.motion_mlp(fd)
        l_m = MotionRegressionLoss()(pv, gt_vel, v_valid)
        ld['L_motion'] = l_m.item()
        total = total + lam_mot * l_m
    else:
        ld['L_motion'] = 0.0

    new_prev = {ids[i]: z_AFN[i].detach().clone() for i in range(M)}

    ld['total'] = total.item()
    if total.requires_grad and total.item() > 0:
        total.backward()
        torch.nn.utils.clip_grad_norm_(mods.all_params(), 1.0)
        optimizer.step()

    return ld, new_prev


# ============================================================
# Phase 3: 评估（全 CPU，用预缓存）
# ============================================================
def evaluate_with_cache(mods, cache, mot20_root, out_root, gt_all, name):
    """使用预缓存的检测结果进行跟踪评估。零 CUDA 调用。"""
    mods.eval_mode()
    mods.reset_memory()
    tracker = LightTracker()
    pred_dir = ensure_dir(os.path.join(out_root, "mot", name))
    dets_all = defaultdict(lambda: defaultdict(list))

    for seq, seq_cache in cache.items():
        tracker.reset()
        mods.reset_memory()
        mot_txt = os.path.join(pred_dir, f"{seq}.txt")

        with open(mot_txt, "w", encoding="utf-8") as fmot:
            for i, (boxes, scores, fp) in enumerate(seq_cache, 1):
                N = len(boxes)
                if N > 0:
                    # cv2.imread 不支持非 ASCII 路径，使用 imdecode 绕过
                    img_bgr = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        img_pil = Image.open(fp).convert('RGB')
                        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                    feats = extract_appearance_batch(
                        mods.appearance_extractor, img_bgr, boxes, mods.d_model)
                    bl = boxes.tolist() if hasattr(boxes, 'tolist') else [list(b) for b in boxes]
                    sl = scores.tolist() if hasattr(scores, 'tolist') else list(scores)
                    tracker.update(bl, feats, sl)
                else:
                    tracker.update([], [], [])

                for t in tracker.tracks:
                    if not t.confirmed:
                        continue
                    bb = t.bbox
                    x, y, w, h = bb[0], bb[1], bb[2]-bb[0], bb[3]-bb[1]
                    if w > 0 and h > 0:
                        fmot.write(f"{i},{t.track_id},{x:.1f},{y:.1f},"
                                   f"{w:.1f},{h:.1f},{t.confidence:.4f},1,1,0\n")

                for bbox, sc in zip(boxes, scores):
                    bb = bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox)
                    dets_all[seq][i].append((bb, float(sc)))

        validate_mot_file(mot_txt, f"{name}-{seq}")
        postprocess_mot_file(mot_txt)

    map50 = compute_map50_person(dets_all, gt_all)
    seqs = list(cache.keys())
    mot_r = simple_mot_evaluation(mot20_root, pred_dir, seqs)

    return {
        "mAP50": round(map50, 4),
        "IDF1": round(mot_r.get("IDF1", 0.0), 4),
        "HOTA": round(mot_r.get("HOTA", 0.0), 4),
        "MOTA": round(mot_r.get("MOTA", 0.0), 4),
        "IDSW": int(mot_r.get("IDSW", 0)),
    }


# ============================================================
# 单组实验
# ============================================================
def run_experiment(cfg, cache, mot20_root, mods, snap, out_root,
                   gt_all, n_epochs):
    name = cfg["name"]
    print(f"\n{'='*60}")
    print(f"  {name}: λ_TC={cfg['lambda_tc']}, λ_motion={cfg['lambda_motion']}")
    print(f"{'='*60}")

    mods.load_snapshot(snap)
    mods.reset_memory()

    opt = optim.AdamW(mods.all_params(), lr=1e-4, weight_decay=1e-4)
    all_losses = []
    tracker = LightTracker()

    for epoch in range(1, n_epochs + 1):
        ep_losses = []
        t0 = time.perf_counter()

        for seq, seq_cache in cache.items():
            tracker.reset()
            mods.reset_memory()
            prev_afn = {}
            print(f"    Epoch {epoch}/{n_epochs}, {seq}: "
                  f"{len(seq_cache)} 帧", end="", flush=True)

            for boxes, scores, fp in seq_cache:
                ld, prev_afn = train_one_frame(
                    mods, boxes, scores, fp, tracker, prev_afn, opt,
                    cfg['lambda_ug'], cfg['lambda_ent'],
                    cfg['lambda_tc'], cfg['lambda_motion'])
                ep_losses.append(ld.get('total', 0.0))

            avg = np.mean(ep_losses[-len(seq_cache):])
            print(f" → loss={avg:.6f}")

        all_losses.extend(ep_losses)
        print(f"    Epoch {epoch}: avg={np.mean(ep_losses):.6f}, "
              f"time={time.perf_counter()-t0:.1f}s")

    # 评估
    print(f"  [评估]...")
    ev = evaluate_with_cache(mods, cache, mot20_root, out_root, gt_all, name)

    avg_loss = np.mean(all_losses) if all_losses else 0.0
    result = {
        "name": name, "desc": cfg["desc"],
        "lambda_tc": cfg["lambda_tc"],
        "lambda_motion": cfg["lambda_motion"],
        "lambda_ug": cfg["lambda_ug"],
        "lambda_ent": cfg["lambda_ent"],
        **ev,
        "avg_train_loss": round(avg_loss, 6),
        "n_epochs": n_epochs,
    }

    print(f"  → IDF1={result['IDF1']:.4f}, HOTA={result['HOTA']:.4f}, "
          f"MOTA={result['MOTA']:.4f}, IDSW={result['IDSW']}")
    return result


# ============================================================
# 主流程
# ============================================================
def run_all(mot20_root, model_path, out_root, device, conf_thr,
            n_epochs, limit):
    print(f"[INFO] PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name()}")
        f, t = torch.cuda.mem_get_info()
        print(f"[INFO] 显存: {f/1024**3:.1f}GB / {t/1024**3:.1f}GB")

    seq2frames = find_sequences(mot20_root)
    if not seq2frames:
        print(f"[ERROR] 未发现序列: {mot20_root}"); return
    for s, fr in seq2frames.items():
        print(f"  {s}: {len(fr)} 帧")

    gt_root = mot20_root
    if not os.path.exists(os.path.join(mot20_root, "MOT20-01")):
        p = os.path.dirname(mot20_root)
        if os.path.exists(os.path.join(p, "MOT20-01")):
            gt_root = p
    gt_all = load_gt_person_boxes(gt_root)
    print(f"[INFO] GT 序列: {len(gt_all)}")

    # ===== Phase 1: 检测预缓存 =====
    print("[INFO] 加载检测器...")
    device_str = device if torch.cuda.is_available() else "cpu"
    detector = DeformableDETRDetector(model_path, conf_thr=conf_thr,
                                      device=device_str)
    cache = precache_detections(detector, seq2frames, limit)

    # 释放检测器，回收 GPU 显存
    print("[INFO] 释放检测器...")
    del detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        f, _ = torch.cuda.mem_get_info()
        print(f"[INFO] 释放后显存: {f/1024**3:.1f}GB")

    # ===== Phase 2+3: 训练 + 评估（全 CPU） =====
    print("[INFO] 创建注意力模块 (CPU)...")
    mods = AttentionModules(d_model=512)
    snap = mods.save_snapshot()

    configs = build_sweep_configs()
    all_results = []
    metr_dir = ensure_dir(os.path.join(out_root, "metrics"))

    print(f"\n{'='*60}")
    print(f"  敏感性分析: λ_TC={LAMBDA_TC_VALUES} × λ_motion={LAMBDA_MOTION_VALUES}")
    print(f"  固定 λ_UG={FIXED_LAMBDA_UG}, λ_Ent={FIXED_LAMBDA_ENT}")
    print(f"  {len(configs)} 组 × {n_epochs} epoch")
    print(f"{'='*60}")

    for idx, cfg in enumerate(configs, 1):
        print(f"\n[{idx}/{len(configs)}] {cfg['name']}")
        try:
            r = run_experiment(cfg, cache, mot20_root, mods, snap,
                             out_root, gt_all, n_epochs)
            all_results.append(r)
        except Exception as e:
            print(f"[ERROR] {cfg['name']}: {e}")
            import traceback; traceback.print_exc()
            all_results.append({
                "name": cfg["name"], "desc": cfg["desc"],
                "lambda_tc": cfg["lambda_tc"],
                "lambda_motion": cfg["lambda_motion"],
                "lambda_ug": cfg["lambda_ug"],
                "lambda_ent": cfg["lambda_ent"],
                "IDF1": 0, "HOTA": 0, "MOTA": 0, "IDSW": 0,
                "error": str(e),
            })
        _save_partial(all_results, metr_dir)

    _print_table(all_results)
    _save_csv(all_results, metr_dir)
    _save_json(all_results, metr_dir)
    _save_latex(all_results, metr_dir)
    _save_heatmap(all_results, metr_dir)
    print(f"\n[DONE] {metr_dir}")


# ============================================================
# 输出
# ============================================================
def _save_partial(r, d):
    with open(os.path.join(d, "partial.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)


def _print_table(results):
    print(f"\n{'='*80}")
    print(f"  敏感性分析结果")
    print(f"{'='*80}")
    print(f"  {'Name':<16} {'λ_TC':>5} {'λ_mot':>5}  "
          f"{'IDF1':>6} {'HOTA':>6} {'MOTA':>6} {'IDSW':>5} {'Loss':>9}")
    print(f"  {'-'*16} {'-'*5} {'-'*5}  {'-'*6} {'-'*6} {'-'*6} {'-'*5} {'-'*9}")
    for r in results:
        print(f"  {r['name']:<16} {r['lambda_tc']:>5.2f} {r['lambda_motion']:>5.2f}  "
              f"{r.get('IDF1',0):>6.4f} {r.get('HOTA',0):>6.4f} "
              f"{r.get('MOTA',0):>6.4f} {r.get('IDSW',0):>5} "
              f"{r.get('avg_train_loss',0):>9.5f}")
    print(f"{'='*80}")
    for m in ['IDF1', 'HOTA', 'MOTA']:
        v = [r.get(m, 0) for r in results if r.get(m, 0) > 0]
        if v:
            print(f"  {m}: μ={np.mean(v):.4f} σ={np.std(v):.4f} "
                  f"[{min(v):.4f}, {max(v):.4f}]")


def _save_csv(results, d):
    p = os.path.join(d, "loss_sensitivity.csv")
    with open(p, "w", newline='', encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "lambda_tc", "lambda_motion",
                     "IDF1", "HOTA", "MOTA", "IDSW", "mAP50",
                     "avg_train_loss", "n_epochs"])
        for r in results:
            w.writerow([r["name"], r["lambda_tc"], r["lambda_motion"],
                        r.get("IDF1",0), r.get("HOTA",0), r.get("MOTA",0),
                        r.get("IDSW",0), r.get("mAP50",0),
                        r.get("avg_train_loss",0), r.get("n_epochs",0)])
    print(f"[INFO] CSV: {p}")


def _save_json(results, d):
    p = os.path.join(d, "loss_sensitivity.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[INFO] JSON: {p}")


def _save_latex(results, d):
    p = os.path.join(d, "loss_sensitivity_table.tex")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Sensitivity analysis of $\\lambda_{\\mathrm{TC}}$ and "
                "$\\lambda_{\\mathrm{motion}}$ on MOT20 "
                "($\\lambda_{\\mathrm{UG}}\\!=\\!0.1$, "
                "$\\lambda_{\\mathrm{Ent}}\\!=\\!0.01$).}\n")
        f.write("\\label{tab:loss_sensitivity}\n")
        f.write("\\setlength{\\tabcolsep}{5pt}\n")
        f.write("\\renewcommand{\\arraystretch}{1.15}\n")
        f.write("\\begin{tabular}{cccccc}\n\\toprule\n")
        f.write("$\\lambda_{\\mathrm{TC}}$ & $\\lambda_{\\mathrm{motion}}$ & "
                "IDF1$\\uparrow$ & HOTA$\\uparrow$ & MOTA$\\uparrow$ & "
                "IDSW$\\downarrow$ \\\\\n\\midrule\n")
        for r in results:
            f.write(f"{r['lambda_tc']} & {r['lambda_motion']} & "
                    f"{r.get('IDF1',0):.4f} & {r.get('HOTA',0):.4f} & "
                    f"{r.get('MOTA',0):.4f} & {r.get('IDSW',0)} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\vspace{2pt}\n\\begin{minipage}{0.9\\linewidth}\n\\footnotesize\n")
        f.write("\\textit{Note:} All experiments share the same D-DETR backbone, "
                "trained for 3 short epochs on MOT20.\n")
        f.write("\\end{minipage}\n\\end{table}\n")
    print(f"[INFO] LaTeX: {p}")


def _save_heatmap(results, d):
    hm = {}
    for m in ["IDF1", "HOTA", "MOTA"]:
        mat = []
        for ltc in LAMBDA_TC_VALUES:
            row = []
            for lm in LAMBDA_MOTION_VALUES:
                v = 0.0
                for r in results:
                    if r["lambda_tc"] == ltc and r["lambda_motion"] == lm:
                        v = r.get(m, 0.0); break
                row.append(v)
            mat.append(row)
        hm[m] = {"rows": LAMBDA_TC_VALUES, "cols": LAMBDA_MOTION_VALUES,
                  "matrix": mat}
    p = os.path.join(d, "loss_sensitivity_heatmap.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(hm, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Heatmap: {p}")


def main():
    ap = argparse.ArgumentParser(description="辅助损失权重敏感性分析")
    ap.add_argument("--mot20", required=True)
    ap.add_argument("--model", default="configs/r50_deformable_detr-checkpoint.pth")
    ap.add_argument("--out", default="out_loss_sensitivity")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run_all(args.mot20, args.model, args.out, args.device, args.conf,
            args.epochs, args.limit)


if __name__ == "__main__":
    main()
