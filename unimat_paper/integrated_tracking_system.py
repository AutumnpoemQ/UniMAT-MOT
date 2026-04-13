# -*- coding: utf-8 -*-
"""
UniMAT 集成跟踪系统（论文对齐版）
==================================
替换所有虚假比例缩放为真实 PyTorch 注意力模块。
集成 TSA、CMA、MAA、AFN、CA-Kalman。
"""

import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from collections import deque, defaultdict
import torchvision.transforms as T

# 导入论文对齐的模块
from joint_detection_tracking_model import (
    TemporalSelfAttention, CrossModalAttention, MotionAwareAttention,
    AttentionFusionNetwork, MotionDecomposition, MotionEncoder,
    MotionPriorRegulation, CAKalmanFilter, compute_uncertainties
)

# 检测器
try:
    from ablation_mot20 import DeformableDETRDetector
except ImportError:
    try:
        from predict import DeformableDETRDetector
    except ImportError:
        DeformableDETRDetector = None


# ===================== 工具函数 =====================
def _tlwh_to_xywh(tlwh):
    t, l, w, h = tlwh
    return np.array([t + w / 2.0, l + h / 2.0, w, h], dtype=float)

def _xywh_to_tlwh(xywh):
    x, y, w, h = xywh
    return np.array([x - w / 2.0, y - h / 2.0, w, h], dtype=float)


# ===================== Detection =====================
class Detection:
    def __init__(self, tlwh, confidence, feature):
        self.tlwh = np.asarray(tlwh, dtype=float)
        self.confidence = float(confidence)
        self.feature = np.asarray(feature, dtype=float) if feature is not None else None
        self.class_id = None
        self.class_name = None


# ===================== Track =====================
class Track:
    def __init__(self, mean, covariance, track_id, n_init, max_age, feature=None, device='cpu'):
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.state = 'Tentative'
        self.features = deque(maxlen=100)
        if feature is not None:
            self.features.append(feature)
        self.n_init = n_init
        self.max_age = max_age
        self.device = device
        self.class_id = None
        self.class_name = None
        self.confidence = 0.5

    def to_tlwh(self):
        """从 CA-Kalman 6维状态 [x,y,...] 计算 tlwh"""
        x, y = self.mean[0], self.mean[1]
        # 使用存储的宽高
        w = getattr(self, '_width', 50.0)
        h = getattr(self, '_height', 100.0)
        return np.array([x - w / 2, y - h / 2, w, h])

    def is_confirmed(self): return self.state == 'Confirmed'
    def is_deleted(self): return self.state == 'Deleted'
    def is_tentative(self): return self.state == 'Tentative'

    def update(self, kf, detection):
        x1, y1, w, h = detection.tlwh
        cx, cy = x1 + w / 2, y1 + h / 2
        self.mean, self.covariance = kf.update(self.mean, self.covariance, np.array([cx, cy]))
        self._width = w
        self._height = h
        self.features.append(detection.feature)
        self.hits += 1
        self.time_since_update = 0
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = float(detection.confidence)
        if self.state == 'Tentative' and self.hits >= self.n_init:
            self.state = 'Confirmed'

    def mark_missed(self):
        if self.state == 'Tentative':
            self.state = 'Deleted'
        elif self.time_since_update > self.max_age:
            self.state = 'Deleted'

    def predict(self, kf):
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1


# ===================== NearestNeighborDistanceMetric =====================
class NearestNeighborDistanceMetric:
    def __init__(self, metric, matching_threshold, budget=None):
        self.matching_threshold = matching_threshold
        self.samples = {}

    def partial_fit(self, features, targets, active_targets):
        for f, t in zip(features, targets):
            self.samples.setdefault(t, deque(maxlen=100)).append(f)

    def distance(self, features, targets):
        cost = np.zeros((len(features), len(targets)), dtype=float)
        for i, feat in enumerate(features):
            for j, t in enumerate(targets):
                if t in self.samples and len(self.samples[t]) > 0:
                    ref = np.mean(np.vstack(self.samples[t]), axis=0)
                    d = np.linalg.norm(feat - ref)
                else:
                    d = 1.0
                cost[i, j] = d
        return cost


# ===================== Tracker (CA-Kalman) =====================
class Tracker:
    def __init__(self, metric, max_iou_distance=0.7, max_age=10, n_init=3, device='cpu'):
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.tracks = []
        self._next_id = 1
        self.kf = CAKalmanFilter()
        self.device = device

    def reset(self):
        self.tracks = []
        self._next_id = 1
        if hasattr(self.metric, 'samples'):
            self.metric.samples = {}

    def _calculate_iou(self, tlwh1, tlwh2):
        x1, y1, w1, h1 = tlwh1
        x2, y2, w2, h2 = tlwh2
        box1 = [x1, y1, x1 + w1, y1 + h1]
        box2 = [x2, y2, x2 + w2, y2 + h2]
        inter_x1, inter_y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
        inter_x2, inter_y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0
        inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        union = w1*h1 + w2*h2 - inter
        return inter / (union + 1e-8)

    def predict(self):
        for t in self.tracks:
            t.predict(self.kf)

    def update(self, detections):
        confirmed = [t for t in self.tracks if not t.is_deleted()]
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(range(len(confirmed)))

        if len(confirmed) > 0 and len(detections) > 0:
            iou_cost = np.zeros((len(detections), len(confirmed)), dtype=float)
            for i, det in enumerate(detections):
                for j, track in enumerate(confirmed):
                    iou = self._calculate_iou(det.tlwh, track.to_tlwh())
                    iou_cost[i, j] = 1.0 - iou

            features = np.array([d.feature for d in detections])
            targets = [t.track_id for t in confirmed]
            appearance_cost = self.metric.distance(features, targets)
            combined_cost = 0.7 * iou_cost + 0.3 * appearance_cost

            matches = []
            for i in range(combined_cost.shape[0]):
                if i not in unmatched_dets:
                    continue
                best_j, best_cost = -1, float('inf')
                for j in range(combined_cost.shape[1]):
                    if j not in unmatched_tracks:
                        continue
                    if combined_cost[i, j] < best_cost and combined_cost[i, j] < self.max_iou_distance:
                        best_cost = combined_cost[i, j]
                        best_j = j
                if best_j != -1:
                    matches.append((i, best_j))
                    unmatched_dets.remove(i)
                    unmatched_tracks.remove(best_j)

            for det_idx, track_idx in matches:
                confirmed[track_idx].update(self.kf, detections[det_idx])

        for i in unmatched_dets:
            x1, y1, w, h = detections[i].tlwh
            cx, cy = x1 + w / 2, y1 + h / 2
            mean, cov = self.kf.initiate(np.array([cx, cy]))
            t = Track(mean, cov, self._next_id, self.n_init, self.max_age,
                      detections[i].feature, device=self.device)
            t._width = w
            t._height = h
            t.class_id = detections[i].class_id
            t.class_name = detections[i].class_name
            t.confidence = float(detections[i].confidence)
            self.tracks.append(t)
            self._next_id += 1

        for t in self.tracks:
            if t.time_since_update > 0:
                t.mark_missed()

        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        feats, tgts = [], []
        for t in self.tracks:
            if len(t.features) > 0:
                feats.append(np.mean(np.vstack(t.features), axis=0))
                tgts.append(t.track_id)
        if feats:
            self.metric.partial_fit(feats, tgts, active_targets)


# ===================== 主系统 =====================
class IntegratedTrackingSystem:
    def __init__(self, detr_model_path, device='cuda:0', conf_thr=0.5,
                 max_age=30, nn_budget=100, max_cosine_distance=0.4,
                 confidence_threshold=None, fusion_mode="concat", **kwargs):
        if confidence_threshold is not None:
            conf_thr = confidence_threshold

        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.conf_thr = float(conf_thr)
        self.fusion_mode = fusion_mode
        self.d_model = 256

        # 检测器（兼容 ablation_mot20.py 的 conf_thr 和 predict.py 的 confidence_threshold）
        if DeformableDETRDetector is not None:
            try:
                self.detector = DeformableDETRDetector(
                    model_path=detr_model_path, conf_thr=self.conf_thr, device=self.device)
            except TypeError:
                self.detector = DeformableDETRDetector(
                    model_path=detr_model_path, confidence_threshold=self.conf_thr, device=self.device)
            self.use_ablation_detector = True
        else:
            raise RuntimeError("无法导入 DeformableDETRDetector")

        self.LABELS = getattr(self.detector, "labels", None)

        # ========== 真实 PyTorch 注意力模块（替换虚假比例缩放）==========
        self.appearance_dim = 512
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
            nn.Linear(256, self.appearance_dim), nn.ReLU(True),
            nn.Dropout(0.2), nn.Linear(self.appearance_dim, self.appearance_dim),
        ).to(self.device)
        self.appearance_extractor.eval()

        # 真实注意力模块
        self.tsa_module = TemporalSelfAttention(d_model=self.appearance_dim).to(self.device)
        self.cma_module = CrossModalAttention(d_model=self.appearance_dim).to(self.device)
        self.motion_decomposition = MotionDecomposition()
        self.motion_encoder = MotionEncoder(input_dim=4, output_dim=128).to(self.device)
        self.maa_module = MotionAwareAttention(
            feat_dim=self.appearance_dim, motion_enc_dim=128).to(self.device)
        self.afn_module = AttentionFusionNetwork(
            d_model=self.appearance_dim).to(self.device)
        self.motion_regulation = MotionPriorRegulation()

        # 轨迹记忆库（论文 Eq.6）
        self.sequence_length = 10
        self.track_memory = defaultdict(lambda: deque(maxlen=self.sequence_length))
        self.track_kalman_covs = {}

        # Tracker (CA-Kalman)
        metric = NearestNeighborDistanceMetric("cosine", max_cosine_distance, nn_budget)
        self.tracker = Tracker(metric, max_iou_distance=0.5, max_age=15, n_init=2, device=self.device)

        self.frame_id = 0
        self.colors = [(36, 255, 12), (255, 0, 0), (0, 0, 255)]
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # 功能开关
        self.use_lstm = False
        self.use_temporal_attn = False
        self.use_cross_modal_attn = False
        self.use_motion_aware_gate = False
        self.use_afn = False
        self.cost_consistency = False

        # 推理模式
        self.tsa_module.eval()
        self.cma_module.eval()
        self.maa_module.eval()
        self.afn_module.eval()

    # ---------- 外观特征提取 ----------
    def _extract_appearance_features(self, image, boxes):
        if isinstance(image, Image.Image):
            img_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            img_np = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        feats = []
        for (x1, y1, x2, y2) in boxes:
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            x1, x2 = max(0, min(x1, img_np.shape[1]-1)), max(0, min(x2, img_np.shape[1]-1))
            y1, y2 = max(0, min(y1, img_np.shape[0]-1)), max(0, min(y2, img_np.shape[0]-1))
            if x2 <= x1 or y2 <= y1:
                feats.append(np.zeros(self.appearance_dim, dtype=np.float32))
                continue
            crop = cv2.resize(img_np[y1:y2, x1:x2], (64, 64))
            tensor = torch.from_numpy(crop).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
            with torch.no_grad():
                f = self.appearance_extractor(tensor)
            feats.append(f.squeeze(0).cpu().numpy())

        if not feats:
            return np.zeros((0, self.appearance_dim), dtype=np.float32)
        return np.asarray(feats, dtype=np.float32)

    # ---------- 真实 TSA ----------
    @torch.no_grad()
    def _apply_real_tsa(self, feature, track_id):
        """为指定轨迹应用真实的 Transformer 时序自注意力。"""
        feat_tensor = torch.tensor(feature, dtype=torch.float32, device=self.device)
        self.track_memory[track_id].append(feat_tensor)

        L = self.sequence_length
        D = self.appearance_dim
        memory = list(self.track_memory[track_id])
        T = len(memory)

        X = torch.zeros(1, L, D, device=self.device)
        mask = torch.ones(1, L, dtype=torch.bool, device=self.device)
        for j in range(min(T, L)):
            X[0, L - min(T, L) + j, :] = memory[-(min(T, L) - j)]
            mask[0, L - min(T, L) + j] = False

        out = self.tsa_module(X, padding_mask=mask)
        return out[0, -1, :].cpu().numpy()  # last-token

    # ---------- 真实 CMA ----------
    @torch.no_grad()
    def _apply_real_cma(self, det_features, track_ids):
        """真实交叉注意力: det(Q) × track-TSA-last-token(K/V)"""
        if len(track_ids) == 0 or len(det_features) == 0:
            return det_features

        # 收集活跃轨迹的 TSA last-token 特征
        track_feats = []
        for tid in track_ids:
            memory = list(self.track_memory.get(tid, []))
            if memory:
                track_feats.append(memory[-1].to(self.device))
            else:
                track_feats.append(torch.zeros(self.appearance_dim, device=self.device))

        det_t = torch.tensor(np.array(det_features), dtype=torch.float32, device=self.device).unsqueeze(0)
        trk_t = torch.stack(track_feats).unsqueeze(0)
        out = self.cma_module(det_t, trk_t)
        return out.squeeze(0).cpu().numpy()

    # ---------- 真实 MAA ----------
    @torch.no_grad()
    def _apply_real_maa(self, feature, motion_state_6d):
        """两阶段层次门控运动感知注意力。"""
        ms = np.array(motion_state_6d[:4], dtype=np.float32) if len(motion_state_6d) >= 4 else np.zeros(4)
        ms_tensor = torch.tensor(ms, dtype=torch.float32, device=self.device).unsqueeze(0)
        m_decomp = self.motion_decomposition(ms_tensor)
        m_enc = self.motion_encoder(m_decomp)
        f_app = torch.tensor(feature, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = self.maa_module(f_app, m_enc)
        return out.squeeze(0).cpu().numpy()

    # ---------- 真实 AFN ----------
    @torch.no_grad()
    def _apply_real_afn(self, z_T, z_C, z_M, det_scores, det_boxes, kalman_covs):
        """真实注意力融合网络。"""
        z_T_t = torch.tensor(z_T, dtype=torch.float32, device=self.device).unsqueeze(0)
        z_C_t = torch.tensor(z_C, dtype=torch.float32, device=self.device).unsqueeze(0)
        z_M_t = torch.tensor(z_M, dtype=torch.float32, device=self.device).unsqueeze(0)

        u_det = torch.tensor([1.0 - det_scores], dtype=torch.float32, device=self.device)
        u_occ = torch.tensor([0.0], dtype=torch.float32, device=self.device)
        u_motion = torch.tensor([0.0], dtype=torch.float32, device=self.device)
        if kalman_covs is not None:
            u_motion = torch.tensor([float(np.trace(kalman_covs))], device=self.device)

        omega = self.motion_regulation(u_occ, u_motion)
        z_M_t = z_M_t * omega.unsqueeze(-1)

        z_AFN, _ = self.afn_module(z_T_t, z_C_t, z_M_t, u_det, u_occ, u_motion)
        return z_AFN.squeeze(0).cpu().numpy()

    # ---------- 逐帧处理 ----------
    def track_frame(self, image_in, frame_idx_or_vis=False):
        if isinstance(frame_idx_or_vis, bool):
            frame_idx_for_log, vis_flag = None, frame_idx_or_vis
        elif isinstance(frame_idx_or_vis, (int, np.integer)):
            frame_idx_for_log, vis_flag = int(frame_idx_or_vis), False
        else:
            frame_idx_for_log, vis_flag = None, bool(frame_idx_or_vis)

        if isinstance(image_in, Image.Image):
            image_bgr = cv2.cvtColor(np.array(image_in), cv2.COLOR_RGB2BGR)
        elif isinstance(image_in, np.ndarray):
            image_bgr = image_in.copy() if image_in.ndim == 3 else cv2.cvtColor(image_in, cv2.COLOR_GRAY2BGR)
        else:
            raise TypeError(f"Unsupported: {type(image_in)}")

        self.frame_id += 1
        frame_tag = frame_idx_for_log if frame_idx_for_log is not None else self.frame_id

        # 1) 检测
        if isinstance(image_in, np.ndarray):
            image_pil = Image.fromarray(cv2.cvtColor(image_in, cv2.COLOR_BGR2RGB))
        else:
            image_pil = image_in
        det_out = self.detector.detect_person_only(image_pil)
        boxes = det_out.get('boxes', [])
        confs = det_out.get('scores', [])
        person_idx = getattr(self.detector, "person_idx", 0)
        cls_ids = [person_idx] * len(boxes)

        # 2) 外观特征
        appearance_features = self._extract_appearance_features(image_bgr, boxes)

        # 3) 收集活跃轨迹 ID（用于 CMA/AFN）
        active_track_ids = [t.track_id for t in self.tracker.tracks if t.is_confirmed()]

        # 4) 如果启用 CMA，使用真实交叉注意力
        if self.use_cross_modal_attn and len(active_track_ids) > 0 and len(appearance_features) > 0:
            appearance_features = self._apply_real_cma(appearance_features, active_track_ids)

        # 5) 构造 Detection 并应用 TSA / MAA / AFN
        detections = []
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            tlwh = [float(x1), float(y1), float(w), float(h)]
            confidence = float(confs[i]) if i < len(confs) else 0.0
            class_id = int(cls_ids[i]) if i < len(cls_ids) else 0

            feat = appearance_features[i] if i < len(appearance_features) else np.zeros(self.appearance_dim)

            # TSA: 真实 Transformer 时序自注意力
            if self.use_temporal_attn:
                # 使用临时 ID（检测级别还没有正式 track_id）
                feat = self._apply_real_tsa(feat, f"det_{frame_tag}_{i}")

            # MAA: 真实两阶段门控
            if self.use_motion_aware_gate:
                ms = [0, 0, 0, 0, 0, 0]  # 新检测没有运动历史
                feat = self._apply_real_maa(feat, ms)

            # AFN: 真实注意力融合网络
            if self.use_afn and self.use_temporal_attn:
                z_T = feat.copy()
                z_C = feat.copy()
                z_M = feat.copy()
                feat = self._apply_real_afn(z_T, z_C, z_M, confidence, None, None)

            feat = feat / (np.linalg.norm(feat) + 1e-12)
            det = Detection(tlwh, confidence, feat)
            det.class_id = class_id
            det.class_name = 'person'
            detections.append(det)

        # 6) Kalman 预测 + 更新
        self.tracker.predict()
        self.tracker.update(detections)

        # 7) 更新已确认轨迹的记忆库
        for t in self.tracker.tracks:
            if t.is_confirmed() and len(t.features) > 0:
                last_feat = t.features[-1]
                if last_feat is not None:
                    feat_t = torch.tensor(last_feat, dtype=torch.float32, device=self.device)
                    self.track_memory[t.track_id].append(feat_t)
                self.track_kalman_covs[t.track_id] = t.covariance

        # 8) 结果
        confirmed = [t for t in self.tracker.tracks if t.is_confirmed() and not t.is_deleted()]
        tracks_list = [{
            "track_id": int(t.track_id),
            "bbox": [float(v) for v in t.to_tlwh()],
            "tlwh": [float(v) for v in t.to_tlwh()],
            "class_name": "person", "class_id": 0,
            "confidence": getattr(t, 'confidence', 0.5)
        } for t in confirmed]

        detections_list = [{
            "bbox": [float(v) for v in d.tlwh],
            "tlwh": [float(v) for v in d.tlwh],
            "class_name": "person", "class_id": 0,
            "confidence": float(d.confidence)
        } for d in detections]

        stats = {
            "frame": int(frame_tag),
            "tracks_all": len(self.tracker.tracks),
            "confirmed": len(confirmed),
            "tentative": len([t for t in self.tracker.tracks if t.is_tentative()]),
            "dets_in": len(detections),
            "dets_person": len(detections),
            "tracks_person": len(confirmed),
            "tracks": tracks_list,
            "detections": detections_list,
        }

        if vis_flag:
            vis_img = image_bgr.copy()
            for t in confirmed:
                tlwh = t.to_tlwh()
                x, y, w, h = map(int, tlwh)
                cv2.rectangle(vis_img, (x, y), (x+w, y+h), (36, 255, 12), 2)
                cv2.putText(vis_img, f'ID {t.track_id}', (x, y-6),
                            self.font, 0.6, (36, 255, 12), 2)
            return vis_img, stats

        return stats

    def reset_tracker(self):
        self.frame_id = 0
        if hasattr(self, 'tracker') and self.tracker is not None:
            self.tracker.reset()
        self.track_memory.clear()
        self.track_kalman_covs.clear()
