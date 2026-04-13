# -*- coding: utf-8 -*-
"""
UniMAT 论文严格对齐实现
=======================
严格按照论文 Eq.1-33 实现：
- MotionDecomposition: 4维输出 [speed, cos(dir), sin(dir), accel]  (Eq.12-14)
- MotionEncoder: 4→128 MLP  (Eq.15)
- TSA: Per-trajectory Memory Bank + Right-alignment + Padding Mask  (Eq.6)
- CMA: Detection(Q) × Track-TSA-last-token(K/V) 交叉注意力  (Eq.7-9)
- MAA: 两阶段层次门控 + 残差 + LayerNorm  (Eq.15-20)
- AFN: MetaController + InteractiveFusion  (Eq.21-24)
- CA-Kalman: 6维常加速度状态  [x,y,ẋ,ẏ,ẍ,ÿ]
- MotionPriorRegulation: 自适应运动权重  (Eq.33)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from collections import defaultdict, deque


# ========================================================================
# 1. Motion Decomposition  (论文 Eq.12-14)
# ========================================================================
class MotionDecomposition(nn.Module):
    """将6维运动状态 [vx, vy, ax, ay, dx, dy] 压缩为4维物理描述子。
    
    输出:  [speed, cos(direction), sin(direction), acceleration]
    为什么用 sin/cos 而非原始角度: 避免 ±π 处的不连续性 (论文 Eq.14)
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, motion_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            motion_state: [..., 6]  含 [vx, vy, ax, ay, dx, dy]
                          或 [..., 4] 含 [vx, vy, ax, ay]（兼容模式）
        Returns:
            m_decomp: [..., 4]  = [speed, cos_dir, sin_dir, accel]
        """
        vx = motion_state[..., 0]
        vy = motion_state[..., 1]
        ax = motion_state[..., 2]
        ay = motion_state[..., 3]

        speed = torch.sqrt(vx ** 2 + vy ** 2 + self.eps)               # Eq.12
        accel = torch.sqrt(ax ** 2 + ay ** 2 + self.eps)               # Eq.13
        direction = torch.atan2(vy, vx)                                 # atan2 ∈ (-π, π]
        cos_dir = torch.cos(direction)                                  # Eq.14
        sin_dir = torch.sin(direction)                                  # Eq.14

        return torch.stack([speed, cos_dir, sin_dir, accel], dim=-1)    # Eq.15


# ========================================================================
# 2. Motion Encoder  (论文: MLP 4→128)
# ========================================================================
class MotionEncoder(nn.Module):
    """将 4 维运动描述子编码为 128 维嵌入。"""
    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, m_decomp: torch.Tensor) -> torch.Tensor:
        return self.net(m_decomp)


# ========================================================================
# 3. Temporal Self-Attention (TSA)  (论文 Eq.6, Sec 3.2.1)
# ========================================================================
class TemporalSelfAttention(nn.Module):
    """Per-trajectory 时序自注意力。
    
    输入: 轨迹外观序列 X ∈ R^{L×D}（右对齐、左零填充）
    输出: 每个位置的增强表示；last-token 作为轨迹级特征 f_temp
    """
    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 1024,
                 dropout: float = 0.1, num_layers: int = 2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='relu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.d_model = d_model

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [B, L, D]  每条轨迹的外观序列（右对齐，左侧填0）
            padding_mask: [B, L]  True 表示该位置是 padding（不参与注意力）
        Returns:
            out: [B, L, D]  增强后的序列（取 out[:, -1, :] 为 last-token 输出）
        """
        out = self.encoder(x, src_key_padding_mask=padding_mask)
        return out


# ========================================================================
# 4. Cross-Modal Attention (CMA)  (论文 Eq.7-9, Sec 3.2.2)
# ========================================================================
class CrossModalAttention(nn.Module):
    """检测特征(Query) × 轨迹TSA-last-token(Key/Value) 的交叉注意力。"""
    def __init__(self, d_model: int = 256, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, det_features: torch.Tensor, track_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            det_features:   [B, N_det, D]   当前帧检测特征
            track_features: [B, M_track, D] 活跃轨迹 TSA last-token 特征
        Returns:
            out: [B, N_det, D]  交叉注意力增强后的检测特征
        """
        # 交叉注意力: Q=det, K=V=track
        attn_out, _ = self.cross_attn(det_features, track_features, track_features)
        x = self.norm1(det_features + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


# ========================================================================
# 5. Motion-Aware Attention (MAA)  (论文 Eq.15-20, Sec 3.2.3)
# ========================================================================
class MotionAwareAttention(nn.Module):
    """两阶段层次门控: 运动编码条件调制外观特征。
    
    Stage 1: m_enc → G1 ⊙ F_app                        (Eq.16-18)
    Stage 2: concat(F1, m_enc) → G2 ⊙ F1               (Eq.19-20)
    Output:  LN(F_app + Dropout(F2))                    (Eq.21)
    """
    def __init__(self, feat_dim: int = 256, motion_enc_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        # Stage 1: 运动编码 → 外观通道门控
        self.gate1_fc = nn.Linear(motion_enc_dim, feat_dim)
        self.gate1_out = nn.Linear(feat_dim, feat_dim)

        # Stage 2: 拼接特征 → 精细门控
        self.gate2_fc = nn.Linear(feat_dim + motion_enc_dim, feat_dim)
        self.gate2_out = nn.Linear(feat_dim, feat_dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(feat_dim)

    def forward(self, f_app: torch.Tensor, m_enc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_app: [..., D]    外观特征
            m_enc: [..., 128]  运动编码
        Returns:
            f_out: [..., D]    运动感知增强特征
        """
        # Stage 1  (Eq.16-18)
        z1 = self.dropout(F.relu(self.gate1_fc(m_enc)))
        g1 = torch.sigmoid(self.gate1_out(z1))
        f1 = g1 * f_app

        # Stage 2  (Eq.19-20)
        f_concat = torch.cat([f1, m_enc], dim=-1)
        z2 = self.dropout(F.relu(self.gate2_fc(f_concat)))
        g2 = torch.sigmoid(self.gate2_out(z2))
        f2 = g2 * f1

        # 残差 + LayerNorm  (Eq.21)
        f_out = self.layer_norm(f_app + self.dropout(f2))
        return f_out


# ========================================================================
# 6. Attention Fusion Network (AFN)  (论文 Eq.21-24, Sec 3.3)
# ========================================================================
class MetaController(nn.Module):
    """根据场景不确定性变量生成动态融合系数 (α,β,γ,λ)。
    
    输入: s = [u_det, u_occ, u_motion, H_T, H_C, H_M]
    其中 H_T/H_C/H_M 是三个注意力分支输出的 pooled summary (标量或低维)
    
    输出: α,β,γ (softmax 归一化), λ (sigmoid)
    """
    def __init__(self, feat_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        # 场景变量: 3个不确定性标量 + 3个分支特征(各取均值→1维) = 6维
        # 或者直接 concat 三个分支特征: 3 + 3*feat_dim → 太大
        # 论文做法: 使用 pooled summary，所以可以取 mean → 标量，得到 6维输入
        # 更灵活的做法: 3标量 + 3×feat_dim，但用 reduce 压缩
        self.branch_reduce = nn.Linear(feat_dim, 1)  # 将每个分支特征压缩为标量
        input_dim = 6  # [u_det, u_occ, u_motion, h_T, h_C, h_M]
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 4)  # [α̃, β̃, γ̃, λ̃]

    def forward(self, u_det: torch.Tensor, u_occ: torch.Tensor, u_motion: torch.Tensor,
                z_T: torch.Tensor, z_C: torch.Tensor, z_M: torch.Tensor):
        """
        Args:
            u_det, u_occ, u_motion: [B] 或 [B,1] 标量不确定性
            z_T, z_C, z_M: [B, D] 三个注意力分支输出
        Returns:
            alpha, beta, gamma: [B,1] 分支权重 (sum=1)
            lam: [B,1] 交互控制系数
        """
        # 将分支特征压缩为标量 summary
        h_T = self.branch_reduce(z_T).squeeze(-1)  # [B]
        h_C = self.branch_reduce(z_C).squeeze(-1)
        h_M = self.branch_reduce(z_M).squeeze(-1)

        # 保证形状一致
        if u_det.dim() == 1:
            u_det = u_det.unsqueeze(-1)
            u_occ = u_occ.unsqueeze(-1)
            u_motion = u_motion.unsqueeze(-1)
        if h_T.dim() == 1:
            h_T = h_T.unsqueeze(-1)
            h_C = h_C.unsqueeze(-1)
            h_M = h_M.unsqueeze(-1)

        s = torch.cat([u_det, u_occ, u_motion, h_T, h_C, h_M], dim=-1)  # [B, 6]

        # 两层 MLP  (Eq.21)
        h = F.relu(self.fc1(s))
        raw = self.fc2(h)  # [B, 4]

        # α,β,γ = softmax(前3维);  λ = sigmoid(第4维)  (Eq.21)
        weights = F.softmax(raw[:, :3], dim=-1)  # [B, 3]
        alpha = weights[:, 0:1]  # [B, 1]
        beta  = weights[:, 1:2]
        gamma = weights[:, 2:3]
        lam   = torch.sigmoid(raw[:, 3:4])  # [B, 1]

        return alpha, beta, gamma, lam


class InteractiveFusion(nn.Module):
    """AFN 的两阶段特征融合: 线性聚合 + 非线性交互。
    
    z_lin = α·z_T + β·z_C + γ·z_M                            (Eq.22)
    z_X   = λ(z_T⊙z_C⊙z_M + z_T⊙z_M) + (1-λ)XAttn(...)   (Eq.23)
    z_AFN = LN(z_lin + z_X)                                   (Eq.24)
    """
    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        # XAttn: Q=z_T, K/V=concat(z_C, z_M)
        self.xattn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, z_T: torch.Tensor, z_C: torch.Tensor, z_M: torch.Tensor,
                alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor,
                lam: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_T, z_C, z_M: [B, D]  三个分支输出
            alpha, beta, gamma: [B, 1]  分支权重
            lam: [B, 1]  交互控制系数
        Returns:
            z_AFN: [B, D]
        """
        # 线性聚合  (Eq.22)
        z_lin = alpha * z_T + beta * z_C + gamma * z_M

        # Hadamard 乘积项
        tri_modal = z_T * z_C * z_M           # 三模态共识
        kinematic_backup = z_T * z_M           # 外观无关的运动学备份

        # XAttn: Q=z_T, K/V=concat(z_C, z_M)  (Eq.23)
        q = z_T.unsqueeze(1)                   # [B, 1, D]
        kv = torch.stack([z_C, z_M], dim=1)    # [B, 2, D]
        xattn_out, _ = self.xattn(q, kv, kv)
        xattn_out = xattn_out.squeeze(1)       # [B, D]

        # 非线性交互  (Eq.23)
        z_X = lam * (tri_modal + kinematic_backup) + (1 - lam) * xattn_out

        # 残差 + LayerNorm  (Eq.24)
        z_AFN = self.layer_norm(z_lin + z_X)
        return z_AFN


class AttentionFusionNetwork(nn.Module):
    """完整的 AFN 模块：MetaController + InteractiveFusion"""
    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.meta_controller = MetaController(feat_dim=d_model)
        self.interactive_fusion = InteractiveFusion(d_model=d_model, nhead=nhead, dropout=dropout)

    def forward(self, z_T, z_C, z_M, u_det, u_occ, u_motion):
        """
        Returns:
            z_AFN: [B, D] 融合后特征
            gate_weights: dict 包含 α,β,γ,λ（用于辅助损失计算）
        """
        alpha, beta, gamma, lam = self.meta_controller(u_det, u_occ, u_motion, z_T, z_C, z_M)
        z_AFN = self.interactive_fusion(z_T, z_C, z_M, alpha, beta, gamma, lam)
        gate_weights = {'alpha': alpha, 'beta': beta, 'gamma': gamma, 'lambda': lam}
        return z_AFN, gate_weights


# ========================================================================
# 7. 运动先验调节  (论文 Eq.33)
# ========================================================================
class MotionPriorRegulation(nn.Module):
    """自适应运动权重: ω_mot = clip(ω₀·exp(-η·u_occ)·exp(-ρ·u_motion), ω_min, ω_max)"""
    def __init__(self, omega_0: float = 1.0, eta: float = 1.0, rho: float = 0.5,
                 omega_min: float = 0.1, omega_max: float = 2.0):
        super().__init__()
        self.omega_0 = omega_0
        self.eta = eta
        self.rho = rho
        self.omega_min = omega_min
        self.omega_max = omega_max

    def forward(self, u_occ: torch.Tensor, u_motion: torch.Tensor) -> torch.Tensor:
        omega = self.omega_0 * torch.exp(-self.eta * u_occ) * torch.exp(-self.rho * u_motion)
        return torch.clamp(omega, self.omega_min, self.omega_max)


# ========================================================================
# 8. 6维 CA Kalman 滤波器  (常加速度模型)
# ========================================================================
class CAKalmanFilter:
    """6维常加速度 Kalman 滤波器: 状态 [x, y, ẋ, ẏ, ẍ, ÿ]"""
    def __init__(self, dt: float = 1.0):
        self.dt = dt
        self.ndim = 6
        # 状态转移矩阵 F (CA 模型)
        self._F = np.eye(6, dtype=float)
        self._F[0, 2] = dt      # x += ẋ·dt
        self._F[1, 3] = dt      # y += ẏ·dt
        self._F[0, 4] = 0.5 * dt ** 2  # x += 0.5·ẍ·dt²
        self._F[1, 5] = 0.5 * dt ** 2
        self._F[2, 4] = dt      # ẋ += ẍ·dt
        self._F[3, 5] = dt      # ẏ += ÿ·dt
        # 观测矩阵 H：只观测位置 [x, y]
        self._H = np.zeros((2, 6), dtype=float)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        # 噪声参数
        self._q_pos = 1.0       # 位置过程噪声
        self._q_vel = 1.0       # 速度过程噪声
        self._q_acc = 0.1       # 加速度过程噪声
        self._r = 4.0           # 观测噪声

    def initiate(self, measurement: np.ndarray):
        """初始化: measurement = [x, y]"""
        mean = np.zeros(6, dtype=float)
        mean[0] = measurement[0]
        mean[1] = measurement[1]
        std = [50., 50., 10., 10., 1., 1.]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        Q = np.diag([self._q_pos, self._q_pos, self._q_vel, self._q_vel,
                      self._q_acc, self._q_acc])
        mean = self._F @ mean
        covariance = self._F @ covariance @ self._F.T + Q
        return mean, covariance

    def update(self, mean, covariance, measurement):
        """measurement = [x, y]"""
        R = np.diag([self._r, self._r])
        S = self._H @ covariance @ self._H.T + R
        K = covariance @ self._H.T @ np.linalg.inv(S + 1e-6 * np.eye(2))
        innovation = measurement - self._H @ mean
        new_mean = mean + K @ innovation
        new_cov = (np.eye(6) - K @ self._H) @ covariance
        return new_mean, new_cov

    def get_motion_state(self, mean) -> np.ndarray:
        """从 Kalman 状态提取 6 维运动向量 [vx, vy, ax, ay, dx, dy]"""
        vx, vy = mean[2], mean[3]
        ax, ay = mean[4], mean[5]
        dx = vx  # displacement proxy
        dy = vy
        return np.array([vx, vy, ax, ay, dx, dy], dtype=float)


# ========================================================================
# 9. 不确定性计算工具  (论文 Eq.22-24)
# ========================================================================
def compute_uncertainties(det_scores, det_boxes, kalman_covs):
    """计算三种场景不确定性。
    
    Args:
        det_scores: [N] 检测置信度
        det_boxes: [N, 4] 检测框 (xyxy)
        kalman_covs: [M, 6, 6] Kalman 协方差矩阵 (可以为 None)
    Returns:
        u_det: [N] 检测不确定性
        u_occ: [N] 遮挡严重度
        u_motion: [N] 运动不确定性 (若无匹配轨迹则为 0)
    """
    device = det_scores.device if isinstance(det_scores, torch.Tensor) else 'cpu'
    N = len(det_scores)
    
    if isinstance(det_scores, torch.Tensor):
        u_det = 1.0 - det_scores  # Eq.22
    else:
        u_det = torch.tensor(1.0 - np.array(det_scores), dtype=torch.float32, device=device)

    # u_occ: max IoU with other detections  (Eq.23)
    u_occ = torch.zeros(N, device=device)
    if N > 1 and det_boxes is not None:
        if not isinstance(det_boxes, torch.Tensor):
            det_boxes = torch.tensor(det_boxes, dtype=torch.float32, device=device)
        for i in range(N):
            max_iou = 0.0
            for j in range(N):
                if i == j:
                    continue
                iou = _box_iou_single(det_boxes[i], det_boxes[j])
                if iou > max_iou:
                    max_iou = iou
            u_occ[i] = max_iou

    # u_motion: trace of Kalman covariance  (Eq.24)
    u_motion = torch.zeros(N, device=device)
    if kalman_covs is not None:
        M = len(kalman_covs)
        for k in range(min(N, M)):
            if isinstance(kalman_covs[k], np.ndarray):
                u_motion[k] = float(np.trace(kalman_covs[k]))
            elif isinstance(kalman_covs[k], torch.Tensor):
                u_motion[k] = torch.trace(kalman_covs[k])

    return u_det, u_occ, u_motion


def _box_iou_single(box1, box2):
    """计算两个 xyxy box 的 IoU"""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, float(box1[2] - box1[0])) * max(0, float(box1[3] - box1[1]))
    area2 = max(0, float(box2[2] - box2[0])) * max(0, float(box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / (union + 1e-8)


# ========================================================================
# 10. MLP Motion Regressor (训练时辅助损失用, 推理时丢弃)
# ========================================================================
class MotionRegressorMLP(nn.Module):
    """辅助 MLP: 将特征差 z_AFN^t - z_AFN^{t-1} 回归为 Kalman velocity [vx, vy]。
    
    论文 Eq.30: 仅训练时使用，推理时丢弃。
    """
    def __init__(self, d_model: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),  # 输出 [vx, vy]
        )

    def forward(self, feature_diff: torch.Tensor) -> torch.Tensor:
        return self.mlp(feature_diff)


# ========================================================================
# 11. JointDetectionTrackingModel (主模型)
# ========================================================================
class JointDetectionTrackingModel(nn.Module):
    """UniMAT 联合检测-跟踪模型（论文完整实现）"""

    def __init__(self, args, d_model: int = 256, motion_enc_dim: int = 128,
                 sequence_length: int = 10):
        super().__init__()
        self.d_model = d_model
        self.sequence_length = sequence_length
        self.device = torch.device(getattr(args, 'device', 'cuda') if torch.cuda.is_available() else 'cpu')

        # --- 检测骨干 (Deformable DETR) ---
        from models.deformable_detr import build as build_detr
        detr_model, detr_criterion, detr_postprocessors = build_detr(args)
        self.detr_model = detr_model.to(self.device)
        self.detr_criterion = detr_criterion

        # --- 运动分支 ---
        self.motion_decomposition = MotionDecomposition()
        self.motion_encoder = MotionEncoder(input_dim=4, output_dim=motion_enc_dim)

        # --- BiLSTM 运动预测器 ---
        self.bilstm = nn.LSTM(
            input_size=6, hidden_size=128, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.1
        )
        self.bilstm_proj = nn.Linear(256, d_model)  # 双向→d_model

        # --- 三个注意力分支 ---
        self.tsa = TemporalSelfAttention(d_model=d_model)
        self.cma = CrossModalAttention(d_model=d_model)
        self.maa = MotionAwareAttention(feat_dim=d_model, motion_enc_dim=motion_enc_dim)

        # --- AFN ---
        self.afn = AttentionFusionNetwork(d_model=d_model)

        # --- 运动先验调节 ---
        self.motion_regulation = MotionPriorRegulation()

        # --- 辅助 MLP (训练用) ---
        self.motion_regressor = MotionRegressorMLP(d_model=d_model)

        # --- 关联头 ---
        self.association_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(d_model, 1),
        )

        # --- CA Kalman ---
        self.ca_kalman = CAKalmanFilter()

        # --- 轨迹记忆库 ---
        self.track_memory = defaultdict(lambda: deque(maxlen=sequence_length))
        self.track_kalman_states = {}  # {tid: (mean, cov)}
        self.prev_afn_features = {}    # {tid: z_AFN^{t-1}}

    def reset_tracks(self):
        """重置所有轨迹状态"""
        self.track_memory.clear()
        self.track_kalman_states.clear()
        self.prev_afn_features.clear()

    def update_memory(self, track_id: int, feature: torch.Tensor):
        """更新轨迹记忆库（论文 Eq.6 的在线更新）"""
        self.track_memory[track_id].append(feature.detach())

    def build_tsa_input(self, track_ids: list, device) -> tuple:
        """构建 TSA 输入：右对齐、左零填充 + padding mask。
        
        Returns:
            X: [M, L, D]  轨迹序列
            mask: [M, L]  padding mask (True=padding)
        """
        L = self.sequence_length
        D = self.d_model
        M = len(track_ids)
        
        if M == 0:
            return torch.zeros(0, L, D, device=device), torch.ones(0, L, dtype=torch.bool, device=device)

        X = torch.zeros(M, L, D, device=device)
        mask = torch.ones(M, L, dtype=torch.bool, device=device)  # True = padding

        for i, tid in enumerate(track_ids):
            feats = list(self.track_memory.get(tid, []))
            T = len(feats)
            if T == 0:
                continue
            T = min(T, L)
            # 右对齐: 最新的帧在最右边
            for j in range(T):
                X[i, L - T + j, :] = feats[-(T - j)]
                mask[i, L - T + j] = False

        return X, mask

    def extract_detection_features(self, images):
        """通过 Deformable DETR 提取检测特征"""
        if not isinstance(images, (list, torch.Tensor)):
            images = [images]
        if isinstance(images, list):
            images = torch.stack(images).to(self.device)
        if images.dim() == 3:
            images = images.unsqueeze(0)

        with torch.set_grad_enabled(self.training):
            outputs = self.detr_model(images)
        return outputs

    def forward(self, images, track_info=None, targets=None):
        """
        前向传播
        
        Args:
            images: [B, 3, H, W]
            track_info: dict with 'track_ids', 'bboxes', 'motion_states', 'det_scores', 'kalman_covs'
            targets: 检测 GT (训练时)
        Returns:
            outputs: dict
        """
        device = self.device
        
        # 1. 检测特征提取
        det_outputs = self.extract_detection_features(images)
        pred_logits = det_outputs['pred_logits']  # [B, Q, C]
        pred_boxes = det_outputs['pred_boxes']     # [B, Q, 4]
        B = pred_logits.shape[0]

        # 如果没有轨迹信息，仅返回检测结果
        if track_info is None or not track_info.get('track_ids'):
            return {
                'pred_logits': pred_logits,
                'pred_boxes': pred_boxes,
                'association_scores': None,
                'afn_features': None,
                'gate_weights': None,
            }

        # 2. 对每个 batch 进行跟踪处理
        all_afn_features = []
        all_gate_weights = []
        all_association_scores = []

        for b in range(B):
            track_ids = track_info['track_ids'][b]
            M = len(track_ids)

            if M == 0:
                all_afn_features.append(torch.zeros(0, self.d_model, device=device))
                all_gate_weights.append(None)
                all_association_scores.append(None)
                continue

            # 获取检测特征 (使用前 M 个 query 作为近似)
            N_det = min(pred_logits.shape[1], 300)
            det_feats = det_outputs.get('detection_features',
                                         pred_logits[b, :N_det, :self.d_model] if pred_logits.shape[-1] >= self.d_model
                                         else F.pad(pred_logits[b, :N_det], (0, self.d_model - pred_logits.shape[-1])))
            if det_feats.dim() == 1:
                det_feats = det_feats.unsqueeze(0)
            if det_feats.shape[-1] != self.d_model:
                det_feats = F.pad(det_feats, (0, max(0, self.d_model - det_feats.shape[-1])))[:, :self.d_model]

            # --- TSA ---
            X_tsa, tsa_mask = self.build_tsa_input(track_ids, device)
            if X_tsa.shape[0] > 0:
                tsa_out = self.tsa(X_tsa, padding_mask=tsa_mask)
                z_T = tsa_out[:, -1, :]  # last-token 输出 [M, D]
            else:
                z_T = torch.zeros(M, self.d_model, device=device)

            # --- CMA ---
            det_feats_3d = det_feats.unsqueeze(0)      # [1, N, D]
            track_feats_3d = z_T.unsqueeze(0)           # [1, M, D]
            cma_out = self.cma(det_feats_3d, track_feats_3d)
            z_C = cma_out.squeeze(0).mean(dim=0, keepdim=True).expand(M, -1)  # [M, D]

            # --- MAA ---
            motion_states = track_info.get('motion_states', [])
            if len(motion_states) > b and len(motion_states[b]) > 0:
                ms_tensor = torch.tensor(np.array(motion_states[b]), dtype=torch.float32, device=device)
                m_decomp = self.motion_decomposition(ms_tensor)
                m_enc = self.motion_encoder(m_decomp)
            else:
                m_enc = torch.zeros(M, 128, device=device)

            # 外观特征: 使用 TSA last-token 作为 f_app
            z_M = self.maa(z_T, m_enc)

            # --- 运动先验调节 ---
            det_scores = track_info.get('det_scores', [])
            kalman_covs = track_info.get('kalman_covs', None)
            if len(det_scores) > b:
                det_s = torch.tensor(det_scores[b], dtype=torch.float32, device=device)
            else:
                det_s = torch.ones(M, device=device) * 0.5

            det_boxes_b = track_info.get('bboxes', [[]])
            if len(det_boxes_b) > b:
                det_b = torch.tensor(det_boxes_b[b], dtype=torch.float32, device=device)
            else:
                det_b = None

            kcovs = kalman_covs[b] if kalman_covs is not None and len(kalman_covs) > b else None
            u_det, u_occ, u_motion = compute_uncertainties(det_s, det_b, kcovs)

            omega_mot = self.motion_regulation(u_occ, u_motion)
            z_M = z_M * omega_mot.unsqueeze(-1)  # 调制 MAA 输出

            # --- AFN ---
            z_AFN, gate_w = self.afn(z_T, z_C, z_M, u_det, u_occ, u_motion)

            all_afn_features.append(z_AFN)
            all_gate_weights.append(gate_w)

            # --- 关联分数 ---
            N_q = det_feats.shape[0]
            det_exp = det_feats.unsqueeze(1).expand(N_q, M, self.d_model)
            trk_exp = z_AFN.unsqueeze(0).expand(N_q, M, self.d_model)
            pair_feat = torch.cat([det_exp, trk_exp], dim=-1)
            scores = self.association_head(pair_feat).squeeze(-1)  # [N_q, M]
            all_association_scores.append(scores)

        return {
            'pred_logits': pred_logits,
            'pred_boxes': pred_boxes,
            'association_scores': all_association_scores,
            'afn_features': all_afn_features,
            'gate_weights': all_gate_weights,
        }


# ========================================================================
# 辅助函数
# ========================================================================
def build_joint_model(args):
    """构建联合模型"""
    print("开始构建 UniMAT 联合检测跟踪模型（论文对齐版）...")
    model = JointDetectionTrackingModel(args)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"模型参数总量: {param_count:,}")
    return model


if __name__ == "__main__":
    import argparse
    from main import get_args_parser
    parser = get_args_parser()
    args = parser.parse_args([])
    model = build_joint_model(args)
    print(f"模型构建成功，参数量: {sum(p.numel() for p in model.parameters()):,}")
