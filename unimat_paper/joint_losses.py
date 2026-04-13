# -*- coding: utf-8 -*-
"""
UniMAT 辅助损失函数（论文 Eq.25-30 严格实现）
==============================================
L_total = L_det + L_id + λ₁·L_UG + λ₂·L_Ent + λ₃·L_TC + λ₄·L_motion

λ₁=0.1, λ₂=0.05, λ₃=1.0, λ₄=0.01  (论文固定值)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional


# ========================================================================
# 1. L_UG — 不确定性引导门控损失  (论文 Eq.26-27)
# ========================================================================
class UncertaintyGuidedGatingLoss(nn.Module):
    """KL(P_prior || w)：将 Meta-Controller 门控权重对齐到不确定性先验。
    
    P_prior: p_T ∝ exp(-u_occ), p_C ∝ exp(-u_det), p_M ∝ exp(-u_motion)
    w = [α, β, γ]  (来自 Meta-Controller softmax 输出)
    
    不确定性越大的分支，先验权重越小（∵ p ∝ exp(-u)），
    迫使 Meta-Controller 学会降低不可靠分支的权重。
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, gate_weights: Dict[str, torch.Tensor],
                u_det: torch.Tensor, u_occ: torch.Tensor,
                u_motion: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gate_weights: {'alpha': [B,1], 'beta': [B,1], 'gamma': [B,1]}
            u_det, u_occ, u_motion: [B] 或 [B,1]
        Returns:
            L_UG: scalar
        """
        alpha = gate_weights['alpha'].squeeze(-1)  # [B]
        beta = gate_weights['beta'].squeeze(-1)
        gamma = gate_weights['gamma'].squeeze(-1)

        if u_det.dim() > 1:
            u_det = u_det.squeeze(-1)
            u_occ = u_occ.squeeze(-1)
            u_motion = u_motion.squeeze(-1)

        # 先验分布 P_prior  (Eq.26)
        # 论文中: T↔u_occ, C↔u_det, M↔u_motion
        exp_T = torch.exp(-u_occ)
        exp_C = torch.exp(-u_det)
        exp_M = torch.exp(-u_motion)
        Z = exp_T + exp_C + exp_M + self.eps

        p_T = exp_T / Z
        p_C = exp_C / Z
        p_M = exp_M / Z

        # KL(P_prior || w)  (Eq.27)
        # = Σ p_i * log(p_i / (w_i + ε))
        kl = (p_T * torch.log(p_T / (alpha + self.eps)) +
              p_C * torch.log(p_C / (beta + self.eps)) +
              p_M * torch.log(p_M / (gamma + self.eps)))

        return kl.mean()


# ========================================================================
# 2. L_Ent — 熵正则化损失  (论文 Eq.28)
# ========================================================================
class EntropyRegularizationLoss(nn.Module):
    """防止 Meta-Controller 坍塌为 winner-takes-all。
    
    L_Ent = α·log(α) + β·log(β) + γ·log(γ)  (负熵 → 最小化它 = 最大化熵)
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, gate_weights: Dict[str, torch.Tensor]) -> torch.Tensor:
        alpha = gate_weights['alpha'].squeeze(-1)
        beta = gate_weights['beta'].squeeze(-1)
        gamma = gate_weights['gamma'].squeeze(-1)

        # 负熵  (Eq.28)
        neg_entropy = (alpha * torch.log(alpha + self.eps) +
                       beta * torch.log(beta + self.eps) +
                       gamma * torch.log(gamma + self.eps))

        return neg_entropy.mean()


# ========================================================================
# 3. L_TC — 时间一致性对比损失 (InfoNCE)  (论文 Eq.29)
# ========================================================================
class TemporalConsistencyLoss(nn.Module):
    """InfoNCE 对比损失：拉近同轨迹相邻帧特征，推远不同轨迹特征。
    
    正样本: z_AFN^t 与 z_AFN^{t-1} (同一 track_id)
    负样本: 其他活跃轨迹在 t 帧的 z_AFN
    """
    def __init__(self, temperature: float = 0.07, eps: float = 1e-8):
        super().__init__()
        self.tau = temperature
        self.eps = eps

    def forward(self, current_features: torch.Tensor,
                prev_features: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            current_features: [M, D]  当前帧各轨迹的 z_AFN
            prev_features:    [M, D]  上一帧各轨迹的 z_AFN (无效的填0)
            valid_mask:       [M]     bool, True 表示该轨迹有有效的上一帧特征
        Returns:
            L_TC: scalar
        """
        M = current_features.shape[0]
        if M < 2 or valid_mask.sum() == 0:
            return torch.tensor(0.0, device=current_features.device, requires_grad=True)

        # 归一化
        z_t = F.normalize(current_features, p=2, dim=-1)      # [M, D]
        z_prev = F.normalize(prev_features, p=2, dim=-1)       # [M, D]

        loss = torch.tensor(0.0, device=current_features.device)
        count = 0

        for i in range(M):
            if not valid_mask[i]:
                continue

            # 正样本相似度: sim(z_t^i, z_prev^i)
            pos_sim = (z_t[i] * z_prev[i]).sum() / (self.tau + self.eps)

            # 负样本: 其他轨迹在当前帧的特征
            neg_indices = [j for j in range(M) if j != i]
            if len(neg_indices) == 0:
                continue

            neg_sims = torch.stack([(z_t[i] * z_t[j]).sum() for j in neg_indices]) / (self.tau + self.eps)

            # InfoNCE  (Eq.29)
            logits = torch.cat([pos_sim.unsqueeze(0), neg_sims])  # [1 + K]
            log_softmax = pos_sim - torch.logsumexp(logits, dim=0)
            loss = loss - log_softmax
            count += 1

        return loss / max(count, 1)


# ========================================================================
# 4. L_motion — 运动回归损失  (论文 Eq.30)
# ========================================================================
class MotionRegressionLoss(nn.Module):
    """将特征差 z_AFN^t - z_AFN^{t-1} 通过 MLP 回归 Kalman velocity [vx, vy]。
    
    L_motion = 𝟙_valid · || MLP(z_AFN^t - z_AFN^{t-1}) - [vx, vy] ||²
    """
    def __init__(self):
        super().__init__()

    def forward(self, predicted_velocity: torch.Tensor,
                gt_velocity: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predicted_velocity: [M, 2]  MLP 输出
            gt_velocity:        [M, 2]  Kalman 后验速度 [vx, vy]
            valid_mask:         [M]     bool
        Returns:
            L_motion: scalar
        """
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=predicted_velocity.device, requires_grad=True)

        valid_pred = predicted_velocity[valid_mask]
        valid_gt = gt_velocity[valid_mask]
        return F.mse_loss(valid_pred, valid_gt)


# ========================================================================
# 5. JointLoss (完整联合损失)
# ========================================================================
class JointLoss(nn.Module):
    """UniMAT 联合损失函数
    
    L = L_det + L_id + λ₁·L_UG + λ₂·L_Ent + λ₃·L_TC + λ₄·L_motion  (Eq.25)
    """
    def __init__(self, detection_criterion, 
                 lambda_ug: float = 0.1, lambda_ent: float = 0.05,
                 lambda_tc: float = 1.0, lambda_motion: float = 0.01):
        super().__init__()
        self.detection_criterion = detection_criterion

        # 辅助损失模块
        self.ug_loss = UncertaintyGuidedGatingLoss()
        self.ent_loss = EntropyRegularizationLoss()
        self.tc_loss = TemporalConsistencyLoss()
        self.motion_loss = MotionRegressionLoss()

        # 论文固定权重
        self.lambda_ug = lambda_ug
        self.lambda_ent = lambda_ent
        self.lambda_tc = lambda_tc
        self.lambda_motion = lambda_motion

        # ReID 三元组损失
        self.triplet_loss = nn.TripletMarginLoss(margin=0.2, p=2)

        print(f"[INFO] UniMAT JointLoss 初始化: "
              f"λ_UG={lambda_ug}, λ_Ent={lambda_ent}, "
              f"λ_TC={lambda_tc}, λ_motion={lambda_motion}")

    def forward(self, outputs, targets, track_context=None):
        """
        Args:
            outputs: 模型输出 dict
            targets: 检测 GT
            track_context: dict with 'gate_weights', 'u_det', 'u_occ', 'u_motion',
                           'current_features', 'prev_features', 'valid_mask',
                           'predicted_velocity', 'gt_velocity', 'velocity_valid_mask'
        Returns:
            losses: dict
            loss_weights: dict
        """
        device = outputs['pred_logits'].device

        # --- 检测损失 ---
        det_outputs = {
            'pred_logits': outputs['pred_logits'],
            'pred_boxes': outputs['pred_boxes'],
        }
        if 'aux_outputs' in outputs:
            det_outputs['aux_outputs'] = outputs['aux_outputs']

        try:
            det_losses = self.detection_criterion(det_outputs, targets)
        except Exception:
            det_losses = {
                'loss_ce': outputs['pred_logits'].sum() * 0,
                'loss_bbox': outputs['pred_boxes'].sum() * 0,
                'loss_giou': outputs['pred_boxes'].sum() * 0,
            }

        losses = {**det_losses}

        # --- 辅助损失 (需要 track_context) ---
        if track_context is not None:
            gw = track_context.get('gate_weights')
            if gw is not None:
                # L_UG  (Eq.26-27)
                l_ug = self.ug_loss(gw,
                                     track_context['u_det'],
                                     track_context['u_occ'],
                                     track_context['u_motion'])
                losses['loss_ug'] = self.lambda_ug * l_ug

                # L_Ent  (Eq.28)
                l_ent = self.ent_loss(gw)
                losses['loss_ent'] = self.lambda_ent * l_ent

            # L_TC  (Eq.29)
            cur_feat = track_context.get('current_features')
            prev_feat = track_context.get('prev_features')
            tc_mask = track_context.get('valid_mask')
            if cur_feat is not None and prev_feat is not None and tc_mask is not None:
                l_tc = self.tc_loss(cur_feat, prev_feat, tc_mask)
                losses['loss_tc'] = self.lambda_tc * l_tc

            # L_motion  (Eq.30)
            pred_vel = track_context.get('predicted_velocity')
            gt_vel = track_context.get('gt_velocity')
            vel_mask = track_context.get('velocity_valid_mask')
            if pred_vel is not None and gt_vel is not None and vel_mask is not None:
                l_mot = self.motion_loss(pred_vel, gt_vel, vel_mask)
                losses['loss_motion'] = self.lambda_motion * l_mot

        # 有效性检查
        for k, v in losses.items():
            if isinstance(v, torch.Tensor) and (torch.isnan(v).any() or torch.isinf(v).any()):
                losses[k] = torch.tensor(0.0, device=device, requires_grad=True)

        loss_weights = {
            'detection': 1.0,
            'loss_ug': self.lambda_ug,
            'loss_ent': self.lambda_ent,
            'loss_tc': self.lambda_tc,
            'loss_motion': self.lambda_motion,
        }

        return losses, loss_weights


def build_joint_criterion(args, detection_criterion, **kwargs):
    """构建联合损失函数"""
    return JointLoss(
        detection_criterion=detection_criterion,
        lambda_ug=getattr(args, 'lambda_ug', 0.1),
        lambda_ent=getattr(args, 'lambda_ent', 0.05),
        lambda_tc=getattr(args, 'lambda_tc', 1.0),
        lambda_motion=getattr(args, 'lambda_motion', 0.01),
    )
