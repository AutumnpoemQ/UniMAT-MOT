# -*- coding: utf-8 -*-
"""
omega_mot 运动先验调节消融实验
================================
回答审稿人问题:
  "The omega_mot regulation is introduced to fix the MAA-alone IDSW problem
   but is never ablated. What is the effect of enabling vs disabling it in
   the full framework? What values do omega_0, eta, rho take?
   Are they tuned per dataset?"

实验设计:
  A) 主消融: full_unimat 框架下，开启 vs 关闭 omega_mot
  B) 超参数敏感性: 固定 full_unimat，扫描 (omega_0, eta, rho) 组合
  C) MAA-alone 对比: 仅 MAA 时，开启 vs 关闭 omega_mot (验证论文声明)
"""

import os, sys, csv, time, argparse, json
import numpy as np
from collections import defaultdict
from PIL import Image
import torch

# 路径设置
_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_this_dir)
sys.path.insert(0, _this_dir)
sys.path.append(_parent_dir)

from joint_detection_tracking_model import MotionPriorRegulation
from integrated_tracking_system import IntegratedTrackingSystem

# 复用消融实验的评估工具
from ablation_mot20 import (
    find_sequences, read_seqinfo, DeformableDETRDetector,
    load_gt_person_boxes, compute_map50_person,
    _is_person, _get_conf_generic, bbox_to_xyxy, xyxy_to_xywh,
    ensure_dir, validate_mot_file, postprocess_mot_file,
    eval_motmetrics, eval_hota, simple_mot_evaluation,
)


# ============================================================
# 实验配置
# ============================================================
# A) 主消融: full_unimat with/without omega_mot
ABLATION_OMEGA_ENABLED = [
    {
        "name": "full_unimat_with_omega",
        "desc": "Full UniMAT + omega_mot regulation (默认配置)",
        "use_omega_mot": True,
        "omega_params": {"omega_0": 1.0, "eta": 1.0, "rho": 0.5},
        "mode": "track",
        "use_lstm": True, "use_temporal_attn": True,
        "use_cross_modal_attn": True, "use_motion_aware_gate": True,
        "use_afn": True, "fusion_mode": "attention", "cost_consistency": True,
    },
    {
        "name": "full_unimat_no_omega",
        "desc": "Full UniMAT WITHOUT omega_mot (z_M 不做调制)",
        "use_omega_mot": False,
        "omega_params": None,
        "mode": "track",
        "use_lstm": True, "use_temporal_attn": True,
        "use_cross_modal_attn": True, "use_motion_aware_gate": True,
        "use_afn": True, "fusion_mode": "attention", "cost_consistency": True,
    },
]

# B) 超参数敏感性 (在 full_unimat 下)
HYPERPARAM_GRID = [
    # (omega_0, eta, rho) — 论文默认值
    {"omega_0": 1.0, "eta": 1.0, "rho": 0.5, "label": "default"},
    # omega_0 变化: 降低基础权重
    {"omega_0": 0.5, "eta": 1.0, "rho": 0.5, "label": "omega0=0.5"},
    {"omega_0": 1.5, "eta": 1.0, "rho": 0.5, "label": "omega0=1.5"},
    {"omega_0": 2.0, "eta": 1.0, "rho": 0.5, "label": "omega0=2.0"},
    # eta 变化: 遮挡抑制强度
    {"omega_0": 1.0, "eta": 0.5, "rho": 0.5, "label": "eta=0.5"},
    {"omega_0": 1.0, "eta": 2.0, "rho": 0.5, "label": "eta=2.0"},
    # rho 变化: 运动不确定性抑制强度
    {"omega_0": 1.0, "eta": 1.0, "rho": 0.1, "label": "rho=0.1"},
    {"omega_0": 1.0, "eta": 1.0, "rho": 1.0, "label": "rho=1.0"},
]

# C) MAA-alone 对比 (验证论文声明: MAA alone + omega_mot → IDSW下降)
ABLATION_MAA_ALONE = [
    {
        "name": "maa_alone_with_omega",
        "desc": "MAA-only + omega_mot regulation",
        "use_omega_mot": True,
        "omega_params": {"omega_0": 1.0, "eta": 1.0, "rho": 0.5},
        "mode": "track",
        "use_lstm": True, "use_temporal_attn": False,
        "use_cross_modal_attn": False, "use_motion_aware_gate": True,
        "use_afn": False, "fusion_mode": "gated",
    },
    {
        "name": "maa_alone_no_omega",
        "desc": "MAA-only WITHOUT omega_mot",
        "use_omega_mot": False,
        "omega_params": None,
        "mode": "track",
        "use_lstm": True, "use_temporal_attn": False,
        "use_cross_modal_attn": False, "use_motion_aware_gate": True,
        "use_afn": False, "fusion_mode": "gated",
    },
]


def make_tracker(model_path, conf_thr, device, exp_cfg, shared_detector=None):
    """创建跟踪器，支持 omega_mot 开关和参数覆盖。"""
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

    # 功能开关
    for flag in ["use_lstm", "use_temporal_attn", "use_cross_modal_attn",
                 "use_motion_aware_gate", "use_afn", "cost_consistency"]:
        if hasattr(tracker, flag):
            setattr(tracker, flag, exp_cfg.get(flag, False))

    # omega_mot 调制开关
    if not exp_cfg.get("use_omega_mot", True):
        # 禁用: 将 omega_mot 设为恒等变换 (omega_0=1, eta=0, rho=0)
        tracker.motion_regulation = MotionPriorRegulation(
            omega_0=1.0, eta=0.0, rho=0.0, omega_min=1.0, omega_max=1.0)
        print(f"  [omega_mot] DISABLED — ω_mot ≡ 1.0 (恒等)")
    elif exp_cfg.get("omega_params") is not None:
        params = exp_cfg["omega_params"]
        tracker.motion_regulation = MotionPriorRegulation(
            omega_0=params["omega_0"], eta=params["eta"], rho=params["rho"])
        print(f"  [omega_mot] ENABLED — ω₀={params['omega_0']}, η={params['eta']}, ρ={params['rho']}")

    return tracker


def run_single_experiment(exp_cfg, seq2frames, mot20_root, detector,
                          model_path, conf_thr, device, out_root, gt_all):
    """运行单个实验并返回指标。"""
    name = exp_cfg["name"]
    print(f"\n{'='*60}")
    print(f"  实验: {name}")
    print(f"  描述: {exp_cfg.get('desc', '')}")
    print(f"{'='*60}")

    tracker = make_tracker(model_path, conf_thr, device, exp_cfg, shared_detector=detector)

    pred_dir = ensure_dir(os.path.join(out_root, "mot", name))
    dets_all = defaultdict(lambda: defaultdict(list))
    all_times = []

    for seq, frames in seq2frames.items():
        tracker.reset_tracker()
        mot_txt = os.path.join(pred_dir, f"{seq}.txt")
        fmot = open(mot_txt, "w", encoding="utf-8")

        for i, fp in enumerate(frames, start=1):
            img = Image.open(fp).convert('RGB')
            t0 = time.perf_counter()
            res = tracker.track_frame(img, i)
            t1 = time.perf_counter()
            all_times.append((t1 - t0) * 1000.0)

            tracks = res.get('tracks', [])
            dets = res.get('detections', [])

            # MOT 导出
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
                    fmot.write(f"{i},{tid},{x:.1f},{y:.1f},{w:.1f},{h:.1f},{conf:.4f},1,1,0\n")

            # mAP 池
            baseline_ref = detector.detect_person_only(img)
            for bbox, score in zip(baseline_ref['boxes'], baseline_ref['scores']):
                dets_all[seq][i].append((bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox), float(score)))

        fmot.close()
        validate_mot_file(mot_txt, f"{name}-{seq}")
        postprocess_mot_file(mot_txt)

    # 计算指标
    avg_ms = np.mean(all_times) if all_times else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    map50 = compute_map50_person(dets_all, gt_all)

    # MOT 指标
    id_metrics = eval_motmetrics(mot20_root, os.path.join(out_root, "mot"))
    hota_metrics = eval_hota(mot20_root, os.path.join(out_root, "mot"))

    metrics = {
        "name": name,
        "mAP50": round(map50, 4),
        "IDF1": round(hota_metrics.get(name, {}).get("IDF1", id_metrics.get(name, {}).get("IDF1", 0.0)), 4),
        "HOTA": round(hota_metrics.get(name, {}).get("HOTA", 0.0), 4),
        "MOTA": round(hota_metrics.get(name, {}).get("MOTA", 0.0), 4),
        "IDSW": int(hota_metrics.get(name, {}).get("IDSW", id_metrics.get(name, {}).get("IDSW", 0))),
        "FPS": round(fps, 2),
    }
    print(f"\n  [结果] {name}: HOTA={metrics['HOTA']}, MOTA={metrics['MOTA']}, "
          f"IDF1={metrics['IDF1']}, IDSW={metrics['IDSW']}, FPS={metrics['FPS']}")
    return metrics


def run_all(mot20_root, model_path, out_root, device, conf_thr, limit=None):
    device = device if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    seq2frames = find_sequences(mot20_root)
    if not seq2frames:
        print(f"[ERROR] 在 {mot20_root} 下未发现序列")
        return

    if limit:
        seq2frames = {k: v[:limit] for k, v in seq2frames.items()}

    # GT
    gt_root = mot20_root
    if not os.path.exists(os.path.join(mot20_root, "MOT20-01")):
        if os.path.exists(os.path.join(mot20_root, "train")):
            gt_root = os.path.join(mot20_root, "train")
    gt_all = load_gt_person_boxes(gt_root)

    # 共享检测器
    detector = DeformableDETRDetector(model_path, conf_thr=conf_thr, device=device)

    all_results = []
    metr_dir = ensure_dir(os.path.join(out_root, "metrics"))

    # ============ Part A: 主消融 (with vs without omega_mot) ============
    print("\n" + "=" * 70)
    print("  Part A: Full UniMAT — omega_mot enabled vs disabled")
    print("=" * 70)
    for exp in ABLATION_OMEGA_ENABLED:
        metrics = run_single_experiment(
            exp, seq2frames, mot20_root, detector, model_path, conf_thr, device, out_root, gt_all)
        all_results.append(metrics)

    # ============ Part B: 超参数敏感性 ============
    print("\n" + "=" * 70)
    print("  Part B: Hyperparameter sensitivity (omega_0, eta, rho)")
    print("=" * 70)
    for hp in HYPERPARAM_GRID:
        exp = {
            "name": f"hp_{hp['label']}",
            "desc": f"omega_0={hp['omega_0']}, eta={hp['eta']}, rho={hp['rho']}",
            "use_omega_mot": True,
            "omega_params": {"omega_0": hp["omega_0"], "eta": hp["eta"], "rho": hp["rho"]},
            "mode": "track",
            "use_lstm": True, "use_temporal_attn": True,
            "use_cross_modal_attn": True, "use_motion_aware_gate": True,
            "use_afn": True, "fusion_mode": "attention", "cost_consistency": True,
        }
        metrics = run_single_experiment(
            exp, seq2frames, mot20_root, detector, model_path, conf_thr, device, out_root, gt_all)
        all_results.append(metrics)

    # ============ Part C: MAA-alone 对比 ============
    print("\n" + "=" * 70)
    print("  Part C: MAA-alone — omega_mot enabled vs disabled")
    print("=" * 70)
    for exp in ABLATION_MAA_ALONE:
        metrics = run_single_experiment(
            exp, seq2frames, mot20_root, detector, model_path, conf_thr, device, out_root, gt_all)
        all_results.append(metrics)

    # ============ 汇总输出 ============
    csv_path = os.path.join(metr_dir, "omega_mot_ablation.csv")
    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "mAP50", "IDF1", "HOTA", "MOTA", "IDSW", "FPS",
                      "omega_0", "eta", "rho", "omega_enabled"])
        for r in all_results:
            name = r["name"]
            # 查找对应的超参数
            omega_0, eta, rho, enabled = "—", "—", "—", "—"
            for exp in ABLATION_OMEGA_ENABLED + ABLATION_MAA_ALONE:
                if exp["name"] == name:
                    enabled = str(exp.get("use_omega_mot", True))
                    p = exp.get("omega_params")
                    if p:
                        omega_0, eta, rho = p["omega_0"], p["eta"], p["rho"]
                    break
            for hp in HYPERPARAM_GRID:
                if name == f"hp_{hp['label']}":
                    omega_0, eta, rho = hp["omega_0"], hp["eta"], hp["rho"]
                    enabled = "True"
                    break

            wr.writerow([name, r["mAP50"], r["IDF1"], r["HOTA"], r["MOTA"], r["IDSW"], r["FPS"],
                         omega_0, eta, rho, enabled])

    print(f"\n[DONE] 结果写入: {csv_path}")

    # 打印汇总表格
    print(f"\n{'='*90}")
    print(f"  omega_mot Ablation Results Summary")
    print(f"{'='*90}")
    print(f"  {'Experiment':<30} {'HOTA':>7} {'MOTA':>7} {'IDF1':>7} {'IDSW':>6} {'FPS':>6}")
    print(f"  {'-'*30} {'-----':>7} {'-----':>7} {'-----':>7} {'----':>6} {'----':>6}")
    for r in all_results:
        print(f"  {r['name']:<30} {r['HOTA']:>7.4f} {r['MOTA']:>7.4f} {r['IDF1']:>7.4f} {r['IDSW']:>6d} {r['FPS']:>6.1f}")
    print(f"{'='*90}")

    # 保存 JSON
    json_path = os.path.join(metr_dir, "omega_mot_ablation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"[INFO] JSON 结果: {json_path}")


def main():
    ap = argparse.ArgumentParser("omega_mot Ablation Experiment")
    ap.add_argument("--mot20", type=str, required=True, help="MOT20 根目录")
    ap.add_argument("--model", type=str, default="configs/r50_deformable_detr-checkpoint.pth")
    ap.add_argument("--out", type=str, default="out_omega_ablation")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="每序列最多帧数")
    args = ap.parse_args()

    run_all(
        mot20_root=args.mot20,
        model_path=args.model,
        out_root=args.out,
        device=args.device,
        conf_thr=args.conf,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
