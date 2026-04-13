# -*- coding: utf-8 -*-
"""
实验 1：端到端 FPS 与轻量化验证（D-DETR）
==========================================
回应审稿人对 FPS 太低和优化策略没有实际数值的顾虑。

实验配置：
  (1) Full Pipeline:     TSA+CMA+MAA, L=10   (论文默认)
  (2) Light-A (no MAA):  TSA+CMA only, L=10  (去掉 MAA 分支)
  (3) Light-B (L=5):     TSA+CMA+MAA, L=5    (缩短记忆窗口)
  (4) Light-C (L=3):     TSA+CMA+MAA, L=3    (更短记忆窗口)
  (5) Light-D (综合):    TSA+CMA only, L=5   (去MAA + 缩短窗口)
  (6) Light-E (no Had):  TSA+CMA+MAA, L=10, λ≡0  (去掉 Hadamard 非线性)

测量指标：
  - 端到端 FPS（含检测 + 跟踪 + 后处理）
  - IDF1、HOTA（核心追踪指标）
  - MOTA、IDSW（辅助指标）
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

# 复用 ablation_mot20 的检测器和评估工具
from ablation_mot20 import (
    find_sequences, read_seqinfo, DeformableDETRDetector,
    load_gt_person_boxes, compute_map50_person,
    _is_person, _get_conf_generic, bbox_to_xyxy, xyxy_to_xywh,
    ensure_dir, validate_mot_file, postprocess_mot_file,
    simple_mot_evaluation,
)


# ============================================================
# 实验配置定义
# ============================================================
EXPERIMENTS = [
    # (1) Full Pipeline — 论文默认配置
    {
        "name": "full_L10",
        "desc": "Full Pipeline: TSA+CMA+MAA, L=10 (论文默认)",
        "use_lstm": True,
        "use_temporal_attn": True,
        "use_cross_modal_attn": True,
        "use_motion_aware_gate": True,
        "use_afn": True,
        "fusion_mode": "attention",
        "cost_consistency": True,
        "sequence_length": 10,
        "force_lambda_zero": False,    # 是否强制 λ=0 (去掉 Hadamard)
    },
    # (2) Light-A: 去掉 MAA 分支
    {
        "name": "noMAA_L10",
        "desc": "Light-A: TSA+CMA only, L=10 (去掉 MAA)",
        "use_lstm": True,
        "use_temporal_attn": True,
        "use_cross_modal_attn": True,
        "use_motion_aware_gate": False,   # ← 关闭 MAA
        "use_afn": True,
        "fusion_mode": "attention",
        "cost_consistency": True,
        "sequence_length": 10,
        "force_lambda_zero": False,
    },
    # (3) Light-B: 缩短记忆窗口 L=5
    {
        "name": "full_L5",
        "desc": "Light-B: TSA+CMA+MAA, L=5 (缩短记忆窗口)",
        "use_lstm": True,
        "use_temporal_attn": True,
        "use_cross_modal_attn": True,
        "use_motion_aware_gate": True,
        "use_afn": True,
        "fusion_mode": "attention",
        "cost_consistency": True,
        "sequence_length": 5,            # ← L=5
        "force_lambda_zero": False,
    },
    # (4) Light-C: 更短记忆窗口 L=3
    {
        "name": "full_L3",
        "desc": "Light-C: TSA+CMA+MAA, L=3 (更短记忆窗口)",
        "use_lstm": True,
        "use_temporal_attn": True,
        "use_cross_modal_attn": True,
        "use_motion_aware_gate": True,
        "use_afn": True,
        "fusion_mode": "attention",
        "cost_consistency": True,
        "sequence_length": 3,            # ← L=3
        "force_lambda_zero": False,
    },
    # (5) Light-D: 综合轻量化 (去MAA + L=5)
    {
        "name": "noMAA_L5",
        "desc": "Light-D: TSA+CMA only, L=5 (综合轻量化)",
        "use_lstm": True,
        "use_temporal_attn": True,
        "use_cross_modal_attn": True,
        "use_motion_aware_gate": False,   # ← 关闭 MAA
        "use_afn": True,
        "fusion_mode": "attention",
        "cost_consistency": True,
        "sequence_length": 5,            # ← L=5
        "force_lambda_zero": False,
    },
    # (6) Light-E: 去掉 Hadamard 非线性交互 (λ≡0)
    {
        "name": "noHadamard_L10",
        "desc": "Light-E: TSA+CMA+MAA, L=10, λ≡0 (去 Hadamard)",
        "use_lstm": True,
        "use_temporal_attn": True,
        "use_cross_modal_attn": True,
        "use_motion_aware_gate": True,
        "use_afn": True,
        "fusion_mode": "attention",
        "cost_consistency": True,
        "sequence_length": 10,
        "force_lambda_zero": True,       # ← λ 强制为 0
    },
]


def make_tracker(model_path, conf_thr, device, exp_cfg, shared_detector=None):
    """创建跟踪器实例，支持 sequence_length / lambda / MAA 开关。

    为什么不直接改 IntegratedTrackingSystem 构造函数:
      保持与现有消融脚本的兼容性，通过 post-init setattr 实现参数覆盖。
    """
    base_kwargs = dict(
        detr_model_path=model_path,
        confidence_threshold=conf_thr,
        fusion_mode=exp_cfg.get("fusion_mode", "concat"),
        device=device,
    )
    tracker = IntegratedTrackingSystem(**base_kwargs)

    # 共享检测器（避免重复加载模型，节省 VRAM）
    if shared_detector is not None:
        tracker.detector = shared_detector
        tracker.use_ablation_detector = True

    # ===== 功能开关 =====
    for flag in ["use_lstm", "use_temporal_attn", "use_cross_modal_attn",
                 "use_motion_aware_gate", "use_afn", "cost_consistency"]:
        if hasattr(tracker, flag):
            setattr(tracker, flag, exp_cfg.get(flag, False))

    # ===== 记忆窗口长度 L =====
    target_L = exp_cfg.get("sequence_length", 10)
    if hasattr(tracker, "sequence_length"):
        tracker.sequence_length = target_L
        # 同时重建 track_memory 的 deque maxlen
        # 因为 defaultdict 的 factory 闭包捕获了旧的 self.sequence_length
        # 需要用新 lambda 替换
        old_data = dict(tracker.track_memory)
        from collections import deque
        tracker.track_memory = defaultdict(lambda: deque(maxlen=target_L))
        for k, v in old_data.items():
            new_q = deque(v, maxlen=target_L)
            tracker.track_memory[k] = new_q
    print(f"  [config] sequence_length = {target_L}")

    # ===== Hadamard 非线性交互开关 =====
    # 当 force_lambda_zero=True 时，将 AFN 的 InteractiveFusion 中的
    # lam 强制为 0，使 z_X = XAttn(...) 而非 Hadamard 乘积项
    if exp_cfg.get("force_lambda_zero", False):
        _patch_afn_lambda_zero(tracker)
        print(f"  [config] force_lambda_zero = True (去掉 Hadamard)")

    return tracker


def _patch_afn_lambda_zero(tracker):
    """Monkey-patch AFN 的 MetaController，使 λ 输出恒为 0。

    物理含义: λ=0 → z_X = (1-λ)·XAttn(z_T, z_C, z_M) = XAttn(...)
    等价于只保留注意力交互，去掉 element-wise 乘积项(tri-modal consensus
    + kinematic backup)，测试高阶 Hadamard 交互的贡献。
    """
    afn = getattr(tracker, "afn_module", None)
    if afn is None:
        return

    mc = getattr(afn, "meta_controller", None)
    if mc is None:
        return

    # 保留原始 forward
    _original_forward = mc.forward

    def _patched_forward(u_det, u_occ, u_motion, z_T, z_C, z_M):
        alpha, beta, gamma, lam = _original_forward(u_det, u_occ, u_motion, z_T, z_C, z_M)
        # 强制 λ=0
        lam = torch.zeros_like(lam)
        return alpha, beta, gamma, lam

    mc.forward = _patched_forward


def run_single_experiment(exp_cfg, seq2frames, mot20_root, detector,
                          model_path, conf_thr, device, out_root, gt_all):
    """运行单个实验配置，返回指标字典。"""
    name = exp_cfg["name"]
    print(f"\n{'='*65}")
    print(f"  实验: {name}")
    print(f"  描述: {exp_cfg.get('desc', '')}")
    print(f"{'='*65}")

    tracker = make_tracker(model_path, conf_thr, device, exp_cfg,
                           shared_detector=detector)

    pred_dir = ensure_dir(os.path.join(out_root, "mot", name))
    dets_all = defaultdict(lambda: defaultdict(list))
    all_times = []     # 记录每帧端到端耗时 (ms)
    frame_count = 0

    for seq, frames in seq2frames.items():
        tracker.reset_tracker()
        mot_txt = os.path.join(pred_dir, f"{seq}.txt")
        fmot = open(mot_txt, "w", encoding="utf-8")

        n_frames = len(frames)
        print(f"  [{name}] 序列 {seq}: {n_frames} 帧")

        for i, fp in enumerate(frames, start=1):
            img = Image.open(fp).convert('RGB')

            # === 端到端计时 (含检测 + 特征 + 注意力 + 关联 + 更新) ===
            t0 = time.perf_counter()
            res = tracker.track_frame(img, i)
            t1 = time.perf_counter()

            elapsed_ms = (t1 - t0) * 1000.0
            all_times.append(elapsed_ms)
            frame_count += 1

            tracks = res.get('tracks', [])
            dets = res.get('detections', [])

            # MOT 格式导出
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
                    fmot.write(f"{i},{tid},{x:.1f},{y:.1f},{w:.1f},{h:.1f},"
                               f"{conf:.4f},1,1,0\n")

            # mAP 池（使用共享检测器的结果）
            baseline_ref = detector.detect_person_only(img)
            for bbox, score in zip(baseline_ref['boxes'], baseline_ref['scores']):
                dets_all[seq][i].append((
                    bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox),
                    float(score)
                ))

        fmot.close()
        validate_mot_file(mot_txt, f"{name}-{seq}")
        postprocess_mot_file(mot_txt)

    # ============ 计算指标 ============
    # FPS 统计
    if all_times:
        avg_ms = np.mean(all_times)
        p50_ms = np.percentile(all_times, 50)
        p95_ms = np.percentile(all_times, 95)
        fps = 1000.0 / avg_ms
    else:
        avg_ms = p50_ms = p95_ms = 0.0
        fps = 0.0

    # mAP@50
    map50 = compute_map50_person(dets_all, gt_all)

    # MOT 指标 — 直接用 simple_mot_evaluation 避免 motmetrics 在大 GT 上卡死
    # simple_mot_evaluation 基于贪心匹配 + IOU≥0.5，返回 HOTA/MOTA/IDF1/IDSW
    seqs_list = list(seq2frames.keys())
    mot_results = simple_mot_evaluation(mot20_root, pred_dir, seqs_list)
    print(f"  [评估] simple_mot_evaluation -> {mot_results}")

    # 汇总
    metrics = {
        "name": name,
        "desc": exp_cfg.get("desc", ""),
        "L": exp_cfg.get("sequence_length", 10),
        "MAA": exp_cfg.get("use_motion_aware_gate", True),
        "Hadamard": not exp_cfg.get("force_lambda_zero", False),
        "mAP50": round(map50, 4),
        "IDF1": round(mot_results.get("IDF1", 0.0), 4),
        "HOTA": round(mot_results.get("HOTA", 0.0), 4),
        "MOTA": round(mot_results.get("MOTA", 0.0), 4),
        "IDSW": int(mot_results.get("IDSW", 0)),
        "FPS": round(fps, 2),
        "avg_ms": round(avg_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "total_frames": frame_count,
    }

    print(f"\n  [结果] {name}:")
    print(f"    FPS     = {metrics['FPS']:.2f}  "
          f"(avg={avg_ms:.1f}ms, p50={p50_ms:.1f}ms, p95={p95_ms:.1f}ms)")
    print(f"    IDF1    = {metrics['IDF1']:.4f}")
    print(f"    HOTA    = {metrics['HOTA']:.4f}")
    print(f"    MOTA    = {metrics['MOTA']:.4f}")
    print(f"    IDSW    = {metrics['IDSW']}")

    return metrics


# ============================================================
# 主流程
# ============================================================
def run_all(mot20_root, model_path, out_root, device, conf_thr,
            limit=None, experiments=None):
    """运行所有实验配置并汇总结果。"""
    device = device if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")
    print(f"[INFO] PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name()}")

    # 发现序列
    seq2frames = find_sequences(mot20_root)
    if not seq2frames:
        print(f"[ERROR] 在 {mot20_root} 下未发现序列")
        return
    for seq, frames in seq2frames.items():
        print(f"  序列 {seq}: {len(frames)} 帧")

    if limit:
        seq2frames = {k: v[:limit] for k, v in seq2frames.items()}
        print(f"[INFO] 限制每序列最多 {limit} 帧")

    # GT
    gt_root = mot20_root
    if not os.path.exists(os.path.join(mot20_root, "MOT20-01")):
        if os.path.exists(os.path.join(mot20_root, "train")):
            gt_root = os.path.join(mot20_root, "train")
    gt_all = load_gt_person_boxes(gt_root)
    print(f"[INFO] GT 序列数: {len(gt_all)}")

    # 共享检测器（只加载一次，节省 VRAM 和时间）
    print("[INFO] 加载共享检测器...")
    detector = DeformableDETRDetector(
        model_path, conf_thr=conf_thr, device=device)

    # 选择要运行的实验
    if experiments is None:
        experiments = EXPERIMENTS
    else:
        # 按名称过滤
        experiments = [e for e in EXPERIMENTS if e["name"] in experiments]

    all_results = []
    metr_dir = ensure_dir(os.path.join(out_root, "metrics"))

    print(f"\n{'='*70}")
    print(f"  端到端 FPS 与轻量化消融实验")
    print(f"  共 {len(experiments)} 个配置")
    print(f"{'='*70}")

    for idx, exp in enumerate(experiments, 1):
        print(f"\n[{idx}/{len(experiments)}] 运行配置: {exp['name']}")
        metrics = run_single_experiment(
            exp, seq2frames, mot20_root, detector,
            model_path, conf_thr, device, out_root, gt_all
        )
        all_results.append(metrics)

        # 逐个实验保存，避免中途断电丢数据
        _save_intermediate(all_results, metr_dir)

    # ============ 最终汇总 ============
    _print_summary_table(all_results)
    _save_csv(all_results, metr_dir)
    _save_json(all_results, metr_dir)
    _save_latex(all_results, metr_dir)

    print(f"\n[DONE] 所有结果保存在: {metr_dir}")


def _save_intermediate(results, metr_dir):
    """中间结果保存（防止中断丢数据）"""
    json_path = os.path.join(metr_dir, "fps_lightweight_partial.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def _print_summary_table(results):
    """打印易读的汇总表格"""
    print(f"\n{'='*95}")
    print(f"  端到端 FPS 与轻量化消融实验 — 结果汇总")
    print(f"{'='*95}")
    header = (f"  {'Configuration':<25} {'L':>3} {'MAA':>4} {'Had':>4} "
              f"{'FPS':>7} {'IDF1':>7} {'HOTA':>7} {'MOTA':>7} {'IDSW':>6}")
    print(header)
    print(f"  {'-'*25} {'---':>3} {'----':>4} {'----':>4} "
          f"{'------':>7} {'------':>7} {'------':>7} {'------':>7} {'-----':>6}")

    for r in results:
        maa_str = "✓" if r.get("MAA", True) else "✗"
        had_str = "✓" if r.get("Hadamard", True) else "✗"
        print(f"  {r['name']:<25} {r['L']:>3} {maa_str:>4} {had_str:>4} "
              f"{r['FPS']:>7.2f} {r['IDF1']:>7.4f} {r['HOTA']:>7.4f} "
              f"{r['MOTA']:>7.4f} {r['IDSW']:>6d}")

    print(f"{'='*95}")

    # 与 Full Pipeline 的对比 Δ
    if len(results) > 1:
        base = results[0]
        print(f"\n  Δ 相对于 {base['name']}:")
        print(f"  {'Configuration':<25} {'ΔFPS':>7} {'ΔIDF1':>8} {'ΔHOTA':>8} {'ΔIDSW':>7}")
        print(f"  {'-'*25} {'------':>7} {'-------':>8} {'-------':>8} {'------':>7}")
        for r in results[1:]:
            d_fps = r['FPS'] - base['FPS']
            d_idf1 = r['IDF1'] - base['IDF1']
            d_hota = r['HOTA'] - base['HOTA']
            d_idsw = r['IDSW'] - base['IDSW']
            fps_sign = "+" if d_fps >= 0 else ""
            print(f"  {r['name']:<25} {fps_sign}{d_fps:>6.2f} "
                  f"{d_idf1:>+8.4f} {d_hota:>+8.4f} {d_idsw:>+7d}")


def _save_csv(results, metr_dir):
    """保存 CSV 结果"""
    csv_path = os.path.join(metr_dir, "fps_lightweight_ablation.csv")
    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "description", "L", "MAA", "Hadamard",
                      "FPS", "avg_ms", "p50_ms", "p95_ms",
                      "IDF1", "HOTA", "MOTA", "IDSW", "mAP50",
                      "total_frames"])
        for r in results:
            wr.writerow([
                r["name"], r.get("desc", ""), r["L"],
                r.get("MAA", True), r.get("Hadamard", True),
                r["FPS"], r["avg_ms"], r["p50_ms"], r["p95_ms"],
                r["IDF1"], r["HOTA"], r["MOTA"], r["IDSW"],
                r["mAP50"], r["total_frames"],
            ])
    print(f"[INFO] CSV 结果: {csv_path}")


def _save_json(results, metr_dir):
    """保存 JSON 结果"""
    json_path = os.path.join(metr_dir, "fps_lightweight_ablation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[INFO] JSON 结果: {json_path}")


def _save_latex(results, metr_dir):
    """生成可直接插入论文的 LaTeX 表格。

    输出格式与论文 Table 1 对齐（Elsevier booktabs 风格）。
    """
    tex_path = os.path.join(metr_dir, "fps_lightweight_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% 自动生成的轻量化消融表格\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{End-to-end FPS and tracking accuracy under "
                "different lightweight configurations (D-DETR backbone, "
                "MOT20 dataset).}\n")
        f.write("\\label{tab:fps_lightweight}\n")
        f.write("\\setlength{\\tabcolsep}{5pt}\n")
        f.write("\\renewcommand{\\arraystretch}{1.15}\n")
        f.write("\\begin{tabular}{lcccccccc}\n")
        f.write("\\toprule\n")
        f.write("Configuration & $L$ & MAA & Hadamard & "
                "FPS$\\uparrow$ & IDF1$\\uparrow$ & HOTA$\\uparrow$ & "
                "MOTA$\\uparrow$ & IDSW$\\downarrow$ \\\\\n")
        f.write("\\midrule\n")

        for r in results:
            maa = "\\checkmark" if r.get("MAA", True) else "--"
            had = "\\checkmark" if r.get("Hadamard", True) else "--"
            f.write(
                f"{r['name']} & {r['L']} & {maa} & {had} & "
                f"{r['FPS']:.2f} & {r['IDF1']:.4f} & {r['HOTA']:.4f} & "
                f"{r['MOTA']:.4f} & {r['IDSW']} \\\\\n"
            )

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print(f"[INFO] LaTeX 表格: {tex_path}")


# ============================================================
# CLI 入口
# ============================================================
def main():
    ap = argparse.ArgumentParser(
        description="端到端 FPS 与轻量化消融实验 (D-DETR)")
    ap.add_argument("--mot20", type=str, required=True,
                    help="MOT20 数据集根目录")
    ap.add_argument("--model", type=str,
                    default="configs/r50_deformable_detr-checkpoint.pth",
                    help="D-DETR 模型路径")
    ap.add_argument("--out", type=str, default="out_fps_lightweight",
                    help="输出目录")
    ap.add_argument("--device", type=str, default="cuda:0",
                    help="计算设备")
    ap.add_argument("--conf", type=float, default=0.5,
                    help="检测置信度阈值")
    ap.add_argument("--limit", type=int, default=None,
                    help="每序列最多帧数 (调试用)")
    ap.add_argument("--exps", type=str, default=None,
                    help="逗号分隔的实验名称 (默认全部)")
    args = ap.parse_args()

    experiments = args.exps.split(",") if args.exps else None

    run_all(
        mot20_root=args.mot20,
        model_path=args.model,
        out_root=args.out,
        device=args.device,
        conf_thr=args.conf,
        limit=args.limit,
        experiments=experiments,
    )


if __name__ == "__main__":
    main()
