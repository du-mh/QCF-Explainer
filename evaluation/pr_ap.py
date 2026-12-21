#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pr_ap.py
========
似真性 (Plausibility) 评估: 对单个 (data_graph, query_graph) 实例
对比 Ours 与各 baseline 选出的边落入真值边集 (E_gt) 的程度。

输入:
    --project-root : 项目根目录
    --dataset      : 数据图名 (例如 yeast, human, synth)
    --query        : 查询图名 (例如 query_dense_4_115)
    --model-name   : 模型名 (默认 FlowSC)
    --gt-threshold : 真值快照阈值 (默认 80, 即读 gt_80.csv)
    --k-mode       : auto=用 Ours 原生输出边数; manual=用 --manual-k
    --manual-k     : 当 k-mode=manual 时使用
    --methods      : 对比方法列表

输出路径:
    results/<model_name>/<dataset>_<query>/evaluation/pr_ap/
    ├── per_query_metrics.csv     # 各方法指标 (AP, P@k, R@k)
    ├── pr_curve_points.csv       # 完整 PR 曲线点
    ├── pr_curve.png              # PR 曲线图
    └── summary.json              # 评估摘要
"""

import os
import sys
import csv
import json
import math
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. 边规范化工具
# =============================================================================

def edge_key(u: int, v: int) -> Tuple[int, int]:
    """将无向边统一表示为 (较小节点, 较大节点)。"""
    u, v = int(u), int(v)
    if u <= v:
        return (u, v)
    return (v, u)


def load_gt_edges(gt_csv_path: str) -> Set[Tuple[int, int]]:
    """从 gt_<threshold>.csv 加载真值边集合 E_gt。"""
    gt_edges = set()
    with open(gt_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                u, v = int(row["edge_u"]), int(row["edge_v"])
                gt_edges.add(edge_key(u, v))
            except (KeyError, ValueError):
                continue
    return gt_edges


# =============================================================================
# 2. 加载各方法的边分数
# =============================================================================

METHOD_SPECS = {
    "ours": {
        "relative_dir": "edge_redundant_explainer",
        "filenames": ["edge_scores.csv", "edge_contributions.csv"],
        "score_columns": [
            "score", "conditional_drop", "contribution",
            "importance", "edge_score", "marginal_drop", "drop",
        ],
    },
    "cf_gnnexplainer": {
        "relative_dir": os.path.join("baseline", "cf_gnnexplainer"),
        "filenames": [
            "cf_gnnexplainer_edge_scores.csv",
            "cfgnnexplainer_edge_scores.csv",
        ],
        "score_columns": [
            "score", "cf_gnnexplainer_score", "cf_score",
            "counterfactual_score", "deletion_score",
            "edge_score", "importance", "mask_score",
        ],
    },
    "gnnexplainer": {
        "relative_dir": os.path.join("baseline", "gnnexplainer"),
        "filenames": ["gnnexplainer_edge_scores.csv"],
        "score_columns": [
            "score", "gnnexplainer_score", "edge_score",
            "importance", "mask_score", "edge_mask",
        ],
    },
    "gnnshap": {
        "relative_dir": os.path.join("baseline", "gnnshap"),
        "filenames": ["gnnshap_edge_scores.csv"],
        "score_columns": [
            "score", "gnnshap_score", "gnnshap_value",
            "shapley_value", "shap_value", "phi",
            "edge_score", "importance", "positive_score", "abs_score",
        ],
    },
    "grad": {
        "relative_dir": os.path.join("baseline", "grad"),
        "filenames": ["grad_edge_scores.csv", "gradient_edge_scores.csv"],
        "score_columns": [
            "score", "grad_score", "gradient_score",
            "abs_grad", "gradient", "edge_score", "importance",
        ],
    },
    "occlusion": {
        "relative_dir": os.path.join("baseline", "occlusion"),
        "filenames": ["occlusion_edge_scores.csv"],
        "score_columns": [
            "score", "occlusion_score", "occlusion_drop",
            "prediction_drop", "conditional_drop",
            "marginal_drop", "drop", "edge_score", "importance",
        ],
    },
    "random": {
        "relative_dir": os.path.join("baseline", "random"),
        "filenames": ["random_edge_scores.csv"],
        "score_columns": [
            "score", "random_score", "edge_score", "importance",
        ],
    },
}

DEFAULT_METHODS = list(METHOD_SPECS.keys())

EDGE_COLUMN_PAIRS = [
    ("edge_u", "edge_v"),
    ("u", "v"),
    ("src", "dst"),
    ("source", "target"),
]

GENERIC_SCORE_COLUMNS = [
    "score", "edge_score", "importance", "conditional_drop",
    "prediction_drop", "marginal_drop", "drop", "contribution",
    "mask_score", "edge_mask", "gnnexplainer_score",
    "gnnshap_score", "gnnshap_value", "cf_gnnexplainer_score",
    "cf_score", "grad_score", "gradient_score", "occlusion_score",
    "occlusion_drop", "random_score", "positive_score",
    "abs_score", "shapley_value", "shap_value", "phi",
]


def discover_score_file(
    method: str, experiment_dir: str,
) -> Optional[str]:
    """自动寻找某方法的边分数文件。"""
    if method not in METHOD_SPECS:
        return None

    spec = METHOD_SPECS[method]
    method_dir = os.path.join(experiment_dir, spec["relative_dir"])

    for filename in spec["filenames"]:
        path = os.path.join(method_dir, filename)
        if os.path.isfile(path):
            return os.path.abspath(path)

    if os.path.isdir(method_dir):
        candidates = []
        for pattern in ["*edge*score*.csv", "*edge*contribution*.csv", "*.csv"]:
            candidates.extend(Path(method_dir).rglob(pattern))

        filtered = []
        seen = set()
        for path in candidates:
            if not path.is_file():
                continue
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            lower_name = path.name.lower()
            excluded = ["history", "summary", "diagnostic",
                        "candidate", "selected", "deletion",
                        "evaluation", "combined"]
            if any(t in lower_name for t in excluded):
                continue
            filtered.append(path)

        def priority(path: Path) -> Tuple[int, int, str]:
            filename = path.name.lower()
            normalized_method = method.replace("_", "")
            normalized_filename = filename.replace("_", "")
            contains_method = 0 if normalized_method in normalized_filename else 1
            contains_edge_score = 0 if "edge" in filename and "score" in filename else 1
            return (contains_method, contains_edge_score, filename)

        filtered.sort(key=priority)
        if filtered:
            return str(filtered[0].resolve())

    return None


def detect_edge_columns(fieldnames: List[str]) -> Tuple[str, str]:
    field_set = set(fieldnames)
    for u_col, v_col in EDGE_COLUMN_PAIRS:
        if u_col in field_set and v_col in field_set:
            return u_col, v_col
    raise ValueError(f"无法识别边端点列：{list(fieldnames)}")


def detect_score_column(method: str, fieldnames: List[str]) -> Tuple[str, bool]:
    field_set = set(fieldnames)
    for column in METHOD_SPECS[method]["score_columns"]:
        if column in field_set:
            return column, False
    for column in GENERIC_SCORE_COLUMNS:
        if column in field_set:
            return column, False
    if "rank" in field_set:
        return "rank", True
    raise ValueError(f"{method} 的 CSV 中无法识别分数列：{list(fieldnames)}")


def _maybe_int(value) -> Optional[int]:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _maybe_float(value) -> Optional[float]:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def load_method_edges(
    method: str, score_path: str,
) -> List[Tuple[Tuple[int, int], float]]:
    """读取一种方法的边分数, 按分数降序排序返回。"""
    best_scores: Dict[Tuple[int, int], float] = {}

    with open(score_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV 为空或没有表头：{score_path}")

        u_col, v_col = detect_edge_columns(reader.fieldnames)
        score_col, rank_fallback = detect_score_column(method, reader.fieldnames)

        for row in reader:
            raw_u = _maybe_int(row.get(u_col))
            raw_v = _maybe_int(row.get(v_col))
            raw_score = _maybe_float(row.get(score_col))

            if raw_u is None or raw_v is None or raw_score is None:
                continue

            edge = edge_key(raw_u, raw_v)
            score = -raw_score if rank_fallback else raw_score

            if edge not in best_scores:
                best_scores[edge] = score
            else:
                best_scores[edge] = max(best_scores[edge], score)

    return sorted(best_scores.items(), key=lambda x: x[1], reverse=True)


# =============================================================================
# 3. 截断 AP 计算
# =============================================================================

def compute_truncated_pr(
    ranked_edges: List[Tuple[int, int]],
    gt_edges: Set[Tuple[int, int]],
    k: int,
) -> Dict:
    """
    计算单个方法在单个查询上的截断 PR 指标。

    返回:
        - ap: 截断 AP (梯形积分, t=1..k)
        - precision_at_k: Precision@k
        - recall_at_k: Recall@k
        - recalls: List[float] of length k
        - precisions: List[float] of length k
        - hits_per_t: List[int] of length k
    """
    if k <= 0 or len(gt_edges) == 0:
        return {
            "ap": 0.0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "recalls": [0.0] * max(k, 0),
            "precisions": [0.0] * max(k, 0),
            "hits_per_t": [0] * max(k, 0),
        }

    total_gt = len(gt_edges)
    recalls, precisions, hits_per_t = [], [], []
    tp_cumsum = 0

    top_k_edges = ranked_edges[:k]

    for t in range(1, k + 1):
        hit = 0
        if t <= len(top_k_edges):
            edge = top_k_edges[t - 1]
            if edge in gt_edges:
                tp_cumsum += 1
                hit = 1

        precision = tp_cumsum / t
        recall = tp_cumsum / total_gt
        precisions.append(precision)
        recalls.append(recall)
        hits_per_t.append(hit)

    # 梯形积分: sum_{i=1}^{k-1} (recall[i] - recall[i-1]) * precision[i]
    ap = 0.0
    for i in range(1, k):
        recall_delta = recalls[i] - recalls[i - 1]
        ap += recall_delta * precisions[i]

    return {
        "ap": ap,
        "precision_at_k": precisions[-1],
        "recall_at_k": recalls[-1],
        "recalls": recalls,
        "precisions": precisions,
        "hits_per_t": hits_per_t,
    }


# =============================================================================
# 4. 路径工具
# =============================================================================

def find_gt_path(
    project_root: str, dataset_name: str,
    query_name: str, threshold: int,
) -> Optional[str]:
    """
    定位真值边集文件。
    路径: datasets/gt_explain/<dataset>_<query>/gt_<threshold>.csv
    """
    gt_dir = os.path.join(
        project_root, "datasets", "gt_explain",
        f"{dataset_name}_{query_name}",
    )
    gt_path = os.path.join(gt_dir, f"gt_{threshold}.csv")
    if os.path.isfile(gt_path):
        return gt_path
    return None


def get_experiment_dir(
    project_root: str, model_name: str,
    dataset_name: str, query_name: str,
) -> str:
    return os.path.join(
        project_root, "results", model_name,
        f"{dataset_name}_{query_name}",
    )


def get_pr_ap_output_dir(
    project_root: str, model_name: str,
    dataset_name: str, query_name: str,
) -> str:
    """
    获取 pr_ap 输出目录路径。
    路径: results/<model_name>/<dataset>_<query>/evaluation/pr_ap/
    """
    return os.path.join(
        project_root, "results", model_name,
        f"{dataset_name}_{query_name}", "evaluation", "pr_ap",
    )


# =============================================================================
# 5. CSV / JSON 保存
# =============================================================================

def save_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("")
        return

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# =============================================================================
# 6. 绘图：单查询 PR 曲线
# =============================================================================

def plot_pr_curve(
    method_curves: Dict[str, Tuple[List[float], List[float]]],
    k_i: int,
    gt_size: int,
    dataset_name: str,
    query_name: str,
    output_path: str,
) -> None:
    """绘制单个查询实例的 PR 曲线 (折线图)。"""
    color_palette = {
        "ours": "#E63946",
        "gnnexplainer": "#457B9D",
        "gnnshap": "#2A9D8F",
        "grad": "#E9C46A",
        "occlusion": "#F4A261",
        "cf_gnnexplainer": "#9B5DE5",
        "random": "#888888",
    }

    METHOD_DISPLAY_NAMES = {
    "ours": "Ours",
    "gnnshap": "GNNShap",
    "occlusion": "Occlusion",
    "grad": "Gradient",
    "gnnexplainer": "GNNExplainer",
    "cf_gnnexplainer": "CF-GNNExplainer",
    "random": "Random",
}

    fig, ax = plt.subplots(figsize=(8, 6))

    method_order = sorted(method_curves.keys(), key=lambda m: (0 if m == "ours" else 1, m))

    for method in method_order:
        recalls, precisions = method_curves[method]
        if not recalls:
            continue

        color = color_palette.get(method, "#333333")
        if method == "ours":
            lw, ls, marker_size, alpha = 2.5, "-", 5, 1.0
        else:
            lw, ls, marker_size, alpha = 1.4, "--", 3, 0.85

        ap_val = _compute_ap_from_curve(recalls, precisions)
        display_name = METHOD_DISPLAY_NAMES.get(method, method)
        ax.plot(
            recalls, precisions,
            color=color, linewidth=lw, linestyle=ls,
            marker='o', markersize=marker_size,
            markevery=max(1, len(recalls) // 10),
            alpha=alpha,
            label=f"{display_name} (AP={ap_val:.3f})",
        )

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(
        f"PR",
        #f"(k_i = {k_i}, |E_gt| = {gt_size}, curve truncated at k_i)",
        fontsize=11,
    )

    max_recall = max((r[-1] for r, _ in method_curves.values() if r), default=1.0)
    ax.set_xlim(-0.02, max(1.05, max_recall * 1.05))
    ax.set_ylim(-0.02, 1.05)
    #ax.grid(True, linestyle="--", alpha=0.4)
    ax.grid(False)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def _compute_ap_from_curve(recalls: List[float], precisions: List[float]) -> float:
    ap = 0.0
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return ap


# =============================================================================
# 7. 主程序
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PR-AP plausibility evaluation for a single (data, query) instance.",
    )
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--dataset", required=True,
                        help="数据图名 (例如 yeast, human, synth)")
    parser.add_argument("--query", required=True,
                        help="查询图名 (例如 query_dense_4_115)")
    parser.add_argument("--model-name", default="FlowSC")
    parser.add_argument("--gt-threshold", type=int, default=80,
                        help="真值快照阈值 (默认 80)")
    parser.add_argument("--k-mode", choices=["auto", "manual"], default="auto",
                        help="auto=Ours 原生输出边数; manual=使用 --manual-k")
    parser.add_argument("--manual-k", type=int, default=None,
                        help="当 --k-mode=manual 时使用")
    parser.add_argument("--methods", nargs="+",
                        default=["ours", "gnnexplainer", "gnnshap",
                                 "grad", "occlusion", "cf_gnnexplainer", "random"],
                        help="需要对比的解释方法列表")
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    dataset_name = args.dataset
    query_name = args.query

    experiment_dir = get_experiment_dir(
        project_root, args.model_name, dataset_name, query_name,
    )
    output_dir = get_pr_ap_output_dir(
        project_root, args.model_name, dataset_name, query_name,
    )

    print("=" * 70)
    print("PR-AP Plausibility Evaluation (Single Query)")
    print("=" * 70)
    print(f"project_root : {project_root}")
    print(f"dataset      : {dataset_name}")
    print(f"query        : {query_name}")
    print(f"model_name   : {args.model_name}")
    print(f"gt_threshold : {args.gt_threshold} (gt_{args.gt_threshold}.csv)")
    print(f"k_mode       : {args.k_mode}", end="")
    if args.k_mode == "manual":
        print(f" (manual_k={args.manual_k})", end="")
    print()
    print(f"methods      : {args.methods}")
    print(f"experiment_dir: {experiment_dir}")
    print(f"output_dir   : {output_dir}")
    print("=" * 70)

    if not os.path.isdir(experiment_dir):
        print(f"[Error] Experiment dir not found: {experiment_dir}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # ---- 1) 真值边集 ----
    gt_path = find_gt_path(
        project_root, dataset_name, query_name, args.gt_threshold,
    )
    if gt_path is None:
        print(
            f"[Skip] GT file not found: "
            f"datasets/gt_explain/{dataset_name}_{query_name}/gt_{args.gt_threshold}.csv"
        )
        sys.exit(1)
    gt_edges = load_gt_edges(gt_path)
    if len(gt_edges) == 0:
        print(f"[Skip] Empty GT set")
        sys.exit(1)
    print(f"GT edges: {len(gt_edges)} (from {gt_path})")

    # ---- 2) 加载各方法边分数 ----
    method_edges: Dict[str, List[Tuple[int, int]]] = {}
    for method in args.methods:
        score_file = discover_score_file(method, experiment_dir)
        if score_file is None:
            print(f"[Warn] {method}: score file not found, skip")
            continue
        ranked = load_method_edges(method, score_file)
        method_edges[method] = [e for e, _ in ranked]
        print(
            f"{method}: {len(ranked)} valid edges  "
            f"({os.path.relpath(score_file, project_root)})"
        )

    if "ours" not in method_edges:
        print(f"[Error] Ours not available")
        sys.exit(1)

    # ---- 3) k_i ----
    if args.k_mode == "manual":
        k_i = args.manual_k
    else:
        k_i = len(method_edges["ours"])

    if k_i is None or k_i <= 0:
        print(f"[Error] k_i = {k_i} invalid")
        sys.exit(1)
    print(f"k_i = {k_i}")

    # ---- 4) 评估每种方法 ----
    per_query_records = []
    full_curves: Dict[str, Tuple[List[float], List[float]]] = {}
    pr_curve_rows = []

    for method in args.methods:
        if method not in method_edges:
            continue

        ranked = method_edges[method]
        metrics = compute_truncated_pr(ranked, gt_edges, k_i)

        record = {
            "dataset": dataset_name,
            "query": query_name,
            "method": method,
            "k_i": k_i,
            "gt_size": len(gt_edges),
            "truncated_ap": f"{metrics['ap']:.6f}",
            "precision_at_k": f"{metrics['precision_at_k']:.6f}",
            "recall_at_k": f"{metrics['recall_at_k']:.6f}",
        }
        per_query_records.append(record)
        full_curves[method] = (metrics["recalls"], metrics["precisions"])

        for t, (r, p, h) in enumerate(
            zip(metrics["recalls"], metrics["precisions"], metrics["hits_per_t"]), 1,
        ):
            pr_curve_rows.append({
                "dataset": dataset_name,
                "query": query_name,
                "method": method,
                "k_i": k_i,
                "t": t,
                "hit": h,
                "recall": f"{r:.6f}",
                "precision": f"{p:.6f}",
            })

        print(
            f"  {method:<20} AP={metrics['ap']:.4f}  "
            f"P@k={metrics['precision_at_k']:.4f}  "
            f"R@k={metrics['recall_at_k']:.4f}"
        )

    # ---- 5) 保存结果 ----
    save_csv(os.path.join(output_dir, "per_query_metrics.csv"), per_query_records)
    print(f"\n[Save] per_query_metrics.csv -> {output_dir}")

    if pr_curve_rows:
        save_csv(os.path.join(output_dir, "pr_curve_points.csv"), pr_curve_rows)
        print(f"[Save] pr_curve_points.csv -> {output_dir}")

    plot_pr_curve(
        full_curves, k_i, len(gt_edges),
        dataset_name, query_name,
        os.path.join(output_dir, "pr_curve.png"),
    )
    print(f"[Plot] pr_curve.png -> {output_dir}")

    summary_data = {
        "dataset": dataset_name,
        "query": query_name,
        "gt_path": os.path.relpath(gt_path, project_root),
        "gt_threshold": args.gt_threshold,
        "k_i": k_i,
        "gt_size": len(gt_edges),
        "k_mode": args.k_mode,
        "manual_k": args.manual_k,
        "methods": {
            r["method"]: {
                "truncated_ap": float(r["truncated_ap"]),
                "precision_at_k": float(r["precision_at_k"]),
                "recall_at_k": float(r["recall_at_k"]),
            }
            for r in per_query_records
        },
    }
    save_json(os.path.join(output_dir, "summary.json"), summary_data)
    print(f"[Save] summary.json -> {output_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()