#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

自包含实现：
    - 自动定位解释结果
    - 逐条累计删边
    - 实时记录"边数 vs 下降比例"
    - 输出 N-equivalent (动态)、MVR、最终下降等指标
"""

import os
import sys
import csv
import json
import math
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set, Sequence

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. 边规范化工具
# =============================================================================

def edge_key(u: int, v: int) -> Tuple[int, int]:
    """
    将无向边统一表示为 (较小节点, 较大节点)。
    """
    u = int(u)
    v = int(v)
    if u <= v:
        return (u, v)
    return (v, u)


def normalize_edge_list(edges) -> List[Tuple[int, int]]:
    """
    规范化无向边列表，去除自环和重复。
    """
    result = []
    seen = set()
    for u, v in edges:
        u, v = int(u), int(v)
        if u == v:
            continue
        e = edge_key(u, v)
        if e in seen:
            continue
        seen.add(e)
        result.append(e)
    return result


# =============================================================================
# 2. 各方法的目录和分数列定义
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
    ("data_u", "data_v"),
    ("node_u", "node_v"),
]


METHOD_EDGE_COLUMN_PAIRS = {
    # 所有方法的 CSV 都带 orig_u/orig_v（原始 ID），与 root.graph 直接对齐。

    "ours": [("orig_u", "orig_v")],
    "occlusion": [("orig_u", "orig_v")],
    "gnnshap": [("orig_u", "orig_v")],
    "gnnexplainer": [("orig_u", "orig_v")],
    "cf_gnnexplainer": [("orig_u", "orig_v")],
    "grad": [("orig_u", "orig_v")],
    "random": [("orig_u", "orig_v")],
}

GENERIC_SCORE_COLUMNS = [
    "score", "edge_score", "importance", "conditional_drop",
    "prediction_drop", "marginal_drop", "drop", "contribution",
    "mask_score", "edge_mask", "gnnexplainer_score",
    "gnnshap_score", "gnnshap_value", "cf_gnnexplainer_score",
    "cf_score", "grad_score", "gradient_score", "occlusion_score",
    "occlusion_drop", "random_score", "positive_score",
    "abs_score", "shapley_value", "shap_value", "phi",
]


# =============================================================================
# 3. 路径工具
# =============================================================================

def add_project_paths(project_root: str) -> None:
    """
    将项目相关目录加入 Python 搜索路径。
    """
    candidates = [
        project_root,
        os.path.join(project_root, "explainer"),
        os.path.join(project_root, "scripts"),
        os.path.join(project_root, "baseline"),
        os.path.join(project_root, "evaluation"),
    ]
    for path in candidates:
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def resolve_path(project_root: str, path: str) -> str:
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(project_root, path))


def resolve_checkpoint_path(
        project_root: str, checkpoint_path: str, model_name: str,
) -> str:
    checkpoint_path = os.path.expanduser(str(checkpoint_path))
    checkpoint_name = os.path.basename(checkpoint_path)
    candidates = []

    if os.path.isabs(checkpoint_path):
        candidates.append(checkpoint_path)
    else:
        candidates.append(os.path.join(project_root, checkpoint_path))

    candidates.append(os.path.join(project_root, "checkpoints", checkpoint_name))
    candidates.append(os.path.join(project_root, "checkpoints", model_name, checkpoint_name))

    checked = set()
    found_path = None
    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if candidate in checked:
            continue
        checked.add(candidate)
        if os.path.isfile(candidate):
            found_path = candidate
            break

    if found_path:
        return found_path

    # 递归搜索
    checkpoint_root = os.path.join(project_root, "checkpoints")
    if os.path.isdir(checkpoint_root):
        matches = [
            str(p.resolve())
            for p in Path(checkpoint_root).rglob(checkpoint_name)
            if p.is_file()
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(
                "找到多个同名 checkpoint，请使用绝对路径：\n  - "
                + "\n  - ".join(matches)
            )

    # 打印可用 checkpoint 帮助调试
    available_checkpoints = []
    if os.path.isdir(checkpoint_root):
        for root, dirs, files in os.walk(checkpoint_root):
            for f in files:
                if f.endswith(".pt"):
                    available_checkpoints.append(os.path.join(root, f))

    error_msg = (
        f"checkpoint 不存在：{checkpoint_path}\n"
        f"项目根目录：{project_root}\n"
        f"尝试过的路径：\n"
    )
    for c in candidates:
        error_msg += f"  - {c}\n"
    if available_checkpoints:
        error_msg += f"\n可用的 checkpoint 文件：\n"
        for ckpt in available_checkpoints[:10]:
            error_msg += f"  - {ckpt}\n"
        if len(available_checkpoints) > 10:
            error_msg += f"  ... 还有 {len(available_checkpoints) - 10} 个\n"

    raise FileNotFoundError(error_msg)


def require_file(path: str, description: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{description} 不存在：{path}")

def read_root_graph_edge_count(root_graph_path: str) -> int:
    """读取 root.graph 头行 't <nodes> <edges>'，返回边数。"""
    require_file(root_graph_path, "hierarchy root.graph")
    with open(root_graph_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts and parts[0] == "t":
                if len(parts) < 3:
                    raise ValueError(f"root.graph 头行格式异常：{line.strip()}")
                return int(parts[2])
    raise ValueError(f"root.graph 中未找到头行 t <nodes> <edges>：{root_graph_path}")

def get_default_problem_paths(
        project_root: str, model_name: str, dataset_name: str, query_name: str,
) -> Dict[str, str]:
    add_project_paths(project_root)
    try:
        from project_paths import get_experiment_paths
    except Exception as exc:
        raise RuntimeError(
            "无法导入 project_paths.get_experiment_paths。"
        ) from exc

    paths = get_experiment_paths(
        model_name=model_name,
        dataset_name=dataset_name,
        query_name=query_name,
    )
    return {
        "checkpoint_path": paths.checkpoint_path,
        "data_graph_path": paths.data_graph_path,
        "query_graph_path": paths.query_graph_path,
    }


# =============================================================================
# 4. 自动寻找边分数文件
# =============================================================================

def discover_score_file(
        method: str, experiment_dir: str, project_root: str,
) -> str:
    """
    自动寻找边分数文件。
    """
    if method not in METHOD_SPECS:
        raise ValueError(f"未知方法：{method}\n可用方法：{DEFAULT_METHODS}")

    spec = METHOD_SPECS[method]
    method_dir = os.path.join(experiment_dir, spec["relative_dir"])

    # 优先尝试标准文件名
    for filename in spec["filenames"]:
        path = os.path.join(method_dir, filename)
        if os.path.isfile(path):
            return os.path.abspath(path)

    # 标准文件名不存在时，自动搜索
    if os.path.isdir(method_dir):
        candidates = []
        for pattern in [
            "*edge*score*.csv",
            "*edge*contribution*.csv",
            "*.csv",
        ]:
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

    raise FileNotFoundError(
        f"没有找到 {method} 的边分数文件。\n"
        f"预期目录：{method_dir}\n"
        f"预期文件名：{spec['filenames']}"
    )


def detect_edge_columns(
    fieldnames: Sequence[str], method: str = None,
) -> Tuple[str, str]:
    field_set = set(fieldnames)
    pairs = METHOD_EDGE_COLUMN_PAIRS.get(method, EDGE_COLUMN_PAIRS)
    for u_col, v_col in pairs:
        if u_col in field_set and v_col in field_set:
            return u_col, v_col
    raise ValueError(
        f"无法识别边端点列：{list(fieldnames)}"
    )


def detect_score_column(method: str, fieldnames: Sequence[str]) -> Tuple[str, bool]:
    field_set = set(fieldnames)
    for column in METHOD_SPECS[method]["score_columns"]:
        if column in field_set:
            return column, False
    for column in GENERIC_SCORE_COLUMNS:
        if column in field_set:
            return column, False
    # 没有可用的分数列时，用 "rank" 占位。
    # 注意：score 只用于展示，删边顺序一律以 rank 列为准
    # （见 detect_rank_column / load_edge_scores）。
    if "rank" in field_set:
        return "rank", True
    raise ValueError(
        f"{method} 的 CSV 中无法识别分数列：{list(fieldnames)}"
    )

# ---- 在第 380 行之后插入 ----

def detect_rank_column(fieldnames: Sequence[str]) -> Optional[str]:
    """
    识别 rank 列。

    rank 是删边顺序的唯一权威来源：
    解释阶段已经按 score 排好序，rank 列记录的就是这个顺序。
    因此后续选边 / 删边 / 画图都必须以 rank 为准，
    绝不能再按 score 列重新排序。

    返回列名；CSV 没有 rank 列时返回 None（此时退回 CSV 原始行序）。
    """
    field_set = set(fieldnames)
    for column in ("rank", "order", "sort_order", "index", "idx"):
        if column in field_set:
            return column
    return None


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


def _build_orig_to_internal_map(data_graph) -> Dict[int, int]:
    mapping = {}
    if isinstance(data_graph, dict) and "internal_to_orig" in data_graph:
        internal_to_orig = data_graph["internal_to_orig"]
        if isinstance(internal_to_orig, dict):
            iterator = internal_to_orig.items()
        else:
            iterator = enumerate(internal_to_orig)
        for internal_id, original_id in iterator:
            try:
                mapping[int(original_id)] = int(internal_id)
            except (TypeError, ValueError):
                continue
    return mapping


def _convert_csv_edge_to_internal(
        raw_u: int, raw_v: int,
        graph_edges: Set[Tuple[int, int]],
        orig_to_internal: Dict[int, int],
) -> Tuple[Optional[Tuple[int, int]], bool]:
    # eval_graph 现在统一使用「内部 ID 空间」（root.graph 经 load_tve_graph 重编号）。
    # CSV 里的 orig_u/orig_v / edge_u/edge_v 都是「原始 ID」，
    # 因此必须走 orig_to_internal 映射。
    #
    # 注意：这里不能再用 direct 短路 —— 原始 ID 可能恰好落在内部 ID 的
    # 数值范围内（例如 youtube 原始 ID 有 42，而内部 ID 也有 42），
    # direct 命中会导致匹配到完全不相干的另一条边。
    if raw_u in orig_to_internal and raw_v in orig_to_internal:
        mapped = edge_key(orig_to_internal[raw_u], orig_to_internal[raw_v])
        if mapped in graph_edges:
            return mapped, True
    return None, False


def load_edge_scores(
        method: str, score_path: str,
        graph_edges: Set[Tuple[int, int]],
        orig_to_internal: Dict[int, int],
) -> Tuple[List[Tuple[Tuple[int, int], float]], dict]:
    """
    读取一种方法的边分数。
    """
    with open(score_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV 为空或没有表头：{score_path}")

        u_col, v_col = detect_edge_columns(reader.fieldnames, method)
        score_col, rank_fallback = detect_score_column(method, reader.fieldnames)
        rank_col = detect_rank_column(reader.fieldnames)
        # collected 中每项为 (rank 值, CSV 行号, 边, 分数)
        collected: list = []
        seen_edges: set = set()
        total_rows = 0
        valid_rows = 0
        invalid_edge_rows = 0
        invalid_score_rows = 0
        invalid_rank_rows = 0
        mapped_rows = 0
        file_order = 0

        for row in reader:
            total_rows += 1
            file_order += 1

            raw_u = _maybe_int(row.get(u_col))
            raw_v = _maybe_int(row.get(v_col))
            raw_score = _maybe_float(row.get(score_col))
            raw_rank = _maybe_int(row.get(rank_col)) if rank_col else None

            if raw_u is None or raw_v is None:
                invalid_edge_rows += 1
                continue

            # score 缺失不再丢边。
            # score 只用于展示，删边顺序由 rank 决定，
            # 丢边会让后面所有边的相对位置发生错位。
            if raw_score is None:
                invalid_score_rows += 1
                raw_score = 0.0

            edge, was_mapped = _convert_csv_edge_to_internal(
                raw_u, raw_v, graph_edges, orig_to_internal,
            )
            if edge is None:
                invalid_edge_rows += 1
                continue

            if edge in seen_edges:
                continue
            seen_edges.add(edge)

            # rank 缺失时用 CSV 行号兜底，保证顺序稳定可复现。
            if raw_rank is None:
                invalid_rank_rows += 1
                raw_rank = file_order

            collected.append((raw_rank, file_order, edge, float(raw_score)))

            valid_rows += 1
            if was_mapped:
                mapped_rows += 1

    # 权威排序：按 rank 升序；rank 相同用 CSV 行号做稳定 tie-break。
    # 关键：score 绝对不参与排序，它只是分数值本身。
    collected.sort(key=lambda item: (item[0], item[1]))

    sorted_scores = [(edge, score) for _r, _o, edge, score in collected]
    metadata = {
        "method": method,
        "score_file": score_path,
        "edge_u_column": u_col,
        "edge_v_column": v_col,
        "score_column": score_col,
        "rank_column": rank_col,
        "rank_fallback": rank_fallback,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "mapped_original_id_rows": mapped_rows,
        "invalid_edge_rows": invalid_edge_rows,
        "invalid_score_rows": invalid_score_rows,
        "invalid_rank_rows": invalid_rank_rows,
        "unique_valid_edges": len(sorted_scores),
    }
    return sorted_scores, metadata


# =============================================================================
# 5. 加载模型和图
# =============================================================================

def load_model_and_graphs(
        project_root: str, model_name: str,
        checkpoint_path: str, data_graph_path: str,
        query_graph_path: str, device: str,
):
    add_project_paths(project_root)
    from explainer.initial_partition import load_tve_graph, InitialPartition
    from explainer.masked_model_adapter import build_masked_counting_model_adapter

    data_graph = load_tve_graph(data_graph_path)
    query_graph = load_tve_graph(query_graph_path)
    model = build_masked_counting_model_adapter(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        device=device,
    )
    return model, data_graph, query_graph


def _scalar_to_float(value) -> float:
    if torch.is_tensor(value):
        value = value.detach().cpu().reshape(-1)[0].item()
    return float(value)


# =============================================================================
# 6. 逐条删边评估（实时记录 drop_curve）
# =============================================================================

@torch.no_grad()
def deletion_curve(
    model, graph, query,
    ranked_edges,
    budget: int,
    total_edges: int,
    drop_percent_step: float = 0.05,
    sparsity_step: float = 0.05,
    sparsity_upper_bound: float = 0.45,
    origin_override=None,
):
    """
    逐条累计删边，实时记录两套曲线：
      1) 纵轴固定（计数下降比例每达到 drop_percent_step 时记录）→ drop_curve_records
      2) 横轴固定（删边比例每达到 sparsity_step 时记录，范围
         sparsity_step ~ sparsity_upper_bound）→ sparsity_fidelity_records
    返回:
        origin: 原始预测值
        records: 每一步的删边详细记录
        drop_curve_records: 纵轴固定记录（与原行为完全一致）
        sparsity_fidelity_records: 横轴固定记录，范围 10%~80%
    """
    # origin 由 main 统一算好后传入，避免每个方法重复做一次昂贵的 C++ filter。
    origin = (
        _scalar_to_float(model.predict(graph, query))
        if origin_override is None
        else float(origin_override)
    )

    active = set(graph["edge_set"])
    records = [{
        "deleted_edges": 0,
        "prediction": origin,
        "drop": 0.0,
        "drop_ratio": 0.0,
        "step_drop": 0.0,
        "mvr": 0,
    }]

    # 实时跟踪：已经记录的最大下降比例阈值（百分位索引）
    # 比如 drop_percent_step=0.05 时：
    #   next_threshold_index=1 表示接下来要记录的是 5%
    next_threshold_index = 1
    drop_curve_records = []

    # 新增：横轴固定（删边比例每达到 sparsity_step 时记录一次）
    # 范围默认 10%~80%，可通过参数调整
    next_sparsity_index = 1
    sparsity_fidelity_records = []

    eps = 1e-12
    selected = ranked_edges[:budget]

    removed_edges: Set[Tuple[int, int]] = set()
    for i, (edge, score) in enumerate(selected, 1):
        previous = records[-1]["prediction"]
        # 累积删除（和原来 active.discard 等价）
        removed_edges.add(edge)
        # ── 改为：调用 predict_without_edges ──
        pred = _scalar_to_float(
            model.predict_without_edges(
                graph=graph,
                query_graph=query,
                removed_edges=removed_edges,
            )
        )

        drop = origin - pred
        step_drop = previous - pred
        drop_ratio = drop / max(abs(origin), eps)

        records.append({
            "deleted_edges": i,
            "prediction": pred,
            "drop": drop,
            "drop_ratio": drop_ratio,
            "step_drop": step_drop,
            "mvr": 1 if step_drop < 0 else 0,
        })

        # 实时检查：当前下降比例是否跨越新的 drop_percent_step 倍数
        while abs(origin) > eps:
            threshold = next_threshold_index * drop_percent_step
            if drop_ratio >= threshold:
                drop_curve_records.append({
                    "drop_percent": int(threshold * 100),
                    "deleted_edges": i,
                    "drop_ratio": drop_ratio,
                })
                next_threshold_index += 1
            else:
                break

        # 新增：横轴固定记录（删边比例每达到 sparsity_step 时记录一次）
        sparsity_now = i / max(total_edges, 1)
        while True:
            sparsity_threshold = next_sparsity_index * sparsity_step
            if sparsity_threshold > sparsity_upper_bound + 1e-12:
                break
            if sparsity_now >= sparsity_threshold - 1e-12:
                sparsity_fidelity_records.append({
                    "sparsity": int(sparsity_threshold * 100),
                    "deleted_edges": i,
                    "fidelity_plus": drop_ratio,
                })
                next_sparsity_index += 1
            else:
                break

    return origin, records, drop_curve_records, sparsity_fidelity_records


# =============================================================================
# 7. 综合指标计算
# =============================================================================

def calculate_summary(
        records, drop_curve_records, top_k: int,
) -> dict:
    """
    计算单种方法的综合指标。
    """
    if not records:
        return {
            "top_k": top_k,
            "final_prediction": None,
            "final_drop": 0.0,
            "final_drop_ratio": 0.0,
            "final_mvr": 0.0,
            "drop_curve": [],
        }

    last = records[-1]
    mvr = (
            sum(x["mvr"] for x in records[1:])
            / max(len(records) - 1, 1)
    )

    return {
        "top_k": top_k,
        "final_prediction": float(last["prediction"]),
        "final_drop": float(last["drop"]),
        "final_drop_ratio": float(last["drop_ratio"]),
        "final_mvr": float(mvr),
        "drop_curve": drop_curve_records,
    }

def drop_ratio_at_budget(
        records: List[dict], budget: int,
) -> Optional[float]:
    """
    取删到第 budget 条边时的累积下降比例。

    用于"相同删边数"口径的公平比较：
    每个方法都只比到 ours 解释的最大边数，
    避免"谁删的边多谁终值高"的误导。

    budget 超出该方法自身的删边数时返回 None。
    """
    if not records:
        return None

    for record in records:
        if record["deleted_edges"] == budget:
            return float(record["drop_ratio"])

    # 没删到 budget 条就结束（该方法边数不足）
    last = records[-1]
    if int(last["deleted_edges"]) < budget:
        return None

    return None

# =============================================================================
# 8. CSV 保存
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


# =============================================================================
# 9. 绘图
# =============================================================================

def plot_prediction_curve(
        all_records: Dict[str, List[dict]],
        origin: float,
        path: str,
        x_max: Optional[int] = None,
        dataset_name: Optional[str] = None,
) -> None:
    """
    绘制预测值 vs 删边数 曲线（deletion_curve.png）。

    Y 轴：最大值按 origin × 1.2 向上取整到 1/2/2.5/5 倍 magnitude，
         整十整百（整数）刻度。曲线允许画到 y=0 边界。
    X 轴：x=0 到 x_max，整数刻度。
    """
    plt.figure(figsize=(10, 6))
    for method, records in all_records.items():
        x = [r["deleted_edges"] for r in records]
        y = [r["prediction"] for r in records]
        plt.plot(x, y, marker="o", markersize=3, label=method)

    # ---------- Y 轴：基于 origin 选取上限 ----------
    y_max = _nice_axis_max(origin * 1.2)
    plt.ylim(0, y_max)
    plt.yticks(_nice_ticks(0, y_max, count=6))

    # ---------- X 轴 ----------
    plt.xlim(0, x_max)
    plt.xticks(range(0, int(x_max or 1) + 1, max(1, int((x_max or 1) / 8))))

    # ---------- 标题 / 标签 / 图例 ----------
    title = _pretty_dataset_name(dataset_name) if dataset_name else "Cumulative deletion fidelity"
    plt.title(title)
    plt.xlabel("Number of deleted edges")
    plt.ylabel("Prediction count")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_drop_ratio_curve(
        all_records: Dict[str, List[dict]],
        path: str,
        x_max: Optional[int] = None,
) -> None:
    """绘制下降比例 vs 删边数 曲线。"""
    plt.figure(figsize=(10, 6))
    for method, records in all_records.items():
        x = [r["deleted_edges"] for r in records]
        y = [r["drop_ratio"] for r in records]
        plt.plot(x, y, marker="o", markersize=3, label=method)
    plt.xlabel("Number of deleted edges")
    plt.ylabel("Cumulative drop ratio")
    plt.title("Cumulative drop ratio vs deleted edges")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    if x_max is not None:
        plt.xlim(0, x_max)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


# =============================================================================
# 辅助绘图函数（供 deletion_curve.png / drop_ratio_curve.png 使用）
# =============================================================================

def _nice_axis_max(value: float) -> float:
    """
    把 value 向上取整到一个"整十整百"的好刻度。
    候选倍数为 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10 × magnitude，
    这样能在"整十整百"附近给出更密的选择（例如 20794 → 25000，而非 50000）。

    Examples:
        123       -> 150
        20794     -> 25000
        1181      -> 1500
        9         -> 10
        200       -> 200
        250       -> 250
    """
    if value <= 0:
        return 1.0
    magnitude = 10 ** int(np.floor(np.log10(value)))  # 20794 -> 10000
    candidates = [magnitude * k for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)]
    for cand in candidates:
        if cand >= value:
            return float(cand)
    return float(candidates[-1])


def _nice_ticks(vmin: float, vmax: float, count: int = 6) -> List[float]:
    """
    返回 count 个均匀分布的"整十整百"刻度（包含 vmax）。
    """
    if vmax <= vmin or count < 2:
        return [vmin, vmax]
    raw = np.linspace(vmin, vmax, count)
    # 对每个刻度取最近整数（或者整十整百的倍数）
    result = []
    for t in raw:
        # 先四舍五入到整数
        rounded = float(int(t + 0.5))
        result.append(rounded)
    # 确保 vmax 在列表里（最后一个元素覆盖 vmax）
    if result[-1] < vmax:
        result[-1] = vmax
    # 去重
    seen = []
    for x in result:
        if not seen or x != seen[-1]:
            seen.append(x)
    return seen


# 各方法的统一样式（marker + linestyle），单图 / 多子图共用
STYLE_MAP = {
    "ours": {"marker": "o", "linestyle": "-", "color": "#1f77b4"},
    "cf_gnnexplainer": {"marker": "^", "linestyle": "-", "color": "#ff7f0e"},
    "gnnexplainer": {"marker": "s", "linestyle": "-", "color": "#2ca02c"},
    "gnnshap": {"marker": "D", "linestyle": "-", "color": "#d62728"},
    "grad": {"marker": "v", "linestyle": "-", "color": "#9467bd"},
    "occlusion": {"marker": "P", "linestyle": "-", "color": "#8c564b"},
    "random": {"marker": "X", "linestyle": "-", "color": "#7f7f7f"},
}

# 所有数据集统一横轴刻度：
#   0 / 2 / 4 / 6 / 8 / 10 / 12
# 其中中间 5 个点（2,4,6,8,10）用于插值取点，
# 0 和 12 只作刻度边界。
UNIVERSAL_XTICKS = [0, 2, 4, 6, 8, 10, 12]

DISPLAY_NAMES = {
    "ours": "Ours",
    "gnnshap": "GNNShap",
    "occlusion": "Occlusion",
    "grad": "Gradient",
    "gnnexplainer": "GNNExplainer",
    "cf_gnnexplainer": "CF-GNNExplainer",
    "random": "Random",
}

DATASET_TITLES = {
    "hprd": "HPRD",
    "yeast": "Yeast",
    "dblp": "DBLP",
    "youtube": "YouTube",
    "eu2005": "EU2005",
    "patents": "Patents",
}

def _pretty_dataset_name(name):
    if not name:
        return name
    key = str(name).lower()
    for k, v in DATASET_TITLES.items():
        if k in key:
            return v
    return str(name)

INTERP_MARKERSIZE = 7
INTERP_LINEWIDTH = 1.2


def _plot_interp_subplot(
    ax,
    all_sparsity_fidelity,
    max_sparsity=None,  # 保留兼容，不再使用
    dataset_name=None,
    with_xlabel=True,
    with_ylabel=True,
    with_legend=False,
):
    # 所有数据集统一刻度，不再按 dataset_name 查表。
    full_ticks = UNIVERSAL_XTICKS

    target_sp = full_ticks[1:-1]  # 中间5个点：2,4,6,8,10（用于插值取点）
    x_right = full_ticks[-1]       # 12（横轴右边界）
    xticks = full_ticks

    for method, records in all_sparsity_fidelity.items():
        if not records:
            continue
        x_orig = np.array([r["sparsity"] for r in records], dtype=float)
        y_orig = np.array([r["fidelity_plus"] for r in records], dtype=float) * 100.0
        mask = x_orig <= x_right + 1e-9
        x_orig = x_orig[mask]
        y_orig = y_orig[mask]
        if len(x_orig) < 2:
            continue

        # 不做外推：np.interp 超出数据范围时会把端点值平铺，
        # 画出"虚假"的恒定曲线。只有当数据覆盖到最右插值点时才画。
        if x_orig.max() < target_sp[-1] - 1e-9:
            # 数据未覆盖到 10%，只画已覆盖范围内的插值点
            valid_sp = [sp for sp in target_sp if sp <= x_orig.max() + 1e-9]
            if len(valid_sp) < 2:
                continue
            y_interp = np.interp(valid_sp, x_orig, y_orig)
            plot_sp = valid_sp
        else:
            y_interp = np.interp(target_sp, x_orig, y_orig)
            plot_sp = target_sp

        style = STYLE_MAP.get(method, {"marker": "o", "linestyle": "-", "color": None})
        ax.plot(
            plot_sp, y_interp,
            marker=style["marker"],
            markersize=INTERP_MARKERSIZE,
            markerfacecolor="none",
            markeredgewidth=1.2,
            linestyle=style["linestyle"],
            linewidth=INTERP_LINEWIDTH,
            color=style["color"],
            label=DISPLAY_NAMES.get(method, method),
        )

    ax.set_xlim(0, x_right)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{int(v)}" for v in xticks])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0", "20", "40", "60", "80", "100"])
    ax.grid(False)


    if with_xlabel:
        ax.set_xlabel("Sparsity (%)")
    if with_ylabel:
        ax.set_ylabel(r"$\mathrm{Fidelity}^+ (\%)$")
    if with_legend:
        ax.legend(loc="lower right")


def plot_sparsity_fidelity_curve(
        all_sparsity_fidelity: Dict[str, List[dict]],
        path: str,
        dataset_name: Optional[str] = None,
        max_sparsity: Optional[float] = None,
) -> float:
    """
    绘制 Sparsity vs Fidelity⁺ 曲线（单实例）。

    输入：
        all_sparsity_fidelity: {method: [{"sparsity": float, "fidelity_plus": float}, ...]}
                              原始稠密数据，单位均为百分比
        path:                   输出图片路径（不含后缀；会同时输出 .pdf 和 .png）
        dataset_name:           子图标题（数据集名称，如 yeast / hprd）
        max_sparsity:           ours 该查询最大 sparsity（百分比）向下取整。若为 None，
                              则从 ours 的记录中自动取最大值。

    返回：
        实际使用的 S_max（百分比），便于外部保存 meta_info。

    绘图规则：
        - S_max = ours 最大 sparsity（百分比）
        - step = S_max / 5
        - 5 个插值目标点：target_sp = [step, 2*step, 3*step, 4*step, 5*step]
        - 完整横轴刻度：xticks = [0] + target_sp + [6*step]，x_right = 6*step
        - 使用 np.interp() 对每个方法原始曲线做线性插值
        - 只绘制插值后的 5 个点（连线 + marker）
        - Ylim = (0, 1)，yticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        - 关闭网格
        - marker 统一空心、线宽 1.2
    """
    # 1) 不再计算/取整 S_max，直接查表
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    _plot_interp_subplot(ax, all_sparsity_fidelity, dataset_name=dataset_name, with_legend=True)
    if dataset_name:
        ax.set_title(_pretty_dataset_name(dataset_name))
    plt.tight_layout()
    base, _ = os.path.splitext(path)
    plt.savefig(base + ".pdf")
    plt.savefig(base + ".png", dpi=300)
    plt.close()
    return 0.0


# =============================================================================
# 10. 主程序
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fidelity evaluation for query-conditioned "
            "subgraph counting explanation."
        )
    )
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--query-name", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--data-graph-path", default=None)
    parser.add_argument("--query-graph-path", default=None)
    parser.add_argument(
        "--methods", nargs="+", default=["ours"],
        help="需要对比的解释方法列表",
    )
    parser.add_argument(
        "--top-k", type=int, default=200,
        help="选择分数最大的 top-k 条边并逐条删除",
    )
    parser.add_argument(
        "--drop-percent-step", type=float, default=0.05,
        help=(
            "实时记录的下降比例步长。0.05 表示每达到 5%, 10%, 15%, ... "
            "就记录当前删边数。"
        ),
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    # -------- 路径解析 --------
    project_root = os.path.abspath(args.project_root)
    add_project_paths(project_root)

    defaults = get_default_problem_paths(
        project_root, args.model_name, args.dataset_name, args.query_name,
    )
    checkpoint = args.checkpoint_path or defaults["checkpoint_path"]
    data_path = args.data_graph_path or defaults["data_graph_path"]
    query_path = args.query_graph_path or defaults["query_graph_path"]

    checkpoint = resolve_checkpoint_path(project_root, checkpoint, args.model_name)
    data_path = resolve_path(project_root, data_path)
    query_path = resolve_path(project_root, query_path)
    require_file(data_path, "data graph")
    require_file(query_path, "query graph")

    model, graph, query = load_model_and_graphs(
        project_root, args.model_name,
        checkpoint, data_path, query_path, args.device,
    )

    origin_full = None
    if os.environ.get("FIDELITY_COMPUTE_ORIGIN_FULL", "0") == "1":
        origin_full = _scalar_to_float(model.predict(graph, query))

    experiment_dir = os.path.join(
        project_root, "results", args.model_name,
        f"{args.dataset_name}_{args.query_name}",
    )

    budget = max(1, int(args.top_k))

    print("===== Fidelity Evaluation =====")
    print("project_root    :", project_root)
    print("model_name      :", args.model_name)
    print("dataset_name    :", args.dataset_name)
    print("query_name      :", args.query_name)
    print("experiment_dir  :", experiment_dir)
    print("methods         :", args.methods)
    print("top_k (budget)  :", budget)
    print("drop_percent_step:", args.drop_percent_step)
    print("output_dir      :", args.output_dir)
    print("original_pred   :", origin_full if origin_full is not None else "(skipped, set FIDELITY_COMPUTE_ORIGIN_FULL=1)")
    print("================================")

    # 主程序需要 InitialPartition，单独 import 一次（保证 main 作用域可见）
    from explainer.initial_partition import InitialPartition

    os.makedirs(args.output_dir, exist_ok=True)


    root_graph_path = os.path.join(
        experiment_dir, "hierarchy_partition", "root.graph",
    )
    root_edge_count = read_root_graph_edge_count(root_graph_path)

    from explainer.initial_partition import load_tve_graph as _load_graph_file
    from explainer.model_adapter import ensure_graph_dict

    eval_graph = ensure_graph_dict(_load_graph_file(root_graph_path))

    # root.graph 用原始 ID；load_tve_graph 会按排序重编号成 0..n-1。
    # 这里建立「原始 ID -> 新内部 ID」的映射，供 load_edge_scores
    # 把 CSV 的 orig_u/orig_v 映射到 eval_graph 的内部 ID。
    _i2o = eval_graph.get("internal_to_orig") or {}
    compact_orig_to_internal = {
        int(o): int(i) for i, o in _i2o.items()
    }

    graph_edges = set(normalize_edge_list(eval_graph["edges"]))

    print(
        f"[fidelity] eval_graph = root.graph: "
        f"{eval_graph['num_vertices']} vertices, {len(graph_edges)} edges "
        f"(原始完整图 {graph['num_vertices']} vertices)"
    )

    origin_reduced = _scalar_to_float(model.predict(eval_graph, query))
    if origin_full is not None:
        print(f"origin_full={origin_full}, origin_reduced={origin_reduced}")
    else:
        print(f"origin_reduced={origin_reduced}")
    origin = origin_reduced

    # -------- 逐方法评估 --------
    all_records = {}
    all_drop_curve = {}
    all_sparsity_fidelity = {}
    summaries = []

    for method in args.methods:
        print(f"\n----- Method: {method} -----")

        score_file = discover_score_file(method, experiment_dir, project_root)
        print(f"score_file: {score_file}")

        ranked, meta = load_edge_scores(
            method, score_file, graph_edges, compact_orig_to_internal,
        )

        ranked_topk = ranked[:budget]
        print(
            f"loaded {len(ranked)} valid edges, "
            f"using top-{len(ranked_topk)} for deletion"
        )

        _, records, drop_curve, sparsity_fid = deletion_curve(
            model=model, graph=eval_graph, query=query,  # 原来是 graph=graph
            ranked_edges=ranked_topk,
            budget=budget,
            total_edges=root_edge_count,
            drop_percent_step=args.drop_percent_step,
            origin_override=origin_reduced,
        )

        all_records[method] = records
        all_drop_curve[method] = drop_curve

        # 重新计算 sparsity_fidelity：按 records 逐条重算（不再依赖 5% 阈值）
        # sparsity = deleted_edges / root.graph 边数 × 100（保留 2 位小数）
        total = float(max(root_edge_count, 1))
        sparsity_fid = [
            {
                "sparsity": round(r["deleted_edges"] / total * 100.0, 2),
                "deleted_edges": r["deleted_edges"],
                "fidelity_plus": r["drop_ratio"],
            }
            for r in records
        ]
        all_sparsity_fidelity[method] = sparsity_fid

        summary = calculate_summary(records, drop_curve, top_k=budget)
        summary["method"] = method
        summary["score_file"] = score_file
        summary["score_column"] = meta.get("score_column", "score")
        summary["total_valid_edges"] = len(ranked)
        summary["evaluated_edges"] = len(ranked_topk)
        summaries.append(summary)

        # 保存每步删边轨迹
        trajectory_path = os.path.join(args.output_dir, f"{method}_trajectory.csv")
        save_csv(trajectory_path, records)

        # 保存该方法的 drop_curve
        if drop_curve:
            drop_curve_rows = [
                {"method": method, **item} for item in drop_curve
            ]
            save_csv(
                os.path.join(args.output_dir, f"{method}_drop_curve.csv"),
                drop_curve_rows,
            )

        # 新增：保存该方法的 sparsity_fidelity（横轴固定记录）
        if sparsity_fid:
            sparsity_fid_rows = [
                {"method": method, **item} for item in sparsity_fid
            ]
            save_csv(
                os.path.join(args.output_dir, f"{method}_sparsity_fidelity.csv"),
                sparsity_fid_rows,
            )

    # -------- 计算 ours 的最大删边数（用于对齐比较） --------
    # ours 只解释最重要的若干条边，baseline 的边数通常更多。
    # 公平比较应以 ours 的删边数为基准，在相同删边数下比 drop_ratio。
    ours_budget = 0
    ours_recs = all_records.get("ours", [])
    if ours_recs:
        ours_budget = int(ours_recs[-1]["deleted_edges"])
    if ours_budget <= 0:
        print("[warn] 未找到 ours 方法，对齐比较基准退化为 0")

    # -------- 综合 summary --------
    flat_summaries = []
    for s in summaries:
        flat = {
            "method": s["method"],
            "score_file": s["score_file"],
            "score_column": s["score_column"],
            "total_valid_edges": s["total_valid_edges"],
            "evaluated_edges": s["evaluated_edges"],
            "top_k": s["top_k"],
            "final_prediction": s["final_prediction"],
            "final_drop": s["final_drop"],
            "final_drop_ratio": s["final_drop_ratio"],
            "final_mvr": s["final_mvr"],
            # ---- 对齐比较：在 ours 的删边数处的累积下降比例 ----
            # None 表示该方法的边数不足 ours，无法在该位置比较。
            "ours_budget": ours_budget,
            "drop_ratio_at_ours_budget": drop_ratio_at_budget(
                all_records.get(s["method"], []), ours_budget,
            ),
        }
        flat_summaries.append(flat)

    # 按"相同删边数下的 drop_ratio"排序，这才是公平比较。
    # 该指标缺失（边数不足 ours）的排在最后。
    flat_summaries.sort(
        key=lambda r: (
            r["drop_ratio_at_ours_budget"] is not None,
            r["drop_ratio_at_ours_budget"] or -1.0,
        ),
        reverse=True,
    )
    save_csv(os.path.join(args.output_dir, "summary.csv"), flat_summaries)

    # 汇总所有方法的 drop_curve
    combined_rows = []
    for method, drop_curve in all_drop_curve.items():
        for item in drop_curve:
            combined_rows.append({
                "method": method,
                "drop_percent": item["drop_percent"],
                "deleted_edges": item["deleted_edges"],
                "drop_ratio": item["drop_ratio"],
            })
    if combined_rows:
        save_csv(
            os.path.join(args.output_dir, "all_methods_drop_curve.csv"),
            combined_rows,
        )

    # 新增：汇总所有方法的 sparsity_fidelity（横轴固定记录）
    sparsity_combined_rows = []
    for method, sparsity_fid in all_sparsity_fidelity.items():
        for item in sparsity_fid:
            sparsity_combined_rows.append({
                "method": method,
                "sparsity": item["sparsity"],
                "deleted_edges": item["deleted_edges"],
                "fidelity_plus": item["fidelity_plus"],
            })
    if sparsity_combined_rows:
        save_csv(
            os.path.join(args.output_dir, "all_methods_sparsity_fidelity.csv"),
            sparsity_combined_rows,
        )

    # ours_budget 已在上面计算好（对齐比较基准）。
    # 这里直接用于 deletion_curve.png / drop_ratio_curve.png 的横轴上限。
    ours_budget = ours_budget if ours_budget > 0 else None

    # -------- 绘图 --------
    plot_prediction_curve(
        all_records, origin,
        os.path.join(args.output_dir, "deletion_curve.png"),
        x_max=ours_budget,
        dataset_name=args.dataset_name,
    )
    plot_drop_ratio_curve(
        all_records,
        os.path.join(args.output_dir, "drop_ratio_curve.png"),
        x_max=ours_budget,
    )

    # 新增：计算 ours 的最大 sparsity，作为单图 / 后续多子图绘图的横轴基准
    ours_max_sparsity = None
    ours_recs = all_sparsity_fidelity.get("ours", [])
    if ours_recs:
        ours_max_sparsity = max(r["sparsity"] for r in ours_recs)

    plot_sparsity_fidelity_curve(
        all_sparsity_fidelity,
        os.path.join(args.output_dir, "sparsity_fidelity_curve.png"),
        dataset_name=args.dataset_name,
    )
    # 新增：保存 meta_info.json（供后续多子图汇总脚本读取）
    meta_info = {
        "dataset_name": args.dataset_name,
        "query_name": args.query_name,
        "model_name": args.model_name,
        "max_sparsity_ours": ours_max_sparsity,
        "total_edges": int(root_edge_count),
        "top_k": int(budget),
        "methods": list(args.methods),
    }
    try:
        with open(
                os.path.join(args.output_dir, "meta_info.json"),
                "w", encoding="utf-8",
        ) as f:
            json.dump(meta_info, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"[warn] 保存 meta_info.json 失败：{exc}")

    # -------- 终端输出 --------
    print("\n===== Fidelity Summary =====")
    print(f"[对齐比较基准：删除 {ours_budget} 条边时的累积 drop_ratio]")
    print(
        f"{'method':<20} {'edges':>6} {'@ours_budget':>13} "
        f"{'final_pred':>14} {'drop_ratio':>10} {'MVR':>8}"
    )
    print("-" * 88)
    for s in flat_summaries:
        aligned = s["drop_ratio_at_ours_budget"]
        aligned_str = f"{aligned:>13.4f}" if aligned is not None else f"{'n/a':>13}"
        print(
            f"{s['method']:<20} {s['evaluated_edges']:>6} "
            f"{aligned_str} "
            f"{s['final_prediction']:>14.6f} {s['final_drop_ratio']:>10.4f} "
            f"{s['final_mvr']:>8.4f}"
        )

    print("\n===== Drop Curve (实时记录：边数 vs 下降比例) =====")
    for method, drop_curve in all_drop_curve.items():
        if not drop_curve:
            continue
        print(f"\n[{method}]")
        for item in drop_curve:
            print(
                f"  累计下降 {item['drop_percent']:>3}%: "
                f"已删 {item['deleted_edges']:>4} 条边 "
                f"(实测 drop_ratio={item['drop_ratio']:.4f})"
            )

    print("\n===== Saved Files =====")
    print("summary:           ", os.path.join(args.output_dir, "summary.csv"))
    print("deletion_curve.png:", os.path.join(args.output_dir, "deletion_curve.png"))
    print("drop_ratio_curve.png:", os.path.join(args.output_dir, "drop_ratio_curve.png"))
    print("sparsity_fidelity_curve.png:", os.path.join(args.output_dir, "sparsity_fidelity_curve.png"))
    print("per-method drop_curve: ", os.path.join(args.output_dir, "{method}_drop_curve.csv"))
    print("combined drop_curve:   ", os.path.join(args.output_dir, "all_methods_drop_curve.csv"))
    print("per-method sparsity_fidelity: ", os.path.join(args.output_dir, "{method}_sparsity_fidelity.csv"))
    print("combined sparsity_fidelity:   ", os.path.join(args.output_dir, "all_methods_sparsity_fidelity.csv"))


if __name__ == "__main__":
    main()