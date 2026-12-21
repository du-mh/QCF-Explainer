import os
import sys
import re
import json
import argparse
import random
import csv
import math
import numpy as np
from typing import Dict, List, Set, Tuple, Optional, Any

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))

for p in [_CURRENT_DIR, _PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)


# ========================================================
# Graph & summary parsing
# ========================================================


def _load_graph_file(path: str) -> Dict[str, Any]:
    """加载 .graph 文件为 dict（与 trust_region_calibration 中 _load_graph_dict 保持一致）"""
    vertices = {}
    edge_records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                vertices[int(parts[1])] = int(parts[2])
            elif parts[0] == "e":
                u, v = int(parts[1]), int(parts[2])
                edge_records.append((u, v))

    orig_ids = sorted(vertices)
    neighbors = [set() for _ in range(len(orig_ids))]
    edges = []
    edge_set = set()

    for ou, ov in edge_records:
        if ou not in vertices or ov not in vertices:
            continue
        if ou == ov:
            continue
        key = (ou, ov) if ou <= ov else (ov, ou)
        if key not in edge_set:
            edge_set.add(key)
            edges.append(key)
            iu = orig_ids.index(ou)
            iv = orig_ids.index(ov)
            neighbors[iu].add(iv)
            neighbors[iv].add(iu)

    return {
        "num_vertices": len(orig_ids),
        "num_edges": len(edge_set),
        "vertices": orig_ids,
        "vertex_id_to_idx": {vid: i for i, vid in enumerate(orig_ids)},
        "labels": [vertices[vid] for vid in orig_ids],
        "edges": sorted(edge_set),
        "edge_set": edge_set,
        "neighbors": [sorted(n) for n in neighbors],
    }


def _parse_summary_for_irrelevant(summary_path: str) -> Tuple[Set[Tuple[int, int]], Set[int]]:
    """
    从 initial_partition/summary.txt 解析无关边集合。

    返回: (irrelevant_edges, irrelevant_vertices)
    """
    irrelevant_edges = set()
    irrelevant_vertices = set()

    if not os.path.exists(summary_path):
        return irrelevant_edges, irrelevant_vertices

    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 优先解析 "irrelevant edges original ids: [...]"
        edges_match = re.search(
            r"irrelevant edges original ids:\s*\[(.*?)\]",
            content,
            re.DOTALL
        )
        if edges_match:
            edges_str = edges_match.group(1)
            edge_matches = re.findall(r"\((\d+),\s*(\d+)\)", edges_str)
            for u, v in edge_matches:
                u, v = int(u), int(v)
                a, b = (u, v) if u <= v else (v, u)
                irrelevant_edges.add((a, b))
                irrelevant_vertices.add(u)
                irrelevant_vertices.add(v)
            return irrelevant_edges, irrelevant_vertices

        # 兼容旧格式：通过 reduced edges 反推
        match = re.search(
            r"reduced edges original ids:\s*\[(.*?)\]",
            content,
            re.DOTALL
        )
        if match:
            edges_str = match.group(1)
            edge_matches = re.findall(r"\((\d+),\s*(\d+)\)", edges_str)
            reduced = set()
            for u, v in edge_matches:
                a, b = (int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))
                reduced.add((a, b))
            print(f"[Info] Found {len(reduced)} reduced edges (old format)")

    except Exception as e:
        print(f"[Warning] Failed to parse summary: {e}")

    return irrelevant_edges, irrelevant_vertices


def _parse_hierarchy_tree(tree_path: str) -> List[Dict[str, Any]]:
    """
    解析 hierarchy_partition/tree.txt

    格式：block_name | type=xxx | depth=xxx | parent=xxx | |V|=xxx | |E|=xxx | contrib=xxx | ...
    """
    blocks = []
    if not os.path.exists(tree_path):
        return blocks

    with open(tree_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if not parts:
                continue

            block_info = {"name": parts[0].strip()}

            for part in parts[1:]:
                part = part.strip()
                if "=" not in part:
                    continue
                key, value = part.split("=", 1)
                key = key.strip()
                value = value.strip()
                try:
                    if key in ("depth", "boundary_edge_count", "candidate_num", "selected_k"):
                        block_info[key] = int(value)
                    elif key in ("contrib", "boundary_contribution", "boundary_raw_drop",
                                 "boundary_ratio", "selected_score"):
                        block_info[key] = float(value) if value != "None" else 0.0
                    else:
                        block_info[key] = value
                except (ValueError, TypeError):
                    block_info[key] = value

            blocks.append(block_info)

    return blocks


def _collect_leaf_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """收集所有叶子块（不作为任何块父块的块）"""
    parent_names = set()
    for block in blocks:
        parent = block.get("parent")
        if parent and parent not in ("None", "", "root"):
            parent_names.add(parent)

    # root 自身不算叶子
    leaf_blocks = []
    for block in blocks:
        name = block.get("name")
        if name in ("root", None):
            continue
        if name not in parent_names:
            leaf_blocks.append(block)

    return leaf_blocks


def _load_block_graph(block_path: str) -> Tuple[Set[int], Set[Tuple[int, int]]]:
    """
    加载单个块的 .graph 文件，返回 (nodes, edges)
    """
    nodes = set()
    edges = set()

    if not os.path.exists(block_path):
        return nodes, edges

    with open(block_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                nodes.add(int(parts[1]))
            elif parts[0] == "e":
                u, v = int(parts[1]), int(parts[2])
                a, b = (u, v) if u <= v else (v, u)
                edges.add((a, b))

    return nodes, edges


def _parse_boundary_edges(boundary_path: str) -> Set[Tuple[int, int]]:
    """解析 boundary_edges.txt 获取所有切边"""
    boundary_edges = set()
    if not os.path.exists(boundary_path):
        return boundary_edges

    with open(boundary_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 4:
                try:
                    u, v = int(row[2]), int(row[3])
                    a, b = (u, v) if u <= v else (v, u)
                    boundary_edges.add((a, b))
                except (ValueError, IndexError):
                    pass

    return boundary_edges


def _load_explained_edges_from_csv(csv_path: str) -> Set[Tuple[int, int]]:
    """
    从 edge_contributions.csv 加载被解释选中的边。
    该文件每一行是一条被选中并计算出 conditional_drop 的边。
    """
    explained = set()
    if not os.path.exists(csv_path):
        return explained

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # 优先使用 original id 列
                    u_str = row.get("orig_u") or row.get("edge_u")
                    v_str = row.get("orig_v") or row.get("edge_v")
                    if u_str is None or v_str is None:
                        continue
                    u, v = int(u_str), int(v_str)
                    a, b = (u, v) if u <= v else (v, u)
                    explained.add((a, b))
                except (ValueError, TypeError):
                    pass
    except Exception as e:
        print(f"[Warning] Failed to read {csv_path}: {e}")

    return explained


def _parse_boundary_by_parent(boundary_path):
    """返回 dict: parent -> set(edges)，parent如 block_0 / block_0_0"""
    from collections import defaultdict
    out = defaultdict(set)
    if not os.path.exists(boundary_path):
        return out
    with open(boundary_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) >= 4:
                try:
                    parent, u, v = row[0].strip(), int(row[2]), int(row[3])
                    a, b = (u, v) if u <= v else (v, u)
                    out[parent].add((a, b))
                except (ValueError, IndexError):
                    pass
    return out


def _load_explained_by_block(csv_path):
    """返回 dict: block_name -> set(edges)，L4只取 block_0_0_0 的"""
    from collections import defaultdict
    out = defaultdict(set)
    if not os.path.exists(csv_path):
        return out
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                b = row.get("block_name")
                u, v = int(row.get("orig_u")), int(row.get("orig_v"))
                a, bb = (u, v) if u <= v else (v, u)
                if b:
                    out[b].add((a, bb))
            except (ValueError, TypeError):
                pass
    return out


def _load_groundtruth_count(groundtruth_file: str, query_name: str) -> Optional[int]:
    """
    从 datasets/groundtruth/<dataset>.txt 读取 query 对应的真实计数值。
    文件格式: "<query_file>: <count>", 例如 "query_dense_4_106.graph: 368"

    参数:
        groundtruth_file: groundtruth 文件路径
        query_name: 原始 query 名（去掉数据集前缀和扩展名），如 "query_dense_4_106"

    返回: 真实计数值，解析失败返回 None
    """
    if not os.path.exists(groundtruth_file):
        return None

    try:
        target_key = f"{query_name}.graph"
        with open(groundtruth_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                # 去掉可能的注释后缀（"... # comment"）
                line = line.split("#")[0].strip()
                # 格式: "xxx.graph: <count>"
                m = re.match(r"^(.+?\.graph)\s*:\s*(\d+)\s*$", line)
                if m:
                    fname, count = m.group(1).strip(), int(m.group(2))
                    if fname == target_key:
                        return count
    except Exception as e:
        print(f"[Warning] Failed to parse groundtruth file {groundtruth_file}: {e}")

    return None


def _build_discrete_color_legend(min_contrib: float, max_contrib: float, n_bins: int = 5):
    """
    构建离散色阶图例元素列表（Patch 形式）。

    将 [min_contrib, max_contrib] 等分为 n_bins 档，每档一个色块，
    颜色用与 _contribution_to_color 相同的连续映射在档中心取值，
    标签展示该档对应的实际贡献值区间（首档用开区间 [-∞, edges[1]]，
    末档用 [edges[n_bins-1], +∞]，中间档用半开区间 [low, high)）。

    参数:
        min_contrib: 叶子块贡献的最小值
        max_contrib: 叶子块贡献的最大值
        n_bins: 档数（默认 5）

    返回:
        List[Patch]: matplotlib.patches.Patch 列表，可直接传给 ax.legend。
                     退化情况（所有贡献相同）下返回单色块。
    """
    from matplotlib.patches import Patch

    # 退化情况：所有贡献相同（单块或所有值一样）
    if max_contrib - min_contrib < 1e-9:
        center_contrib = (min_contrib + max_contrib) / 2.0
        c = _contribution_to_color(0.5)
        return [Patch(
            facecolor=c[:3], edgecolor='black', linewidth=0.5,
            label=f"contrib = {center_contrib:.2f}"
        )]

    # 计算每档边界
    bin_edges = np.linspace(min_contrib, max_contrib, n_bins + 1).tolist()
    patches = []

    for i in range(n_bins):
        # 中心点用于计算颜色
        if i == 0:
            # 首档：norm 用 0.05 避免与端点色完全相同
            norm = 0.05
            label = f"< {bin_edges[1]:.2f}"
        elif i == n_bins - 1:
            # 末档：norm 用 0.95
            norm = 0.95
            label = f"≥ {bin_edges[n_bins - 1]:.2f}"
        else:
            # 中间档：按中心位置归一化
            center = (bin_edges[i] + bin_edges[i + 1]) / 2.0
            norm = (center - min_contrib) / (max_contrib - min_contrib)
            norm = max(0.05, min(0.95, norm))
            label = f"[{bin_edges[i]:.2f}, {bin_edges[i + 1]:.2f})"

        c = _contribution_to_color(norm)
        patches.append(Patch(
            facecolor=c[:3], edgecolor='black', linewidth=0.5,
            label=label
        ))

    return patches


# ========================================================
# Layout (adaptive)
# ========================================================


def _compute_layout(
        G,
        num_nodes: int,
        layout_seed: int = 42,
):
    """
    根据节点数自适应选择布局算法：
        - < 2000 节点：Kamada-Kawai（更美观）
        - >= 2000 节点：Spring layout with reduced iterations
    """
    import networkx as nx

    random.seed(layout_seed)

    if num_nodes < 2000:
        print(f"  [Layout] {num_nodes} nodes -> Kamada-Kawai")
        try:
            pos = nx.kamada_kawai_layout(G)
            return pos
        except Exception as e:
            print(f"  [Layout] Kamada-Kawai failed ({e}), fallback to spring")

    # Spring layout for large graphs
    print(f"  [Layout] {num_nodes} nodes -> Spring (reduced iterations)")
    # k 控制节点间距，iterations 控制收敛轮次
    k_val = 0.3 if num_nodes > 5000 else 0.5
    pos = nx.spring_layout(
        G, k=k_val, iterations=30, seed=layout_seed
    )
    return pos


# ========================================================
# Color mapping
# ========================================================


def _normalize_contributions(contributions: List[float]) -> np.ndarray:
    """
    将贡献值归一化到 [0, 1]。仅基于正贡献做归一化（避免负值 / 0 影响）。
    """
    arr = np.asarray(contributions, dtype=np.float64)

    if arr.size == 0:
        return arr

    # 只考虑正贡献做归一化
    pos_mask = arr > 0
    if not pos_mask.any():
        return np.zeros_like(arr)

    pos_min = arr[pos_mask].min()
    pos_max = arr[pos_mask].max()

    if pos_max - pos_min < 1e-12:
        norm = np.zeros_like(arr)
        norm[pos_mask] = 0.5
        return norm

    norm = np.zeros_like(arr)
    norm[pos_mask] = (arr[pos_mask] - pos_min) / (pos_max - pos_min)
    return norm


def _contribution_to_color(norm_value: float) -> Tuple[float, float, float, float]:
    """
    归一化贡献 -> RGBA 颜色：
        - norm_value = 0 -> 蓝绿色 (0, 128, 128)
        - norm_value = 1 -> 红色 (220, 20, 60)
    中间线性插值。
    """
    # 蓝绿色: (0, 128, 128) -> 红色: (220, 20, 60)
    r_low, g_low, b_low = 0.0, 0.502, 0.502  # teal
    r_high, g_high, b_high = 0.863, 0.078, 0.235  # crimson

    t = float(max(0.0, min(1.0, norm_value)))
    r = r_low + (r_high - r_low) * t
    g = g_low + (g_high - g_low) * t
    b = b_low + (b_high - b_low) * t
    return (r, g, b, 0.85)


# ========================================================
# Discrete binning (contribution -> bin -> color)
# ========================================================

# 8 色离散高对比调色板（按"贡献从大到小"映射：红 -> 绿）
# 这些颜色彼此色相差异大，视觉上高对比。
# 完整候选色池（按色相从红到绿排序）
# n_bins <= 8 时，根据档数动态选"色相差最大"的子集
_DISCRETE_BIN_PALETTE = [
    "#D62728",  # 红 (最高贡献)
    "#FF7F0E",  # 橙
    "#BCBD22",  # 黄绿
    "#17BECF",  # 青
    "#1F77B4",  # 蓝
    "#9467BD",  # 紫
    "#8C564B",  # 棕
    "#2CA02C",  # 绿 (最低贡献)
]


def _select_palette_for_n_bins(n_bins: int) -> List[str]:
    """
    根据档数选择色相差最大的离散调色板。

    端点固定：bin 0 = 红（最大贡献），bin n_bins-1 = 绿（最小贡献）。
    中间档按"色相均匀 + 跳过与端点接近"的原则选取。
    """
    if n_bins == 1:
        return ["#D62728"]
    elif n_bins == 2:
        return ["#D62728", "#2CA02C"]  # 红 -> 绿
    elif n_bins == 3:
        return ["#D62728", "#1F77B4", "#2CA02C"]  # 红/蓝/绿 (三原色)
    elif n_bins == 4:
        return ["#D62728", "#9467BD", "#1F77B4", "#2CA02C"]  # 红/紫/蓝/绿
    elif n_bins == 5:
        return ["#D62728", "#FF7F0E", "#9467BD", "#1F77B4", "#2CA02C"]
    elif n_bins == 6:
        return ["#D62728", "#FF7F0E", "#BCBD22", "#17BECF", "#1F77B4", "#2CA02C"]
    elif n_bins == 7:
        return ["#D62728", "#FF7F0E", "#BCBD22", "#17BECF", "#1F77B4", "#9467BD", "#2CA02C"]
    else:  # n_bins >= 8
        return list(_DISCRETE_BIN_PALETTE)


def _bin_contributions(
        contrib_values: List[float],
        max_bins: int = 8,
):
    """
    按贡献分布分箱（分位数分箱 + 重复值合并）。

    输入:
        contrib_values: 各叶子块的贡献值列表
        max_bins: 最大档数。块数 <= max_bins 时每块独立一档；否则按分位数等频分箱。

    返回:
        (bin_idx, bin_edges):
            bin_idx:  每个贡献值对应的档位索引（0 = 贡献最大档, n_bins-1 = 最小）
            bin_edges: 每档对应的 (low, high) 区间边界，按"从大到小"排列
    """
    arr = np.asarray(contrib_values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.array([], dtype=np.int64), []

    # 块数 <= max_bins：每块独立一档
    if n <= max_bins:
        order = np.argsort(-arr, kind="stable")  # 贡献从大到小
        bin_idx = np.empty(n, dtype=np.int64)
        for new_pos, orig_idx in enumerate(order):
            bin_idx[orig_idx] = new_pos
        sorted_vals = np.sort(arr)[::-1]
        bin_edges = [(float(v), float(v)) for v in sorted_vals]
        return bin_idx, bin_edges

    # 块数 > max_bins：分位数分箱
    try:
        import pandas as pd
        qcat, bin_edges_raw = pd.qcut(
            arr, q=max_bins, labels=False, retbins=True, duplicates="drop"
        )
        n_bins = len(bin_edges_raw) - 1
        # qcat: 0 = 最小贡献 -> 转为 0 = 最大贡献
        bin_idx = (n_bins - 1) - qcat.values.astype(np.int64)
        # 构造"从大到小"排列的 (low, high) 列表
        # bin_edges_raw 升序：[min, ..., max]
        # 反转后 [max, ..., min]，相邻两个一组得到 (high, low) -> 转为 (low, high)
        bin_edges = []
        rev = bin_edges_raw[::-1]
        for high, low in zip(rev[:-1], rev[1:]):
            bin_edges.append((float(low), float(high)))
        return bin_idx, bin_edges
    except ImportError:
        # 无 pandas 时的回退：等距分箱
        n_bins = max_bins
        sorted_arr = np.sort(arr)
        # 用分位数位置确定边界
        edges = [float(sorted_arr[int(i * (n - 1) / n_bins)]) for i in range(n_bins + 1)]
        edges[0] = float(arr.min())
        edges[-1] = float(arr.max())
        bin_idx = np.digitize(arr, edges[1:-1], right=False)
        bin_idx = (n_bins - 1) - bin_idx
        bin_edges = []
        for i in range(n_bins):
            if i == 0:
                bin_edges.append((edges[-2], edges[-1]))
            elif i == n_bins - 1:
                bin_edges.append((edges[0], edges[1]))
            else:
                bin_edges.append((edges[n_bins - 1 - i], edges[n_bins - i]))
        return bin_idx, bin_edges


def _bin_color(bin_idx: int, n_bins: int) -> Tuple[float, float, float, float]:
    """
    档位 -> 离散颜色（RGBA）。

    根据 n_bins 选出色相差最大的调色板后，按档位索引选色。
    bin_idx=0 -> 红（最大贡献），bin_idx=n_bins-1 -> 绿（最小贡献）。
    """
    import matplotlib.colors as mcolors
    palette = _select_palette_for_n_bins(n_bins)
    if bin_idx < len(palette):
        hex_color = palette[bin_idx]
    else:
        # 防御性回退（理论上 n_bins > 8 时 _bin_contributions 已限制）
        hex_color = palette[bin_idx % len(palette)]
    rgb = mcolors.to_rgb(hex_color)
    return (rgb[0], rgb[1], rgb[2], 0.85)


# ========================================================
# Main visualization
# ========================================================


def visualize_block_explanation(
        data_graph_path: str,
        summary_path: str,
        hierarchy_dir: str,
        edge_explainer_dir: str,
        output_dir: str,
        layout_seed: int = 42,
        figsize: Tuple[int, int] = (30, 13),  # 左右栏要加宽,原来(20,16)是单图竖版
        node_size: float = 25.0,  # 只给右图用
        edge_width: float = 0.6,  # 只给右图用
        left_node_size: float = 4.0,  # 新增:左图全量9k点必须小
        left_edge_width: float = 0.15,  # 新增:左图35k边必须细
        local_hops: int = 1,  # 新增:右图取Top块周围几跳
        dpi: int = 200,
        groundtruth_count: Optional[int] = None,
) -> Optional[str]:
    """
    主可视化函数。

    参数:
        data_graph_path: 原始数据图路径
        summary_path: initial_partition/summary.txt 路径
        hierarchy_dir: hierarchy_partition/ 目录
        edge_explainer_dir: edge_redundant_explainer/ 目录（可选，没有则跳过边解释可视化）
        output_dir: 输出目录
        layout_seed: 布局随机种子
        figsize: 图像大小
        node_size: 节点大小
        edge_width: 边宽度
        dpi: 图像 DPI
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch, Rectangle, Ellipse, FancyArrowPatch, ConnectionPatch
    except ImportError:
        print("[Error] matplotlib not available. Please install: pip install matplotlib")
        return None

    import networkx as nx

    print("=" * 70)
    print("[BlockVisualizer] Starting visualization")
    print("=" * 70)

    # L1全局 = root.graph，4983点，别碰317k的dblp.graph
    root_graph_path = os.path.join(hierarchy_dir, "root.graph")
    root_nodes, root_edges = _load_block_graph(root_graph_path)
    print(f"  L1 root: |V|={len(root_nodes)} |E|={len(root_edges)}")


    # 3. 解析层次分块树
    print("\n[Step 3] Parsing hierarchy tree...")
    tree_path = os.path.join(hierarchy_dir, "tree.txt")
    all_blocks = _parse_hierarchy_tree(tree_path)
    contrib_of = {b["name"]: float(b.get("contrib", 0.0)) for b in all_blocks}
    l1_names = sorted([b["name"] for b in all_blocks if b.get("depth") == 1])
    # l1就是 block_0~block_281共282个
    l2_names = ["block_0_0", "block_0_1", "block_0_2", "block_0_3", "block_0_4"]
    l3_names = ["block_0_0_0", "block_0_0_1"]
    l4_name = "block_0_0_0"
    block0_leaves = ["block_0_1", "block_0_2", "block_0_3", "block_0_4",
                    "block_0_0_0", "block_0_0_1"]
    leaf_names = [n for n in l1_names if n != "block_0"] + block0_leaves

    def load_one(nm):
        return _load_block_graph(os.path.join(hierarchy_dir, f"{nm}.graph"))

    l1_data = {nm: load_one(nm) for nm in l1_names}
    l2_data = {nm: load_one(nm) for nm in l2_names}
    l3_data = {nm: load_one(nm) for nm in l3_names}
    core_nodes, core_edges = load_one(l4_name)
    b0_nodes, b0_edges = load_one("block_0")
    b0_0_nodes, b0_0_edges = load_one("block_0_0")
    leaf_data = {nm: load_one(nm) for nm in leaf_names}

    # 每层独立归一化，282块贡献一样才同色
    g2r = plt.get_cmap("turbo")
    
    def level_colors(names, use_log=False):
        # 逻辑不动,还是排名映射
        vals = [contrib_of[n] for n in names]
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        if use_log:
            norm = mcolors.LogNorm(vmin=max(lo, 1e-9), vmax=hi)
        else:
            norm = mcolors.Normalize(vmin=lo, vmax=hi)
        import math
        small = [x for x in names if x not in block0_leaves]
        big = [x for x in names if x in block0_leaves]
        logv = {x: math.log10(max(contrib_of.get(x, 0.0), 1e-9)) for x in names}
        lo_s, hi_s = min(logv[x] for x in small), max(logv[x] for x in small)
        lo_b, hi_b = min(logv[x] for x in big), max(logv[x] for x in big)
        rank_color = {}
        for nm in small:
            t = 0.0 + 0.62 * (logv[nm] - lo_s) / max(hi_s - lo_s, 1e-12)
            rank_color[nm] = g2r(t)
        b_ord = sorted(big, key=lambda x: logv[x])
        for i, nm in enumerate(b_ord):
            t = 0.72 + 0.28 * i / max(len(b_ord) - 1, 1)
            rank_color[nm] = g2r(t)
        return rank_color, norm

    leaf_color, leaf_norm = level_colors(leaf_names, use_log=True)
    l1_color = l2_color = l3_color = leaf_color
    l1_norm = leaf_norm

    boundary_by_parent = _parse_boundary_by_parent(os.path.join(hierarchy_dir, "boundary_edges.txt"))
    l2_cuts = boundary_by_parent.get("block_0", set())
    l3_cuts = boundary_by_parent.get("block_0_0", set())
    print(f"  L2 cuts(parent=block_0): {len(l2_cuts)}, L3 cuts(parent=block_0_0): {len(l3_cuts)}")

    explained_by_block = _load_explained_by_block(os.path.join(edge_explainer_dir, "edge_contributions.csv"))
    l4_key = {e for e in explained_by_block.get(l4_name, set()) if e in core_edges}
    print(f"  L4 {l4_name}: |V|={len(core_nodes)} |E|={len(core_edges)} key={len(l4_key)}")


    def layout_cached(tag, nodes, edges, seed):
        cache = os.path.join(output_dir, f"pos_{tag}.npy")
        if os.path.exists(cache):
            arr = np.load(cache, allow_pickle=True).item()
            print(f"  Loaded cached pos {tag} from {cache}")
            return {k: tuple(v) for k, v in arr.items()}
        G = nx.Graph()
        G.add_nodes_from(list(nodes))
        G.add_edges_from(list(edges))
        p = _compute_layout(G, G.number_of_nodes(), layout_seed=seed)
        os.makedirs(output_dir, exist_ok=True)
        np.save(cache, p)
        return p
    
    def layout_packed_by_block(block_data, ordered_names, seed=42, cell=3.0, max_r=1.0):
        """块内独立布局 + 块中心网格排布，保证块与块不重叠。"""
        import math
        import networkx as nx
        # 贡献已在外层排好序，红的挨红的、绿的挨绿的
        n = len(ordered_names)
        if n <= 5:
            cols = n  # L2/L3横着一排放，层次感强
        else:
            cols = int(math.ceil(math.sqrt(n)))  # L1约17x17
        # 半径按sqrt(|V|)缩放，大块稍大但不超过max_r，保证不超出格子
        sizes = {nm: len(block_data[nm][0]) for nm in ordered_names}
        max_n = max(sizes.values()) if sizes else 1
        pos = {}
        for idx, nm in enumerate(ordered_names):
            nds, eds = block_data[nm]
            if not nds:
                continue
            r, c = divmod(idx, cols)
            cx, cy = c * cell, -r * cell
            if len(nds) == 1:
                only = next(iter(nds))
                pos[only] = (cx, cy)
                continue
            Gs = nx.Graph()
            Gs.add_nodes_from(list(nds))
            Gs.add_edges_from([e for e in eds if e[0] in nds and e[1] in nds])
            try:
                sub = nx.spring_layout(Gs, seed=seed, iterations=50)
            except Exception:
                sub = {nn: (0.0, 0.0) for nn in nds}
            xs = [sub[nn][0] for nn in nds]
            ys = [sub[nn][1] for nn in nds]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            maxd = max([abs(sub[nn][0] - mx) for nn in nds] +
                        [abs(sub[nn][1] - my) for nn in nds] + [1e-9])
            rn = max_r * (len(nds) / max_n) ** 0.5
            rn = max(rn, max_r * 0.25)  # 太小的块也给保底半径，别缩成点
            for nn in nds:
                dx, dy = (sub[nn][0] - mx) / maxd, (sub[nn][1] - my) / maxd
                pos[nn] = (cx + dx * rn, cy + dy * rn)
        return pos
    
    def layout_organic_clustered(block_data, ordered_names, seed=42):
        import networkx as nx
        # 1. 粗图：每个块一个超节点，有切边就连起来，没有就全连弱边让spring散开
        import random
        rng = random.Random(seed)
        coarse = nx.Graph()
        coarse.add_nodes_from(ordered_names)
        for i, nm in enumerate(ordered_names):
            # 每个块连3个随机块，不再是链式，环就没了
            others = [x for x in ordered_names if x != nm]
            for jm in rng.sample(others, k=min(3, len(others))):
                coarse.add_edge(nm, jm, weight=0.1)
            # 前10个大贡献块互相连，形成中心核，红团聚在中间
            if i < 10:
                for jm in ordered_names[:10]:
                    if jm != nm:
                        coarse.add_edge(nm, jm, weight=0.5)
        centers = nx.spring_layout(coarse, seed=seed, k=2.5, iterations=120)
        # 2. 块内独立布局，半径按sqrt(|V|)但压缩差距，别让block_0一家独大
        sizes = {nm: len(block_data[nm][0]) for nm in ordered_names}
        max_n = max(sizes.values()) if sizes else 1
        pos = {}
        for nm in ordered_names:
            nds, eds = block_data[nm]
            if not nds:
                continue
            cx, cy = centers[nm]
            if len(nds) == 1:
                only = next(iter(nds))
                pos[only] = (float(cx), float(cy))
                continue
            Gs = nx.Graph()
            Gs.add_nodes_from(list(nds))
            Gs.add_edges_from([e for e in eds if e[0] in nds and e[1] in nds])
            try:
                sub = nx.spring_layout(Gs, seed=seed, iterations=30)
            except Exception:
                sub = {nn: (0.0, 0.0) for nn in nds}
            xs = [sub[nn][0] for nn in nds]
            ys = [sub[nn][1] for nn in nds]
            mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
            maxd = max([abs(sub[nn][0]-mx) for nn in nds] + [abs(sub[nn][1]-my) for nn in nds] + [1e-9])
            rn = 0.35 * (len(nds)/max_n) ** 0.25 + 0.12
            for nn in nds:
                dx, dy = (sub[nn][0]-mx)/maxd, (sub[nn][1]-my)/maxd
                pos[nn] = (float(cx + dx*rn), float(cy + dy*rn))
        return pos

    l1_ordered = sorted(l1_names, key=lambda nn: contrib_of.get(nn, 0.0), reverse=True)

    def layout_dense_blob(block_data, ordered_names, seed=42, gap=-0.08, cluster_names=None, pair=None, fixed_centers=None):
        """282互不连通块紧密行排成一整团，不留网格缝。"""
        import networkx as nx
        sizes = {nm: len(block_data[nm][0]) for nm in ordered_names}
        max_n = max(sizes.values()) if sizes else 1
        # 半径压缩：3312点的大块不会吞掉全图，6点小块也有保底可见
        rad = {nm: 0.34 * (sizes[nm] / max_n) ** 0.35 + 0.05 for nm in ordered_names}
        # 1. 块内小布局，归一化到单位圆
        sub_norm = {}
        for nm in ordered_names:
            nds, eds = block_data[nm]
            if not nds:
                continue
            if len(nds) == 1:
                only = next(iter(nds))
                sub_norm[nm] = {only: (0.0, 0.0)}
                continue
            srt = sorted(nds)
            Gs = nx.Graph()
            Gs.add_nodes_from(srt)
            Gs.add_edges_from([e for e in eds if e[0] in nds and e[1] in nds])
            if len(srt) <= 14:
                # 小块正多边形：4点永远是正方形，同样结构画出来一样
                import math
                sub = {nn: (math.cos(2*math.pi*i/len(srt)),
                            math.sin(2*math.pi*i/len(srt)))
                    for i, nn in enumerate(srt)}
            else:
                try:
                    sub = nx.spring_layout(Gs, seed=seed, iterations=30)
                except Exception:
                    sub = {nn: (0.0, 0.0) for nn in nds}
            xs = [sub[nn][0] for nn in nds]
            ys = [sub[nn][1] for nn in nds]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            maxd = max([abs(sub[nn][0] - mx) for nn in nds] +
                    [abs(sub[nn][1] - my) for nn in nds] + [1e-9])
            sub_norm[nm] = {nn: ((sub[nn][0] - mx) / maxd * (0.55 if len(nds) <= 14 else 1.0),
                    (sub[nn][1] - my) / maxd * (0.55 if len(nds) <= 14 else 1.0)) for nn in nds}
        # 2. 大椭圆随机密排：block_0放中心，其余随机撒点，不重叠就收
        import random as _rd
        import math as _mh
        rng2 = _rd.Random(seed + 1)
        total_area = sum(_mh.pi * rad[nm] ** 2 for nm in ordered_names)
        W = _mh.sqrt(total_area * 0.20 * 1.4 / 4)  # 矩形半宽
        H = W / 1.4  # 矩形半高
        centers = {}
        placed = []
        if fixed_centers:
            for nm in ordered_names:
                if nm in fixed_centers:
                    centers[nm] = fixed_centers[nm]
                    placed.append(nm)
        if ordered_names[0] not in centers:
            centers[ordered_names[0]] = (0.0, 0.0)
            placed.append(ordered_names[0])
        cset = set(cluster_names) if cluster_names else set()
        pair_first = pair[0] if pair else None
        pair_second = pair[1] if pair and len(pair) > 1 else None
        for nm in ordered_names[1:]:
            if nm in centers:
                continue
            r = rad[nm]
            # 0_0_1直接贴着0_0_0放,保证5团里的那一团是双色并排
            done = False
            is_c = nm in cset
            for _ in range(300):
                cx = (rng2.random()*2-1) * W * (0.50 if is_c else 0.85)
                cy = (rng2.random()*2-1) * H * (0.50 if is_c else 0.85)
                ok = True
                for q in placed:
                    qx, qy = centers[q]
                    q_in = q in cset
                    # 簇内允许压,簇外不许压进簇里,外块就进不了红椭圆了
                    if is_c and q_in:
                        thresh = (r + rad[q]) * 0.40
                    elif (not is_c) and (not q_in):
                        thresh = (r + rad[q]) * 0.15
                    else:
                        thresh = (r + rad[q]) * 0.25
                    if (cx - qx) ** 2 + (cy - qy) ** 2 < thresh ** 2:
                        ok = False
                        break
                if ok:
                    centers[nm] = (cx, cy)
                    placed.append(nm)
                    done = True
                    break
            if not done:  # 实在塞不下就放矩形内随机位置,允许压叠
                centers[nm] = ((rng2.random()*2-1)*W*0.98,
                            (rng2.random()*2-1)*H*0.98)
                placed.append(nm)
        ox, oy = 0.0, 0.0
        pos = {}
        for nm in ordered_names:
            cx, cy = centers[nm][0] - ox, centers[nm][1] - oy
            r = rad[nm]
            for nn, (dx, dy) in sub_norm.get(nm, {}).items():
                pos[nn] = (cx + dx * r, cy + dy * r)
        return pos

    leaf_ordered = sorted(leaf_names, key=lambda nn: contrib_of.get(nn, 0.0), reverse=True)
    l1_layout_order = block0_leaves + [n for n in leaf_ordered if n not in block0_leaves]
    l2_layout_order = sorted(block0_leaves, key=lambda nn: contrib_of.get(nn, 0.0), reverse=True)
    l3_layout_order = sorted(l3_names, key=lambda nn: contrib_of.get(nn, 0.0), reverse=True)
    block0_anchors = {
        "block_0_0_0": (-0.45, 0.25),
        "block_0_0_1": (-0.12, 0.25),
        "block_0_1": (0.50, 0.35),
        "block_0_2": (0.50, -0.35),
        "block_0_3": (-0.15, -0.45),
        "block_0_4": (-0.55, -0.20),
    }
    pos1 = layout_dense_blob(leaf_data, l1_layout_order, seed=layout_seed, gap=-0.25, cluster_names=block0_leaves, pair=None, fixed_centers={k: (v[0]*0.55, v[1]*0.55) for k, v in block0_anchors.items()})
    pos2 = layout_dense_blob({k: leaf_data[k] for k in block0_leaves}, l2_layout_order, seed=layout_seed, gap=0.05, cluster_names=block0_leaves, pair=None, fixed_centers=block0_anchors)
    pos3 = layout_dense_blob({k: leaf_data[k] for k in l3_names}, l3_layout_order, seed=layout_seed, gap=0.05, fixed_centers={k: block0_anchors[k] for k in l3_names})
        
    G4 = nx.Graph()
    G4.add_nodes_from(list(core_nodes))
    G4.add_edges_from(list(core_edges))
    pos4 = nx.kamada_kawai_layout(G4)

    # 计算预测计数值（用于标题）：从 tree.txt 中 root 节点的 contrib 字段获取
    predicted_count = None
    for blk in all_blocks:
        if blk.get("name") == "root" and "contrib" in blk:
            predicted_count = blk["contrib"]
            break
    # 底部留出放渐变棒的空间: 画布加高 1 英寸, 画框保持原来大小
    fig = plt.figure(figsize=(figsize[0], figsize[1] + 1.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.10,left=0.02, right=0.98, top=0.97, bottom=0.10)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[0, 3])
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor("#fafafa")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(True)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("black")
            sp.set_linewidth(1.5)
    

    # L1: root底282块按贡献着色，已铺满root，不画背景
    G1 = nx.Graph()
    G1.add_nodes_from(list(root_nodes))
    G1.add_edges_from(list(root_edges))
    for nm in leaf_ordered:
        nds, eds = leaf_data[nm]
        if eds:
            nx.draw_networkx_edges(G1, pos1, edgelist=list(eds),
                edge_color=[leaf_color[nm][:3]], width=0.4, alpha=0.95, ax=ax1)
    for nm in leaf_ordered:
        nds, _ = leaf_data[nm]
        if nds:
            nx.draw_networkx_nodes(G1, pos1, nodelist=list(nds),
                node_color=[leaf_color[nm][:3]], node_size=4, alpha=1.0, linewidths=0.0, ax=ax1)
    # L1画块0内部两层切边,都是虚线
    if l2_cuts:
        nx.draw_networkx_edges(G1, pos1, edgelist=list(l2_cuts),
            edge_color="#808080", width=0.6, alpha=0.7, style="dashed", ax=ax1)
    if l3_cuts:
        nx.draw_networkx_edges(G1, pos1, edgelist=list(l3_cuts),
            edge_color="#808080", width=0.6, alpha=0.7, style="dashed", ax=ax1)
    ax1.set_xlim(ax1.get_xlim())
    ax1.set_ylim(ax1.get_ylim())
    ax1.margins(0.02)

    # L2: 5块 + 249切边虚线，不画背景
    G2 = nx.Graph(); G2.add_nodes_from(list(b0_nodes)); G2.add_edges_from(list(b0_edges))
    for nm in l2_layout_order:
        nds, eds = leaf_data[nm]
        if eds:
            nx.draw_networkx_edges(G2, pos2, edgelist=list(eds),
                edge_color=[leaf_color[nm][:3]], width=0.5, alpha=0.95, ax=ax2)
    if l2_cuts:
        nx.draw_networkx_edges(G2, pos2, edgelist=list(l2_cuts),
            edge_color="#808080", width=0.8, alpha=0.85, style="dashed", ax=ax2)
    for nm in l2_layout_order:
        nds, _ = leaf_data[nm]
        if nds:
            nx.draw_networkx_nodes(G2, pos2, nodelist=list(nds),
                node_color=[leaf_color[nm][:3]],
                node_size=12, alpha=1.0, linewidths=0.0, ax=ax2)
    ax2.set_xlim(ax2.get_xlim())
    ax2.set_ylim(ax2.get_ylim())
    ax2.margins(0.02)
    # L3: 2块 + 21切边虚线，不画背景，画法同L2
    G3 = nx.Graph(); G3.add_nodes_from(list(b0_0_nodes)); G3.add_edges_from(list(b0_0_edges))
    for nm in l3_layout_order:
        nds, eds = leaf_data[nm]
        if eds:
            nx.draw_networkx_edges(G3, pos3, edgelist=list(eds),
                edge_color=[leaf_color[nm][:3]], width=0.6, alpha=0.95, ax=ax3)
    if l3_cuts:
        nx.draw_networkx_edges(G3, pos3, edgelist=list(l3_cuts),
            edge_color="#808080", width=0.8, alpha=0.85, style="dashed", ax=ax3)
    for nm in l3_layout_order:
        nds, _ = leaf_data[nm]
        if nds:
            nx.draw_networkx_nodes(G3, pos3, nodelist=list(nds),
                node_color=[leaf_color[nm][:3]],
                node_size=18, alpha=1.0, linewidths=0.0, ax=ax3)
    ax3.set_xlim(ax3.get_xlim())
    ax3.set_ylim(ax3.get_ylim())
    ax3.margins(0.02)
    # L4: 只画block_0_0_0红 + 金色，不画背景不画切边
    if core_edges:
        nx.draw_networkx_edges(G4, pos4, edgelist=list(core_edges),
            edge_color=[leaf_color[l4_name][:3]], width=1.5, alpha=0.9, ax=ax4)
    if l4_key:
        nx.draw_networkx_edges(G4, pos4, edgelist=list(l4_key),
            edge_color="#FFD700", width=3.0, alpha=1.0, ax=ax4)
    nx.draw_networkx_nodes(G4, pos4, nodelist=list(core_nodes),
        node_color=[leaf_color[l4_name][:3]], node_size=20, alpha=0.95, linewidths=0.0, ax=ax4)

    def add_red_ellipse(ax, pos, nodes, pad=0.25, frac=0.80):
        import numpy as np
        xs = np.array([pos[n][0] for n in nodes if n in pos])
        ys = np.array([pos[n][1] for n in nodes if n in pos])
        cx, cy = float(np.median(xs)), float(np.median(ys))
        dx = np.abs(xs - cx); dy = np.abs(ys - cy)
        rx = float(np.quantile(dx, frac)) * (1 + pad) + 1e-6
        ry = float(np.quantile(dy, frac)) * (1 + pad) + 1e-6
        e = Ellipse((cx, cy), rx*2, ry*2, fill=False,
                    edgecolor="#FF0000", linewidth=2.0, linestyle="-", zorder=10)
        ax.add_patch(e)
        return cx, cy, rx*2, ry*2

    # L1圈block_0, L2圈block_0_0, L3圈block_0_0_0, 全正红实线椭圆
    cx1, cy1, w1, h1 = add_red_ellipse(ax1, pos1, b0_nodes)
    cx2, cy2, w2, h2 = add_red_ellipse(ax2, pos2, b0_0_nodes)
    cx3, cy3, w3, h3 = add_red_ellipse(ax3, pos3, core_nodes)

    # 箭头: 一头连椭圆右缘数据坐标, 一头指到下一个轴边框
    con12 = ConnectionPatch(xyA=(cx1+w1/2, cy1), coordsA=ax1.transData,
                            xyB=(0, 0.5), coordsB=ax2.transAxes,
                            color="#FF0000", linewidth=1.5,
                            arrowstyle="-|>", mutation_scale=15, zorder=11)
    fig.add_artist(con12)
    con23 = ConnectionPatch(xyA=(cx2+w2/2, cy2), coordsA=ax2.transData,
                            xyB=(0, 0.5), coordsB=ax3.transAxes,
                            color="#FF0000", linewidth=1.5,
                            arrowstyle="-|>", mutation_scale=15, zorder=11)
    fig.add_artist(con23)
    con34 = ConnectionPatch(xyA=(cx3+w3/2, cy3), coordsA=ax3.transData,
                            xyB=(0, 0.5), coordsB=ax4.transAxes,
                            color="#FF0000", linewidth=1.5,
                            arrowstyle="-|>", mutation_scale=15, zorder=11)
    fig.add_artist(con34)

    sm = cm.ScalarMappable(cmap=g2r, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.478, 0.045, 0.30, 0.018])  # 棒右移, 让"标题+Low+棒+High"整体居中
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_ticks([])
    cbar.ax.tick_params(bottom=False, labelbottom=False, top=False, labeltop=False)
    cbar.ax.text(-0.18, 0.5, "Block Contribution:", ha="right", va="center", transform=cbar.ax.transAxes, fontsize=49)
    cbar.ax.text(-0.02, 0.5, "Low", ha="right", va="center",
                transform=cbar.ax.transAxes, fontsize=41)
    cbar.ax.text(1.02, 0.5, "High", ha="left", va="center",
                transform=cbar.ax.transAxes, fontsize=41)

    # 15. 保存
    print("\n[Step 13] Saving...")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "block_explanation_visualization.png")
    plt.savefig(output_path, dpi=dpi, facecolor='white')
    plt.close()
    print(f"  [Saved] {output_path}")

    # 16. 保存统计摘要
    summary = {
        "dataset": "dblp",
        "levels": {
            "L1_root": {"num_vertices": len(root_nodes), "num_edges": len(root_edges), "num_blocks": len(l1_names)},
            "L2_block_0": {"num_blocks": len(l2_names), "num_cut_edges": len(l2_cuts)},
            "L3_block_0_0": {"num_blocks": len(l3_names), "num_cut_edges": len(l3_cuts)},
            "L4": {"name": l4_name, "num_vertices": len(core_nodes),
                "num_edges": len(core_edges), "num_key_edges": len(l4_key)},
        },
        "counts": {"groundtruth": groundtruth_count, "predicted": predicted_count},
        "contributions": {n: contrib_of[n] for n in l1_names + l2_names + l3_names},
    }

    summary_path_out = os.path.join(output_dir, "visualization_summary.json")
    with open(summary_path_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  [Saved] {summary_path_out}")

    # 17. 保存叶子块贡献 CSV
    contrib_csv_path = os.path.join(output_dir, "hierarchical_block_contributions.csv")
    with open(contrib_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["block_name", "level", "contribution",
                        "num_nodes", "num_edges"])
        for level, names, data in [
            ("L1", l1_names, l1_data),
            ("L2", l2_names, l2_data),
            ("L3", l3_names, l3_data),
        ]:
            for name in names:
                nds, eds = data[name]
                writer.writerow([
                    name,
                    level,
                    f"{contrib_of.get(name, 0.0):.6f}",
                    len(nds),
                    len(eds),
                ])
    print(f"  [Saved] {contrib_csv_path}")

    print("\n" + "=" * 70)
    print("[Done] Block visualization complete!")
    print(f"  Main visualization: {output_path}")
    print(f"  Summary: {summary_path_out}")
    print(f"  Block contributions: {contrib_csv_path}")
    print("=" * 70)

    return output_path


# ========================================================
# CLI
# ========================================================


def run(args):
    """执行可视化"""
    result_root = os.path.join(
        args.project_root, "results",
        args.model_name,
        f"{args.dataset_name}_{args.query_name}"
    )

    data_graph_path = os.path.join(
        args.project_root, "datasets",
        args.dataset_name, "data_graph",
        f"{args.dataset_name}.graph"
    )

    summary_path = os.path.join(result_root, "initial_partition", "summary.txt")
    hierarchy_dir = os.path.join(result_root, "hierarchy_partition")
    edge_explainer_dir = os.path.join(result_root, "edge_redundant_explainer")

    output_dir = os.path.join(result_root, "evaluation", "block_visualization")

    # 解析 groundtruth 真实计数值（datasets/groundtruth/<dataset>.txt）
    groundtruth_file = os.path.join(
        args.project_root, "datasets", "groundtruth",
        f"{args.dataset_name}.txt"
    )
    groundtruth_count = _load_groundtruth_count(groundtruth_file, args.query_name)

    print("\n[Paths]")
    print(f"  project_root    : {args.project_root}")
    print(f"  result_root     : {result_root}")
    print(f"  data_graph_path : {data_graph_path}")
    print(f"  summary_path    : {summary_path}")
    print(f"  hierarchy_dir   : {hierarchy_dir}")
    print(f"  edge_explainer  : {edge_explainer_dir}")
    print(f"  output_dir      : {output_dir}")
    print(f"  groundtruth_file: {groundtruth_file}")
    if groundtruth_count is not None:
        print(f"  groundtruth_count: {groundtruth_count}")
    else:
        print(f"  [Warning] No groundtruth entry for {args.query_name} in {groundtruth_file}")
    print()

    # 必要文件检查
    if not os.path.exists(summary_path):
        print(f"[Error] Summary not found: {summary_path}")
        return
    if not os.path.exists(hierarchy_dir):
        print(f"[Error] Hierarchy directory not found: {hierarchy_dir}")
        return

    # 执行可视化
    visualize_block_explanation(
        data_graph_path=data_graph_path,
        summary_path=summary_path,
        hierarchy_dir=hierarchy_dir,
        edge_explainer_dir=edge_explainer_dir,
        output_dir=output_dir,
        layout_seed=args.seed,
        figsize=(args.fig_width, args.fig_height),
        node_size=args.node_size,
        edge_width=args.edge_width,
        left_node_size=args.left_node_size,
        left_edge_width=args.left_edge_width,
        local_hops=args.local_hops,
        dpi=args.dpi,
        groundtruth_count=groundtruth_count,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize block-level explanations on the original data graph"
    )
    parser.add_argument("--project_root", type=str,
                        default=_PROJECT_ROOT,
                        help="Project root directory")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Model name (e.g., FlowSC, NeurSC)")
    parser.add_argument("--dataset_name", type=str, required=True,
                        help="Dataset name (e.g., hprd, dblp)")
    parser.add_argument("--query_name", type=str, required=True,
                        help="Query name (e.g., query_dense_4_106)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for layout")
    parser.add_argument("--fig_width", type=int, default=30)
    parser.add_argument("--fig_height", type=int, default=13)
    parser.add_argument("--node_size", type=float, default=40.0)  # 右图
    parser.add_argument("--edge_width", type=float, default=1.0)  # 右图
    parser.add_argument("--left-node-size", type=float, default=4.0)
    parser.add_argument("--left-edge-width", type=float, default=0.15)
    parser.add_argument("--local-hops", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=200,
                        help="Output image DPI")

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
