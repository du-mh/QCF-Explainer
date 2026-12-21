# -*- coding: utf-8 -*-
"""
trust_region_calibration.py

职责：
    1. 读取无关边集合（从 initial_partition/summary.txt 的 irrelevant edges）
    2. 构造校准扰动图 G2（在 G 基础上加无关边）
    3. 用测试集 qerror 95% 分位数划分"可信/不可信"G2
    4. 找 embedding 距离分界值 D（可信域阈值）
    5. 验证解释过程扰动图 G1 是否落入可信域
    6. 输出：
       - trust_region_report.json
       - qerror_vs_distance.png（散点图）
       - trust_reliability_pie.png（饼图）

运行方式：
    python evaluation/trust_region_calibration.py \
        --model_name FlowSC \
        --count_model_name flowsc \
        --checkpoint_path checkpoints/FlowSC/flowsc_hprd_q4.pt \
        --dataset_name hprd \
        --query_name query_dense_4_106 \
        --device cuda:0 \
        --num_calibration_samples 500 \
        --quantile 0.95

前置条件：
    1. initial_partition/summary.txt 中已记录 irrelevant edges
       （需要先重新运行解释代码，触发 initial_partition 重新写入 summary.txt）
    2. perturbation_reliability/perturbation_reliability_records.csv 已存在
    3. 模型 checkpoint 存在
"""

import os
import sys
import json
import csv
import random
import argparse
import re
import math
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional

import numpy as np

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
_EXPLAINER_DIR = os.path.join(_PROJECT_ROOT, "explainer")
_SCRIPTS_DIR = os.path.join(_PROJECT_ROOT, "scripts")

for p in [_CURRENT_DIR, _PROJECT_ROOT, _EXPLAINER_DIR, _SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)


# ========================================================
# Config
# ========================================================


class TrustRegionConfig:
    """可信域校准配置"""

    def __init__(
        self,
        quantile: float = 0.95,
        seed: int = 0,
        # G2 构造参数
        num_calibration_samples: int = 500,
        # 60% 精确采样（基于解释过程中出现的 changed_edge_count）
        # 40% 随机分布（从 1 到 max_changed_edges * 1.1 的其他整数中随机选）
        exact_ratio: float = 0.6,
        # 最多加边数量上限（max_changed_edges * max_ratio）
        max_edge_ratio: float = 1.1,
        # 每种加边数量至少构造多少个 G2
        min_per_edge_count: int = 1,
    ):
        self.quantile = quantile
        self.seed = seed
        self.num_calibration_samples = num_calibration_samples
        self.exact_ratio = exact_ratio
        self.max_edge_ratio = max_edge_ratio
        self.min_per_edge_count = min_per_edge_count
        random.seed(seed)


# ========================================================
# 路径与解析
# ========================================================


class TrustRegionPaths:
    """与 scripts/project_paths.py 的 ExperimentPaths 保持一致的路径推断逻辑"""

    def __init__(
        self,
        project_root: str,
        model_name: str,
        count_model_name: str,
        dataset_name: str,
        query_name: str,
    ):
        self.project_root = project_root
        self.model_name = model_name
        self.count_model_name = count_model_name
        self.dataset_name = dataset_name
        self.query_name = query_name

    @property
    def query_size(self) -> str:
        parts = str(self.query_name).split("_")
        for p in parts:
            if p.isdigit():
                return p
        return "unknown"

    @property
    def result_root(self) -> str:
        return os.path.join(
            self.project_root, "results", self.model_name,
            f"{self.dataset_name}_{self.query_name}"
        )

    @property
    def perturbation_records_dir(self) -> str:
        return os.path.join(self.result_root, "perturbation_reliability")

    @property
    def initial_partition_dir(self) -> str:
        return os.path.join(self.result_root, "initial_partition")

    @property
    def data_graph_path(self) -> str:
        return os.path.join(
            self.project_root, "datasets", self.dataset_name,
            "data_graph", f"{self.dataset_name}.graph"
        )

    @property
    def query_graph_path(self) -> str:
        return os.path.join(
            self.project_root, "datasets", self.dataset_name,
            "query_graph", f"query_{self.query_size}",
            f"{self.query_name}.graph"
        )

    @property
    def evaluation_dir(self) -> str:
        return os.path.join(self.result_root, "evaluation", "trust_region")

    @property
    def test_predictions_path(self) -> str:
        """测试集预测结果文件路径（按数据图和查询规模组织，不是按具体查询图）"""
        # 文件在模型根目录下，如 results/FlowSC/hprd_q4_test_predictions.csv
        model_result_root = os.path.join(
            self.project_root, "results", self.model_name
        )
        return os.path.join(
            model_result_root, f"{self.dataset_name}_q{self.query_size}_test_predictions.csv"
        )

    def print_summary(self) -> None:
        print("=" * 80)
        print("[TrustRegionPaths]")
        print(f"  model_name               : {self.model_name}")
        print(f"  count_model_name         : {self.count_model_name}")
        print(f"  dataset_name             : {self.dataset_name}")
        print(f"  query_name               : {self.query_name}")
        print(f"  result_root             : {self.result_root}")
        print(f"  perturbation_records_dir : {self.perturbation_records_dir}")
        print(f"  data_graph_path         : {self.data_graph_path}")
        print(f"  query_graph_path        : {self.query_graph_path}")
        print(f"  initial_partition_dir   : {self.initial_partition_dir}")
        print(f"  evaluation_dir          : {self.evaluation_dir}")
        print("=" * 80)


def infer_query_size(query_name: str) -> str:
    for p in str(query_name).split("_"):
        if p.isdigit():
            return p
    return "unknown"


def _load_graph_dict(path: str) -> dict:
    """加载 .graph 文件为 dict"""
    vertices = {}
    edge_records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                vertices[int(parts[1])] = parts[2]
            elif parts[0] == "e":
                u, v = int(parts[1]), int(parts[2])
                edge_label = parts[3] if len(parts) > 3 else None
                edge_records.append((u, v, edge_label))

    orig_ids = sorted(vertices)
    orig_to_internal = {x: i for i, x in enumerate(orig_ids)}
    internal_to_orig = {i: x for x, i in orig_to_internal.items()}

    neighbors = [set() for _ in range(len(orig_ids))]
    edges = []
    edge_set = set()
    edge_labels = {}

    for ou, ov, edge_label in edge_records:
        if ou not in orig_to_internal or ov not in orig_to_internal:
            continue
        u, v = orig_to_internal[ou], orig_to_internal[ov]
        if u == v:
            continue
        key = (u, v) if u <= v else (v, u)
        if key not in edge_set:
            edge_set.add(key)
            edges.append(key)
            neighbors[u].add(v)
            neighbors[v].add(u)
            if edge_label is not None:
                edge_labels[key] = edge_label

    neighbors = [sorted(x) for x in neighbors]
    return {
        "num_vertices": len(orig_ids),
        "num_edges": len(edges),
        "vertices": list(range(len(orig_ids))),
        "labels": [vertices[internal_to_orig[i]] for i in range(len(orig_ids))],
        "degrees": [len(x) for x in neighbors],
        "edges": sorted(edges),
        "edge_set": edge_set,
        "edge_labels": edge_labels,
        "neighbors": neighbors,
        "orig_to_internal": orig_to_internal,
        "internal_to_orig": internal_to_orig,
    }


def _parse_irrelevant_edges_from_summary(summary_path: str, data_graph: dict) -> Tuple[set, dict]:
    """
    从 initial_partition/summary.txt 解析无关边集合及无关边涉及顶点的标签。

    返回：(irrelevant_edges_set, vertex_label_map)
    - irrelevant_edges_set: 无关边集合，元素为 (u, v)（原始 id）
    - vertex_label_map: dict[vid -> label]，来自 irrelevant vertex labels 段

    支持三种格式（按优先级）：
    1. 新格式（含 irrelevant vertex labels）：直接解析
    2. 新格式（只有 edges）：解析边，从 data_graph 查 label
    3. 旧格式（只有 reduced edges）：通过 reduced 反推
    """
    irrelevant = set()
    vertex_labels = {}

    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            content = f.read()

        # ---- 新格式：irrelevant edges original ids + irrelevant vertex labels ----
        edges_match = re.search(
            r"irrelevant edges original ids:\s*\[(.*?)\]",
            content,
            re.DOTALL
        )
        labels_match = re.search(
            r"irrelevant vertex labels:\s*\{(.*?)\}",
            content,
            re.DOTALL
        )

        if edges_match:
            edges_str = edges_match.group(1)
            edge_matches = re.findall(r"\((\d+),\s*(\d+)\)", edges_str)
            for u, v in edge_matches:
                irrelevant.add((int(u), int(v)))

        if labels_match:
            labels_str = labels_match.group(1)
            # 格式：vid: label, vid: label, ...
            label_matches = re.findall(r"(\d+):\s*(\d+)", labels_str)
            for vid, lab in label_matches:
                vertex_labels[int(vid)] = int(lab)

        if irrelevant:
            if vertex_labels:
                print(f"[Info] Parsed {len(irrelevant)} irrelevant edges + "
                      f"{len(vertex_labels)} vertex labels from summary (new format with labels)")
            else:
                print(f"[Info] Parsed {len(irrelevant)} irrelevant edges from summary (new format, no labels)")
            return irrelevant, vertex_labels
    except Exception as e:
        print(f"[Warning] Failed to parse summary new format: {e}")

    # ---- 旧格式兼容：通过 reduced edges 反推 ----
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            content = f.read()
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
                reduced.add((int(u), int(v)))
            data_edge_set = set(data_graph.get("edge_set", []))
            irrelevant = data_edge_set - reduced
            print(f"[Info] Inferred {len(irrelevant)} irrelevant edges from summary (old format, by difference)")
            return irrelevant, {}
    except Exception as e:
        print(f"[Warning] Failed to infer irrelevant edges from reduced: {e}")

    return irrelevant, vertex_labels


def _parse_changed_edge_counts_from_records(csv_path: str) -> List[int]:
    """从 perturbation_reliability_records.csv 解析 changed_edge_count 分布"""
    counts = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    cnt = int(row.get("changed_edge_count", 0))
                    counts.append(cnt)
                except (ValueError, TypeError):
                    pass
    except Exception as e:
        print(f"[Warning] Failed to parse changed_edge_counts: {e}")
    return counts


def _make_graph_with_original_ids(
    graph_G: dict,
    data_graph: dict,
    additional_edges_original: set,
    _g_edges_orig_cache: dict = None,
    _g_vertices_orig_cache: dict = None,
) -> dict:
    """
    在 G 基础上添加无关边，构造 G2 图 dict。

    - graph_G 是 internal ID 体系（vertices = range(n), edge_set = internal）。
      这里需要先把 G 的顶点/边转成 original ID。
    - additional_edges_original 是 original ID（来自 summary.txt 解析）。
    - data_graph 是 G0（original ID 体系），用于提供 G2 顶点的 label。

    返回值里 vertices / edges / neighbors 全部使用 original ID（与下游
    FlowSCMaskedAdapter.predict 期望一致）。
    """
    if _g_edges_orig_cache is None:
        _g_edges_orig_cache = {}
        _g_vertices_orig_cache = {}

    cache_key = (id(graph_G), frozenset(additional_edges_original))
    if cache_key not in _g_edges_orig_cache:
        i2o = graph_G.get("internal_to_orig", {})
        g_edges_orig = set()
        g_vertices_orig = set()
        for u, v in graph_G["edge_set"]:
            ou = i2o.get(u, u)
            ov = i2o.get(v, v)
            a, b = (ou, ov) if ou <= ov else (ov, ou)
            g_edges_orig.add((a, b))
            g_vertices_orig.add(ou)
            g_vertices_orig.add(ov)
        _g_edges_orig_cache[cache_key] = g_edges_orig
        _g_vertices_orig_cache[cache_key] = g_vertices_orig

    g_edges_orig = _g_edges_orig_cache[cache_key]
    g_vertices_orig = _g_vertices_orig_cache[cache_key]

    # 新顶点（additional_edges 引入的顶点）
    new_vertices_orig = set()
    for u, v in additional_edges_original:
        new_vertices_orig.add(u)
        new_vertices_orig.add(v)

    # 合并顶点
    all_vertices_orig = g_vertices_orig | new_vertices_orig

    # 只保留在 data_graph 中的顶点
    data_vertices_orig = set(data_graph["orig_to_internal"].keys())
    valid_vertices_orig = sorted(all_vertices_orig & data_vertices_orig)

    # 合并边（用 original ID）
    merged_edges_orig = g_edges_orig | additional_edges_original
    valid_edges_orig = {
        (u, v) if u <= v else (v, u)
        for u, v in merged_edges_orig
        if u in data_graph["orig_to_internal"] and v in data_graph["orig_to_internal"]
    }

    # 构建 neighbors（用 original ID）
    valid_set = set(valid_vertices_orig)
    neighbors_dict = {v: set() for v in valid_vertices_orig}
    for u, v in valid_edges_orig:
        if u in valid_set and v in valid_set:
            neighbors_dict[u].add(v)
            neighbors_dict[v].add(u)
    neighbors_list = [sorted(neighbors_dict[v]) for v in valid_vertices_orig]

    # Labels：从 data_graph 里按 original ID 取
    data_o2i = data_graph["orig_to_internal"]
    data_labels = data_graph["labels"]
    new_labels = [data_labels[data_o2i[v]] for v in valid_vertices_orig]

    return {
        "num_vertices": len(valid_vertices_orig),
        "num_edges": len(valid_edges_orig),
        "vertices": valid_vertices_orig,             # original ID
        "labels": new_labels,
        "degrees": [len(neighbors_dict[v]) for v in valid_vertices_orig],
        "edges": sorted(valid_edges_orig),           # original ID
        "edge_set": valid_edges_orig,
        "neighbors": neighbors_list,                 # original ID
        "orig_to_internal": data_graph["orig_to_internal"],
        "internal_to_orig": data_graph["internal_to_orig"],
        # 新增：传给 FlowSCAdapter._forward_count_bypass 使用，
        # 用于扩展 G 的 filter 输出
        "_added_vertices": new_vertices_orig,
        "_added_edges": additional_edges_original,
    }


def _is_connected(graph: dict) -> bool:
    """检查图的连通性"""
    if graph["num_vertices"] == 0:
        return True
    if graph["num_vertices"] == 1:
        return True

    neighbors = graph["neighbors"]
    n = graph["num_vertices"]

    # 找第一个有邻居的顶点作为 BFS 起点
    # 避免起始顶点是孤立点导致误判不连通
    start = 0
    for i in range(n):
        if len(neighbors[i]) > 0:
            start = i
            break

    visited = [False] * n
    queue = [start]
    visited[start] = True
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        for nb in neighbors[cur]:
            if not visited[nb]:
                visited[nb] = True
                queue.append(nb)

    return all(visited)


def _build_calibration_G2_samples(
    graph_G: dict,
    data_graph: dict,
    irrelevant_edges: set,
    perturb_edge_counts: List[int],
    cfg: TrustRegionConfig,
    dump_dir: Optional[str] = None,
    irr_vertex_labels: Optional[dict] = None,
) -> List[dict]:
    """
    构造校准扰动图 G2 样本。

    策略：
    - cfg.exact_ratio 比例的样本：精确采样解释过程中实际出现的 changed_edge_count，
      所有出现过的边数**等比例分配**（每种边数构造相同数量的样本）
    - (1 - cfg.exact_ratio) 比例的样本：在 [1, max_edge_count] 范围内随机选择边数
      （排除已精确采样的）

    参数：
        graph_G: 经过初始过滤后的图（相关边 = G）
        data_graph: 原始数据图（包含所有顶点，用于构造新顶点）
        irrelevant_edges: 无关边集合（original id 格式）
        perturb_edge_counts: 解释过程中出现的 changed_edge_count 列表
        cfg: 配置

    返回：
        样本列表，每个样本包含 {"graph": ..., "added_edges": set, "num_added": int}
    """
    if not irrelevant_edges:
        print("[Warning] No irrelevant edges available for calibration")
        return []

    # 一次性预筛选：只保留与 G 顶点相连的无关边（至少一个端点在 G 中）
    i2o = graph_G["internal_to_orig"]
    G_vertices_original = set(i2o.values())
    irrelevant_list = [
        e for e in irrelevant_edges
        if e[0] in G_vertices_original or e[1] in G_vertices_original
    ]
    print(f"[Info] Filtered {len(irrelevant_edges)} irrelevant edges "
          f"to {len(irrelevant_list)} edges connected to G vertices")
    random.shuffle(irrelevant_list)

    # 确定精确采样的边数集合
    edge_count_counter = Counter(perturb_edge_counts)
    exact_edge_counts = sorted(edge_count_counter.keys())
    max_perturbed_edges = max(perturb_edge_counts) if perturb_edge_counts else 1
    max_allowed = int(max_perturbed_edges * cfg.max_edge_ratio)

    # 去掉已精确采样的边数，剩余作为随机采样候选
    all_possible = set(range(1, max_allowed + 1))
    exact_set = set(exact_edge_counts)
    random_possible = sorted(all_possible - exact_set)

    # 计算每种边数要构造多少个
    n_exact = int(cfg.num_calibration_samples * cfg.exact_ratio)
    n_random = cfg.num_calibration_samples - n_exact

    samples = []

    # 一次性计算 G 的连通分量（用于高效连通性检查）
    g_components, g_vertices_original, internal_to_component = _get_g_components_and_vertices(graph_G)
    num_components = len(set(g_components.values()))
    print(f"[Info] G has {num_components} connected component(s), {len(g_vertices_original)} vertices")

    # ---- 精确采样部分：按出现频率分配 ----
    if exact_edge_counts and n_exact > 0:
        n_per_count = max(cfg.min_per_edge_count, n_exact // len(exact_edge_counts))
        for ec in exact_edge_counts:
            n_this = min(n_per_count, n_exact - len(samples))
            for _ in range(n_this):
                added = _try_add_edges(
                    graph_G, data_graph, irrelevant_list, ec,
                    g_components, g_vertices_original,
                )
                if added is not None:
                    samples.append(added)
                else:
                    break
            if len(samples) >= n_exact:
                break

        # 如果 n_exact 还有剩余（因为某些边数无法构造），随机补充
        while len(samples) < n_exact:
            ec = random.choice(exact_edge_counts)
            added = _try_add_edges(
                graph_G, data_graph, irrelevant_list, ec,
                g_components, g_vertices_original,
            )
            if added is not None:
                samples.append(added)
            else:
                break

    # ---- 随机采样部分 ----
    random.shuffle(random_possible)
    for ec in random_possible:
        if len(samples) >= cfg.num_calibration_samples:
            break
        n_this = max(cfg.min_per_edge_count, n_random // max(len(random_possible), 1))
        for _ in range(n_this):
            if len(samples) >= cfg.num_calibration_samples:
                break
            added = _try_add_edges(graph_G, data_graph, irrelevant_list, ec, g_components, g_vertices_original)
            if added is not None:
                samples.append(added)
            else:
                break

    # 如果还不够，随机从所有无关边中补充
    while len(samples) < cfg.num_calibration_samples:
        ec = random.randint(1, max_allowed)
        added = _try_add_edges(graph_G, data_graph, irrelevant_list, ec, g_components, g_vertices_original)
        if added is not None:
            samples.append(added)

    print(f"[Info] Built {len(samples)} calibration G2 samples")
    if samples:
        added_counts = [s["num_added"] for s in samples]
        print(f"[Info] Added edge count: min={min(added_counts)}, max={max(added_counts)}, mean={np.mean(added_counts):.1f}")

    # 落盘 G2 samples：每个 sample 按 G 的连通分量拆成多个 .graph 文件
    #   g2_sample_<block_idx>_<sample_idx>.graph
    # 生成规则（增量模拟）：
    #   起点 = G 在该 block 的原始 v 行 + e 行（original id + 真实 label + 真实 degree）
    #   遍历 sample["added_edges"]（排序后保证确定），按以下规则处理每条 (u, v)：
    #     - u, v 都不在 G（无 component 归属） → 跳过
    #     - 否则归属 bucket = u 所在 component（若 u 在 G 中），否则 v 所在 component
    #     - 在该 bucket 上：
    #         u 不在 state_vids → 新增 v 行 v <id> <label> 1
    #         v 不在 state_vids → 新增 v 行 v <id> <label> 1
    #         u, v 都在 → 两个 v 行的 degree 各 +1
    #         新增 e 行 e u v
    if dump_dir and samples:
        try:
            os.makedirs(dump_dir, exist_ok=True)

            i2o = graph_G["internal_to_orig"]
            data_o2i = data_graph["orig_to_internal"]
            data_labels = data_graph["labels"]

            # G 的 original-id 边 / 顶点，按 component 分组
            comp_edges_orig = {}
            comp_verts_orig = {}
            for u, v in graph_G["edge_set"]:
                ou = i2o.get(u, u)
                ov = i2o.get(v, v)
                a, b = (ou, ov) if ou <= ov else (ov, ou)
                c = internal_to_component[u] if u < len(internal_to_component) else 0
                comp_edges_orig.setdefault(c, set()).add((a, b))
                comp_verts_orig.setdefault(c, set()).add(a)
                comp_verts_orig.setdefault(c, set()).add(b)
            if not comp_edges_orig:
                # G 没边，给一个空 block
                comp_edges_orig[0] = set()
                comp_verts_orig[0] = set(i2o.get(i, i) for i in range(graph_G["num_vertices"]))
            block_ids = sorted(comp_edges_orig.keys())
            num_blocks = len(block_ids)
            print(f"[Dump] G blocks: {num_blocks}")

            # 顶点 original id -> block id（G 内部的顶点）
            v_to_block = {}
            for c, vs in comp_verts_orig.items():
                for vid in vs:
                    v_to_block[vid] = c

            def _label_of(vid):
                # 优先用 summary.txt 解析出的 label（离线场景也能工作）
                if irr_vertex_labels and vid in irr_vertex_labels:
                    return irr_vertex_labels[vid]
                if vid in data_o2i:
                    return int(data_labels[data_o2i[vid]])
                return 0

            for sample_idx, s in enumerate(samples):
                # 排序保证确定
                added_edges = sorted(
                    {(int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))
                     for u, v in s.get("added_edges", [])}
                )

                # 每个 block 单独的增量状态（互不影响）
                block_state = {}
                for c in block_ids:
                    base_vids = sorted(comp_verts_orig[c])
                    deg = {vid: 0 for vid in base_vids}
                    for a, b in comp_edges_orig[c]:
                        if a in deg:
                            deg[a] += 1
                        if b in deg:
                            deg[b] += 1
                    block_state[c] = {
                        "vids": list(base_vids),
                        "deg": deg,
                        "edges": sorted(comp_edges_orig[c]),
                        "added_count": 0,
                    }

                # 新顶点归属（added_edges 引入的）一旦确定就锁住
                added_vertex_block = {}

                def _bucket(u, v):
                    # 优先用 u 在 G 中的归属；其次 v；新顶点的归属以首次出现为准
                    if u in v_to_block:
                        return v_to_block[u]
                    if v in v_to_block:
                        return v_to_block[v]
                    if u in added_vertex_block:
                        return added_vertex_block[u]
                    if v in added_vertex_block:
                        return added_vertex_block[v]
                    # 都不在：跳过
                    return None

                for u, v in added_edges:
                    bucket = _bucket(u, v)
                    if bucket is None:
                        continue
                    state = block_state[bucket]

                    # 记录新顶点归属
                    if u not in v_to_block and u not in added_vertex_block:
                        added_vertex_block[u] = bucket
                    if v not in v_to_block and v not in added_vertex_block:
                        added_vertex_block[v] = bucket

                    u_new = u not in state["vids"]
                    v_new = v not in state["vids"]

                    # 规则：u, v 都在 → 两个 v 行 degree 各 +1（顺序处理：先 +1 再加边）
                    # 规则：u 不在 → 新增 v 行 v u <label_u> 1
                    # 规则：v 不在 → 新增 v 行 v v <label_v> 1
                    if u_new:
                        state["vids"].append(u)
                        state["deg"][u] = 1
                    if v_new:
                        state["vids"].append(v)
                        state["deg"][v] = 1

                    if not u_new and not v_new:
                        state["deg"][u] = state["deg"].get(u, 0) + 1
                        state["deg"][v] = state["deg"].get(v, 0) + 1

                    state["edges"].append((u, v))
                    state["added_count"] += 1

                # 写文件
                for c in block_ids:
                    state = block_state[c]
                    fname = f"g2_sample_{c}_{sample_idx:04d}.graph"
                    fpath = os.path.join(dump_dir, fname)
                    with open(fpath, "w", encoding="utf-8") as f:
                        f.write(f"t {len(state['vids'])} {len(state['edges'])}\n")
                        for vid in state["vids"]:
                            f.write(f"v {int(vid)} {_label_of(int(vid))} {int(state['deg'].get(vid, 0))}\n")
                        for u, v in state["edges"]:
                            f.write(f"e {int(u)} {int(v)}\n")

                # 校验：每个 G2 sample 至少有一条 added edge 加进去（否则就还是 G）
                total_added = sum(state["added_count"] for state in block_state.values())
                if total_added == 0:
                    print(f"[Warning] Sample {sample_idx} had no added edges actually added to any block")

            print(f"[Info] Dumped {len(samples)} G2 samples x {num_blocks} block(s) to {dump_dir}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[Warning] Failed to dump G2 samples: {e}")

    return samples


def _get_g_components_and_vertices(graph_G: dict) -> Tuple[dict, set]:
    """
    计算 G 的连通分量和顶点集合。
    返回：(orig_to_component, g_vertices_original)
    - orig_to_component: original vertex id -> component id（用于 union-find）
    - g_vertices_original: G 的所有 original vertex id
    """
    n = graph_G["num_vertices"]
    neighbors = graph_G["neighbors"]
    i2o = graph_G["internal_to_orig"]

    visited = [False] * n
    component_id = [-1] * n
    comp_id_counter = 0
    g_vertices_original = set()

    for start in range(n):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            component_id[cur] = comp_id_counter
            g_vertices_original.add(i2o.get(cur, cur))
            for nb in neighbors[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        comp_id_counter += 1

    # orig_to_component: original vertex id -> component id
    orig_to_component = {
        i2o.get(i, i): component_id[i]
        for i in range(n)
    }
    # internal_to_component: internal vertex id -> component id（用于 dump 时按 block 分组 G 的 edges）
    internal_to_component = component_id
    return orig_to_component, g_vertices_original, internal_to_component


def _try_add_edges(
    graph_G: dict,
    data_graph: dict,
    irrelevant_list: list,
    target_num: int,
    g_components: dict = None,
    g_vertices_original: set = None,
) -> Optional[dict]:
    """
    尝试向 G 添加恰好 target_num 条无关边，生成连通的 G2。
    返回样本 dict 或 None（无法构造时）。

    严格要求：
    1. 每条添加的无关边至少有一个端点在 G 的顶点集合中
    2. G2 整体连通（union-find 检查：连接 G 的所有分量）

    高效实现：只计算一次连通分量，union-find 增量更新。
    """
    # G 的连通分量和顶点集
    if g_components is None or g_vertices_original is None:
        g_components, g_vertices_original, _ = _get_g_components_and_vertices(graph_G)

    # 找出所有与 G 顶点相连的无关边候选
    candidates = [
        e for e in irrelevant_list
        if (e[0] in g_vertices_original or e[1] in g_vertices_original)
    ]

    if len(candidates) < target_num:
        return None

    random.shuffle(candidates)

    # ---- union-find：每个 G 分量是一个元素 ----
    num_components = len(set(g_components.values()))
    parent = list(range(num_components))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x, y):
        px, py = _find(x), _find(y)
        if px != py:
            parent[px] = py

    def _all_connected():
        roots = set(_find(i) for i in range(num_components))
        return len(roots) == 1

    def _can_add_edge(edge):
        """检查添加此边是否能帮助连通 G 的分量"""
        u, v = edge
        cu = g_components.get(u)
        cv = g_components.get(v)
        # 只有当两端都在 G 中且在不同分量时才帮助连通
        if cu is not None and cv is not None and _find(cu) != _find(cv):
            return True
        return False

    added_edges = set()

    # 第一轮：优先选择能连接不同 G 分量的边（只在 G 有多个分量时才有意义）
    if not _all_connected():
        for edge in candidates:
            if len(added_edges) >= target_num:
                break
            if _can_add_edge(edge):
                added_edges.add(edge)
                u, v = edge
                _union(g_components[u], g_components[v])

    # 补充到 target_num：随便选其他候选（两端至少一端在 G 中）
    for edge in candidates:
        if len(added_edges) >= target_num:
            break
        if edge not in added_edges:
            added_edges.add(edge)

    if len(added_edges) == 0:
        return None

    g2_graph = _make_graph_with_original_ids(graph_G, data_graph, added_edges)
    return {
        "graph": g2_graph,
        "added_edges": added_edges,
        "num_added": len(added_edges),
    }


def _qerror(pred: float, true: float) -> float:
    """计算 qerror，true > 0"""
    if true <= 0:
        return float("inf")
    if pred <= 0:
        return float("inf")
    return max(pred, true) / min(pred, true)


def _find_distance_threshold(
    trusted_dists: List[float],
    untrusted_dists: List[float],
) -> Tuple[float, float, float]:
    """
    从可信和不可信 G2 的 embedding 距离分布中找分界值 D。

    策略：合并所有距离，在每个候选阈值处评估 F1-like score，
    找使得 "trusted 在阈值内 + untrusted 在阈值外" 最优的分界值。
    """
    all_dists = sorted(set(trusted_dists + untrusted_dists))
    if not all_dists:
        return 0.0, 0.0, 0.0

    # 加入中间值作为候选阈值
    candidates = []
    for i in range(len(all_dists) - 1):
        candidates.append((all_dists[i] + all_dists[i + 1]) / 2)
    candidates = sorted(set(candidates))

    if not candidates:
        return float("inf"), 0.0, 0.0

    best_threshold = candidates[0]
    best_score = 0.0

    for D in candidates:
        tp = sum(1 for d in trusted_dists if d <= D)
        fn = len(trusted_dists) - tp
        fp = sum(1 for d in untrusted_dists if d <= D)
        tn = len(untrusted_dists) - fp

        # F1-like score
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        score = 2 * precision * recall / (precision + recall + 1e-10)

        if score > best_score:
            best_score = score
            best_threshold = D

    return best_threshold, best_score, len(trusted_dists)


def _safe_float(v) -> str:
    """把数值安全地变成可写 CSV 的字符串（NaN/inf 写成空字符串）"""
    if v is None:
        return ""
    try:
        import math
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                return ""
        return str(v)
    except Exception:
        return ""


def _save_calibration_csv(records: List[dict], true_count: float, output_path: str):
    """
    保存每个校准扰动图 G2 的详细记录到 CSV：
    - sample_idx
    - prediction
    - true_count
    - qerror
    - embedding (concatenated 字符串)
    - embedding_distance
    - num_added_edges
    """
    fieldnames = [
        "sample_idx",
        "prediction",
        "true_count",
        "qerror",
        "embedding",
        "embedding_distance",
        "num_added_edges",
        "embedding_dim",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, r in enumerate(records):
            emb = r.get("embedding")
            emb_str = ""
            emb_dim = 0
            if emb is not None:
                try:
                    emb_arr = np.asarray(emb, dtype=np.float32).flatten()
                    emb_dim = len(emb_arr)
                    # 限制输出长度，避免文件过大；保留前 32 维 + 后 32 维 + 总维度
                    if len(emb_arr) > 64:
                        parts = list(emb_arr[:32]) + list(emb_arr[-32:])
                        emb_str = ",".join(f"{x:.6f}" for x in parts)
                        emb_str = f"dim={len(emb_arr)}|{emb_str[:200]}..."
                    else:
                        emb_str = ",".join(f"{x:.6f}" for x in emb_arr)
                except Exception:
                    emb_str = ""

            writer.writerow({
                "sample_idx": idx,
                "prediction": _safe_float(r.get("prediction")),
                "true_count": _safe_float(true_count),
                "qerror": _safe_float(r.get("qerror")),
                "embedding": emb_str,  # 完整 embedding 字符串
                "embedding_distance": _safe_float(r.get("embedding_distance")),
                "num_added_edges": r.get("num_added", 0),
                "embedding_dim": emb_dim,
            })

    # 同时保存完整 embedding（npy 文件，便于后续分析）
    npy_path = output_path.replace(".csv", "_embeddings.npy")
    valid_embeddings = []
    valid_indices = []
    for idx, r in enumerate(records):
        emb = r.get("embedding")
        if emb is not None:
            try:
                emb_arr = np.asarray(emb, dtype=np.float32).flatten()
                valid_embeddings.append(emb_arr)
                valid_indices.append(idx)
            except Exception:
                pass

    if valid_embeddings:
        try:
            # 每个 embedding 维度可能不同，存储为 object array
            np.save(npy_path, np.array(valid_embeddings, dtype=object), allow_pickle=True)
            print(f"[Saved] {npy_path} ({len(valid_embeddings)} embeddings)")
        except Exception as e:
            print(f"[Warning] Failed to save embeddings npy: {e}")


def _print_calibration_diagnostics(
    records: List[dict],
    true_count: float,
    qerror_thresh: float,
    dist_thresh: float,
):
    """打印校准诊断信息，定位为什么 trust_rate=0 / qerror=NaN。"""
    n = len(records)
    if n == 0:
        print("[Diag] No calibration records")
        return

    preds = [r.get("prediction") for r in records]
    qerrs = [r.get("qerror") for r in records]
    dists = [r.get("embedding_distance") for r in records]

    # 统计
    valid_preds = [p for p in preds if p is not None]
    valid_qerrs = [q for q in qerrs if q is not None and not (isinstance(q, float) and (math.isnan(q) or math.isinf(q)))]
    valid_dists = [d for d in dists if d is not None]

    inf_qerrs = sum(1 for q in qerrs if q is not None and isinstance(q, float) and math.isinf(q))
    nan_qerrs = sum(1 for q in qerrs if q is not None and isinstance(q, float) and math.isnan(q))

    zero_preds = sum(1 for p in preds if p is not None and p == 0.0)

    print("\n" + "=" * 70)
    print("[Diagnostics]")
    print(f"  Total samples         : {n}")
    print(f"  Valid predictions     : {len(valid_preds)} / {n}")
    print(f"  Zero predictions (=0) : {zero_preds}  ← if > 0, model failed")
    print(f"  Valid qerrors         : {len(valid_qerrs)} / {n}")
    print(f"  Inf qerrors (= inf)   : {inf_qerrs}  ← if > 0, model returned 0 / wrong")
    print(f"  NaN qerrors           : {nan_qerrs}")
    print(f"  Valid embedding dists : {len(valid_dists)} / {n}  ← if = 0, no embedding!")

    if valid_preds:
        preds_arr = np.asarray(valid_preds, dtype=np.float64)
        print(f"  Prediction stats: min={preds_arr.min():.4f}, "
              f"max={preds_arr.max():.4f}, mean={preds_arr.mean():.4f}")
    print(f"  True count            : {true_count:.4f}")

    if valid_qerrs:
        qerrs_arr = np.asarray(valid_qerrs, dtype=np.float64)
        print(f"  Qerror stats (valid)  : min={qerrs_arr.min():.4f}, "
              f"max={qerrs_arr.max():.4f}, mean={qerrs_arr.mean():.4f}")
    print(f"  Qerror threshold      : {qerror_thresh:.4f}  ← NaN=inf problem")
    print(f"  Distance threshold    : {dist_thresh:.6f}")
    print("=" * 70 + "\n")

    # ---- 打印每个 G2 的详细信息 ----
    print("\n" + "=" * 90)
    print(f"{'Idx':>4} | {'Prediction':>12} | {'Qerror':>10} | {'Embedding Distance':>20} | {'Num Added Edges':>15}")
    print("-" * 90)
    for idx, r in enumerate(records):
        pred = r.get("prediction")
        qerr = r.get("qerror")
        dist = r.get("embedding_distance")
        num_added = r.get("num_added", 0)
        
        # embedding 信息
        emb = r.get("embedding")
        emb_info = ""
        if emb is not None:
            try:
                emb_arr = np.asarray(emb, dtype=np.float32).flatten()
                emb_info = f"emb_shape={emb_arr.shape}"
            except Exception:
                emb_info = "emb_parse_error"
        else:
            emb_info = "emb=None"
        
        # 格式化输出
        pred_str = f"{pred:.4f}" if pred is not None else "N/A"
        qerr_str = f"{qerr:.4f}" if qerr is not None and not (isinstance(qerr, float) and (math.isnan(qerr) or math.isinf(qerr))) else str(qerr) if qerr is not None else "N/A"
        dist_str = f"{dist:.6f}" if dist is not None else "N/A"
        
        print(f"{idx:>4} | {pred_str:>12} | {qerr_str:>10} | {dist_str:>20} | {num_added:>15}")
    print("=" * 90)
    
    # ---- 打印 embedding 详细统计 ----
    if valid_dists:
        print("\n[Embedding Distance Statistics]")
        dists_arr = np.asarray(valid_dists, dtype=np.float64)
        print(f"  Min    : {dists_arr.min():.6f}")
        print(f"  Max    : {dists_arr.max():.6f}")
        print(f"  Mean   : {dists_arr.mean():.6f}")
        print(f"  Median : {np.median(dists_arr):.6f}")
        print(f"  Std    : {dists_arr.std():.6f}")


# ========================================================
# Calibrator
# ========================================================


class TrustRegionCalibrator:
    """可信域校准器"""

    def __init__(
        self,
        model,
        graph_G: dict,
        data_graph: dict,
        query_graph: dict,
        true_count: float,
        cfg: TrustRegionConfig,
        test_qerror_p95: float = None,
        emb_G: np.ndarray = None,  # G 的 embedding（从解释记录中获取）
        irr_vertex_labels: dict = None,  # 无关边涉及的顶点标签 dict[vid -> label]
    ):
        self.model = model
        self.graph_G = graph_G
        self.data_graph = data_graph
        self.query_graph = query_graph
        self.true_count = true_count
        self.cfg = cfg
        self.test_qerror_p95 = test_qerror_p95  # 测试集 qerror 95% 分位数

        self._irr_vertex_labels = irr_vertex_labels or {}
        if self._irr_vertex_labels:
            print(f"[Info] TrustRegionCalibrator: stored {len(self._irr_vertex_labels)} irrelevant vertex labels for dump")

        # G 的 embedding：优先使用外部传入的（来自解释记录），
        # 否则调用 _compute_reference() 自己算。
        if emb_G is not None:
            self._emb_G = emb_G
            print(f"[Info] TrustRegionCalibrator: using pre-computed G embedding, shape={self._emb_G.shape}")
        else:
            print("[Info] TrustRegionCalibrator: no G embedding provided, computing via model.get_embedding ...")
            self._emb_G = self._compute_reference()
            if self._emb_G is None:
                print("[Warning] G embedding fallback failed. Distance-based threshold will be unavailable.")

        # 预热 G 的 filter 输出缓存：调用一次 model.predict(G, query, bypass_filter=False)
        # 这样 FlowSCAdapter._cached_g_filter_output 会被填充，
        # 后续 G2 扩展路径（_forward_count_bypass_g2_extension）才能复用。
        try:
            _ = self.model.predict(self.graph_G, self.query_graph)
            if hasattr(self.model, "_cached_g_filter_output") and self.model._cached_g_filter_output is not None:
                print("[Info] TrustRegionCalibrator: G filter output cache warmed (for G2 extension path).")
            else:
                print("[Warning] TrustRegionCalibrator: G filter output cache not populated by warm-up.")
        except Exception as _e_warm:
            print(f"[Warning] TrustRegionCalibrator: failed to warm G filter cache: {_e_warm}")

    def _compute_reference(self):
        """计算 G 的 reference embedding（如果没有预先传入的话）"""
        # 注意：使用 bypass_filter=False，走正常 C++ filter。
        # G 和 G0 都用正常 filter，这样 embedding 距离才有意义。
        
        try:
            emb = self.model.get_embedding(
                self.graph_G, self.query_graph, bypass_filter=False
            )
            if emb is not None:
                emb = np.asarray(emb, dtype=np.float32)
                print(f"[Info] G reference embedding computed: shape={emb.shape}")
                return emb
            else:
                print(f"[Warning] G reference embedding is None!")
                return None
        except Exception as e:
            print(f"[Warning] Failed to get G embedding: {e}")
            return None

    def build_calibration(
        self,
        irrelevant_edges: set,
        perturb_edge_counts: List[int],
        dump_dir: Optional[str] = None,
    ) -> Tuple[float, float, float, List[dict]]:
        """
        构造校准扰动图 G2，找阈值。

        返回：
            (qerror_threshold, distance_threshold, trust_rate, calibration_records)
        """
        print(f"[Info] Building calibration with {self.cfg.num_calibration_samples} samples...")
        samples = _build_calibration_G2_samples(
            self.graph_G, self.data_graph, irrelevant_edges, perturb_edge_counts, self.cfg,
            dump_dir=dump_dir,
            irr_vertex_labels=self._irr_vertex_labels,
        )

        if not samples:
            print("[Error] No calibration samples built")
            return float("inf"), float("inf"), 0.0, []

        qerror_threshold = float("inf")
        records = []

        n_zero_pred = 0
        n_none_emb = 0
        for item in samples:
            try:
                pred = self.model.predict(
                    graph=item["graph"],
                    query_graph=self.query_graph,
                    bypass_filter=True,   # G2 加无关边 → 跳过 C++ filter 直接编码预测
                )
            except Exception as e:
                pred = 0.0
                if n_zero_pred < 3:
                    print(f"[Warning] predict() exception: {e}")

            pred_f = float(pred)
            if pred_f == 0.0:
                n_zero_pred += 1
                if n_zero_pred <= 5:
                    print(f"[Warning] predict() returned 0 for sample with {item['num_added']} added edges")
            qerr = _qerror(pred_f, self.true_count)

            # embedding（bypass_filter=True）
            print(f"[DEBUG] Calling get_embedding for sample {len(records)}, graph edges={item['graph'].get('num_edges', 'N/A')}")
            try:
                emb = self.model.get_embedding(
                    item["graph"], self.query_graph, bypass_filter=True
                )
                print(f"[DEBUG] get_embedding returned: {type(emb)}, {'None' if emb is None else 'valid'}")
                emb = np.asarray(emb, dtype=np.float32) if emb is not None else None
            except Exception as e:
                emb = None
                print(f"[Warning] get_embedding() exception: {e}")
                import traceback
                traceback.print_exc()

            if emb is None:
                n_none_emb += 1
            dist = None
            if emb is not None and self._emb_G is not None:
                try:
                    emb_arr = np.asarray(emb, dtype=np.float32).flatten()
                    ref = np.asarray(self._emb_G, dtype=np.float32).flatten()
                    if emb_arr.shape == ref.shape:
                        dist = float(np.linalg.norm(emb_arr - ref))
                    else:
                        if not hasattr(self, "_warned_shape"):
                            print(f"[Warning] Embedding shape mismatch: G2={emb_arr.shape}, G={ref.shape}")
                            self._warned_shape = True
                        dist = None
                except Exception as e:
                    if not hasattr(self, "_warned_dist"):
                        print(f"[Warning] Distance computation failed: {e}")
                        self._warned_dist = True
                    dist = None

            records.append({
                "qerror": qerr,
                "prediction": pred_f,
                "embedding": emb,           # 完整向量（用于 CSV / 后续分析）
                "embedding_distance": dist,
                "num_added": item["num_added"],
                "added_edges": list(item["added_edges"]),  # 也保存添加的边，便于追溯
            })

            # 每 50 条打印进度
            if (len(records)) % 50 == 0:
                print(f"[Progress] {len(records)}/{len(samples)} predictions done")

        # 聚合诊断
        print(f"[Info] During loop: zero predictions = {n_zero_pred}/{len(records)}, "
              f"none embeddings = {n_none_emb}/{len(records)}")
        
        # ---- G/G2 embedding 诊断 ----
        print("\n[Embedding Diagnosis]")
        print(f"  G embedding shape: {self._emb_G.shape if self._emb_G is not None else 'None'}")
        if self._emb_G is not None:
            g_emb = np.asarray(self._emb_G, dtype=np.float32).flatten()
            print(f"  G embedding stats: min={g_emb.min():.6f}, max={g_emb.max():.6f}, mean={g_emb.mean():.6f}")
        
        valid_dist = [r["embedding_distance"] for r in records if r["embedding_distance"] is not None]
        if valid_dist:
            print(f"  G2 embedding distances: min={min(valid_dist):.6f}, max={max(valid_dist):.6f}, mean={np.mean(valid_dist):.6f}")
            print(f"  Unique distance values: {len(set(valid_dist))} / {len(valid_dist)}")
            if len(set(valid_dist)) < 10:
                print(f"  Distance value distribution: {sorted(set(valid_dist))}")
        else:
            print("  [Warning] No valid embedding distances!")

        # qerror 阈值：使用测试集 qerror 95% 分位数作为分界线
        # 如果没有测试集分位数，则回退到用 G2 自己的 qerror 分位数
        if self.test_qerror_p95 is not None and not math.isinf(self.test_qerror_p95) and not math.isnan(self.test_qerror_p95):
            qerror_threshold = self.test_qerror_p95
            print(f"[Info] Using test set qerror 95th percentile as threshold: {qerror_threshold:.4f}")
        else:
            all_qerrors = [r["qerror"] for r in records if r["qerror"] is not None and not (isinstance(r["qerror"], float) and (math.isnan(r["qerror"]) or math.isinf(r["qerror"])))]
            if not all_qerrors:
                # 兜底：使用全部的有限 qerror，若全部是 inf 则保持 inf
                all_qerrors = [r["qerror"] for r in records if r["qerror"] is not None]
            if all_qerrors:
                qerror_threshold = float(np.quantile(all_qerrors, self.cfg.quantile))
            else:
                qerror_threshold = float("inf")
            print(f"[Info] Using G2 qerror quantile as threshold: {qerror_threshold:.4f}")

        # 标记可信/不可信（只取 qerror != inf 且 qerror <= threshold 的样本为可信）
        trusted_dists = []
        untrusted_dists = []
        for r in records:
            q = r.get("qerror")
            if q is None or (isinstance(q, float) and (math.isnan(q) or math.isinf(q))):
                # 无限 qerror 视为不可信
                if r["embedding_distance"] is not None:
                    untrusted_dists.append(r["embedding_distance"])
                continue
            if q <= qerror_threshold:
                if r["embedding_distance"] is not None:
                    trusted_dists.append(r["embedding_distance"])
            else:
                if r["embedding_distance"] is not None:
                    untrusted_dists.append(r["embedding_distance"])

        # 找距离分界值 D
        dist_threshold, opt_score, n_trusted = _find_distance_threshold(
            trusted_dists, untrusted_dists
        )

        # 可信率
        n_total = len(records)
        trust_rate = len(trusted_dists) / max(n_total, 1)

        print(f"[Info] qerror threshold: {qerror_threshold:.4f}")
        print(f"[Info] distance threshold D: {dist_threshold:.4f}")
        print(f"[Info] trusted G2 count: {len(trusted_dists)}, untrusted: {len(untrusted_dists)}")
        print(f"[Info] trust rate: {trust_rate:.2%}")

        return qerror_threshold, dist_threshold, trust_rate, records


# ========================================================
# 画图
# ========================================================


def _ensure_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("[Warning] matplotlib not available, skipping plots")
        return None


def plot_qerror_vs_distance(records: List[dict], qerror_threshold: float, dist_threshold: float, output_path: str):
    """画 qerror vs embedding_distance 散点图"""
    plt = _ensure_matplotlib()
    if plt is None:
        return

    trusted = [(r["qerror"], r["embedding_distance"]) for r in records
               if r["qerror"] <= qerror_threshold and r["embedding_distance"] is not None]
    untrusted = [(r["qerror"], r["embedding_distance"]) for r in records
                 if r["qerror"] > qerror_threshold and r["embedding_distance"] is not None]

    fig, ax = plt.subplots(figsize=(10, 7))

    if trusted:
        tx, ty = zip(*trusted)
        ax.scatter(tx, ty, c="green", alpha=0.6, label=f"Within Q-error Threshold (n={len(trusted)})", s=30)
    if untrusted:
        ux, uy = zip(*untrusted)
        ax.scatter(ux, uy, c="red", alpha=0.6, label=f"Above Q-error Threshold (n={len(untrusted)})", s=30)

    ax.axvline(x=qerror_threshold, color="blue", linestyle="--", linewidth=1.5,
            label=f"Q-error Threshold = {qerror_threshold:.2f}")
    ax.axhline(y=dist_threshold, color="orange", linestyle="--", linewidth=1.5,
            label=f"Embedding Distance Threshold = {dist_threshold:.4f}")

    ax.set_xlabel("Q-error", fontsize=12)
    ax.set_ylabel("Embedding Distance", fontsize=12)
    ax.legend(fontsize=10)
    # ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[Saved] {output_path}")


def plot_trust_reliability_pie(
    trusted_count: int,
    untrusted_count: int,
    in_trusted: int,
    out_trusted: int,
    output_path: str,
):
    """画两个饼图：
    1. 校准 G2 的可信/不可信分布
    2. 解释 G1 落入/未落入可信域的分布
    """
    plt = _ensure_matplotlib()
    if plt is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 左图：校准 G2
    g2_labels = [f"Within Q-error Threshold\n{trusted_count}", f"Above Q-error Threshold\n{untrusted_count}"]
    g2_sizes = [trusted_count, untrusted_count]
    g2_colors = ["#4CAF50", "#F44336"]
    g2_explode = (0.05, 0)
    if sum(g2_sizes) > 0:
        ax1.pie(g2_sizes, labels=g2_labels, colors=g2_colors, explode=g2_explode,
                autopct="%1.1f%%", startangle=90, textprops={"fontsize": 12})
    ax1.set_title("Calibration", fontsize=13)

    # 右图：解释 G1 落入可信域
    g1_labels = [f"Within Distance Threshold\n{in_trusted}", f"Above Distance Threshold\n{out_trusted}"]
    g1_sizes = [in_trusted, out_trusted]
    g1_colors = ["#2196F3", "#FFC107"]
    g1_explode = (0.05, 0)
    if sum(g1_sizes) > 0:
        ax2.pie(g1_sizes, labels=g1_labels, colors=g1_colors, explode=g1_explode,
                autopct="%1.1f%%", startangle=90, textprops={"fontsize": 12})
    ax2.set_title("Explanation", fontsize=13)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[Saved] {output_path}")


# ========================================================
# 验证解释记录
# ========================================================


def validate_explanation_records(
    records_csv_path: str,
    dist_threshold: float,
) -> Tuple[int, int, List[dict]]:
    """
    验证解释过程扰动图 G1 是否落入可信域。

    直接使用 CSV 中的 embedding_distance 字段。
    """
    rows = []
    try:
        with open(records_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception as e:
        print(f"[Error] Failed to read records CSV: {e}")
        return 0, 0, []

    in_region = 0
    out_region = 0
    results = []

    for r in rows:
        emb_dist_str = r.get("embedding_distance", "")
        try:
            emb_dist = float(emb_dist_str) if emb_dist_str.strip() else None
        except (ValueError, TypeError):
            emb_dist = None

        if emb_dist is not None and emb_dist <= dist_threshold:
            in_region += 1
            flag = True
        else:
            out_region += 1
            flag = False

        results.append({
            "stage": r.get("stage", ""),
            "case_id": r.get("case_id", ""),
            "embedding_distance": emb_dist,
            "in_trust_region": flag,
        })

    return in_region, out_region, results


# ========================================================
# 主函数
# ========================================================


def run(args):
    """执行完整流程"""
    random.seed(args.seed)
    np.random.seed(args.seed)

    cfg = TrustRegionConfig(
        quantile=args.quantile,
        seed=args.seed,
        num_calibration_samples=args.num_calibration_samples,
        exact_ratio=args.exact_ratio,
        max_edge_ratio=args.max_edge_ratio,
        min_per_edge_count=args.min_per_edge_count,
    )

    paths = TrustRegionPaths(
        project_root=args.project_root,
        model_name=args.model_name,
        count_model_name=args.count_model_name,
        dataset_name=args.dataset_name,
        query_name=args.query_name,
    )

    print("=" * 80)
    print("[TrustRegionCalibrator] Starting trust region calibration")
    paths.print_summary()
    print(f"[Config] quantile={cfg.quantile}, num_samples={cfg.num_calibration_samples}")
    print(f"[Config] exact_ratio={cfg.exact_ratio}, max_edge_ratio={cfg.max_edge_ratio}")
    print("=" * 80)

    os.makedirs(paths.evaluation_dir, exist_ok=True)

    # ---- 1. 加载模型 ----
    print("\n[Step 1] Loading model...")

    # 与 fidelity.py 保持一致的路径设置
    sys.path.insert(0, paths.project_root)
    sys.path.insert(0, os.path.join(paths.project_root, "explainer"))
    sys.path.insert(0, os.path.join(paths.project_root, "scripts"))

    from explainer.masked_model_adapter import build_masked_counting_model_adapter

    model = build_masked_counting_model_adapter(
        model_name=args.count_model_name,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
    )
    print(f"[OK] Model loaded: {args.count_model_name}")

    # ---- 2. 加载图数据 ----
    print("\n[Step 2] Loading graphs...")
    data_graph = _load_graph_dict(paths.data_graph_path)
    query_graph = _load_graph_dict(paths.query_graph_path)
    print(f"[OK] Data graph: {data_graph['num_vertices']} vertices, {data_graph['num_edges']} edges")
    print(f"[OK] Query graph: {query_graph['num_vertices']} vertices, {query_graph['num_edges']} edges")

    # ---- 3. 加载 reduced graph（G） ----
    print("\n[Step 3] Loading reduced graph (G) from initial_partition...")
    sys.path.insert(0, _EXPLAINER_DIR)
    from initial_partition import load_tve_graph as _load_tve

    block_graph_path = os.path.join(paths.initial_partition_dir, "block_0.graph")
    if not os.path.exists(block_graph_path):
        raise FileNotFoundError(f"block_0.graph not found at {block_graph_path}")

    graph_G_internal = _load_tve(block_graph_path)
    # block graph 使用 internal id，直接用它构造 graph dict
    n = graph_G_internal["num_vertices"]
    graph_G = {
        "num_vertices": n,
        "num_edges": graph_G_internal["num_edges"],
        "vertices": list(range(n)),
        "labels": graph_G_internal["labels"],
        "degrees": [len(graph_G_internal["neighbors"][i]) for i in range(n)],
        "edges": graph_G_internal["edges"],
        "edge_set": graph_G_internal["edge_set"],
        "neighbors": graph_G_internal["neighbors"],
        "orig_to_internal": graph_G_internal.get("orig_to_internal", {}),
        "internal_to_orig": graph_G_internal.get("internal_to_orig", {}),
    }
    print(f"[OK] G (reduced graph): {graph_G['num_vertices']} vertices, {graph_G['num_edges']} edges")

    # ---- 4. 读取无关边 ----
    print("\n[Step 4] Parsing irrelevant edges...")
    summary_path = os.path.join(paths.initial_partition_dir, "summary.txt")
    irrelevant_edges, irr_vertex_labels = _parse_irrelevant_edges_from_summary(summary_path, data_graph)
    print(f"[OK] Irrelevant edges: {len(irrelevant_edges)}, "
          f"irrelevant vertex labels: {len(irr_vertex_labels)}")

    if not irrelevant_edges:
        print("[Error] No irrelevant edges found. Please re-run explanation to regenerate summary.txt")
        return

    # ---- 5. 读取扰动 changed_edge_count 分布 ----
    print("\n[Step 5] Parsing perturbation edge counts from records CSV...")
    perturb_csv = os.path.join(paths.perturbation_records_dir, "perturbation_reliability_records.csv")
    perturb_edge_counts = _parse_changed_edge_counts_from_records(perturb_csv)
    if perturb_edge_counts:
        counter = Counter(perturb_edge_counts)
        print(f"[OK] Edge counts distribution (top 5): {counter.most_common(5)}")
    else:
        print("[Warning] No perturbation edge counts found, using default range")

    # ---- 6. 从数据集获取 G 的真值计数和向量表示 ----
    print("\n[Step 6] Getting G's ground truth count and embedding...")
    
    # 从解释记录中获取 G 的 embedding
    # hierarchy_cut 阶段的记录包含 G 的 embedding
    g_embedding_from_records = None
    try:
        with open(perturb_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("stage") == "hierarchy_cut":
                    emb_str = row.get("perturbed_embedding", "")
                    if emb_str and emb_str.strip():
                        emb_parts = [float(x) for x in emb_str.split(";")]
                        g_embedding_from_records = np.array(emb_parts, dtype=np.float32)
                        print(f"[OK] G embedding from records: shape={g_embedding_from_records.shape}")
                        break
    except Exception as e:
        print(f"[Warning] Failed to read G embedding from records: {e}")
    
    # 从数据集获取 G 的真值计数
    print("\n[Step 6b] Getting G's ground truth count...")
    
    # 路径: datasets/groundtruth/{dataset_name}.txt
    # 文件内容格式: "query_dense_4_150.graph: 1234"  （注意没有数据集名前缀）
    groundtruth_path = os.path.join(
        paths.project_root, "datasets", "groundtruth",
        f"{paths.dataset_name}.txt"
    )
    
    true_count = None
    
    # 方法1: 从 groundtruth 文件获取
    if os.path.exists(groundtruth_path):
        try:
            # 查询图名称（不含数据集前缀）：query_dense_4_150.graph
            query_name_for_gt = f"{paths.query_name}.graph"
            with open(groundtruth_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith(query_name_for_gt + ":") or line.startswith(query_name_for_gt + " "):
                        # 格式: query_name: count
                        parts = line.split(":")
                        if len(parts) == 2:
                            true_count = float(parts[1].strip())
                            print(f"[OK] G true count from groundtruth file: {true_count:.4f}")
                            break
        except Exception as e:
            print(f"[Warning] Failed to read true count from groundtruth: {e}")
    
    # 方法2: 从测试集预测结果中获取
    # 注意：FlowSC 的真实值列名是 'true'，NeurSC 的列名是 'true_cardinality'
    if true_count is None and os.path.exists(paths.test_predictions_path):
        try:
            with open(paths.test_predictions_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                test_columns = reader.fieldnames
                print(f"[Debug] Test predictions columns: {test_columns}")
                
                # 根据不同模型，尝试不同的列名获取真实值
                # FlowSC: 'true'
                # NeurSC: 'true_cardinality'
                true_value_columns = ["true", "true_cardinality", "ground_truth", "count", "actual_count"]
                
                for row in reader:
                    query_val = row.get("query", "")
                    # 查询图名称可能带有数据集前缀或不含
                    # 例如 dblp_query_dense_4_150 或 query_dense_4_150
                    if query_val == paths.query_name or query_val == f"{paths.dataset_name}_{paths.query_name}":
                        for col in true_value_columns:
                            if col in row and row[col].strip():
                                true_count = float(row[col])
                                print(f"[OK] G true count from test predictions (column='{col}'): {true_count:.4f}")
                                break
                        break
        except Exception as e:
            print(f"[Warning] Failed to read true count from test predictions: {e}")
    
    if true_count is None:
        print("[Error] Cannot find G's true count.")
        print(f"[Error]   Searched groundtruth: {groundtruth_path}")
        print(f"[Error]   Searched test predictions: {paths.test_predictions_path}")
        return
    
    if g_embedding_from_records is None:
        # 不再 hard fail — TrustRegionCalibrator 会在内部 fallback 自己算
        print("[Warning] No G embedding in explanation records. "
              "Will fall back to model.get_embedding(data_graph, query_graph) at calibration time.")
        g_embedding_from_records = None

    # ---- 7. 加载测试集 qerror 95% 分位数 ----
    print("\n[Step 7] Loading test set qerror 95th percentile...")
    test_pred_path = paths.test_predictions_path
    if os.path.exists(test_pred_path):
        try:
            test_df = []
            with open(test_pred_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                test_df = list(reader)
            if test_df:
                # 自动检测 qerror 列名
                sample_row = test_df[0]
                qerror_col = None
                for col in ["qerror", "q_error", "error", "q_error_ratio"]:
                    if col in sample_row:
                        qerror_col = col
                        break
                if qerror_col:
                    qerrors = [float(r[qerror_col]) for r in test_df if r[qerror_col].strip()]
                    test_qerror_p95 = float(np.quantile(qerrors, cfg.quantile))
                    print(f"[OK] Test set qerror 95th percentile: {test_qerror_p95:.4f} (n={len(qerrors)})")
                else:
                    print(f"[Warning] Could not find qerror column in {test_pred_path}")
                    print(f"[Warning] Columns: {list(sample_row.keys())}")
                    test_qerror_p95 = None
        except Exception as e:
            print(f"[Warning] Failed to load test predictions: {e}")
            test_qerror_p95 = None
    else:
        print(f"[Warning] Test predictions file not found: {test_pred_path}")
        test_qerror_p95 = None

    # ---- 8. 构造校准扰动图 G2 ----
    print("\n[Step 8] Building calibration G2 samples...")

    calibrator = TrustRegionCalibrator(
        model=model,
        graph_G=graph_G,
        data_graph=data_graph,
        query_graph=query_graph,
        true_count=true_count,
        cfg=cfg,
        test_qerror_p95=test_qerror_p95,
        emb_G=g_embedding_from_records,
        irr_vertex_labels=irr_vertex_labels,
    )

    qerror_thresh, dist_thresh, trust_rate, cal_records = calibrator.build_calibration(
        irrelevant_edges=irrelevant_edges,
        perturb_edge_counts=perturb_edge_counts,
        dump_dir=os.path.join(paths.evaluation_dir, "g2_dump"),
    )

    # ---- 8b. 保存详细 CSV（含每样本 prediction/qerror/embedding/distance） ----
    print("\n[Step 8b] Saving detailed calibration records to CSV...")
    cal_csv_path = os.path.join(paths.evaluation_dir, "calibration_g2_records.csv")
    _save_calibration_csv(cal_records, true_count, cal_csv_path)
    print(f"[Saved] {cal_csv_path}")

    # ---- 8c. 打印诊断统计 ----
    _print_calibration_diagnostics(cal_records, true_count, qerror_thresh, dist_thresh)

    # ---- 9. 验证解释扰动图 G1 ----
    print("\n[Step 9] Validating explanation perturbation records...")
    in_region, out_region, g1_results = validate_explanation_records(
        perturb_csv, dist_thresh
    )
    g1_trust_rate = in_region / max(in_region + out_region, 1)
    print(f"[Info] G1 in trust region: {in_region}/{in_region + out_region} = {g1_trust_rate:.2%}")

    # ---- 10. 画图 ----
    print("\n[Step 10] Generating plots...")

    # 散点图：qerror vs embedding_distance
    scatter_path = os.path.join(paths.evaluation_dir, "qerror_vs_distance.png")
    plot_qerror_vs_distance(cal_records, qerror_thresh, dist_thresh, scatter_path)

    # 饼图：校准 G2 + 解释 G1
    pie_path = os.path.join(paths.evaluation_dir, "trust_reliability_pie.png")
    trusted_cal = sum(1 for r in cal_records if r["qerror"] <= qerror_thresh)
    untrusted_cal = len(cal_records) - trusted_cal
    plot_trust_reliability_pie(
        trusted_cal, untrusted_cal, in_region, out_region, pie_path
    )

    # ---- 11. 保存报告 ----
    report = {
        "config": {
            "quantile": cfg.quantile,
            "seed": cfg.seed,
            "num_calibration_samples": cfg.num_calibration_samples,
            "exact_ratio": cfg.exact_ratio,
            "max_edge_ratio": cfg.max_edge_ratio,
        },
        "thresholds": {
            "qerror": float(qerror_thresh),
            "embedding_distance": float(dist_thresh),
        },
        "calibration": {
            "total_samples": len(cal_records),
            "trusted_count": trusted_cal,
            "untrusted_count": untrusted_cal,
            "trust_rate": float(trust_rate),
        },
        "explanation": {
            "total_records": in_region + out_region,
            "in_trust_region": in_region,
            "outside_trust_region": out_region,
            "trust_rate": float(g1_trust_rate),
        },
        "test_qerror_p95": float(test_qerror_p95) if test_qerror_p95 is not None else None,
    }

    def _safe_json_value(v):
        """把不可 JSON 序列化的值（inf/-inf/nan）转成 None"""
        if v is None:
            return None
        if isinstance(v, float):
            if math.isnan(v):
                return None
            if math.isinf(v):
                return None
        return v

    report_path = os.path.join(paths.evaluation_dir, "trust_region_report.json")
    # 递归清洗 NaN/inf
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(x) for x in obj]
        return _safe_json_value(obj)

    report_clean = _clean(report)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_clean, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved] {report_path}")

    print("\n" + "=" * 80)
    print("[Done] Trust region calibration complete")
    print(f"  qerror threshold    : {qerror_thresh:.4f}")
    print(f"  distance threshold D: {dist_thresh:.4f}")
    print(f"  G2 trust rate       : {trust_rate:.2%}")
    print(f"  G1 trust rate       : {g1_trust_rate:.2%} ({in_region}/{in_region + out_region})")
    print("=" * 80)


# ========================================================
# 命令行入口
# ========================================================


def main():
    parser = argparse.ArgumentParser(description="Trust Region Calibration")
    parser.add_argument("--project_root", type=str, default=_PROJECT_ROOT)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--count_model_name", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--query_name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_calibration_samples", type=int, default=500)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument(
        "--exact_ratio", type=float, default=0.6,
        help="基于解释过程中实际采样到的扰动边数构造的样本占总样本的比例。"
             "所有出现过的扰动边数等比例分配（每种边数构造相同数量的样本）。"
             "例如 0.6 表示 60% 的校准图采用解释过程中出现过的扰动边数（等分），"
             "剩余 40% 随机选择边数。设为 0.0 则完全不用解释过程的边数，"
             "设为 1.0 则全部使用。",
    )
    parser.add_argument("--max_edge_ratio", type=float, default=1.1)
    parser.add_argument("--min_per_edge_count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
