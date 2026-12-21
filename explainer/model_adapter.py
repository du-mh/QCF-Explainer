# -*- coding: utf-8 -*-

"""
Unified model adapter for GNN subgraph counting models.

这个文件是解释模块调用所有子图计数模型的统一入口。

解释方法、baseline、evaluation 只应该调用这些接口：
    model.predict(graph, query_graph)
    model.predict_with_edges(graph, query_graph, active_edges)
    model.predict_without_edges(graph, query_graph, removed_edges)
    model.get_embedding(graph, query_graph)

其中 graph / query_graph 都使用 initial_partition.py 读出来的统一 graph dict 格式：
    {
        "num_vertices": int,
        "labels": List[int],
        "edges": List[Tuple[int, int]],
        "edge_set": Set[Tuple[int, int]],
        "num_edges": int,
        "neighbors": List[List[int]],
        "degrees": List[int],
        ...
    }

设计原则：
    不改各个 counting model 的网络结构。
    只在 adapter 里把统一 graph dict 转换成各模型原本需要的输入格式。
"""

import inspect
import json
import os
import sys
import tempfile
import io
import contextlib
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import numpy as np
from torch.utils.data import DataLoader

try:
    import networkx as nx
except Exception:
    nx = None

try:
    from torch_geometric.data import Data
except Exception:
    Data = None


# ---------------------------------------------------------------------
# Import project utilities
# ---------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))

if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from hierarchical_partition import CountingModelAdapter, Edge, edge_key


# ---------------------------------------------------------------------
# Common graph utilities
# ---------------------------------------------------------------------

def normalize_edges(edges: Set[Edge]) -> Set[Edge]:
    """
    将边统一成无向边 key: (min(u, v), max(u, v))。
    """
    return {
        edge_key(int(u), int(v))
        for u, v in edges
        if int(u) != int(v)
    }


def ensure_graph_dict(graph: Dict[str, Any]) -> Dict[str, Any]:
    """
    确保 graph dict 字段完整。

    这个函数不会改变节点编号，只补齐：
        edges
        edge_set
        num_edges
        labels
        neighbors
        degrees

    如果顶点的 original ID 不连续（如 G2 采样中引入了无关边，
    导致顶点是 original ID 73, 76, ..., 8592），则自动重新映射为
    0..n-1 的连续 internal ID，保证后续边界检查和邻居表正常工作。
    """
    if graph is None:
        raise ValueError("graph is None.")

    g = dict(graph)

    if "num_vertices" not in g:
        if "labels" in g:
            g["num_vertices"] = len(g["labels"])
        else:
            raise ValueError("graph must contain num_vertices or labels.")

    n = int(g["num_vertices"])

    if "labels" not in g or g["labels"] is None:
        g["labels"] = [0 for _ in range(n)]

    if len(g["labels"]) < n:
        raise ValueError(
            f"len(labels)={len(g['labels'])} is smaller than num_vertices={n}."
        )

    raw_edges = g.get("edges", None)

    if raw_edges is None and "edge_set" in g:
        raw_edges = list(g["edge_set"])

    if raw_edges is None:
        raw_edges = []

    edges = sorted(normalize_edges(set(raw_edges)))

    # 检测 vertices 是否为不连续的 original ID（如 73, 8578, ...）。
    # 如果是，则重新映射为 0..n-1 的连续 internal ID。
    vertices = g.get("vertices")
    if vertices is not None:
        vertex_ids = sorted(vertices)
        needs_remap = (
            len(vertex_ids) == n
            and (
                # 不连续：最小>0 或 最大>=n-1 或有间隙
                vertex_ids[0] != 0
                or vertex_ids[-1] >= n
                or any(vertex_ids[i + 1] - vertex_ids[i] > 1 for i in range(n - 1))
            )
        )
    else:
        needs_remap = False

    if needs_remap:
        orig_to_internal = {vid: i for i, vid in enumerate(vertex_ids)}
        internal_to_orig = {i: vid for i, vid in enumerate(vertex_ids)}
        orig_labels = g["labels"]

        # remap edges
        remapped_edges = set()
        for u, v in edges:
            remapped_edges.add((orig_to_internal[u], orig_to_internal[v]))
        edges = sorted(remapped_edges)

        # remap labels：按 internal ID 顺序重排
        remapped_labels = [orig_labels[orig_to_internal[vid]] for vid in vertex_ids]

        # 更新 g
        g["vertices"] = list(range(n))
        g["labels"] = remapped_labels
        g["orig_to_internal"] = orig_to_internal
        g["internal_to_orig"] = internal_to_orig
        n = n  # unchanged

    for u, v in edges:
        if u < 0 or v < 0 or u >= n or v >= n:
            raise ValueError(
                f"edge {(u, v)} is out of range for graph with {n} vertices."
            )

    neighbors = [set() for _ in range(n)]

    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    g["edges"] = edges
    g["edge_set"] = set(edges)
    g["num_edges"] = len(edges)
    g["neighbors"] = [sorted(x) for x in neighbors]
    g["degrees"] = [len(x) for x in neighbors]

    return g


def get_all_graph_edges(graph) -> Set[Edge]:
    graph = ensure_graph_dict(graph)

    if "edge_set" in graph:
        return normalize_edges(set(graph["edge_set"]))

    return normalize_edges(set(graph["edges"]))


def make_graph_with_edges(graph, active_edges: Set[Edge]):
    """
    基于 active_edges 构造一个新的 graph dict。

    graph 是 initial_partition.py 读出来的统一格式。
    这里只改变边、邻接表、度数，节点和标签不变。
    """
    graph = ensure_graph_dict(graph)
    active_edges = normalize_edges(active_edges)

    new_graph = dict(graph)
    n = int(graph["num_vertices"])

    neighbors = [set() for _ in range(n)]

    for u, v in active_edges:
        if u < 0 or v < 0 or u >= n or v >= n:
            raise ValueError(
                f"active edge {(u, v)} is out of range for graph with {n} vertices."
            )

        neighbors[u].add(v)
        neighbors[v].add(u)

    new_graph["edges"] = sorted(active_edges)
    new_graph["edge_set"] = set(active_edges)
    new_graph["num_edges"] = len(active_edges)
    new_graph["neighbors"] = [sorted(x) for x in neighbors]
    new_graph["degrees"] = [len(x) for x in neighbors]

    return new_graph


def read_graph_file(path: str) -> Dict[str, Any]:
    """
    读取 .graph / .tve 格式。

    支持：
        t n m
        v node_id label
        v node_id label degree
        e u v
        e u v edge_label
    """
    labels = {}
    edges = []
    edge_labels = {}

    num_vertices = None

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            if parts[0] == "t":
                if len(parts) >= 2:
                    num_vertices = int(parts[1])

            elif parts[0] == "v":
                node_id = int(parts[1])
                label = int(parts[2])
                labels[node_id] = label

            elif parts[0] == "e":
                u = int(parts[1])
                v = int(parts[2])
                e = edge_key(u, v)
                edges.append(e)

                if len(parts) >= 4:
                    edge_labels[e] = int(parts[3])

    if num_vertices is None:
        if labels:
            num_vertices = max(labels.keys()) + 1
        else:
            raise ValueError(f"cannot infer num_vertices from {path}")

    label_list = [0 for _ in range(num_vertices)]

    for node_id, label in labels.items():
        if node_id < 0 or node_id >= num_vertices:
            raise ValueError(
                f"node_id {node_id} is out of range for graph with {num_vertices} vertices."
            )
        label_list[node_id] = int(label)

    graph = {
        "num_vertices": num_vertices,
        "labels": label_list,
        "edges": edges,
        "edge_labels": edge_labels,
    }

    return ensure_graph_dict(graph)


def write_graph_file(graph: Dict[str, Any], path: str, with_degree: bool = True):
    """
    写统一 .graph 格式。

    FlowSC 需要 v 行有 degree，所以默认 with_degree=True。
    """
    graph = ensure_graph_dict(graph)

    dirname = os.path.dirname(path)

    if dirname:
        os.makedirs(dirname, exist_ok=True)

    n = int(graph["num_vertices"])
    edges = sorted(normalize_edges(set(graph["edges"])))
    labels = graph["labels"]
    degrees = graph["degrees"]
    edge_labels = graph.get("edge_labels", {})

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"t {n} {len(edges)}\n")

        for i in range(n):
            if with_degree:
                f.write(f"v {i} {int(labels[i])} {int(degrees[i])}\n")
            else:
                f.write(f"v {i} {int(labels[i])}\n")

        for u, v in edges:
            e = edge_key(u, v)

            if e in edge_labels:
                f.write(f"e {u} {v} {int(edge_labels[e])}\n")
            else:
                f.write(f"e {u} {v}\n")


def graph_dict_to_networkx(graph: Dict[str, Any]):
    """
    graph dict -> networkx.Graph。

    给 DeSCo / 其他可能使用 networkx 的模型使用。
    """
    if nx is None:
        raise ImportError(
            "networkx is not installed, but graph_dict_to_networkx was called."
        )

    graph = ensure_graph_dict(graph)

    G = nx.Graph()

    for i, label in enumerate(graph["labels"]):
        G.add_node(
            int(i),
            label=int(label),
            type=int(label),
            feat=[float(label)],
        )

    for u, v in graph["edges"]:
        G.add_edge(int(u), int(v))

    return G


def graph_dict_to_pyg_data(graph: Dict[str, Any], device: str = "cpu"):
    """
    graph dict -> torch_geometric.data.Data。

    给 DeSCo / 其他 PyG 模型使用。
    """
    if Data is None:
        raise ImportError(
            "torch_geometric is not installed, but graph_dict_to_pyg_data was called."
        )

    graph = ensure_graph_dict(graph)

    x = torch.tensor(
        [[float(label)] for label in graph["labels"]],
        dtype=torch.float,
        device=device,
    )

    edge_index_list = []

    for u, v in graph["edges"]:
        u = int(u)
        v = int(v)
        edge_index_list.append([u, v])
        edge_index_list.append([v, u])

    if edge_index_list:
        edge_index = torch.tensor(
            edge_index_list,
            dtype=torch.long,
            device=device,
        ).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)

    return Data(
        x=x,
        edge_index=edge_index,
        num_nodes=int(graph["num_vertices"]),
    )


def default_checkpoint_path(project_root: str, model_name: str) -> str:
    """
    默认最终训练模型路径。
    """
    return os.path.join(project_root, "checkpoints", f"{model_name}.pt")


def default_pretrained_path(project_root: str, model_name: str) -> str:
    """
    默认预训练模型路径。
    """
    return os.path.join(project_root, "models", model_name, "pretrained_model.pt")


def load_torch_checkpoint(path: str, device):
    if path is None:
        raise ValueError("checkpoint_path is None.")

    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint_path does not exist: {path}")

    return torch.load(path, map_location=device)


def _collate_(samples):
    """
    FlowSC Graph_Pairs 使用的 collate_fn。
    保持你原来可以正常调用 FlowSC 的逻辑。
    """
    g_info, q_info, c_info, n_info = map(list, zip(*samples))
    return g_info, q_info, c_info, n_info


# ---------------------------------------------------------------------
# Base adapter
# ---------------------------------------------------------------------

class BaseSubgraphCountingAdapter(CountingModelAdapter):
    """
    所有 GNN 子图计数模型的统一接口。

    解释代码只调用：
        predict
        predict_with_edges
        predict_without_edges

    具体模型只需要在子类中实现：
        load_model
        convert_graph
        forward_count
    """

    def __init__(
        self,
        checkpoint_path=None,
        device="cpu",
        project_root=None,
        model_name=None,
    ):
        self.project_root = project_root or _PROJECT_ROOT
        self.model_name = model_name or self.__class__.__name__.replace("Adapter", "")

        self.checkpoint_path = checkpoint_path or default_checkpoint_path(
            self.project_root,
            self.model_name,
        )

        if device == "cuda":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.torch_device = torch.device(device)

        self.model = self.load_model(self.checkpoint_path)

        if hasattr(self.model, "to"):
            self.model.to(self.torch_device)

        if hasattr(self.model, "eval"):
            self.model.eval()

    def load_model(self, checkpoint_path):
        raise NotImplementedError

    def convert_graph(self, graph):
        return ensure_graph_dict(graph)

    def forward_count(self, data_input, query_input) -> float:
        raise NotImplementedError

    def get_embedding(self, graph, query_graph, bypass_filter: bool = False):
        """
        返回模型预测头之前的隐藏表示。

        trust_region_calibration.py使用。
        如果具体模型没有暴露hidden feature，
        返回None，由可信域模块跳过embedding距离。
        """

        graph = ensure_graph_dict(graph)
        query_graph = ensure_graph_dict(query_graph)

        if hasattr(self.model, "get_embedding"):
            return self.model.get_embedding(
                graph,
                query_graph,
                bypass_filter=bypass_filter,
            )

        return None

    def predict(self, graph, query_graph, bypass_filter: bool = False):
        """
        预测计数。

        参数 bypass_filter：
            - False（默认）：走 C++ filter。解释过程中的删边/联盟图用这个。
            - True：跳过 C++ filter 主体逻辑，直接用完整图编码预测。
              校准 G2 时用这个。
        """
        graph = ensure_graph_dict(graph)
        query_graph = ensure_graph_dict(query_graph)

        data_input = self.convert_graph(graph)
        query_input = self.convert_graph(query_graph)

        return float(
            self.forward_count(
                data_input=data_input,
                query_input=query_input,
                bypass_filter=bypass_filter,
            )
        )

    def predict_with_edges(self, graph, query_graph, active_edges: Set[Edge]):
        graph = ensure_graph_dict(graph)

        masked_graph = make_graph_with_edges(
            graph=graph,
            active_edges=active_edges,
        )

        return self.predict(
            graph=masked_graph,
            query_graph=query_graph,
        )

    def predict_without_edges(self, graph, query_graph, removed_edges: Set[Edge]):
        graph = ensure_graph_dict(graph)

        all_edges = get_all_graph_edges(graph)
        active_edges = all_edges - normalize_edges(set(removed_edges))

        return self.predict_with_edges(
            graph=graph,
            query_graph=query_graph,
            active_edges=active_edges,
        )


# ---------------------------------------------------------------------
# FlowSC adapter
# ---------------------------------------------------------------------

class FlowSCAdapter(BaseSubgraphCountingAdapter):
    """
    FlowSC 适配器。

    这一块尽量保持你原来可运行的逻辑：
        1. 把 graph / query_graph 临时写成 FlowSC 需要的 .graph 文件；
        2. 构造 Graph_Pairs；
        3. 走 FlowSC 原始 data loader 和 Flow_Learner 前向。
    """

    def __init__(self, checkpoint_path=None, device="cpu"):
        self.project_root = _PROJECT_ROOT
        self.flowsc_root = os.path.join(self.project_root, "models", "FlowSC")
        self.tmp_root = os.path.join(self.project_root, "tmp", "FlowSC_adapter_tmp")

        if device == "cuda":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.torch_device = torch.device(device)

        if self.flowsc_root not in sys.path:
            sys.path.insert(0, self.flowsc_root)

        from data_loader import Graph_Pairs
        from learner import Flow_Learner
        from utils import (
            generate_adjacency_matrix,
            bfs_layers,
            data_flow,
            query_flow,
            generate_query_adj,
        )

        self.Graph_Pairs = Graph_Pairs
        self.Flow_Learner = Flow_Learner
        self.generate_adjacency_matrix = generate_adjacency_matrix
        self.bfs_layers = bfs_layers
        self.data_flow = data_flow
        self.query_flow = query_flow
        self.generate_query_adj = generate_query_adj

        # 用于缓存 G 的 filter 输出，供 G2 扩展使用（不影响 G/G0/G1 的预测）
        self._cached_g_filter_output = None

        os.makedirs(self.tmp_root, exist_ok=True)

        # 保留你原来的 LD_LIBRARY_PATH 设置逻辑。
        filter_graph_lib = os.path.join(self.flowsc_root, "filter", "build1", "graph")
        filter_utility_lib = os.path.join(self.flowsc_root, "filter", "build1", "utility")

        os.environ["LD_LIBRARY_PATH"] = (
            filter_graph_lib
            + ":"
            + filter_utility_lib
            + ":"
            + os.environ.get("LD_LIBRARY_PATH", "")
        )

        super().__init__(
            checkpoint_path=checkpoint_path,
            device=str(self.torch_device),
            project_root=self.project_root,
            model_name="FlowSC",
        )

    def load_model(self, checkpoint_path):
        model = self.Flow_Learner(out_dim=128).to(self.torch_device)

        state = load_torch_checkpoint(checkpoint_path, self.torch_device)

        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        else:
            model.load_state_dict(state)

        model.eval()
        return model

    def convert_graph(self, graph):
        return ensure_graph_dict(graph)

    def write_graph(self, graph, path):
        write_graph_file(graph, path, with_degree=True)

    def build_tmp_dataset(self, data_graph, query_graph):
        """
        为一次 predict 构造临时 FlowSC dataset。

        注意：
            groundtruth 只写 dummy count=1。
            预测时不会使用真实标签，只是为了让 Graph_Pairs 能正常初始化。
        """
        data_graph = ensure_graph_dict(data_graph)
        query_graph = ensure_graph_dict(query_graph)

        dataset_name = "adapter_tmp"
        query_size = int(query_graph["num_vertices"])

        root_path = os.path.join(self.tmp_root, "dataset")
        groundtruth_path = os.path.join(self.tmp_root, "groundtruth")
        split_path = os.path.join(self.tmp_root, "split")

        data_dir = os.path.join(root_path, dataset_name, "data_graph")
        query_dir = os.path.join(
            root_path,
            dataset_name,
            "query_graph",
            f"query_{query_size}",
        )

        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(query_dir, exist_ok=True)
        os.makedirs(groundtruth_path, exist_ok=True)
        os.makedirs(split_path, exist_ok=True)

        data_graph_path = os.path.join(data_dir, f"{dataset_name}.graph")
        query_graph_path = os.path.join(query_dir, "query.graph")
        groundtruth_file = os.path.join(groundtruth_path, f"{dataset_name}.txt")
        split_file = os.path.join(split_path, f"{dataset_name}.txt")

        self.write_graph(data_graph, data_graph_path)
        self.write_graph(query_graph, query_graph_path)

        with open(groundtruth_file, "w", encoding="utf-8") as f:
            f.write("query.graph: 1\n")

        split_info = {
            dataset_name: {
                str(query_size): {
                    "pretrain": [],
                    "train": [],
                    "val": [],
                    "test": ["query.graph"],
                }
            }
        }

        with open(split_file, "w", encoding="utf-8") as f:
            json.dump(split_info, f)

        return dataset_name, query_size, root_path + "/", groundtruth_path + "/", split_file

    def make_graph_pairs_dataset(
            self,
            dataset_name,
            query_size,
            root_path,
            groundtruth_path,
            split_file,
    ):
        """
        解释阶段构造临时 FlowSC Graph_Pairs 数据集。

        注意：
        FlowSC 原始 data_loader.py 会打印：
            pretrain query num
            train query num
            val query num
            test query num
        这些只是数据集 split 数量，不代表正在训练。
        解释阶段会频繁调用模型预测，因此这里屏蔽这些无关打印。
        """
        params = inspect.signature(self.Graph_Pairs.__init__).parameters

        dataset_name_list = [dataset_name]
        query_size_list = [query_size]

        def _build_dataset():
            if "split_file" in params:
                return self.Graph_Pairs(
                    dataset_name_list,
                    query_size_list,
                    root_path,
                    groundtruth_path,
                    split_file,
                    batch_query_num=10,
                    mode="test",
                )

            return self.Graph_Pairs(
                dataset_name_list,
                query_size_list,
                root_path,
                groundtruth_path,
                batch_query_num=10,
                mode="test",
            )

        with contextlib.redirect_stdout(io.StringIO()):
            dataset = _build_dataset()

        return dataset

    def forward_count(self, data_input, query_input, bypass_filter: bool = False) -> float:
        """
        对单个 (data_graph, query_graph) 做计数。

        参数 bypass_filter：
            - False（默认）：走完整 C++ filter 流程。用于解释过程中的实际预测。
            - True：跳过 C++ filter，直接用图的完整边结构构造 generator，
              再走完整 model（encoder + prediction head）出预测。
              用于校准场景，让 G2（加了无关边的图）直接被编码预测，
              不让 C++ filter 把 G2 过滤成 G 而导致距离为 0。
        """
        if bypass_filter:
            return self._forward_count_bypass(data_input, query_input)

        # ---- 路径 A：正常 C++ filter 流程 ----
        dataset_name, query_size, root_path, groundtruth_path, split_file = self.build_tmp_dataset(
            data_input,
            query_input,
        )

        dataset = self.make_graph_pairs_dataset(
            dataset_name,
            query_size,
            root_path,
            groundtruth_path,
            split_file,
        )

        dataset.mode = "test"
        dataset.test_idx_batches = [[0]]
        dataset.num_test_batches = 1

        test_data = DataLoader(
            dataset,
            shuffle=False,
            num_workers=0,
            collate_fn=_collate_,
        )

        with torch.no_grad():
            for _, (g_info, q_info, c_info, n_info) in enumerate(test_data):
                cs_size, candidates_size, g_nodes, g_edges = g_info[0][0]
                q_vertices, q_labels, q_degrees, q_edges = q_info[0][0]

                # 缓存 G 的 filter 输出（供 G2 扩展使用，不影响 G/G0/G1 的预测逻辑）
                _orig_to_compact_cache = {}
                try:
                    _orig_to_compact_cache = dict(
                        getattr(dataset.finder, "original_to_compact", {}) or {}
                    )
                except Exception:
                    _orig_to_compact_cache = {}
                self._cached_g_filter_output = {
                    "cs_size": cs_size,
                    "candidates_size": candidates_size,
                    "g_nodes": g_nodes,
                    "g_edges": g_edges,
                    "original_to_compact": _orig_to_compact_cache,
                    "q_vertices": list(q_vertices),
                    "q_labels": list(q_labels),
                    "q_degrees": list(q_degrees),
                    "q_edges": [list(q_edges[0]), list(q_edges[1])],
                }

                if len(cs_size) != len(q_vertices):
                    raise RuntimeError(
                        "FlowSC candidate-size length mismatch: "
                        f"len(cs_size)={len(cs_size)}, "
                        f"query_vertices={len(q_vertices)}"
                    )

                no_valid_candidate = (
                    candidates_size <= 0
                    or len(cs_size) == 0
                    or any(int(size) <= 0 for size in cs_size)
                )

                if no_valid_candidate:
                    return 0.0

                root = cs_size.index(max(cs_size))
                layers = self.bfs_layers(q_edges, root)

                query_adj = self.generate_query_adj(q_edges, len(q_vertices))
                query_generator = self.query_flow(query_adj, q_labels, layers)

                adj = self.generate_adjacency_matrix(g_edges, candidates_size)
                data_generator = self.data_flow(q_labels, g_nodes, layers, root, adj)

                pred_counts, _ = self.model(
                    query_generator,
                    data_generator,
                    self.torch_device,
                )

                return float(pred_counts.detach().cpu().view(-1)[0].item())

        raise RuntimeError("FlowSCAdapter prediction failed.")

    def _extend_filter_output_for_G2(self, g_filter: dict, g2_added_vertices_orig: set, g2_added_edges_orig: set, n_query_vertices: int, query_edges=None) -> dict:
        """
        在 G 的 filter 输出基础上扩展，得到 G2 的等效 filter 输出。

        关键思想：
            - G 部分：保持 G 的 filter 输出不变（compact ID 体系）
            - 新顶点（original ID）：分配新的 compact ID（从 max+1 开始）
            - 新增边：original ID → compact ID 后检查是否两端都在候选集中
            - 新增边端点只作为某条查询边端点的候选（不作为所有 q 顶点的候选）

        参数：
            g_filter: G 的 filter 输出 {cs_size, candidates_size, g_nodes, g_edges, original_to_compact, ...}
            g2_added_vertices_orig: G2 相比 G 新增的顶点（original ID）
            g2_added_edges_orig: G2 相比 G 新增的边（original ID）
            n_query_vertices: 查询图顶点数
            query_edges: 查询图边列表（[(u, v), ...]），用于决定新增边端点作为哪条查询边端点的候选

        返回：
            扩展后的 filter 输出 dict，结构与 g_filter 一致
        """
        cs_size = list(g_filter["cs_size"])  # 复制
        g_nodes = [list(g_filter["g_nodes"][i]) for i in range(len(g_filter["g_nodes"]))]
        g_edges_rows = list(g_filter["g_edges"][0])
        g_edges_cols = list(g_filter["g_edges"][1])
        candidates_size = int(g_filter["candidates_size"])

        # G 的所有候选点（compact ID）
        all_g_candidates = set()
        for ns in g_nodes:
            all_g_candidates.update(ns)

        # G 顶点 original → compact 映射（从缓存取）
        g_orig_to_compact = dict(g_filter.get("original_to_compact", {}) or {})

        # 分配新紧凑 ID 给新顶点
        max_compact = max(all_g_candidates) if all_g_candidates else -1
        next_compact_id = max_compact + 1

        new_vertices_added = {}  # original_id -> new_compact_id

        for v_orig in g2_added_vertices_orig:
            new_cid = next_compact_id
            next_compact_id += 1
            new_vertices_added[v_orig] = new_cid
            candidates_size += 1

        # ---- 规范化 query_edges 为无向边 ----
        _q_edges_normalized = []
        _seen_q_edges = set()
        for _qe in (query_edges or []):
            try:
                _u, _v = int(_qe[0]), int(_qe[1])
            except Exception:
                continue
            _a, _b = (_u, _v) if _u <= _v else (_v, _u)
            if (_a, _b) not in _seen_q_edges:
                _seen_q_edges.add((_a, _b))
                _q_edges_normalized.append((_a, _b))

        # ---- 给每条新增边分配查询边（使用固定 seed 保证可复现） ----
        _added_edges_list = list(g2_added_edges_orig)
        _rng = np.random.RandomState(42)
        if len(_added_edges_list) > 0 and len(_q_edges_normalized) > 0:
            _assigned_qe_idx = _rng.randint(
                0, len(_q_edges_normalized), size=len(_added_edges_list)
            )
        else:
            _assigned_qe_idx = []

        # ---- 按"边 → 端点对齐"分配候选（v1→q_u, v2→q_v） ----
        def _add_to_candidates(_orig, _q_idx):
            """把 original ID _orig 加入 g_nodes[_q_idx]（去重，更新 cs_size）"""
            if _q_idx < 0 or _q_idx >= len(g_nodes):
                return
            # 找 compact ID
            if _orig in new_vertices_added:
                _c = new_vertices_added[_orig]
            elif _orig in g_orig_to_compact:
                _c = g_orig_to_compact[_orig]
            else:
                return  # 既不是新顶点也不是 G 顶点，跳过
            if _c not in g_nodes[_q_idx]:
                g_nodes[_q_idx].append(_c)
                cs_size[_q_idx] += 1

        for _idx, (v1_orig, v2_orig) in enumerate(_added_edges_list):
            if _idx >= len(_assigned_qe_idx):
                continue
            _qe_idx = int(_assigned_qe_idx[_idx])
            _q_u, _q_v = _q_edges_normalized[_qe_idx]
            _add_to_candidates(v1_orig, _q_u)
            _add_to_candidates(v2_orig, _q_v)

        # ---- 新增边加入 g_edges（端点都在候选集中才加入） ----
        final_candidate_set = all_g_candidates | set(new_vertices_added.values())

        for u_orig, v_orig in g2_added_edges_orig:
            u_compact = new_vertices_added.get(u_orig)
            if u_compact is None:
                u_compact = g_orig_to_compact.get(u_orig)
            v_compact = new_vertices_added.get(v_orig)
            if v_compact is None:
                v_compact = g_orig_to_compact.get(v_orig)

            if u_compact is None or v_compact is None:
                continue

            if u_compact in final_candidate_set and v_compact in final_candidate_set:
                g_edges_rows.append(u_compact)
                g_edges_cols.append(v_compact)

        # ---- 合并 original ↔ compact 映射 ----
        merged_orig_to_compact = {**g_orig_to_compact, **new_vertices_added}
        merged_compact_to_orig = {v: k for k, v in merged_orig_to_compact.items()}

        return {
            "cs_size": cs_size,
            "candidates_size": candidates_size,
            "g_nodes": g_nodes,
            "g_edges": [g_edges_rows, g_edges_cols],
            "original_to_compact": merged_orig_to_compact,
            "compact_to_original": merged_compact_to_orig,
        }

    def _forward_count_bypass_g2_extension(self, data_input, query_input, added_vertices, added_edges) -> float:
        """
        G2 扩展路径：复用 G 的 filter 输出 + 扩展新顶点/边，再走 encoder + prediction head。
        """
        try:
            n_query = int(query_input.get("num_vertices", 0))
            n_g = int(data_input.get("num_vertices", 0))
            if n_query == 0 or n_g == 0:
                print(f"[FlowSC._forward_count_bypass_g2_extension] empty query/graph, returning 0.0")
                return 0.0

            # 1. 扩展 G 的 filter 输出 → 得到 G2 的等效 filter 输出
            # 优先用缓存的 q_edges (rows, cols 二元组)，保持与 G path 一致
            _cached_q_edges = self._cached_g_filter_output.get("q_edges", None) if self._cached_g_filter_output else None
            if _cached_q_edges is not None:
                _q_rows, _q_cols = list(_cached_q_edges[0]), list(_cached_q_edges[1])
                _query_edges_for_extend = [
                    (int(_q_rows[i]), int(_q_cols[i]))
                    for i in range(len(_q_rows))
                ]
            else:
                _query_edges_for_extend = [
                    tuple((int(e[0]), int(e[1])))
                    for e in (query_input.get("edges", []) or [])
                ]
            g2_filter = self._extend_filter_output_for_G2(
                self._cached_g_filter_output,
                added_vertices,
                added_edges,
                n_query,
                query_edges=_query_edges_for_extend,
            )

            cs_size = g2_filter["cs_size"]
            candidates_size = g2_filter["candidates_size"]
            g_nodes = g2_filter["g_nodes"]
            g_edges = g2_filter["g_edges"]

            # 2. 后续与正常 filter 路径一致
            # 优先用缓存的 q_labels / q_edges (rows, cols)，保持与 G path 完全一致
            _cached_q_labels = self._cached_g_filter_output.get("q_labels", None) if self._cached_g_filter_output else None
            if _cached_q_labels is not None:
                q_labels = np.asarray(_cached_q_labels, dtype=np.float32)
            else:
                q_labels = np.array(query_input.get("labels", []), dtype=np.float32)
            if _cached_q_edges is not None:
                _q_edges = (_q_rows, _q_cols)
            else:
                _q_edges = [tuple(e) for e in query_input.get("edges", [])]
            root = cs_size.index(max(cs_size))
            layers = self.bfs_layers(_q_edges, root)

            query_adj = self.generate_query_adj(_q_edges, n_query)
            query_generator = self.query_flow(query_adj, q_labels, layers)

            adj = self.generate_adjacency_matrix(g_edges, candidates_size)
            data_generator = self.data_flow(q_labels, g_nodes, layers, root, adj)

            pred_counts, _ = self.model(query_generator, data_generator, self.torch_device)
            print(f"[FlowSC._forward_count_bypass_g2_extension] done, prediction={float(pred_counts.detach().cpu().view(-1)[0].item())}")
            return float(pred_counts.detach().cpu().view(-1)[0].item())
        except Exception as _e:
            import traceback
            print(f"[FlowSC._forward_count_bypass_g2_extension] exception: {_e}")
            traceback.print_exc()
            return 0.0

    def _compute_encoder_output_g2_extension(self, graph, query_graph, added_vertices, added_edges):
        """
        G2 扩展路径：复用 G 的 filter 输出 + 扩展新顶点/边，再走 encoder 获取 embedding。
        """
        try:
            n_query = int(query_graph.get("num_vertices", 0))
            n_g = int(graph.get("num_vertices", 0))
            if n_query == 0 or n_g == 0:
                print(f"[FlowSC._compute_encoder_output_g2_extension] empty query/graph, returning None")
                return None

            # 1. 扩展 G 的 filter 输出 → 得到 G2 的等效 filter 输出
            # 优先用缓存的 q_edges (rows, cols 二元组)，保持与 G path 一致
            _cached_q_edges = self._cached_g_filter_output.get("q_edges", None) if self._cached_g_filter_output else None
            if _cached_q_edges is not None:
                _q_rows, _q_cols = list(_cached_q_edges[0]), list(_cached_q_edges[1])
                _query_edges_for_extend = [
                    (int(_q_rows[i]), int(_q_cols[i]))
                    for i in range(len(_q_rows))
                ]
            else:
                _query_edges_for_extend = [
                    tuple((int(e[0]), int(e[1])))
                    for e in (query_graph.get("edges", []) or [])
                ]
            g2_filter = self._extend_filter_output_for_G2(
                self._cached_g_filter_output,
                added_vertices,
                added_edges,
                n_query,
                query_edges=_query_edges_for_extend,
            )

            cs_size = g2_filter["cs_size"]
            candidates_size = g2_filter["candidates_size"]
            g_nodes = g2_filter["g_nodes"]
            g_edges = g2_filter["g_edges"]

            # 2. 后续与正常 filter 路径一致
            # 优先用缓存的 q_labels / q_edges (rows, cols)，保持与 G path 完全一致
            _cached_q_labels = self._cached_g_filter_output.get("q_labels", None) if self._cached_g_filter_output else None
            if _cached_q_labels is not None:
                q_labels = np.asarray(_cached_q_labels, dtype=np.float32)
            else:
                q_labels = np.array(query_graph.get("labels", []), dtype=np.float32)
            if _cached_q_edges is not None:
                _q_edges = (_q_rows, _q_cols)
            else:
                _q_edges = [tuple(e) for e in query_graph.get("edges", [])]
            root = cs_size.index(max(cs_size))
            layers = self.bfs_layers(_q_edges, root)

            query_adj = self.generate_query_adj(_q_edges, n_query)
            query_generator = self.query_flow(query_adj, q_labels, layers)

            adj = self.generate_adjacency_matrix(g_edges, candidates_size)
            data_generator = self.data_flow(q_labels, g_nodes, layers, root, adj)

            # 调用 model.encoder() 获取 embedding
            g_x, q_x = self.model.encoder(query_generator, data_generator, self.torch_device)

            g_emb = g_x.detach().cpu().numpy()
            q_emb = q_x.detach().cpu().numpy()
            g_pooled = np.mean(g_emb, axis=0)
            q_pooled = np.mean(q_emb, axis=0)
            embedding = np.concatenate([g_pooled, q_pooled]).astype(np.float32)

            print(f"[FlowSC._compute_encoder_output_g2_extension] done, embedding shape={embedding.shape}")
            return embedding
        except Exception as _e:
            import traceback
            print(f"[FlowSC._compute_encoder_output_g2_extension] exception: {_e}")
            traceback.print_exc()
            return None

    def _forward_count_bypass(self, data_input, query_input) -> float:
        """
        跳过 C++ filter，直接用完整图走 encoder + prediction head。

        完全不跑 GraphPairs / C++ filter，直接从 data_input / query_input
        字典提取顶点和边，构造 generator，走完整 model（encoder + prediction head）。
        
        bypass 模式的关键：按照查询的 BFS 层结构，用数据图的完整顶点集合
        构造 g_nodes，使得 data_flow 能够正常迭代。

        G2 扩展路径：如果 data_input 包含 _added_vertices 和 _added_edges，
        则复用 G 的 filter 输出并扩展新顶点/边，再走 encoder + prediction head。
        """
        data_input = ensure_graph_dict(data_input)
        query_input = ensure_graph_dict(query_input)

        # 检查是否走 G2 扩展路径
        g2_added_vertices = data_input.get("_added_vertices", None)
        g2_added_edges = data_input.get("_added_edges", None)

        if (g2_added_vertices is not None and g2_added_edges is not None
                and self._cached_g_filter_output is not None):
            # 走 G2 扩展路径
            return self._forward_count_bypass_g2_extension(
                data_input, query_input, g2_added_vertices, g2_added_edges
            )

        # ---- 原 bypass 逻辑（保留作为兜底）----
        try:
            _n_q = int(query_input.get("num_vertices", 0))
            _n_g = int(data_input.get("num_vertices", 0))
            if _n_q == 0 or _n_g == 0:
                print(f"[FlowSC._forward_count_bypass] empty graph/query, returning 0.0")
                return 0.0

            # query 特征
            _q_labels = np.array(query_input.get("labels", []), dtype=np.float32)
            _q_edges = [tuple(e) for e in query_input.get("edges", [])]

            # BFS layers for query
            _root = 0
            try:
                _layers = self.bfs_layers(_q_edges, _root)
            except Exception:
                _layers = {0: list(range(_n_q))}
                for _lv in range(1, _n_q):
                    _layers[_lv] = [_lv]

            # 构建 bypass 模式的 g_nodes：
            # 策略：将所有数据图顶点放入第 0 层（根节点候选），
            # 第 1 层及以后放入第 0 层顶点的邻居
            _node_cluster = {0: list(range(_n_g))}  # 根节点候选 = 所有顶点
            
            # 构建数据图的邻居表
            _g_edges_full = [tuple(e) for e in data_input.get("edges", [])]
            _all_neighbors = {i: set() for i in range(_n_g)}
            for u, v in _g_edges_full:
                if u < _n_g and v < _n_g:
                    _all_neighbors[u].add(v)
                    _all_neighbors[v].add(u)
            
            # 第 1 层及以后：放入所有邻居（简单策略）
            _other_layer_nodes = set()
            for _n in range(_n_g):
                _other_layer_nodes.update(_all_neighbors.get(_n, set()))
            
            for _depth in range(1, len(_layers)):
                _node_cluster[_depth] = list(range(_n_g))  # 所有顶点
            
            _q_rows = [e[0] for e in _q_edges]
            _q_cols = [e[1] for e in _q_edges]
            _q_adj = self.generate_query_adj((_q_rows, _q_cols), _n_q)
            _q_gen = self.query_flow(_q_adj, _q_labels, _layers)

            # 完整数据图的邻接矩阵
            _g_rows = [e[0] for e in _g_edges_full]
            _g_cols = [e[1] for e in _g_edges_full]
            _adj_full = self.generate_adjacency_matrix((_g_rows, _g_cols), _n_g)
            _d_gen = self.data_flow(_q_labels, _node_cluster, _layers, _root, _adj_full)

            pred_counts, _ = self.model(_q_gen, _d_gen, self.torch_device)
            _result = float(pred_counts.detach().cpu().view(-1)[0].item())
            print(f"[FlowSC._forward_count_bypass] done, prediction={_result}")
            return _result

        except Exception as _e:
            import traceback
            print(f"[FlowSC._forward_count_bypass] exception: {_e}")
            traceback.print_exc()
            return 0.0

    def _compute_encoder_output(self, graph, query_graph, bypass_filter=False):
        """
        FlowSC 共享辅助方法：构造 generator 并调用 model.encoder。

        参数 bypass_filter：
            - False（默认）：走完整流程，通过 C++ filter 得到 g_nodes/g_edges。
              用于解释过程中的实际预测，此时数据图已经过初始过滤。
            - True：跳过 C++ filter，直接用扰动图的完整边结构构造 generator。
              用于校准可信域时对无关边扰动图产生有差异的 embedding，
              因为无关边扰动本身不应影响计数，但会改变图结构送入 encoder。

        返回拼接后的 (g_pooled || q_pooled) numpy 向量，
        失败 / 无候选时返回 None。
        """
        import traceback as _tb
        import hashlib as _hl
        # 诊断日志：写到固定 log 文件，绕过 stdout 缓冲
        _diag_log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test_flowsc_embedding.log")
        _diag_log = os.path.abspath(_diag_log)

        def print(msg):
            try:
                with open(_diag_log, "a", encoding="utf-8") as _f:
                    _f.write(msg + "\n")
            except Exception:
                pass

        print(f"[FlowSC._compute_encoder_output] ENTRY, bypass_filter={bypass_filter}, graph edges={graph['num_edges']}")

        # 调试：确保这是 bypass_filter=True 的调用
        if bypass_filter:
            print(f"[FlowSC._compute_encoder_output] CONFIRMED BYPASS mode!")
        else:
            print(f"[FlowSC._compute_encoder_output] NORMAL mode")

        # ---- 路径A：bypass filter，检查是否走 G2 扩展路径 ----
        if bypass_filter:
            # 检查是否走 G2 扩展路径
            g2_added_vertices = graph.get("_added_vertices", None)
            g2_added_edges = graph.get("_added_edges", None)

            if (g2_added_vertices is not None and g2_added_edges is not None
                    and self._cached_g_filter_output is not None):
                # 走 G2 扩展路径
                print(f"[FlowSC._compute_encoder_output] BYPASS G2 extension mode")
                return self._compute_encoder_output_g2_extension(
                    graph, query_graph, g2_added_vertices, g2_added_edges
                )

            # ---- 原 bypass 逻辑（保留作为兜底）----
            print(f"[FlowSC._compute_encoder_output] BYPASS mode: directly using full graph, no GraphPairs/C++ filter")
            try:
                _n_q_raw = query_graph.get("num_vertices", 0)
                _n_g_raw = graph.get("num_vertices", 0)
                print(f"[DEBUG] _compute_encoder_output BYPASS: _n_q_raw={_n_q_raw} (type={type(_n_q_raw)}), _n_g_raw={_n_g_raw} (type={type(_n_g_raw)})")
                _n_q = int(_n_q_raw)
                _n_g = int(_n_g_raw)
                if _n_q == 0 or _n_g == 0:
                    print(f"[FlowSC._compute_encoder_output] BYPASS: empty query/graph, returning None")
                    return None

                # 直接从 query_graph dict 提取特征（不经过 GraphPairs）
                _q_labels = np.array(query_graph.get("labels", []), dtype=np.float32)
                _q_edges_raw = query_graph.get("edges", [])
                _q_edges = [tuple(e) for e in _q_edges_raw]

                # BFS layers：用 query edges 找根节点和层次结构
                _root = 0
                try:
                    _layers = self.bfs_layers(_q_edges, _root)
                except Exception:
                    _layers = {0: list(range(_n_q))}
                    for _lv in range(1, _n_q):
                        _layers[_lv] = [_lv]

                # generate_query_adj 期望 (rows, cols) 格式
                _q_rows = [e[0] for e in _q_edges]
                _q_cols = [e[1] for e in _q_edges]
                _q_adj = self.generate_query_adj((_q_rows, _q_cols), _n_q)
                _q_gen = self.query_flow(_q_adj, _q_labels, _layers)

                # 完整数据图（bypass filter，用所有顶点和边）
                # 注意：graph 来自 _make_graph_with_original_ids，edges 已经是 [(u,v), ...] 格式
                _g_nodes_full = [[i for i in range(_n_g)]]
                _g_edges_full = [tuple(e) for e in graph.get("edges", [])]
                # generate_adjacency_matrix 期望 (rows, cols) 格式
                _g_rows = [e[0] for e in _g_edges_full]
                _g_cols = [e[1] for e in _g_edges_full]
                _adj_full = self.generate_adjacency_matrix((_g_rows, _g_cols), _n_g)
                _d_gen = self.data_flow(_q_labels, _g_nodes_full, _layers, _root, _adj_full)

                # 调用 model.encoder() 直接获取 embedding
                print(f"[FlowSC._compute_encoder_output] BYPASS: calling model.encoder() with n_g={_n_g}, n_q={_n_q}")
                _g_x, _q_x = self.model.encoder(_q_gen, _d_gen, self.torch_device)
                print(f"[FlowSC._compute_encoder_output] BYPASS: encoder returned g_x={_g_x.shape}, q_x={_q_x.shape}")
                
                # 计算 pooling 后的 embedding
                _g_emb = _g_x.detach().cpu().numpy()
                _q_emb = _q_x.detach().cpu().numpy()
                _g_pooled = np.mean(_g_emb, axis=0)
                _q_pooled = np.mean(_q_emb, axis=0)
                _embedding = np.concatenate([_g_pooled, _q_pooled]).astype(np.float32)
                print(f"[FlowSC._compute_encoder_output] BYPASS: done, embedding shape={_embedding.shape}")
                return _embedding
            except Exception as _e:
                import traceback as _tb
                print(f"[FlowSC._compute_encoder_output] BYPASS exception: {_e}")
                _tb.print_exc()
                return None

        # ---- 路径B：正常流程，走 C++ filter ----
        dataset_name, query_size, root_path, groundtruth_path, split_file = (
            self.build_tmp_dataset(graph, query_graph)
        )

        dataset = self.make_graph_pairs_dataset(
            dataset_name,
            query_size,
            root_path,
            groundtruth_path,
            split_file,
        )

        dataset.mode = "test"
        dataset.test_idx_batches = [[0]]
        dataset.num_test_batches = 1

        test_data = DataLoader(
            dataset,
            shuffle=False,
            num_workers=0,
            collate_fn=_collate_,
        )

        with torch.no_grad():
            for i, (g_info, q_info, c_info, n_info) in enumerate(test_data):
                cs_size, candidates_size, g_nodes, g_edges = g_info[0][0]
                q_vertices, q_labels, q_degrees, q_edges = q_info[0][0]

                no_valid_candidate = (
                    candidates_size <= 0
                    or len(cs_size) == 0
                    or any(int(size) <= 0 for size in cs_size)
                )
                if no_valid_candidate:
                    return None

                try:
                    root = cs_size.index(max(cs_size))
                    layers = self.bfs_layers(q_edges, root)

                    query_adj = self.generate_query_adj(q_edges, len(q_vertices))
                    query_generator = self.query_flow(query_adj, q_labels, layers)

                    adj = self.generate_adjacency_matrix(g_edges, candidates_size)
                    data_generator = self.data_flow(
                        q_labels, g_nodes, layers, root, adj
                    )

                    g_x, q_x = self.model.encoder(
                        query_generator,
                        data_generator,
                        self.torch_device,
                    )

                    g_emb = g_x.detach().cpu().numpy()
                    q_emb = q_x.detach().cpu().numpy()

                    g_pooled = np.mean(g_emb, axis=0)
                    q_pooled = np.mean(q_emb, axis=0)

                    embedding = np.concatenate([g_pooled, q_pooled])
                    return embedding.astype(np.float32)

                except Exception as e:
                    return None

        return None
    def get_embedding(self, graph, query_graph, bypass_filter=False):
        """
        返回 FlowSC 模型内部的 encoder 输出作为 embedding。

        Flow_Learner.forward() 的结构：
            g_x, q_x = self.encoder(query_generator, data_generator, device)
            pred = self.prediction(q_x, g_x)

        这里返回 g_x（数据图 embedding）和 q_x（查询图 embedding）的拼接，
        这才是模型真正用来做预测的 hidden representation。

        不参与模型预测，只用于 trust region。

        参数 bypass_filter：
            - False（默认）：走完整流程，用于解释过程中的实际预测。
            - True：跳过 C++ filter，用于校准时对扰动图产生有差异的 embedding。
        """
        import torch

        graph = ensure_graph_dict(graph)
        query_graph = ensure_graph_dict(query_graph)

        try:
            emb = self._compute_encoder_output(graph, query_graph, bypass_filter=bypass_filter)
            return emb
        except Exception as e:
            import traceback
            print(f"[ERROR] FlowSC get_embedding failed: {e}")
            traceback.print_exc()
            return None


# ---------------------------------------------------------------------
# Placeholder adapters for selected counting models
# ---------------------------------------------------------------------
#
# 下面这些类先提供统一入口和清晰报错。
# 后续你每改好一个模型训练脚本和 checkpoint 保存格式，
# 我们只需要补对应类的 load_model() 和 forward_count()。
#
# 这样做的好处：
#   1. FlowSC 当前可用逻辑不受影响；
#   2. build_counting_model_adapter 已经支持所有计划中的模型名；
#   3. 后续解释代码无需再改，只补 adapter 内部实现。
# ---------------------------------------------------------------------

class DeSCoAdapter(
    BaseSubgraphCountingAdapter
):
    """
    DeSCo 统一解释调用接口。

    checkpoint_path 指向：
        checkpoints/DeSCo/.../manifest.json
    """

    def __init__(
        self,
        checkpoint_path=None,
        device="cpu",
    ):
        self.project_root = (
            _PROJECT_ROOT
        )

        self.desco_root = (
            os.path.join(
                self.project_root,
                "models",
                "DeSCo",
            )
        )

        if self.desco_root not in sys.path:
            sys.path.insert(
                0,
                self.desco_root,
            )

        if checkpoint_path is None:
            checkpoint_path = (
                os.path.join(
                    self.project_root,
                    "checkpoints",
                    "DeSCo",
                    "manifest.json",
                )
            )

        super().__init__(
            checkpoint_path=(
                checkpoint_path
            ),
            device=device,
            project_root=(
                self.project_root
            ),
            model_name="DeSCo",
        )

    def load_model(
        self,
        checkpoint_path,
    ):
        if not os.path.isfile(
            checkpoint_path
        ):
            raise FileNotFoundError(
                f"DeSCo manifest not found: "
                f"{checkpoint_path}"
            )

        from subgraph_counting.inference import DeSCoPredictor

        return DeSCoPredictor(
            manifest_path=(
                checkpoint_path
            ),
            device=str(
                self.torch_device
            ),
        )

    def convert_graph(
        self,
        graph,
    ):
        return ensure_graph_dict(
            graph
        )

    def forward_count(
        self,
        data_input,
        query_input,
    ) -> float:
        return (
            self.model
            .predict_graph_dict(
                data_graph=data_input,
                query_graph=query_input,
                use_gossip=True,
            )
        )


class LSSAdapter(BaseSubgraphCountingAdapter):
    """
    LSS freq/freq checkpoint adapter。

    解释器输入完整数据图和查询图；
    adapter 每次根据当前数据图重建 LSS frequency sketch。
    """

    def __init__(
        self,
        checkpoint_path=None,
        device="cpu",
    ):
        self.project_root = _PROJECT_ROOT

        self.lss_root = os.path.join(
            self.project_root,
            "models",
            "LSS",
        )

        if self.lss_root not in sys.path:
            sys.path.insert(
                0,
                self.lss_root,
            )

        from cardnet import CardNet

        from train_counting import (
            build_frequency_stats_from_graph_dict,
            make_lss_inputs_from_graph_dict,
        )

        self.CardNet = CardNet

        self.build_frequency_stats_from_graph_dict = (
            build_frequency_stats_from_graph_dict
        )

        self.make_lss_inputs_from_graph_dict = (
            make_lss_inputs_from_graph_dict
        )

        super().__init__(
            checkpoint_path=checkpoint_path,
            device=device,
            project_root=self.project_root,
            model_name="LSS",
        )

    @staticmethod
    def _load_checkpoint(
        checkpoint_path,
        device,
    ):
        """
        兼容新旧 PyTorch 的 torch.load 参数。
        """
        try:
            return torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=False,
            )
        except TypeError:
            return torch.load(
                checkpoint_path,
                map_location=device,
            )

    def load_model(
        self,
        checkpoint_path,
    ):
        checkpoint = self._load_checkpoint(
            checkpoint_path,
            self.torch_device,
        )

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "LSS checkpoint must be a dict "
                "saved by models/LSS/train_counting.py."
            )

        required = {
            "model_state_dict",
            "model_args",
            "stats",
        }

        missing = sorted(
            required - set(checkpoint)
        )

        if missing:
            raise KeyError(
                f"LSS checkpoint is missing keys: "
                f"{missing}"
            )

        embed_type = str(
            checkpoint.get(
                "embed_type",
                "freq",
            )
        ).lower()

        edge_embed_type = str(
            checkpoint.get(
                "edge_embed_type",
                "freq",
            )
        ).lower()

        if embed_type != "freq":
            raise NotImplementedError(
                "The current LSS adapter supports "
                "only embed_type=freq."
            )

        if edge_embed_type != "freq":
            raise NotImplementedError(
                "The current LSS adapter supports "
                "only edge_embed_type=freq."
            )

        self.lss_checkpoint = checkpoint
        self.lss_stats = checkpoint["stats"]

        self.lss_k = int(
            checkpoint.get("k", 3)
        )

        self.lss_model_args = SimpleNamespace(
            **checkpoint["model_args"]
        )

        model = self.CardNet(
            self.lss_model_args,
            int(
                self.lss_stats[
                    "num_node_feat"
                ]
            ),
            int(
                self.lss_stats[
                    "num_edge_feat"
                ]
            ),
        ).to(self.torch_device)

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        model.eval()
        return model

    def convert_graph(
        self,
        graph,
    ):
        return ensure_graph_dict(
            graph
        )

    def _forward_lss(
        self,
        query_graph,
        current_stats,
    ):
        """
        共享的 LSS 前向。

        普通预测和 soft edge-mask 预测都调用这里。
        """
        (
            decomp_x,
            decomp_edge_index,
            decomp_edge_attr,
        ) = self.make_lss_inputs_from_graph_dict(
            query_graph=query_graph,
            stats=current_stats,
            k=self.lss_k,
            device=self.torch_device,
        )

        log_prediction, _ = self.model(
            decomp_x,
            decomp_edge_index,
            decomp_edge_attr,
        )

        log_prediction = torch.clamp(
            log_prediction.reshape(()),
            min=-60.0,
            max=60.0,
        )

        # LSS 训练目标是 log2(count)，
        # 因此推理时还原为 count。
        return torch.pow(
            log_prediction.new_tensor(2.0),
            log_prediction,
        )

    def forward_count(
        self,
        data_input,
        query_input,
    ) -> float:
        """
        完整硬图预测。

        data_input 可以是原图，也可以是删除部分边后的图。
        """
        current_stats = (
            self.build_frequency_stats_from_graph_dict(
                graph=data_input,
                reference_stats=self.lss_stats,
            )
        )

        with torch.no_grad():
            prediction = self._forward_lss(
                query_graph=query_input,
                current_stats=current_stats,
            )

        return float(
            prediction.detach().cpu().item()
        )


class NeurSCAdapter(BaseSubgraphCountingAdapter):
    """
    NeurSC 统一解释适配器。

    支持：
        basic
            -> BasicCountNet
            -> NeurSC-I

        attentive
            -> AttentiveCountNet
            -> NeurSC-D

        wasserstein
            -> 使用经过 Wasserstein
               discriminator 训练后的
               AttentiveCountNet
            -> 完整 NeurSC

    注意：
        Wasserstein discriminator
        只参与训练，不参与推理。
    """

    def __init__(
        self,
        checkpoint_path=None,
        device="cpu",
    ):
        self.project_root = _PROJECT_ROOT

        self.neursc_root = os.path.join(
            self.project_root,
            "models",
            "NeurSC",
        )

        self.tmp_root = os.path.join(
            self.project_root,
            "tmp",
            "NeurSC_adapter_tmp",
        )

        self.gql_binary = os.path.join(
            self.neursc_root,
            "filter_neursc",
            "build",
            "matching",
            "SubgraphMatching.out",
        )

        if not os.path.isfile(
            self.gql_binary
        ):
            raise FileNotFoundError(
                "NeurSC GQL binary not found: "
                f"{self.gql_binary}. "
                "Please compile the NeurSC "
                "C++ filter first."
            )

        os.makedirs(
            self.tmp_root,
            exist_ok=True,
        )

        # 使用 package 导入，避免和 FlowSC 的
        # model.py / utils.py 发生重名冲突。
        from models.NeurSC.model import (
            BasicCountNet,
            AttentiveCountNet,
        )

        from models.NeurSC.filtering import (
            Filtering,
        )

        from models.NeurSC.preprocess import (
            SampleSubgraph,
        )

        from models.NeurSC.utils import (
            generate_features,
            load_g_graph,
            load_p_data,
            preprocess_data_edge,
            preprocess_query2data,
        )

        self.BasicCountNet = BasicCountNet
        self.AttentiveCountNet = (
            AttentiveCountNet
        )
        self.Filtering = Filtering
        self.SampleSubgraph = SampleSubgraph

        self.generate_features = (
            generate_features
        )

        self.load_g_graph = load_g_graph
        self.load_p_data = load_p_data

        self.preprocess_data_edge = (
            preprocess_data_edge
        )

        self.preprocess_query2data = (
            preprocess_query2data
        )

        super().__init__(
            checkpoint_path=checkpoint_path,
            device=device,
            project_root=self.project_root,
            model_name="NeurSC",
        )

    def load_model(
        self,
        checkpoint_path,
    ):
        checkpoint = load_torch_checkpoint(
            checkpoint_path,
            self.torch_device,
        )

        if (
            isinstance(checkpoint, dict)
            and "model_state_dict"
            in checkpoint
        ):
            state_dict = checkpoint[
                "model_state_dict"
            ]

            checkpoint_args = checkpoint.get(
                "args",
                {},
            )

        else:
            state_dict = checkpoint
            checkpoint_args = {}

        if hasattr(
            checkpoint_args,
            "__dict__",
        ):
            checkpoint_args = vars(
                checkpoint_args
            )

        if not isinstance(
            checkpoint_args,
            dict,
        ):
            checkpoint_args = {}

        self.in_feat = int(
            checkpoint_args.get(
                "in_feat",
                64,
            )
        )

        self.hidden_dim = int(
            checkpoint_args.get(
                "hidden_dim",
                128,
            )
        )

        self.out_dim = int(
            checkpoint_args.get(
                "out_dim",
                64,
            )
        )

        self.pooling_method = (
            checkpoint_args.get(
                "pooling_method",
                "sumpool",
            )
        )

        self.model_variant = str(
            checkpoint_args.get(
                "model_name",
                "basic",
            )
        ).lower()

        if self.model_variant == "basic":

            model = self.BasicCountNet(
                self.in_feat,
                self.hidden_dim,
                self.hidden_dim,
                self.out_dim,
                self.pooling_method,
            )

        elif self.model_variant in {
            "attentive",
            "wasserstein",
        }:

            model = self.AttentiveCountNet(
                self.in_feat,
                self.hidden_dim,
                self.hidden_dim,
                self.out_dim,
                self.pooling_method,
            )

        else:
            raise ValueError(
                "Unsupported NeurSC "
                f"checkpoint variant: "
                f"{self.model_variant}"
            )

        model = model.to(
            self.torch_device
        )

        # 兼容 DataParallel 保存的 module.xxx key。
        if any(
            str(key).startswith("module.")
            for key in state_dict.keys()
        ):
            state_dict = {
                (
                    key[7:]
                    if str(key).startswith(
                        "module."
                    )
                    else key
                ): value
                for key, value
                in state_dict.items()
            }

        model.load_state_dict(
            state_dict,
            strict=True,
        )

        model.eval()

        return model

    def convert_graph(
        self,
        graph,
    ):
        return ensure_graph_dict(graph)

    def _prepare_neursc_inputs(
        self,
        data_graph,
        query_graph,
        bypass_filter: bool = False,
    ):
        """
        运行一次 NeurSC 的离散预处理。

        参数 bypass_filter：
            - False（默认）：走 C++ filter。用于解释过程中的实际预测。
            - True：跳过 C++ filter，用完整图作为候选子图。
              用于校准场景，让扰动图 G2 的无关边被包含进来。

        返回：
            query_graph_info
            subgraphs

        subgraphs 是 SampleSubgraph 返回的六元组；
        没有候选子图时为 None。
        """
        data_graph = ensure_graph_dict(
            data_graph
        )

        query_graph = ensure_graph_dict(
            query_graph
        )

        with tempfile.TemporaryDirectory(
            prefix="predict_",
            dir=self.tmp_root,
        ) as tmp_dir:

            data_graph_path = os.path.join(
                tmp_dir,
                "data.graph",
            )

            query_graph_path = os.path.join(
                tmp_dir,
                "query.graph",
            )

            write_graph_file(
                data_graph,
                data_graph_path,
                with_degree=True,
            )

            write_graph_file(
                query_graph,
                query_graph_path,
                with_degree=True,
            )

            data_graph_info = (
                self.load_g_graph(
                    data_graph_path
                )
            )

            query_graph_info = (
                self.load_p_data(
                    query_graph_path
                )
            )

            filter_model = self.Filtering(
                query_graph_info,
                data_graph_info,
            )

            sampler = self.SampleSubgraph(
                query_graph_info,
                data_graph_info,
            )

            (
                candidates,
                candidate_count,
                induced_subgraph_list,
                neighbor_offset,
                candidate_info,
            ) = filter_model.flowsc_cpp_GQL(
                query_graph_file=(
                    query_graph_path
                ),
                data_graph_file=(
                    data_graph_path
                ),
                gql_binary=self.gql_binary,
            )

            query_vertex_num = len(
                query_graph_info[0]
            )

            # bypass_filter=True：跳过 C++ filter，用完整图作为候选子图
            if bypass_filter:
                print("[NeurSC._prepare_neursc_inputs] BYPASS: using full graph as candidate subgraph")
                # 用 data_graph_info 中所有顶点作为候选（包装成嵌套列表格式）
                all_vertices = list(data_graph_info[0])
                subgraphs = sampler.find_subgraph_induced(
                    candidates=[all_vertices]  # 包装成 [all_vertices] 格式
                )
                return (
                    query_graph_info,
                    subgraphs,
                    None,
                )

            no_valid_candidate = (
                not candidates
                or 0 in candidate_count
                or len(candidates)
                < query_vertex_num
            )

            if no_valid_candidate:
                return (
                    query_graph_info,
                    None,
                    candidate_info,
                )

            subgraphs = (
                sampler.load_induced_subgraph(
                    candidates,
                    induced_subgraph_list,
                    neighbor_offset,
                )
            )

            return (
                query_graph_info,
                subgraphs,
                candidate_info,
            )

    def forward_count(
        self,
        data_input,
        query_input,
        bypass_filter: bool = False,
    ) -> float:
        (
            query_graph_info,
            subgraphs,
            candidate_info,
        ) = self._prepare_neursc_inputs(
            data_input,
            query_input,
            bypass_filter=bypass_filter,
        )

        if subgraphs is None:
            return 0.0

        single_feat_dim = (
            self.in_feat // 4
        )

        query_feat = (
            self.generate_features(
                query_graph_info,
                single_feat_dim,
            ).to(
                self.torch_device
            )
        )

        query_edge_list = torch.tensor(
            query_graph_info[3],
            dtype=torch.long,
            device=self.torch_device,
        )

        (
            new_vertices,
            new_v_label,
            new_degree,
            new_edges,
            new_e_label,
            new_v_neigh,
        ) = subgraphs

        total_prediction = torch.zeros(
            (),
            dtype=torch.float32,
            device=self.torch_device,
        )

        with torch.no_grad():
            for index in range(
                len(new_vertices)
            ):
                subgraph_info = [
                    new_vertices[index],
                    new_v_label[index],
                    new_degree[index],
                    new_edges[index],
                    new_e_label[index],
                    new_v_neigh[index],
                ]

                subgraph_feat = (
                    self.generate_features(
                        subgraph_info,
                        single_feat_dim,
                    ).to(
                        self.torch_device
                    )
                )

                data_edge_list = torch.tensor(
                    self.preprocess_data_edge(
                        subgraph_info[0],
                        subgraph_info[3],
                    ),
                    dtype=torch.long,
                    device=self.torch_device,
                )

                if self.model_variant == "basic":

                    pred, _ = self.model(
                        query_feat,
                        subgraph_feat,
                        query_edge_list,
                        data_edge_list,
                    )
                    component_prediction = pred.reshape(-1)[0]

                else:

                    query2data_edge_list = (
                        torch.tensor(
                            self.preprocess_query2data(
                                subgraph_info[0],
                                candidate_info,
                            ),
                            dtype=torch.long,
                            device=self.torch_device,
                        )
                    )

                    (
                        pred_count,
                        _,
                        _,
                    ) = self.model(
                        query_feat,
                        subgraph_feat,
                        query_edge_list,
                        data_edge_list,
                        query2data_edge_list,
                    )

                    component_prediction = (
                        pred_count
                        .reshape(-1)[0]
                    )

                total_prediction = (
                    total_prediction
                    + component_prediction
                )

        return float(
            total_prediction
            .detach()
            .cpu()
            .item()
        )

    def get_embedding(self, graph, query_graph, bypass_filter=False):
        """
        NeurSC 可信域验证使用。

        对于 AttentiveCountNet（attentive/wasserstein），返回模型内部真正的
        hidden representation: out_query_x 和 out_data_x 的拼接。

        对于 BasicCountNet（basic），由于模型不暴露 hidden representation，
        返回 None，由调用方处理。

        bypass_filter 参数：NeurSC 不使用 C++ filter，
        该参数仅用于 API 一致性，传入后忽略。
        """
        # BasicCountNet 不暴露 hidden representation
        if self.model_variant == "basic":
            return None

        graph = ensure_graph_dict(graph)
        query_graph = ensure_graph_dict(query_graph)

        try:
            # 复用 forward_count 中的数据准备逻辑
            (
                query_graph_info,
                subgraphs,
                candidate_info,
            ) = self._prepare_neursc_inputs(graph, query_graph, bypass_filter=bypass_filter)

            if subgraphs is None or len(subgraphs[0]) == 0:
                return None

            single_feat_dim = self.in_feat // 4

            # 生成 query 特征
            query_feat = self.generate_features(
                query_graph_info, single_feat_dim
            ).to(self.torch_device)

            query_edge_list = torch.tensor(
                query_graph_info[3],
                dtype=torch.long,
                device=self.torch_device,
            )

            (
                new_vertices,
                new_v_label,
                new_degree,
                new_edges,
                new_e_label,
                new_v_neigh,
            ) = subgraphs

            # 收集所有子图的 embedding 并平均
            all_query_embs = []
            all_data_embs = []

            with torch.no_grad():
                for index in range(len(new_vertices)):
                    subgraph_info = [
                        new_vertices[index],
                        new_v_label[index],
                        new_degree[index],
                        new_edges[index],
                        new_e_label[index],
                        new_v_neigh[index],
                    ]

                    subgraph_feat = self.generate_features(
                        subgraph_info, single_feat_dim
                    ).to(self.torch_device)

                    data_edge_list = torch.tensor(
                        self.preprocess_data_edge(
                            subgraph_info[0],
                            subgraph_info[3],
                        ),
                        dtype=torch.long,
                        device=self.torch_device,
                    )

                    query2data_edge_list = torch.tensor(
                        self.preprocess_query2data(
                            subgraph_info[0],
                            candidate_info,
                        ),
                        dtype=torch.long,
                        device=self.torch_device,
                    )

                    # 调用模型获取 hidden representation
                    # 对于 AttentiveCountNet，forward 返回 (pred, out_query_x, out_data_x)
                    _, out_query_x, out_data_x = self.model(
                        query_feat,
                        subgraph_feat,
                        query_edge_list,
                        data_edge_list,
                        query2data_edge_list,
                    )

                    # out_query_x: (num_vertices, embedding_dim)
                    # out_data_x: (num_vertices, embedding_dim)
                    query_emb = torch.mean(out_query_x, dim=0)
                    data_emb = torch.mean(out_data_x, dim=0)

                    all_query_embs.append(query_emb.cpu().numpy())
                    all_data_embs.append(data_emb.cpu().numpy())

            # 跨子图平均
            avg_query_emb = np.mean(all_query_embs, axis=0)
            avg_data_emb = np.mean(all_data_embs, axis=0)

            # 拼接 query embedding 和 data embedding
            embedding = np.concatenate([avg_query_emb, avg_data_emb])
            return embedding.astype(np.float32)

        except Exception:
            # 出错时返回 None，让调用方跳过 embedding 距离检查
            return None


class NSICAdapter(BaseSubgraphCountingAdapter):
    """
    NeuralSubgraphCounting / NSIC adapter.

    预期最终 checkpoint:
        checkpoints/NSIC.pt

    这个模型目录名建议保持：
        models/NeuralSubgraphCounting/
    """

    def __init__(self, checkpoint_path=None, device="cpu"):
        self.project_root = _PROJECT_ROOT
        self.nsic_root = os.path.join(self.project_root, "models", "NeuralSubgraphCounting")
        self.nsic_src_root = os.path.join(self.nsic_root, "src")

        for p in [self.nsic_root, self.nsic_src_root]:
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        super().__init__(
            checkpoint_path=checkpoint_path,
            device=device,
            project_root=self.project_root,
            model_name="NSIC",
        )

    def load_model(self, checkpoint_path):
        raise NotImplementedError(
            "NSICAdapter.load_model is not implemented yet. "
            "After NeuralSubgraphCounting training script is adapted to save checkpoints/NSIC.pt, "
            "implement model construction and state_dict loading here."
        )

    def convert_graph(self, graph):
        return ensure_graph_dict(graph)

    def forward_count(self, data_input, query_input) -> float:
        raise NotImplementedError(
            "NSICAdapter.forward_count is not implemented yet. "
            "Need to call NeuralSubgraphCounting's original inference pipeline here."
        )


# ---------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------

def build_counting_model_adapter(
    model_name: str,
    checkpoint_path: str = None,
    device: str = "cpu",
):
    """
    构造统一 counting model adapter。

    支持模型名：
        FlowSC
        DeSCo
        LSS
        NeurSC
        NSIC / NeuralSubgraphCounting
    """
    raw_name = model_name
    name = model_name.lower().replace("-", "_")

    if name == "flowsc":
        return FlowSCAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name == "desco":
        return DeSCoAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name in {"lss", "alss"}:
        return LSSAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name == "neursc":
        return NeurSCAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name in {
        "nsic",
        "neuralsubgraphcounting",
        "neural_subgraph_counting",
        "neural_subgraph_counting_master",
    }:
        return NSICAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    raise ValueError(
        f"unknown model_name: {raw_name}. "
        "Supported names: FlowSC, DeSCo, LSS, NeurSC, NSIC/NeuralSubgraphCounting."
    )