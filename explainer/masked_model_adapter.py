# -*- coding: utf-8 -*-

"""
不同子图计数模型的可微 edge-mask adapter。

普通 predict / predict_without_edges 由
model_adapter.py 中的模型 adapter 实现。

本文件只实现梯度边筛选所需的：

    forward_count_with_edge_mask(...)
"""

import os
import sys
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader


_THIS_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

_PROJECT_ROOT = os.path.abspath(
    os.path.join(_THIS_DIR, "..")
)

for _path in (_PROJECT_ROOT, _THIS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


from hierarchical_partition import Edge, edge_key
from model_adapter import (
    FlowSCAdapter,
    LSSAdapter,
    NeurSCAdapter,
    DeSCoAdapter,
    ensure_graph_dict,
    _collate_,
)


class MaskedCountModelAdapter:

    def predict(
        self,
        graph,
        query_graph,
        bypass_filter: bool = False,
    ):
        raise NotImplementedError

    def predict_without_edges(
        self,
        graph,
        query_graph,
        removed_edges,
    ):
        raise NotImplementedError

    def forward_count_with_edge_mask(
        self,
        graph,
        query_graph,
        candidate_edges,
        edge_mask,
    ):
        raise NotImplementedError


class FlowSCMaskedAdapter(
    FlowSCAdapter,
    MaskedCountModelAdapter,
):
    """
    为 FlowSC 增加可微 edge mask。

    注意：
    1. 数据图解释边使用原始输入图节点 ID；
    2. FlowSC C++ filter 使用 compact ID；
    3. 本类负责二者之间的转换；
    4. 原始 FlowSC predict() 不受影响。
    """

    def __init__(
        self,
        checkpoint_path=None,
        device="cpu",
    ):
        super().__init__(
            checkpoint_path=checkpoint_path,
            device=device,
        )

        # 缓存固定 FlowSC filter 的结果。
        self._masked_batch_cache: Dict[
            Tuple[int, int, int, int],
            tuple,
        ] = {}

        # 缓存每层 sparse adjacency 的固定索引布局。
        # 每次 forward 只替换 values，不重复构造索引。
        self._masked_layout_cache: Dict[
            tuple,
            tuple,
        ] = {}

    def clear_explainer_cache(
            self,
            clear_batch: bool = False,
    ) -> None:
        """
        清理解释阶段的临时缓存。

        _masked_layout_cache 持有 CUDA tensor，必须及时释放；
        _masked_batch_cache 主要是 Python 对象，长轮次下也应按需清理。
        """
        self._masked_layout_cache.clear()

        if clear_batch:
            self._masked_batch_cache.clear()

    @staticmethod
    def _graph_signature(
        graph,
        query_graph,
    ) -> Tuple[int, int, int, int]:
        return (
            id(graph),
            id(query_graph),
            int(
                graph.get(
                    "num_edges",
                    len(graph.get("edges", [])),
                )
            ),
            int(
                query_graph.get(
                    "num_edges",
                    len(query_graph.get("edges", [])),
                )
            ),
        )

    @staticmethod
    def _normalize_candidate_edges(
        candidate_edges,
    ) -> List[Edge]:
        result = []
        seen = set()

        for u, v in candidate_edges:
            u = int(u)
            v = int(v)

            if u == v:
                continue

            edge = edge_key(u, v)

            if edge not in seen:
                seen.add(edge)
                result.append(edge)

        return result

    def _get_flow_batch(
        self,
        graph,
        query_graph,
    ):
        """
        构建并缓存 FlowSC 一次前向所需的数据。

        同时取得：
            compact_to_original
            original_to_compact
        """
        key = self._graph_signature(
            graph,
            query_graph,
        )

        if key in self._masked_batch_cache:
            return self._masked_batch_cache[key]

        (
            dataset_name,
            query_size,
            root_path,
            groundtruth_path,
            split_file,
        ) = self.build_tmp_dataset(
            graph,
            query_graph,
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

        loader = DataLoader(
            dataset,
            shuffle=False,
            num_workers=0,
            collate_fn=_collate_,
        )

        for _, (
            g_info,
            q_info,
            _,
            _,
        ) in enumerate(loader):

            (
                cs_size,
                candidates_size,
                g_nodes,
                g_edges,
            ) = g_info[0][0]

            (
                q_vertices,
                q_labels,
                q_degrees,
                q_edges,
            ) = q_info[0][0]

            finder = dataset.finder

            compact_to_original = dict(
                finder.compact_to_original
            )

            original_to_compact = dict(
                finder.original_to_compact
            )

            if (
                len(compact_to_original)
                != int(candidates_size)
            ):
                raise RuntimeError(
                    "Incomplete FlowSC "
                    "compact_to_original mapping."
                )

            if (
                len(original_to_compact)
                != int(candidates_size)
            ):
                raise RuntimeError(
                    "FlowSC compact/original mapping "
                    "is not bijective."
                )

            batch = (
                cs_size,
                candidates_size,
                g_nodes,
                g_edges,
                q_vertices,
                q_labels,
                q_degrees,
                q_edges,
                compact_to_original,
                original_to_compact,
            )

            self._masked_batch_cache[key] = batch

            return batch

        raise RuntimeError(
            "FlowSCMaskedAdapter failed "
            "to build a FlowSC batch."
        )

    def effective_candidate_edges(
        self,
        graph,
        query_graph,
        candidate_edges,
    ) -> List[Edge]:
        """
        只保留实际进入 FlowSC 固定计算图的候选边。

        输入和输出均使用原始输入图节点 ID。
        """
        batch = self._get_flow_batch(
            graph,
            query_graph,
        )

        g_edges = batch[3]
        compact_to_original = batch[8]

        flow_edges = set()

        for u_compact, v_compact in zip(
            g_edges[0],
            g_edges[1],
        ):
            u_compact = int(u_compact)
            v_compact = int(v_compact)

            if u_compact == v_compact:
                continue

            if (
                u_compact not in compact_to_original
                or v_compact not in compact_to_original
            ):
                raise RuntimeError(
                    "FlowSC edge contains "
                    "an unmapped compact node."
                )

            u_original = compact_to_original[
                u_compact
            ]

            v_original = compact_to_original[
                v_compact
            ]

            flow_edges.add(
                edge_key(
                    u_original,
                    v_original,
                )
            )

        return [
            edge
            for edge in self._normalize_candidate_edges(
                candidate_edges
            )
            if edge in flow_edges
        ]

    def _masked_sub_adjacency(
        self,
        row_nodes: List[int],
        col_nodes: List[int],
        g_edges,
        mask_index: Dict[Edge, int],
        edge_mask: torch.Tensor,
        layout_key: tuple,
    ) -> torch.Tensor:
        """
        构建与 FlowSC 原 scipy 切片语义一致的可微稀疏矩阵。

        关键修复：
        col_nodes 中同一个节点可能出现多次，
        所以必须保存 node -> 所有列位置。
        """
        cached = self._masked_layout_cache.get(
            layout_key
        )

        if cached is None:
            row_pos = {
                int(node): row
                for row, node in enumerate(row_nodes)
            }

            # 不能写成 node -> 单个 col。
            col_positions: Dict[
                int,
                List[int],
            ] = {}

            for col, node in enumerate(col_nodes):
                col_positions.setdefault(
                    int(node),
                    [],
                ).append(col)

            # (row, col, mask_source_id)
            # source_id == -1 表示固定权重 1。
            entries: List[
                Tuple[int, int, int]
            ] = []

            for u_raw, v_raw in zip(
                g_edges[0],
                g_edges[1],
            ):
                u = int(u_raw)
                v = int(v_raw)

                row = row_pos.get(u)
                cols = col_positions.get(v)

                if row is None or cols is None:
                    continue

                source_id = int(
                    mask_index.get(
                        edge_key(u, v),
                        -1,
                    )
                )

                # v 可能在 col_nodes 中出现多次。
                for col in cols:
                    entries.append((
                        row,
                        col,
                        source_id,
                    ))

            # 与原 FlowSC:
            # adjacency.setdiag(1.0)
            # 保持一致。
            for node_raw in row_nodes:
                node = int(node_raw)

                for col in col_positions.get(
                    node,
                    [],
                ):
                    entries.append((
                        row_pos[node],
                        col,
                        -1,
                    ))

            entries.sort(
                key=lambda item: (
                    item[0],
                    item[1],
                )
            )

            # 合并重复矩阵坐标。
            merged: List[
                Tuple[int, int, int]
            ] = []

            for row, col, source_id in entries:
                if (
                    merged
                    and merged[-1][0] == row
                    and merged[-1][1] == col
                ):
                    (
                        old_row,
                        old_col,
                        old_source,
                    ) = merged[-1]

                    # 对角线固定值 1 优先。
                    if (
                        old_source == -1
                        or source_id == -1
                    ):
                        merged[-1] = (
                            old_row,
                            old_col,
                            -1,
                        )

                    elif old_source != source_id:
                        raise RuntimeError(
                            "Different candidate edges "
                            "map to one sparse matrix entry."
                        )
                else:
                    merged.append((
                        row,
                        col,
                        source_id,
                    ))

            index_rows = [
                row
                for row, _, _ in merged
            ]

            index_cols = [
                col
                for _, col, _ in merged
            ]

            source_ids = [
                source_id
                for _, _, source_id in merged
            ]

            cached = (
                torch.tensor(
                    [
                        index_rows,
                        index_cols,
                    ],
                    dtype=torch.int64,
                    device=edge_mask.device,
                ),
                torch.tensor(
                    source_ids,
                    dtype=torch.int64,
                    device=edge_mask.device,
                ),
                (
                    len(row_nodes),
                    len(col_nodes),
                ),
            )

            self._masked_layout_cache[
                layout_key
            ] = cached

        (
            indices,
            source_ids,
            matrix_shape,
        ) = cached

        if source_ids.numel() == 0:
            values = edge_mask.new_empty((0,))
        else:
            controlled = source_ids.ge(0)

            gathered = edge_mask.index_select(
                0,
                source_ids.clamp_min(0),
            )

            values = torch.where(
                controlled,
                gathered,
                torch.ones_like(gathered),
            )

        # 使用 COO，保证 values -> edge_mask 的梯度链路稳定。
        # 不强行声明 is_coalesced=True；让 PyTorch 自己校验/合并，
        # 避免稀疏矩阵布局偶发不满足 coalesced 假设时在 CUDA backward 崩溃。
        return torch.sparse_coo_tensor(
            indices,
            values,
            size=matrix_shape,
            device=edge_mask.device,
        ).coalesce()

    def _masked_data_flow(
        self,
        q_labels,
        node_cluster,
        layers,
        root_idx,
        g_edges,
        mask_index,
        edge_mask,
        layout_prefix,
        depth=1,
        previous_nodes=None,
        previous_labels=None,
    ):
        """
        FlowSC 原 data_flow 的可微替代。

        消息传递层次顺序保持不变。
        """
        if depth > len(layers):
            return

        if previous_nodes is None:
            previous_nodes = list(
                node_cluster[root_idx]
            )

            previous_labels = {
                int(node): q_labels[root_idx]
                for node in previous_nodes
            }

        if depth < len(layers):
            current_nodes_set = set()
            current_labels = {}

            for cluster_idx in layers[depth]:
                for node in node_cluster[
                    cluster_idx
                ]:
                    node = int(node)

                    current_nodes_set.add(node)

                    current_labels[node] = (
                        q_labels[cluster_idx]
                    )

            current_nodes = list(
                current_nodes_set
            )

        else:
            current_nodes = None
            current_labels = None

        l_features = torch.tensor(
            [
                previous_labels[int(node)]
                for node in previous_nodes
            ],
            dtype=torch.float32,
            device=edge_mask.device,
        )

        yield from self._masked_data_flow(
            q_labels,
            node_cluster,
            layers,
            root_idx,
            g_edges,
            mask_index,
            edge_mask,
            layout_prefix,
            depth + 1,
            current_nodes,
            current_labels,
        )

        if current_nodes is None:
            yield None, l_features
            return

        # 保持原 FlowSC 列节点拼接顺序。
        col_nodes = (
            list(current_nodes)
            + list(previous_nodes)
        )

        layout_key = layout_prefix + (
            depth,
            tuple(
                int(node)
                for node in previous_nodes
            ),
            tuple(
                int(node)
                for node in col_nodes
            ),
        )

        adj_torch = self._masked_sub_adjacency(
            row_nodes=list(previous_nodes),
            col_nodes=col_nodes,
            g_edges=g_edges,
            mask_index=mask_index,
            edge_mask=edge_mask,
            layout_key=layout_key,
        )

        yield adj_torch, l_features

    def forward_count_with_edge_mask(
        self,
        graph,
        query_graph,
        candidate_edges,
        edge_mask,
    ):
        """
        在固定 FlowSC filter 计算图上进行 soft mask 前向。

        candidate_edges 使用原始输入图节点编号。
        """
        if not torch.is_tensor(edge_mask):
            edge_mask = torch.tensor(
                edge_mask,
                dtype=torch.float32,
                device=self.torch_device,
            )
        elif (
                edge_mask.device != self.torch_device
                or edge_mask.dtype != torch.float32
        ):
            edge_mask = edge_mask.to(
                device=self.torch_device,
                dtype=torch.float32,
            )

        edge_mask = edge_mask.reshape(-1)

        candidate_edges = (
            self._normalize_candidate_edges(
                candidate_edges
            )
        )

        if (
            edge_mask.numel()
            != len(candidate_edges)
        ):
            raise ValueError(
                "edge_mask length={} does not match "
                "candidate edge count={}.".format(
                    edge_mask.numel(),
                    len(candidate_edges),
                )
            )

        (
            cs_size,
            candidates_size,
            g_nodes,
            g_edges,
            q_vertices,
            q_labels,
            q_degrees,
            q_edges,
            compact_to_original,
            original_to_compact,
        ) = self._get_flow_batch(
            graph,
            query_graph,
        )

        if (
            candidates_size == 0
            or not cs_size
            or min(cs_size) == 0
        ):
            # 保留 edge_mask 梯度链路。
            return edge_mask.sum() * 0.0

        # FlowSC g_edges 使用 compact ID，
        # 所以把原图 candidate edge 映射过去。
        mask_index: Dict[
            Edge,
            int,
        ] = {}

        for index, (
            u_original,
            v_original,
        ) in enumerate(candidate_edges):

            u_compact = (
                original_to_compact.get(
                    int(u_original)
                )
            )

            v_compact = (
                original_to_compact.get(
                    int(v_original)
                )
            )

            if (
                u_compact is None
                or v_compact is None
            ):
                continue

            mask_index[
                edge_key(
                    u_compact,
                    v_compact,
                )
            ] = index

        root = cs_size.index(
            max(cs_size)
        )

        layers = self.bfs_layers(
            q_edges,
            root,
        )

        query_adj = self.generate_query_adj(
            q_edges,
            len(q_vertices),
        )

        query_generator = self.query_flow(
            query_adj,
            q_labels,
            layers,
        )

        layout_prefix = (
            self._graph_signature(
                graph,
                query_graph,
            ),
            tuple(candidate_edges),
            str(edge_mask.device),
        )

        data_generator = self._masked_data_flow(
            q_labels=q_labels,
            node_cluster=g_nodes,
            layers=layers,
            root_idx=root,
            g_edges=g_edges,
            mask_index=mask_index,
            edge_mask=edge_mask,
            layout_prefix=layout_prefix,
        )

        pred_counts, _ = self.model(
            query_generator,
            data_generator,
            self.torch_device,
        )

        return pred_counts.reshape(-1)[0]

class NeurSCMaskedAdapter(
    NeurSCAdapter,
    MaskedCountModelAdapter,
):
    """
    NeurSC 的可微数据边 mask adapter。

    普通反事实删边：
        重新运行 GQL、分块、特征和模型。

    梯度 soft mask：
        固定当前图的 GQL 候选结果、分块结果和离散节点特征，
        只对 data GIN 中的边消息乘 edge_mask。

    原因：
        GQL 是 C++ 离散过滤；
        度数二进制编码也是离散特征；
        它们不能直接对连续 edge_mask 求梯度。
    """

    def __init__(
        self,
        checkpoint_path=None,
        device="cpu",
    ):
        super().__init__(
            checkpoint_path=checkpoint_path,
            device=device,
        )

        self._masked_neursc_cache = {}

    @staticmethod
    def _graph_signature(
        graph,
        query_graph,
    ):
        return (
            id(graph),
            id(query_graph),
            int(
                graph.get(
                    "num_edges",
                    len(
                        graph.get(
                            "edges",
                            [],
                        )
                    ),
                )
            ),
            int(
                query_graph.get(
                    "num_edges",
                    len(
                        query_graph.get(
                            "edges",
                            [],
                        )
                    ),
                )
            ),
        )

    @staticmethod
    def _normalize_candidate_edges(
        candidate_edges,
    ):
        result = []
        seen = set()

        for u, v in candidate_edges:
            u = int(u)
            v = int(v)

            if u == v:
                continue

            edge = edge_key(u, v)

            if edge not in seen:
                seen.add(edge)
                result.append(edge)

        return result

    def clear_explainer_cache(
        self,
        clear_batch=False,
    ):
        if clear_batch:
            self._masked_neursc_cache.clear()

    def _get_masked_neursc_inputs(
        self,
        graph,
        query_graph,
    ):
        graph = ensure_graph_dict(graph)
        query_graph = ensure_graph_dict(
            query_graph
        )

        key = self._graph_signature(
            graph,
            query_graph,
        )

        if key not in self._masked_neursc_cache:
            self._masked_neursc_cache[
                key
            ] = self._prepare_neursc_inputs(
                graph,
                query_graph,
            )

        return self._masked_neursc_cache[
            key
        ]

    def effective_candidate_edges(
        self,
        graph,
        query_graph,
        candidate_edges,
    ):
        """
        只保留真正进入 NeurSC 候选诱导子图的边。

        输入和输出都使用解释框架中的原始图节点编号。
        """
        (
            _query_graph_info,
            subgraphs,
            _candidate_info,
        ) = self._get_masked_neursc_inputs(
            graph,
            query_graph,
        )

        if subgraphs is None:
            return []

        new_edges = subgraphs[3]

        effective_edge_set = set()

        for component_edges in new_edges:
            edge_u = component_edges[0]
            edge_v = component_edges[1]

            for u, v in zip(
                edge_u,
                edge_v,
            ):
                u = int(u)
                v = int(v)

                if u != v:
                    effective_edge_set.add(
                        edge_key(u, v)
                    )

        return [
            edge
            for edge
            in self._normalize_candidate_edges(
                candidate_edges
            )
            if edge in effective_edge_set
        ]

    @staticmethod
    def _weighted_gin_layer(
        gin_conv,
        x,
        edge_index,
        edge_weight,
    ):
        """
        等价实现 PyG GINConv：

            h_i' = MLP(
                (1 + eps) h_i
                + sum_j m_ji h_j
            )

        当所有 edge_weight 都为 1 时，
        应与原 GINConv 前向一致。
        """
        aggregate = torch.zeros_like(x)

        if edge_index.numel() > 0:
            source = edge_index[0]
            target = edge_index[1]

            messages = (
                x.index_select(
                    0,
                    source,
                )
                * edge_weight.unsqueeze(-1)
            )

            aggregate.index_add_(
                0,
                target,
                messages,
            )

        output = (
            (1.0 + gin_conv.eps) * x
            + aggregate
        )

        return gin_conv.nn(output)

    def _weighted_data_gin(
        self,
        node_features,
        edge_index,
        edge_weight,
    ):
        data_gin = self.model.data_GNN

        x = self._weighted_gin_layer(
            data_gin.GIN_layer_1,
            node_features,
            edge_index,
            edge_weight,
        )

        x = self._weighted_gin_layer(
            data_gin.GIN_layer_2,
            x,
            edge_index,
            edge_weight,
        )

        return x

    def forward_count_with_edge_mask(
        self,
        graph,
        query_graph,
        candidate_edges,
        edge_mask,
    ):
        graph = ensure_graph_dict(graph)
        query_graph = ensure_graph_dict(
            query_graph
        )

        if not torch.is_tensor(edge_mask):
            edge_mask = torch.tensor(
                edge_mask,
                dtype=torch.float32,
                device=self.torch_device,
            )
        else:
            edge_mask = edge_mask.to(
                device=self.torch_device,
                dtype=torch.float32,
            )

        edge_mask = edge_mask.reshape(-1)

        candidate_edges = (
            self._normalize_candidate_edges(
                candidate_edges
            )
        )

        if (
            edge_mask.numel()
            != len(candidate_edges)
        ):
            raise ValueError(
                "edge_mask length={} does not "
                "match candidate edge count={}."
                .format(
                    edge_mask.numel(),
                    len(candidate_edges),
                )
            )

        mask_index = {
            edge: index
            for index, edge
            in enumerate(candidate_edges)
        }

        (
            query_graph_info,
            subgraphs,
            candidate_info,
        ) = self._get_masked_neursc_inputs(
            graph,
            query_graph,
        )

        # 保留 edge_mask 的梯度链路。
        total_prediction = (
            edge_mask.sum() * 0.0
        )

        if subgraphs is None:
            return total_prediction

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

        # 查询图不属于数据边解释对象，
        # 因此仍使用原始 query GIN。
        query_x_intra = (
            self.model.query_GNN(
                query_feat,
                query_edge_list,
            )
        )

        basic_query_embedding = None

        if self.model_variant == "basic":
            basic_query_embedding = (
                self.model.pool_operation(
                    query_x_intra
                )
            )

        (
            new_vertices,
            new_v_label,
            new_degree,
            new_edges,
            new_e_label,
            new_v_neigh,
        ) = subgraphs

        for component_index in range(
            len(new_vertices)
        ):
            subgraph_info = [
                new_vertices[
                    component_index
                ],
                new_v_label[
                    component_index
                ],
                new_degree[
                    component_index
                ],
                new_edges[
                    component_index
                ],
                new_e_label[
                    component_index
                ],
                new_v_neigh[
                    component_index
                ],
            ]

            data_feat = (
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

            original_edge_u = (
                subgraph_info[3][0]
            )

            original_edge_v = (
                subgraph_info[3][1]
            )

            directed_weights = []

            for u, v in zip(
                original_edge_u,
                original_edge_v,
            ):
                edge = edge_key(
                    int(u),
                    int(v),
                )

                index = mask_index.get(
                    edge
                )

                if index is None:
                    # 当前没有解释该边，
                    # 将它视为固定背景边。
                    directed_weights.append(
                        edge_mask.new_tensor(
                            1.0
                        )
                    )
                else:
                    # 无向边的两个方向共用同一个 mask。
                    directed_weights.append(
                        edge_mask[index]
                    )

            if directed_weights:
                data_edge_weight = (
                    torch.stack(
                        directed_weights
                    )
                )
            else:
                data_edge_weight = (
                    edge_mask.new_empty(
                        (0,)
                    )
                )

            data_x = (
                self._weighted_data_gin(
                    data_feat,
                    data_edge_list,
                    data_edge_weight,
                )
            )

            if self.model_variant == "basic":

                out_query_x = (
                    query_x_intra
                )

                out_data_x = data_x

                query_embedding = (
                    basic_query_embedding
                )

                data_embedding = (
                    self.model.pool_operation(
                        out_data_x
                    )
                )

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

                query2data_in_feat = (
                    torch.cat(
                        (
                            query_feat,
                            data_feat,
                        ),
                        dim=0,
                    )
                )

                query2data_x = (
                    self.model.attention_layer(
                        query2data_in_feat,
                        query2data_edge_list,
                    )
                )

                num_query_vertices = (
                    query_feat.shape[0]
                )

                query_x_with_data = (
                    query2data_x[
                    :num_query_vertices,
                    :
                    ]
                )

                data_x_with_query = (
                    query2data_x[
                    num_query_vertices:,
                    :
                    ]
                )

                out_query_x = torch.cat(
                    (
                        query_x_intra,
                        query_x_with_data,
                    ),
                    dim=1,
                )

                out_data_x = torch.cat(
                    (
                        data_x,
                        data_x_with_query,
                    ),
                    dim=1,
                )

                query_embedding = (
                    self.model.pool_operation(
                        out_query_x
                    )
                )

                data_embedding = (
                    self.model.pool_operation(
                        out_data_x
                    )
                )

            combined_embedding = torch.cat(
                (
                    query_embedding,
                    data_embedding,
                ),
                dim=1,
            )

            component_prediction = (
                self.model.linear_layers(
                    combined_embedding
                ).reshape(-1)[0]
            )

            total_prediction = (
                total_prediction
                + component_prediction
            )

        return total_prediction

class LSSMaskedAdapter(
    LSSAdapter,
    MaskedCountModelAdapter,
):
    """
    LSS freq/freq 的可微 edge-mask adapter。

    普通硬删边预测由 LSSAdapter.predict_without_edges() 完成；
    本类只补充梯度筛边所需的 soft edge mask 前向。
    """

    @staticmethod
    def _normalize_candidate_edges(
        candidate_edges,
    ) -> List[Edge]:
        """
        统一无向边方向并去重，同时保持原始顺序。
        """
        result = []
        seen = set()

        for u, v in candidate_edges:
            u = int(u)
            v = int(v)

            if u == v:
                continue

            edge = edge_key(u, v)

            if edge not in seen:
                seen.add(edge)
                result.append(edge)

        return result

    def clear_explainer_cache(
        self,
        clear_batch: bool = False,
    ) -> None:
        """
        当前 LSS adapter 不缓存 CUDA 稀疏布局，
        也不缓存 FlowSC/NeurSC 那样的离散过滤结果。

        保留这个接口，是为了让解释代码能够用同一种方式
        调用 FlowSC、NeurSC 和 LSS。
        """
        return None

    def effective_candidate_edges(
        self,
        graph,
        query_graph,
        candidate_edges,
    ) -> List[Edge]:
        """
        LSS frequency sketch 使用当前完整数据图的全局统计。

        因此，只要候选边当前确实存在于 graph 中，
        就把它视为有效候选边。
        """
        graph = ensure_graph_dict(graph)

        active_edges = set(
            graph["edge_set"]
        )

        return [
            edge
            for edge in self._normalize_candidate_edges(
                candidate_edges
            )
            if edge in active_edges
        ]

    def forward_count_with_edge_mask(
        self,
        graph,
        query_graph,
        candidate_edges,
        edge_mask,
    ):
        """
        对候选数据边施加连续 mask，并重新构造 LSS frequency sketch。

        返回 torch 标量，不能在这里调用：
            detach()
            cpu()
            item()

        因为 edge_explanation.py 还需要继续对 edge_mask 求梯度。
        """
        graph = ensure_graph_dict(graph)

        query_graph = ensure_graph_dict(
            query_graph
        )

        if not torch.is_tensor(edge_mask):
            edge_mask = torch.tensor(
                edge_mask,
                dtype=torch.float32,
                device=self.torch_device,
            )
        else:
            edge_mask = edge_mask.to(
                device=self.torch_device,
                dtype=torch.float32,
            )

        edge_mask = edge_mask.reshape(-1)

        candidate_edges = (
            self._normalize_candidate_edges(
                candidate_edges
            )
        )

        if (
            edge_mask.numel()
            != len(candidate_edges)
        ):
            raise ValueError(
                "edge_mask length={} does not "
                "match candidate edge count={}."
                .format(
                    edge_mask.numel(),
                    len(candidate_edges),
                )
            )

        current_stats = (
            self.build_frequency_stats_from_graph_dict(
                graph=graph,
                reference_stats=self.lss_stats,
                candidate_edges=candidate_edges,
                edge_mask=edge_mask,
                device=self.torch_device,
            )
        )

        prediction = self._forward_lss(
            query_graph=query_graph,
            current_stats=current_stats,
        )

        # 即使当前 frequency sketch 对候选边不敏感，
        # 也保留一条值为 0 的梯度链路。
        #
        # 这样 torch.autograd 不会因为 prediction
        # 与 edge_mask 没有计算关系而直接报错。
        return (
            prediction
            + edge_mask.sum() * 0.0
        )

class DeSCoMaskedAdapter(
    DeSCoAdapter,
    MaskedCountModelAdapter,
):
    """
    DeSCo 的解释调用接口。

    普通预测、保留边预测、删除边预测继承自
    DeSCoAdapter 和 BaseSubgraphCountingAdapter。

    当前不实现可微 edge mask。
    """

    def forward_count_with_edge_mask(
        self,
        graph,
        query_graph,
        candidate_edges,
        edge_mask,
    ):
        raise NotImplementedError(
            "DeSCo currently supports "
            "predict(), predict_with_edges() "
            "and predict_without_edges(), "
            "but does not support a "
            "differentiable edge mask. "
            "Run the hierarchical explanation "
            "without --run_edge_explanation."
        )

def build_masked_counting_model_adapter(
    model_name,
    checkpoint_path,
    device="cpu",
):
    name = (
        str(model_name)
        .strip()
        .lower()
        .replace("-", "_")
    )

    if name == "flowsc":
        return FlowSCMaskedAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name == "desco":
        return DeSCoMaskedAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name == "neursc":
        return NeurSCMaskedAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    if name in {
        "lss",
        "alss",
    }:
        return LSSMaskedAdapter(
            checkpoint_path=checkpoint_path,
            device=device,
        )

    raise ValueError(
        "Differentiable edge-mask adapter "
        f"is not implemented for: "
        f"{model_name}. "
        "Currently supported masked models: "
        "FlowSC, NeurSC, LSS."
    )