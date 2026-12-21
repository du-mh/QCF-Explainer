import time
import os
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import networkx as nx

Edge = Tuple[int, int]

def edge_key(u: int, v: int) -> Edge:
    return (u, v) if u <= v else (v, u)

@dataclass
class Block:
    name: str
    nodes: Set[int]
    edges: Set[Edge]
    depth: int
    contribution: float = 0.0
    parent_name: Optional[str] = None
    block_type: str = "internal"

    # 记录每条数据边可以对应哪些查询边，用于计算边权
    edge_to_query_edges: Dict[Edge, List[Edge]] = field(default_factory=dict)

    children: List["Block"] = field(default_factory=list)

    # 以下字段只用于记录层次分块过程，保存到 tree.txt
    candidate_num: int = 0
    split_status: str = "not_checked"
    selected_k: int = 0
    selected_score: Optional[float] = None
    selected_cross_edge_count: int = 0

    # 当前父块切分时产生的切边，不挂到任何 child 上
    boundary_edges: Set[Edge] = field(default_factory=set)
    # 当前切边在原图上下文中的反事实下降
    boundary_raw_drop: float = 0.0
    # boundary_raw_drop / parent_raw_drop
    boundary_ratio: float = 0.0
    # 从 parent.contribution 中预留给切边的贡献
    boundary_contribution: float = 0.0
    # 仅用于输出
    boundary_edge_count: int = 0

@dataclass
class HierConfig:
    # 解释树最大深度（最大递归深度）
    max_depth: int = 3
    # 子块最小节点数约束，按原数据图节点数比例计算
    # min_child_nodes = max(total_data_nodes * min_node_ratio, min_node_abs)
    min_node_ratio: float = 0.01
    min_node_abs: int = 4
    # 子块最大节点数比例
    max_node_ratio: float = 0.95
    # 树上每次切边时，较大的那一侧不能超过当前 component 的这个比例
    # 例如 0.80 表示一次切边不能切成 5% + 95% 这种极端结构
    max_split_child_ratio: float = 0.80
    # 块贡献停止阈值
    # min_contribution = max(original_prediction * min_contribution_ratio, min_contribution_abs)
    min_contribution_ratio: float = 0.01
    min_contribution_abs: float = 1.0
    # 每次最多把一个父块分成 k_max 个子块
    # 实际会尝试切 1 条、2 条、...、k_max-1 条树边
    k_max: int = 5
    # 每个父块最多保留多少个候选分块方案
    candidate_partitions: int = 200
    # 每个父块构造多少棵扰动最大生成树
    # num_trees 越大，候选分块方案越多，但运行越慢
    num_trees: int = 10
    # 最大生成树边权扰动幅度
    # tree_noise = 0.0 时，每次都是同一棵最大生成树
    # tree_noise = 0.2 时，每条边权最多上下浮动 20%
    tree_noise: float = 0.2
    # 候选分块的最大跨边损失比例
    # cross_score = 跨子块边权重 / 父块内部总边权重
    max_cross_ratio: float = 0.5
    # 为了更多分块加入的容忍阈值。如果更多子块方案的损失没有比当前最优差太多，就优先更多分块
    split_score_tolerance: float = 0.05
    # 节点数平衡惩罚权重
    # struct_score = cross_score + balance_lambda * node_balance_score
    balance_lambda: float = 0.05
    # 结构损失筛选后，只对前 r 个候选分组计算模型预测损失
    model_eval_top_r: int = 5
    # 模型损失权重
    # 设置为0时，不使用模型损失
    # 设置为0.05或0.1时，轻微考虑模型预测下降
    # total_score  = struct_score + lambda_model * model_score
    lambda_model: float = 0.1
    # 最大叶子边数，叶子块边数过大时，尽量继续分
    max_leaf_edges: int = 10000
    # 结构边权：
    # w(e) = alpha_cn * w_cn(e) + beta_candidate * w_candidate(e)
    # 两顶点共同邻居数（数越大，说明边处在更密集的结构中，权重更高）
    # 数据边作为查询边候选的数量（数越大，说明数据边可能参与了更多的匹配，权重更高）
    # 边权系数
    alpha_cn: float = 1.0
    beta_candidate: float = 1.0
    # 随机种子（生成扰动生成树，随机断树边，候选分块采样）
    random_seed: int = 0
    # 是否打印调试信息
    verbose: bool = True

class CountingModelAdapter:
# GNN子图计数模型接口
    def predict(self, graph, query_graph):
        """
        返回 graph 上查询图 query_graph 的预测计数。
        """
        raise NotImplementedError

    def predict_with_edges(self, graph, query_graph, active_edges: Set[Edge]):
        """
        在 graph 中只保留 active_edges 后，返回预测计数。
        """
        raise NotImplementedError

    def predict_without_edges(self, graph, query_graph, removed_edges: Set[Edge]):
        """
        在 graph 中删除 removed_edges 后，返回预测计数。
        """
        raise NotImplementedError

class BlockAttributor:
# 分块归因接口
    def attribute(
        self,
        parent: Block,
        children: List[Block],
        model: Optional[CountingModelAdapter],
        query_graph,
        data_graph,
        context_blocks: Optional[List[Block]] = None,
    ) -> Dict[str, float]:
        raise NotImplementedError

def build_nx_graph(nodes: Set[int], edges: Set[Edge]) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    return g

def build_partition_graph(block: Block) -> nx.Graph:
    return build_nx_graph(set(block.nodes), set(block.edges))

def compute_edge_weights(
# 计算边权
    g: nx.Graph,
    edge_to_query_edges: Optional[Dict[Edge, List[Edge]]] = None,
    alpha_cn: float = 1.0,
    beta_candidate: float = 1.0,
) -> Dict[Edge, float]:

    edge_to_query_edges = edge_to_query_edges or {}
    neighbors = {u: set(g.neighbors(u)) for u in g.nodes()}

    weights = {}

    for u, v in g.edges():
        e = edge_key(u, v)

        cn = len(neighbors[u] & neighbors[v])
        w_cn = 1.0 + math.log1p(cn)

        query_support = len(edge_to_query_edges.get(e, []))
        w_candidate = 1.0 + math.log1p(query_support)

        weights[e] = alpha_cn * w_cn + beta_candidate * w_candidate

    return weights

def cross_edges(g: nx.Graph, parts: List[Set[int]]) -> Set[Edge]:
    node_to_part = {u: i for i, part in enumerate(parts) for u in part}
    return {edge_key(u, v) for u, v in g.edges() if node_to_part[u] != node_to_part[v]}

def cross_edges_and_score(
    g: nx.Graph,
    parts: List[Set[int]],
    weights: Dict[Edge, float],
    total_weight: float,
) -> tuple[Set[Edge], float]:
    node_to_part = {}

    for idx, part in enumerate(parts):
        for node in part:
            node_to_part[node] = idx

    cross = set()
    cross_weight = 0.0

    for u, v in g.edges():
        if node_to_part.get(u) != node_to_part.get(v):
            edge = edge_key(u, v)
            cross.add(edge)
            cross_weight += weights.get(edge, 1.0)

    return cross, cross_weight / max(total_weight, 1e-12)

def node_balance_score(parts: List[Set[int]]) -> float:
    sizes = [len(part) for part in parts]

    if not sizes or sum(sizes) == 0:
        return 1.0

    avg = sum(sizes) / len(sizes)
    return max(abs(size - avg) for size in sizes) / max(sum(sizes), 1)

def model_cross_score(
    model: Optional[CountingModelAdapter],
    data_graph,
    query_graph,
    cross: Set[Edge],
    original_prediction: float,
    eps: float = 1e-12,
) -> float:
    if model is None or not cross:
        return 0.0

    after = model.predict_without_edges(
        graph=data_graph,
        query_graph=query_graph,
        removed_edges=set(cross),
    )

    drop = max(float(original_prediction) - float(after), 0.0)
    return drop / max(abs(float(original_prediction)), eps)

def get_size_bounds(total_data_nodes: int, cfg: HierConfig) -> Tuple[int, int]:
    min_nodes = max(int(total_data_nodes * cfg.min_node_ratio), cfg.min_node_abs)
    max_nodes = max(int(total_data_nodes * cfg.max_node_ratio), min_nodes)
    return min_nodes, max_nodes

def valid_partition(parts: List[Set[int]], total_data_nodes: int, cfg: HierConfig) -> bool:
    min_nodes, max_nodes = get_size_bounds(total_data_nodes, cfg)
    return all(min_nodes <= len(part) <= max_nodes for part in parts)

def split_component_by_tree_edge(
# 在生成树上切边
    tree: nx.Graph,
    component: Set[int],
    cut_edge: Edge,
) -> Tuple[Set[int], Set[int]]:
    # 在当前树分量 component 内切一条树边 cut_edge。
    # 这里只在真正选中某条切边后调用一次，不再对每条树边都调用。
    u, v = cut_edge
    component = set(component)

    visited = {u}
    stack = [u]

    while stack:
        x = stack.pop()

        for nb in tree.neighbors(x):
            if nb not in component:
                continue

            if (x == u and nb == v) or (x == v and nb == u):
                continue

            if nb not in visited:
                visited.add(nb)
                stack.append(nb)

    return visited, component - visited


def valid_cut_edges_for_component(
# 判断生成树上的切边是否合法
    tree: nx.Graph,
    component: Set[int],
    min_child_nodes: int,
    max_split_child_ratio: float = 1.0,
) -> List[Edge]:
    # 找当前树分量中的合法切边。
    # 新方法：对 component 做一次 DFS，得到每个节点的子树大小。
    # 对树边 parent[u]-u，切开后的两边大小分别是：
    # subtree_size[u] 和 total_size - subtree_size[u]。
    # 这样不用对每条树边都重新 DFS。

    component = set(component)

    if len(component) < 2 * min_child_nodes:
        return []

    root = next(iter(component))
    parent = {root: None}
    order = [root]
    stack = [root]

    while stack:
        u = stack.pop()

        for v in tree.neighbors(u):
            if v not in component:
                continue

            if v in parent:
                continue

            parent[v] = u
            order.append(v)
            stack.append(v)

    # 正常情况下 component 是连通树分量。
    # 如果不是连通的，直接返回空，避免后续切分出错。
    if len(order) != len(component):
        return []

    subtree_size = {u: 1 for u in order}

    for u in reversed(order[1:]):
        subtree_size[parent[u]] += subtree_size[u]

    total_size = len(component)
    valid_edges = []

    # 最大一侧不能超过当前 component 的 max_split_child_ratio
    # 例如 ratio=0.80，则 800 + 30275 这种切法会被过滤
    max_child_nodes = int(total_size * max_split_child_ratio)

    for u in order[1:]:
        left_size = subtree_size[u]
        right_size = total_size - left_size

        if left_size < min_child_nodes:
            continue

        if right_size < min_child_nodes:
            continue

        if left_size > max_child_nodes:
            continue

        if right_size > max_child_nodes:
            continue

        valid_edges.append(edge_key(u, parent[u]))

    return valid_edges

def sample_tree_cut(
    tree: nx.Graph,
    cut_num: int,
    total_data_nodes: int,
    cfg: HierConfig,
    rng: random.Random,
) -> Optional[List[Set[int]]]:
    min_child_nodes, _ = get_size_bounds(total_data_nodes, cfg)
    parts = [set(tree.nodes())]

    for _ in range(cut_num):
        parts.sort(key=len, reverse=True)
        split_result = None

        for i, component in enumerate(parts):
            if len(component) < 2 * min_child_nodes:
                continue

            valid_edges = valid_cut_edges_for_component(
                tree=tree,
                component=component,
                min_child_nodes=min_child_nodes,
                max_split_child_ratio=cfg.max_split_child_ratio,
            )
            if not valid_edges:
                continue

            left, right = split_component_by_tree_edge(tree, component, rng.choice(valid_edges))
            split_result = (i, left, right)
            break

        if split_result is None:
            return None

        i, left, right = split_result
        parts = parts[:i] + parts[i + 1:] + [left, right]

    return parts if valid_partition(parts, total_data_nodes, cfg) else None

def partition_key(parts: List[Set[int]]) -> Tuple[Tuple[int, ...], ...]:
    return tuple(sorted(tuple(sorted(part)) for part in parts))

def build_perturbed_maximum_spanning_tree(
# 构造扰动最大生成树
    g: nx.Graph,
    weights: Dict[Edge, float],
    cfg: HierConfig,
    rng: random.Random,
    tree_index: int,
) -> nx.Graph:
    """
    构造扰动最大生成树。

    tree_index = 0：
        使用原始结构边权，得到标准最大生成树。

    tree_index > 0：
        对边权加入随机扰动，再构造最大生成树。

    扰动公式：
        w'(e) = w(e) * (1 + r)

    其中：
        r ∈ [-tree_noise, tree_noise]

    这样可以得到多棵不同但仍然有结构偏好的生成树。
    """
    weighted_g = nx.Graph()
    weighted_g.add_nodes_from(g.nodes())

    for u, v in g.edges():
        e = edge_key(u, v)
        w = weights[e]

        if tree_index > 0 and cfg.tree_noise > 0:
            w = w * (1.0 + rng.uniform(-cfg.tree_noise, cfg.tree_noise))

        weighted_g.add_edge(u, v, weight=max(w, 1e-12))

    return nx.maximum_spanning_tree(weighted_g, weight="weight")


def generate_candidate_partitions(
# 生成候选切边方案
    block: Block,
    total_data_nodes: int,
    cfg: HierConfig,
    rng: random.Random,
) -> List[List[Set[int]]]:

    g = build_partition_graph(block)

    if len(g.nodes()) == 0 or len(g.edges()) == 0:
        return []

    if not nx.is_connected(g):
        parts = [
            set(component)
            for component in nx.connected_components(g)
        ]

        if valid_partition(parts, total_data_nodes, cfg):
            return [parts]

        return []

    weights = compute_edge_weights(
        g=g,
        edge_to_query_edges=block.edge_to_query_edges,
        alpha_cn=cfg.alpha_cn,
        beta_candidate=cfg.beta_candidate,
    )

    candidates = []
    seen = set()

    num_trees = max(1, cfg.num_trees)

    for tree_index in range(num_trees):
        tree = build_perturbed_maximum_spanning_tree(
            g=g,
            weights=weights,
            cfg=cfg,
            rng=rng,
            tree_index=tree_index,
        )

        max_cut_num = min(cfg.k_max - 1, len(tree.edges()))

        for cut_num in range(1, max_cut_num + 1):
            valid_count = 0

            # 多尝试一些次数，因为即使有合法切边，也可能采到重复方案
            trial_limit = cfg.candidate_partitions * 20

            for _ in range(trial_limit):
                if valid_count >= cfg.candidate_partitions:
                    break

                parts = sample_tree_cut(
                    tree=tree,
                    cut_num=cut_num,
                    total_data_nodes=total_data_nodes,
                    cfg=cfg,
                    rng=rng,
                )

                if parts is None:
                    continue

                key = partition_key(parts)

                if key in seen:
                    continue

                seen.add(key)
                candidates.append(parts)
                valid_count += 1

    return candidates

def choose_best_partition(
    block: Block,
    candidates: List[List[Set[int]]],
    model: Optional[CountingModelAdapter],
    query_graph,
    data_graph,
    original_prediction: float,
    cfg: HierConfig,
) -> Optional[List[Set[int]]]:
    if not candidates:
        return None

    g = build_partition_graph(block)
    weights = compute_edge_weights(g,block.edge_to_query_edges,cfg.alpha_cn,cfg.beta_candidate,)
    total_weight = sum(weights.values())

    scored = []

    raw_k_count = {}
    valid_k_count = {}

    for parts in candidates:
        k = len(parts)
        raw_k_count[k] = raw_k_count.get(k, 0) + 1

        cross, cross_score = cross_edges_and_score(
            g,
            parts,
            weights,
            total_weight,
        )

        if cross_score > cfg.max_cross_ratio:
            continue

        valid_k_count[k] = valid_k_count.get(k, 0) + 1

        balance_score = node_balance_score(parts)
        struct_score = cross_score + cfg.balance_lambda * balance_score

        scored.append({
            "parts": parts,
            "cross": cross,
            "cross_score": cross_score,
            "balance_score": balance_score,
            "struct_score": struct_score,
            "model_score": 0.0,
            "total_score": struct_score,
        })

    print(
        f"[Choose] {block.name} raw_k_count={raw_k_count}, valid_k_count={valid_k_count}",
        flush=True,
    )

    if not scored:
        return None

    by_k = {}

    for item in scored:
        k = len(item["parts"])
        by_k.setdefault(k, []).append(item)

    eval_items = []

    for k in sorted(by_k):
        items = sorted(by_k[k], key=lambda x: x["struct_score"])
        eval_items.extend(items[:max(1, cfg.model_eval_top_r)])

    if cfg.lambda_model > 0:
        for idx, item in enumerate(eval_items, start=1):
            item["model_score"] = model_cross_score(
                model=model,
                data_graph=data_graph,
                query_graph=query_graph,
                cross=item["cross"],
                original_prediction=original_prediction,
            )
            item["total_score"] = item["struct_score"] + cfg.lambda_model * item["model_score"]

            print(
                f"[Choose] {block.name} model_score {idx}/{len(eval_items)} "
                f"k={len(item['parts'])} model_score={item['model_score']:.6g}",
                flush=True,
            )

    min_total_score = min(item["total_score"] for item in eval_items)

    acceptable = [
        item
        for item in eval_items
        if item["total_score"] <= min_total_score + cfg.split_score_tolerance
    ]

    best = max(
        acceptable,
        key=lambda item: (
            len(item["parts"]),
            -item["total_score"],
            -item["cross_score"],
            -item["balance_score"],
        ),
    )

    block.selected_k = len(best["parts"])
    block.selected_score = best["total_score"]
    block.selected_cross_edge_count = len(best["cross"])

    print(
        f"[Choose] {block.name} selected_k={block.selected_k}, "
        f"cross={best['cross_score']:.6f}, "
        f"balance={best['balance_score']:.6f}, "
        f"model={best['model_score']:.6f}, "
        f"total={best['total_score']:.6f}",
        flush=True,
    )

    return best["parts"]


def split_edges_by_parts_without_boundary(
    block: Block,
    parts: List[Set[int]],
) -> Tuple[List[Set[int]], List[Set[Edge]], Set[Edge]]:
    """
    根据 parts 切分 parent block。

    返回：
        child_nodes:
            每个 child 的节点集合，只是 part 本身。

        child_edges:
            每个 child 的内部边，两个端点必须在同一个 part 内。

        boundary_edges:
            当前这次切分产生的切边，两个端点属于不同 part。
            这些边不挂到任何 child 上，而是保存在 parent.boundary_edges。
    """
    node_to_part = {
        u: i
        for i, part in enumerate(parts)
        for u in part
    }

    child_nodes = [set(part) for part in parts]
    child_edges = [set() for _ in parts]
    boundary_edges = set()

    for u, v in block.edges:
        e = edge_key(u, v)

        pu = node_to_part.get(u)
        pv = node_to_part.get(v)

        # 理论上不应该发生；保守处理为 boundary
        if pu is None or pv is None:
            boundary_edges.add(e)
            continue

        if pu == pv:
            child_edges[pu].add(e)
        else:
            boundary_edges.add(e)

    return child_nodes, child_edges, boundary_edges

def restore_children(
    parent: Block,
    parts: List[Set[int]],
    cfg: HierConfig,
) -> Tuple[List[Block], Set[Edge]]:
    child_nodes, child_edges, boundary_edges = split_edges_by_parts_without_boundary(
        block=parent,
        parts=parts,
    )

    children = []

    for i, part in enumerate(parts):
        edges = child_edges[i]
        nodes = child_nodes[i]

        children.append(Block(
            name=f"{parent.name}_{i}",
            nodes=set(nodes),
            edges=set(edges),
            depth=parent.depth + 1,
            contribution=0.0,
            parent_name=parent.name,
            edge_to_query_edges={
                e: parent.edge_to_query_edges.get(e, [])
                for e in edges
            },
        ))

    return children, boundary_edges

def union_block_edges(blocks: List[Block]) -> Set[Edge]:
    edges = set()

    for block in blocks:
        edges.update(edge_key(u, v) for u, v in block.edges)

        # 上下文 block 如果自己有 boundary_edges，也应该作为背景边
        edges.update(edge_key(u, v) for u, v in getattr(block, "boundary_edges", set()))

    return edges

def make_boundary_context_block(parent: Block, boundary_edges: Set[Edge]) -> Block:
    nodes = set()

    for u, v in boundary_edges:
        nodes.add(u)
        nodes.add(v)

    return Block(
        name=f"{parent.name}_boundary",
        nodes=nodes,
        edges=set(boundary_edges),
        depth=parent.depth + 1,
        contribution=0.0,
        parent_name=parent.name,
        block_type="boundary",
        edge_to_query_edges={
            e: parent.edge_to_query_edges.get(e, [])
            for e in boundary_edges
        },
    )

def safe_predict_with_edges(
    model: CountingModelAdapter,
    data_graph,
    query_graph,
    active_edges: Set[Edge],
    label: str = "",
    zero_on_no_candidate: bool = True,
) -> float:
    """
    对 masked graph 做安全预测。

    FlowSC 的 C++ GQL 在某些极端 masked graph 上可能没有输出
    'Candidate Sizes'，这通常表示该 masked graph 没有有效候选匹配。
    对 boundary/context 这种辅助预测，遇到这种情况返回 0 更合理，
    否则层次分块会因为一个空背景图直接崩掉。
    """
    active_edges = {edge_key(u, v) for u, v in active_edges}

    if not active_edges:
        return 0.0

    try:
        return float(
            model.predict_with_edges(
                graph=data_graph,
                query_graph=query_graph,
                active_edges=active_edges,
            )
        )
    except RuntimeError as exc:
        msg = str(exc)

        if zero_on_no_candidate and (
            "Missing C++ filter output line" in msg
            or "Candidate Sizes" in msg
        ):
            print(
                f"[Warn] safe_predict_with_edges returns 0.0: "
                f"label={label}, |active_edges|={len(active_edges)}, error={msg}",
                flush=True,
            )
            return 0.0

        raise

def compute_boundary_reserve_contextual(
    parent: Block,
    boundary_edges: Set[Edge],
    model: Optional[CountingModelAdapter],
    data_graph,
    query_graph,
    context_blocks: Optional[List[Block]] = None,
    fixed_edges: Optional[Set[Edge]] = None,
    reliability_auditor=None,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    """
    在原图上下文中计算当前切边贡献。

    full_pred:
        f(context + parent)

    without_boundary_pred:
        f(context + parent - boundary_edges)

    context_pred:
        f(context)

    boundary_raw_drop:
        full_pred - without_boundary_pred

    parent_raw_drop:
        full_pred - context_pred

    boundary_ratio:
        boundary_raw_drop / parent_raw_drop

    boundary_contribution:
        parent.contribution * boundary_ratio
    """
    if model is None or not boundary_edges:
        return 0.0, 0.0, 0.0

    context_blocks = context_blocks or []

    # initial partition 只限制 explanation players，
    # 被过滤掉的原图边仍作为固定背景存在。
    context_edges = {
        edge_key(u, v)
        for u, v
        in (fixed_edges or set())
    }

    context_edges.update(
        union_block_edges(
            context_blocks
        )
    )
    parent_edges = {edge_key(u, v) for u, v in parent.edges}
    boundary_edges = {edge_key(u, v) for u, v in boundary_edges}

    full_edges = context_edges | parent_edges
    without_boundary_edges = context_edges | (parent_edges - boundary_edges)
    context_only_edges = context_edges

    print(
        f"[BoundaryPred] {parent.name}: "
        f"|context_edges|={len(context_edges)}, "
        f"|parent_edges|={len(parent_edges)}, "
        f"|boundary_edges|={len(boundary_edges)}, "
        f"|full_edges|={len(full_edges)}, "
        f"|without_boundary_edges|={len(without_boundary_edges)}",
        flush=True,
    )

    full_pred = safe_predict_with_edges(
        model=model,
        data_graph=data_graph,
        query_graph=query_graph,
        active_edges=full_edges,
        label=f"{parent.name}/full",
        zero_on_no_candidate=True,
    )

    without_boundary_pred = safe_predict_with_edges(
        model=model,
        data_graph=data_graph,
        query_graph=query_graph,
        active_edges=without_boundary_edges,
        label=f"{parent.name}/without_boundary",
        zero_on_no_candidate=True,
    )

    context_pred = safe_predict_with_edges(
        model=model,
        data_graph=data_graph,
        query_graph=query_graph,
        active_edges=context_only_edges,
        label=f"{parent.name}/context_only",
        zero_on_no_candidate=True,
    )

    # 只审计已经最终采用的 boundary cut。
    # choose_best_partition 里的几十个候选 cut 不逐个审计。
    if reliability_auditor is not None:
        reliability_auditor.audit_active_edges(

            stage="hierarchy_cut",

            case_id=(
                f"{parent.name}/"
                "boundary_cut"
            ),

            reference_active_edges=(
                full_edges
            ),

            perturbed_active_edges=(
                without_boundary_edges
            ),

            reference_prediction=(
                full_pred
            ),

            perturbed_prediction=(
                without_boundary_pred
            ),

            metadata={

                "parent_name": (
                    parent.name
                ),

                "depth": int(
                    parent.depth
                ),

                "boundary_edge_count": (
                    len(
                        boundary_edges
                    )
                ),

                "context_edge_count": (
                    len(
                        context_edges
                    )
                ),

                "parent_edge_count": (
                    len(
                        parent_edges
                    )
                ),
            },
        )

    boundary_raw_drop = max(full_pred - without_boundary_pred, 0.0)
    parent_raw_drop = max(full_pred - context_pred, 0.0)

    if parent_raw_drop <= eps:
        print(
            f"[Warn] {parent.name}: parent_raw_drop is too small. "
            f"full_pred={full_pred:.6f}, context_pred={context_pred:.6f}. "
            f"boundary contribution set to 0.",
            flush=True,
        )
        return 0.0, boundary_raw_drop, 0.0

    boundary_ratio = boundary_raw_drop / max(parent_raw_drop, eps)
    boundary_ratio = max(0.0, min(boundary_ratio, 1.0))

    boundary_contribution = float(parent.contribution) * boundary_ratio
    boundary_contribution = max(
        0.0,
        min(boundary_contribution, float(parent.contribution)),
    )

    print(
        f"[BoundaryPred] {parent.name}: "
        f"full={full_pred:.6f}, "
        f"without_boundary={without_boundary_pred:.6f}, "
        f"context={context_pred:.6f}, "
        f"boundary_raw_drop={boundary_raw_drop:.6f}, "
        f"parent_raw_drop={parent_raw_drop:.6f}, "
        f"boundary_ratio={boundary_ratio:.6f}, "
        f"boundary_contribution={boundary_contribution:.6f}",
        flush=True,
    )

    return boundary_contribution, boundary_raw_drop, boundary_ratio

def assign_contributions_with_boundary(
    parent: Block,
    children: List[Block],
    boundary_edges: Set[Edge],
    attributor: BlockAttributor,
    model: Optional[CountingModelAdapter],
    query_graph,
    data_graph,
    context_blocks: Optional[List[Block]] = None,
    reliability_auditor=None,
) -> None:
    """
    对一个父块做贡献分配：

        parent.contribution
        = parent.boundary_contribution
        + sum(child.contribution)

    切边：
        不作为 Shapley player；
        不挂到任何 child；
        作为固定背景传入 context；
        其贡献由原图上下文反事实单独计算。

    子块：
        只用内部边作为 player；
        Shapley 只决定 child_budget 在子块之间的比例。
    """
    context_blocks = context_blocks or []

    boundary_contribution, raw_drop, ratio = (
        compute_boundary_reserve_contextual(

            parent=parent,

            boundary_edges=(
                boundary_edges
            ),

            model=model,

            data_graph=data_graph,

            query_graph=query_graph,

            context_blocks=(
                context_blocks
            ),

            fixed_edges=getattr(
                attributor,
                "fixed_edges",
                set(),
            ),

            reliability_auditor=(
                reliability_auditor
            ),
        )
    )

    parent.boundary_edges = set(boundary_edges)
    parent.boundary_edge_count = len(boundary_edges)
    parent.boundary_raw_drop = raw_drop
    parent.boundary_ratio = ratio
    parent.boundary_contribution = boundary_contribution

    child_budget = float(parent.contribution) - float(boundary_contribution)
    child_budget = max(child_budget, 0.0)

    # parent_attr 表示扣除切边后的父块剩余结构
    parent_attr = Block(
        name=parent.name,
        nodes=set(parent.nodes),
        edges=set(parent.edges) - set(boundary_edges),
        depth=parent.depth,
        contribution=child_budget,
        parent_name=parent.parent_name,
        block_type=parent.block_type,
        edge_to_query_edges={
            e: qes
            for e, qes in parent.edge_to_query_edges.items()
            if e not in boundary_edges
        },
    )

    # 切边作为固定背景，不作为 player
    context_for_attr = list(context_blocks)

    if boundary_edges:
        context_for_attr.append(
            make_boundary_context_block(parent, boundary_edges)
        )

    raw_contribs = attributor.attribute(
        parent=parent_attr,
        children=children,
        model=model,
        query_graph=query_graph,
        data_graph=data_graph,
        context_blocks=context_for_attr,
    )

    # 保险起见，重新归一化到 child_budget
    scores = {
        child.name: max(float(raw_contribs.get(child.name, 0.0)), 0.0)
        for child in children
    }

    score_sum = sum(scores.values())

    if score_sum <= 1e-12:
        total_edges = sum(len(child.edges) for child in children)

        for child in children:
            if total_edges > 0:
                child.contribution = child_budget * len(child.edges) / total_edges
            else:
                child.contribution = child_budget / max(len(children), 1)

        return

    for child in children:
        child.contribution = child_budget * scores[child.name] / score_sum

def assign_contributions(
    parent: Block,
    children: List[Block],
    attributor: BlockAttributor,
    model: Optional[CountingModelAdapter],
    query_graph,
    data_graph,
    context_blocks: Optional[List[Block]] = None,
) -> None:
    contribs = attributor.attribute(parent, children, model, query_graph, data_graph, context_blocks or [])
    for child in children:
        child.contribution = contribs.get(child.name, 0.0)


def need_split(
    block: Block,
    total_data_nodes: int,
    original_prediction: float,
    cfg: HierConfig,
) -> bool:
    if block.depth >= cfg.max_depth:
        return False

    min_nodes = max(int(total_data_nodes * cfg.min_node_ratio), cfg.min_node_abs)
    min_contribution = max(
        abs(original_prediction) * cfg.min_contribution_ratio,
        cfg.min_contribution_abs,
    )

    if len(block.nodes) <= min_nodes:
        return False

    if len(block.edges) == 0:
        return False

    too_many_edges = len(block.edges) > cfg.max_leaf_edges

    if not too_many_edges and block.contribution < min_contribution:
        return False

    return True

def recursive_partition(
# 递归分块
    block: Block,
    total_data_nodes: int,
    original_prediction: float,
    model: Optional[CountingModelAdapter],
    attributor: BlockAttributor,
    query_graph,
    data_graph,
    cfg: HierConfig,
    rng: random.Random,
    context_blocks: Optional[List[Block]] = None,
    reliability_auditor=None,
) -> None:

    if context_blocks is None:
        context_blocks = []

    if not need_split(
        block=block,
        total_data_nodes=total_data_nodes,
        original_prediction=original_prediction,
        cfg=cfg,
    ):
        block.split_status = "stop_by_constraints"
        return

    if cfg.verbose:
        print(
            f"splitting {block.name}: depth={block.depth}, core_nodes={len(block.nodes)}, edges={len(block.edges)}")

    t0 = time.time()
    candidates = generate_candidate_partitions(
        block=block,
        total_data_nodes=total_data_nodes,
        cfg=cfg,
        rng=rng,
    )
    print(f"[Timer] {block.name} generate candidates: {len(candidates)}, time={time.time() - t0:.2f}s", flush=True)

    block.candidate_num = len(candidates)

    if cfg.verbose:
        print("candidate partitions of {}: {}".format(block.name, len(candidates)))

    t0 = time.time()
    best_parts = choose_best_partition(
        block=block,
        candidates=candidates,
        model=model,
        query_graph=query_graph,
        data_graph=data_graph,
        original_prediction=original_prediction,
        cfg=cfg,
    )
    print(f"[Timer] {block.name} choose partition time={time.time() - t0:.2f}s", flush=True)

    if best_parts is None:
        block.split_status = "no_valid_partition"
        return

    t0 = time.time()
    children, boundary_edges = restore_children(
        parent=block,
        parts=best_parts,
        cfg=cfg,
    )
    print(
        f"[Timer] {block.name} restore children: {len(children)}, "
        f"boundary_edges={len(boundary_edges)}, "
        f"time={time.time() - t0:.2f}s",
        flush=True,
    )

    t0 = time.time()
    assign_contributions_with_boundary(
        parent=block,
        children=children,
        boundary_edges=boundary_edges,
        attributor=attributor,
        model=model,
        query_graph=query_graph,
        data_graph=data_graph,
        context_blocks=context_blocks,
        reliability_auditor=reliability_auditor,
    )
    print(f"[Timer] {block.name} assign contributions time={time.time() - t0:.2f}s", flush=True)

    block.children = children
    block.split_status = "split"

    # 当前父块的切边要作为下一层解释的固定背景
    boundary_context = make_boundary_context_block(block, boundary_edges) if boundary_edges else None

    for child in children:
        child_context = list(context_blocks)
        child_context.extend(sibling for sibling in children if sibling.name != child.name)

        if boundary_context is not None:
            child_context.append(boundary_context)

        recursive_partition(
            block=child,
            total_data_nodes=total_data_nodes,
            original_prediction=original_prediction,
            model=model,
            attributor=attributor,
            query_graph=query_graph,
            data_graph=data_graph,
            cfg=cfg,
            rng=rng,
            context_blocks=child_context,
            reliability_auditor=reliability_auditor,
        )


def get_edge_query_map_for_edges(initial_result, edges: Set[Edge]):
    """
    从 initial_partition 的 reduced_graph 中取出：
        数据边 -> 可对应查询边
    """

    reduced_graph = initial_result.get("reduced_graph")

    if reduced_graph is None:
        return {}

    all_map = reduced_graph.get("edge_to_query_edges", {})

    result = {}

    for e in edges:
        e = edge_key(e[0], e[1])
        result[e] = all_map.get(e, [])

    return result


def initial_blocks_to_children(initial_result) -> List[Block]:
    """
    把 initial_partition 的初始块转成解释树第一层节点。
    """

    children = []

    for block in initial_result["blocks"]:
        edges = {
            edge_key(u, v)
            for u, v in block["edges"]
        }

        child = Block(
            name=f"block_{block['id']}",
            nodes=set(block["vertices"]),
            edges=edges,
            depth=1,
            contribution=0.0,
            parent_name="root",
            edge_to_query_edges=get_edge_query_map_for_edges(
                initial_result=initial_result,
                edges=edges,
            ),
        )

        children.append(child)

    return children


def build_root_from_initial_result(
    initial_result,
    original_prediction: float,
) -> Block:
    nodes = set()
    edges = set()
    edge_to_query_edges = {}

    for block in initial_result["blocks"]:
        nodes.update(block["vertices"])

        for u, v in block["edges"]:
            e = edge_key(u, v)
            edges.add(e)

    reduced_graph = initial_result.get("reduced_graph")

    if reduced_graph is not None:
        edge_to_query_edges = reduced_graph.get("edge_to_query_edges", {})

    root = Block(
        name="root",
        nodes=nodes,
        edges=edges,
        depth=0,
        contribution=original_prediction,
        parent_name=None,
        edge_to_query_edges=edge_to_query_edges,
    )

    return root


def run_hierarchical_partition(
    initial_result,
    model: Optional[CountingModelAdapter],
    attributor: Optional[BlockAttributor],
    query_graph=None,
    data_graph=None,
    original_prediction: Optional[float] = None,
    cfg: Optional[HierConfig] = None,
    reliability_auditor=None,
) -> Block:

    if cfg is None:
        cfg = HierConfig()

    if attributor is None:
        raise ValueError("必须传入正式的分块归因器，例如 ExactBlockShapleyAttributor。")

    if data_graph is None:
        data_graph = initial_result.get("data_graph")

    if query_graph is None:
        query_graph = initial_result.get("query_graph")

    if original_prediction is None:
        if model is None:
            raise ValueError("original_prediction 和 model 不能同时为空。")

        original_prediction = model.predict(
            graph=data_graph,
            query_graph=query_graph,
        )

    rng = random.Random(cfg.random_seed)

    root = build_root_from_initial_result(
        initial_result=initial_result,
        original_prediction=original_prediction,
    )

    initial_children = initial_blocks_to_children(initial_result)

    assign_contributions(
        parent=root,
        children=initial_children,
        attributor=attributor,
        model=model,
        query_graph=query_graph,
        data_graph=data_graph,
        context_blocks=[],
    )

    root.children = initial_children

    if isinstance(data_graph, dict) and "vertices" in data_graph:
        total_data_nodes = len(data_graph["vertices"])
    else:
        total_data_nodes = len(root.nodes)

    for child in root.children:
        child_context = [
            sibling
            for sibling in root.children
            if sibling.name != child.name
        ]

        recursive_partition(
            block=child,
            total_data_nodes=total_data_nodes,
            original_prediction=original_prediction,
            model=model,
            attributor=attributor,
            query_graph=query_graph,
            data_graph=data_graph,
            cfg=cfg,
            rng=rng,
            context_blocks=child_context,
            reliability_auditor=reliability_auditor,
        )

    return root

def iter_blocks(block: Block):
    yield block

    for child in block.children:
        yield from iter_blocks(child)


def fmt(x):
    return "None" if x is None else f"{float(x):.4f}"

def print_tree(block: Block, indent: int = 0) -> None:
    prefix = "    " * indent

    print(
        f"{prefix}{block.name} | "
        f"depth={block.depth} | "
        f"|V|={len(block.nodes)} | "
        f"|E|={len(block.edges)} | "
        f"contrib={block.contribution:.4f} | "
        f"boundary_contrib={fmt(block.boundary_contribution)} | "
        f"boundary_raw_drop={fmt(block.boundary_raw_drop)} | "
        f"boundary_ratio={fmt(block.boundary_ratio)} | "
        f"boundary_edges={block.boundary_edge_count} | "
        f"split={block.split_status}"
    )

    for child in block.children:
        print_tree(child, indent + 1)

def collect_blocks(root: Block) -> List[Block]:
    blocks = [root]

    for child in root.children:
        blocks.extend(collect_blocks(child))

    return blocks


def get_original_node_id(data_graph, node_id):
    """
    将层次分块内部节点编号转回原数据图节点编号。

    如果 data_graph 为空，就直接返回 node_id。
    """
    if data_graph is None:
        return node_id

    if isinstance(data_graph, dict) and "internal_to_orig" in data_graph:
        return data_graph["internal_to_orig"].get(node_id, node_id)

    return node_id


def save_block_graph(
    block: Block,
    path: str,
    data_graph=None,
    use_original_id: bool = True,
) -> None:

    nodes = sorted(block.nodes)
    edges = sorted(block.edges)

    degree = {u: 0 for u in nodes}

    for u, v in edges:
        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1

    id_map = {u: get_original_node_id(data_graph, u) for u in nodes} if use_original_id else {u: u for u in nodes}

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"t {len(nodes)} {len(edges)}\n")

        for u in nodes:
            out_id = id_map[u]

            label = data_graph["labels"][u] if isinstance(data_graph, dict) and "labels" in data_graph and u < len(data_graph["labels"]) else 0

            f.write(f"v {out_id} {label} {degree[u]}\n")

        for u, v in edges:
            out_u = id_map[u]
            out_v = id_map[v]
            f.write(f"e {out_u} {out_v} 0\n")

def save_boundary_edges(
    root: Block,
    output_dir: str,
    data_graph=None,
    use_original_id: bool = True,
) -> None:
    path = os.path.join(output_dir, "boundary_edges.txt")
    blocks = collect_blocks(root)

    with open(path, "w", encoding="utf-8") as f:
        f.write("parent\tdepth\tu\tv\n")

        for block in blocks:
            for u, v in sorted(block.boundary_edges):
                out_u = get_original_node_id(data_graph, u) if use_original_id else u
                out_v = get_original_node_id(data_graph, v) if use_original_id else v

                f.write(
                    f"{block.name}\t"
                    f"{block.depth}\t"
                    f"{out_u}\t"
                    f"{out_v}\n"
                )

def save_block_boundary_graph(
    block: Block,
    path: str,
    data_graph=None,
    use_original_id: bool = True,
) -> None:
    nodes = set()

    for u, v in block.boundary_edges:
        nodes.add(u)
        nodes.add(v)

    edges = sorted(block.boundary_edges)
    nodes = sorted(nodes)

    id_map = {
        u: get_original_node_id(data_graph, u)
        for u in nodes
    } if use_original_id else {u: u for u in nodes}

    degree = {u: 0 for u in nodes}

    for u, v in edges:
        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"t {len(nodes)} {len(edges)}\n")

        for u in nodes:
            out_id = id_map[u]
            label = (
                data_graph["labels"][u]
                if isinstance(data_graph, dict)
                and "labels" in data_graph
                and u < len(data_graph["labels"])
                else 0
            )

            f.write(f"v {out_id} {label} {degree[u]}\n")

        for u, v in edges:
            f.write(f"e {id_map[u]} {id_map[v]} 0\n")

def save_hierarchy_tree(
    root: Block,
    output_dir: str,
    data_graph=None,
    use_original_id: bool = True,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    blocks = collect_blocks(root)

    tree_path = os.path.join(output_dir, "tree.txt")

    with open(tree_path, "w", encoding="utf-8") as f:
        for block in blocks:
            f.write(
                f"{block.name} | "
                f"type={block.block_type} | "
                f"depth={block.depth} | "
                f"parent={block.parent_name} | "
                f"|V|={len(block.nodes)} | "
                f"|E|={len(block.edges)} | "
                f"contrib={block.contribution:.6f} | "
                f"boundary_contribution={block.boundary_contribution:.6f} | "
                f"boundary_raw_drop={block.boundary_raw_drop:.6f} | "
                f"boundary_ratio={block.boundary_ratio:.6f} | "
                f"boundary_edge_count={block.boundary_edge_count} | "
                f"candidate_num={block.candidate_num} | "
                f"split_status={block.split_status} | "
                f"selected_k={block.selected_k} | "
                f"selected_score={block.selected_score} | "
                f"selected_cross_edge_count={block.selected_cross_edge_count} | "
                f"\n"
            )

    for block in blocks:
        block_path = os.path.join(output_dir, f"{block.name}.graph")

        save_block_graph(
            block=block,
            path=block_path,
            data_graph=data_graph,
            use_original_id=use_original_id,
        )

        if block.boundary_edges:
            boundary_path = os.path.join(output_dir, f"{block.name}_boundary.graph")

            save_block_boundary_graph(
                block=block,
                path=boundary_path,
                data_graph=data_graph,
                use_original_id=use_original_id,
            )

    save_boundary_edges(
        root=root,
        output_dir=output_dir,
        data_graph=data_graph,
        use_original_id=use_original_id,
    )