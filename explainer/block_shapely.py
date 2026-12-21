import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

try:
    from .hierarchical_partition import (
        Block,
        BlockAttributor,
        CountingModelAdapter,
        Edge,
        edge_key,
    )
except ImportError:
    from hierarchical_partition import (
        Block,
        BlockAttributor,
        CountingModelAdapter,
        Edge,
        edge_key,
    )

@dataclass
class BlockShapleyConfig:
    # 玩家数不超过该值时使用精确 Shapley
    max_exact_players: int = 20

    # 玩家数过多时的近似方式：
    # "leave_one_out"：删除单个块，计算预测下降
    # "size"：直接按块边数分配，不调用模型
    large_player_mode: str = "leave_one_out"

    allocation_mode: str = "positive"
    fallback_to_size: bool = True
    use_cache: bool = False

def normalize_edges(edges: Set[Edge]) -> Set[Edge]:
    return {edge_key(u, v) for u, v in edges}

def get_all_graph_edges(graph) -> Set[Edge]:
    return normalize_edges(set(graph["edge_set"] if "edge_set" in graph else graph["edges"]))

def block_edges(block: Block) -> Set[Edge]:
    return normalize_edges(set(block.edges))

def union_block_edges(blocks: List[Block]) -> Set[Edge]:
    return set().union(*(block_edges(block) for block in blocks)) if blocks else set()

class ExactBlockShapleyAttributor(BlockAttributor):
# 块级shapely归因
    def __init__(
            self,
            cfg: Optional[
                BlockShapleyConfig
            ] = None,
            reliability_auditor=None,
    ):
        self.cfg = (
            cfg
            if cfg is not None
            else BlockShapleyConfig()
        )

        self.fixed_edges = None

        self.reliability_auditor = (
            reliability_auditor
        )
        # self.cache: Dict[frozenset, float] = {}

        # main.py 中已经计算好的完整图原始预测值
        self.original_prediction: Optional[float] = None

    def set_original_prediction(self, value: float) -> None:
        """
        保存 main.py 已经计算好的完整图预测值，
        避免初始块 LOO 时再次调用模型计算完整图。
        """
        self.original_prediction = float(value)

    def init_explanation_space(self, root: Block, data_graph) -> None:
        self.fixed_edges = get_all_graph_edges(data_graph) - block_edges(root)

    def build_active_edges(
            self,
            players: List[Block],
            context_blocks: List[Block],
            mask: int,
    ) -> Set[Edge]:

        active = set(self.fixed_edges)
        active.update(union_block_edges(context_blocks))

        for i, player in enumerate(players):
            if mask & (1 << i):
                active.update(block_edges(player))

        return active


    def predict_value(
            self,
            model: CountingModelAdapter,
            data_graph,
            query_graph,
            active_edges: Set[Edge],
    ) -> float:
        """
        调用 GNN 子图计数模型进行一次预测。

        不缓存 active_edges，因为每个反事实图都不同且只使用一次。
        """

        active_edges = normalize_edges(active_edges)

        value = model.predict_with_edges(
            graph=data_graph,
            query_graph=query_graph,
            active_edges=active_edges,
        )

        return float(value)

    def compute_coalition_values(
            self,
            players: List[Block],
            context_blocks: List[Block],
            model: CountingModelAdapter,
            query_graph,
            data_graph,
            group_name: str,
    ) -> Dict[int, float]:

        n = len(players)

        if n > self.cfg.max_exact_players:
            raise ValueError(
                f"当前 player 数为 {n}，精确枚举需要 2^{n} 次预测，"
                f"超过 max_exact_players={self.cfg.max_exact_players}。"
            )

        values = {}

        for mask in range(1 << n):
            active_edges = self.build_active_edges(players, context_blocks, mask)
            values[mask] = self.predict_value(model, data_graph, query_graph, active_edges)

        if (
                self.reliability_auditor
                is not None
                and
                n > 0
        ):

            # full coalition 是 reference
            full_mask = (
                    (1 << n)
                    -
                    1
            )

            reference_edges = (
                self.build_active_edges(
                    players,
                    context_blocks,
                    full_mask,
                )
            )

            reference_value = float(
                values[
                    full_mask
                ]
            )

            # full_mask 自己没必要检查，
            # 因为它就是 reference。
            candidate_masks = list(
                range(
                    full_mask
                )
            )

            sampled_masks = (
                self.reliability_auditor
                .sample_items(

                    candidate_masks,

                    group_key=(
                        f"exact_shapley:"
                        f"{group_name}:"
                        f"n={n}"
                    ),
                )
            )

            for mask in sorted(
                    sampled_masks
            ):
                active_edges = (
                    self.build_active_edges(
                        players,
                        context_blocks,
                        mask,
                    )
                )

                selected_players = [

                    players[i].name

                    for i
                    in range(n)

                    if mask
                       &
                       (1 << i)
                ]

                (
                    self.reliability_auditor
                    .audit_active_edges(

                        stage=(
                            "shapley_exact"
                        ),

                        case_id=(
                            f"{group_name}/"
                            f"mask_{mask}"
                        ),

                        reference_active_edges=(
                            reference_edges
                        ),

                        perturbed_active_edges=(
                            active_edges
                        ),

                        reference_prediction=(
                            reference_value
                        ),

                        perturbed_prediction=float(
                            values[
                                mask
                            ]
                        ),

                        metadata={

                            "group_name": (
                                group_name
                            ),

                            "player_count": n,

                            "mask": int(
                                mask
                            ),

                            "selected_player_count": (
                                len(
                                    selected_players
                                )
                            ),

                            "selected_players": (
                                selected_players
                            ),
                        },
                    )
                )

        return values


    def approximate_leave_one_out(
            self,
            players: List[Block],
            context_blocks: List[Block],
            model: CountingModelAdapter,
            query_graph,
            data_graph,
            group_name: str,
    ) -> List[float]:
        """
        对每个块计算删除反事实下降值：

            raw_drop_i = v(N) - v(N \\ {i})

        返回 raw_drop。
        后续 shapley_to_contribution() 会将这些值归一化，
        并按比例分摊 parent.contribution。
        """

        import time

        n = len(players)

        # 完整解释空间
        full_edges = set(self.fixed_edges)
        full_edges.update(union_block_edges(context_blocks))
        full_edges.update(union_block_edges(players))

        if self.original_prediction is not None:
            full_value = float(self.original_prediction)

            print(
                f"[Block attribution] reuse original prediction, "
                f"players={n}, "
                f"active_edges={len(full_edges)}, "
                f"value={full_value:.6f}",
                flush=True,
            )

        else:
            print(
                f"[Block attribution] original prediction unavailable, "
                f"recompute full prediction, "
                f"players={n}, active_edges={len(full_edges)}",
                flush=True,
            )

            full_t0 = time.time()

            full_value = self.predict_value(
                model=model,
                data_graph=data_graph,
                query_graph=query_graph,
                active_edges=full_edges,
            )

            print(
                f"[Block attribution] full prediction finished, "
                f"value={full_value:.6f}, "
                f"time={time.time() - full_t0:.2f}s",
                flush=True,
            )

        raw_drops = []

        audit_indices = set()

        if (
                self.reliability_auditor
                is not None
                and
                n > 0
        ):
            audit_indices = (
                self.reliability_auditor
                .sample_items(

                    list(
                        range(n)
                    ),

                    group_key=(
                        f"shapley_loo:"
                        f"{group_name}:"
                        f"n={n}"
                    ),
                )
            )

        for i, player in enumerate(players):
            player_edge_set = block_edges(player)

            removed_edges = set(full_edges)
            removed_edges.difference_update(player_edge_set)

            print(
                f"[Block attribution] START "
                f"{i + 1}/{n}, "
                f"block={player.name}, "
                f"block_edges={len(player_edge_set)}, "
                f"remaining_edges={len(removed_edges)}",
                flush=True,
            )


            t0 = time.time()

            without_value = model.predict_with_edges(
                graph=data_graph,
                query_graph=query_graph,
                active_edges=removed_edges,
            )
            without_value = float(without_value)


            elapsed = time.time() - t0
            raw_drop = float(full_value - without_value)

            if (
                    self.reliability_auditor
                    is not None
                    and
                    i in audit_indices
            ):
                (
                    self.reliability_auditor
                    .audit_active_edges(

                        stage="shapley_loo",

                        case_id=(
                            f"{group_name}/"
                            f"remove_"
                            f"{player.name}"
                        ),

                        reference_active_edges=(
                            full_edges
                        ),

                        perturbed_active_edges=(
                            removed_edges
                        ),

                        reference_prediction=(
                            full_value
                        ),

                        perturbed_prediction=(
                            without_value
                        ),

                        metadata={

                            "group_name": (
                                group_name
                            ),

                            "player_count": n,

                            "removed_player": (
                                player.name
                            ),

                            "removed_player_edge_count": (
                                len(
                                    player_edge_set
                                )
                            ),
                        },
                    )
                )

            # 只使用正向下降作为归因权重
            positive_drop = max(raw_drop, 0.0)
            raw_drops.append(positive_drop)

            print(
                f"[Block attribution] FINISH "
                f"{i + 1}/{n}, "
                f"block={player.name}, "
                f"time={elapsed:.2f}s, "
                f"full={full_value:.6f}, "
                f"without={without_value:.6f}, "
                f"raw_drop={raw_drop:.6f}, "
                f"positive_drop={positive_drop:.6f}",
                flush=True,
            )
            # 当前删除图之后不再使用，及时释放引用
            del removed_edges

        total_drop = sum(raw_drops)

        print(
            f"[Block attribution] LOO finished: "
            f"players={n}, "
            f"sum_positive_drop={total_drop:.6f}",
            flush=True,
        )

        return raw_drops

    def exact_shapley(
            self,
            players: List[Block],
            coalition_values: Dict[int, float],
    ) -> List[float]:
        """精确 Shapley 计算。"""

        n = len(players)
        fact = [math.factorial(i) for i in range(n + 1)]
        phi = [0.0 for _ in range(n)]

        for i in range(n):
            bit_i = 1 << i

            for mask in range(1 << n):
                if mask & bit_i:
                    continue

                s = mask.bit_count()
                weight = (
                    fact[s]
                    * fact[n - s - 1]
                    / fact[n]
                )

                phi[i] += weight * (
                    coalition_values[mask | bit_i]
                    - coalition_values[mask]
                )

        return phi

    def shapley_to_contribution(
            self,
            parent: Block,
            players: List[Block],
            phi: List[float],
    ) -> Dict[str, float]:

        if self.cfg.allocation_mode == "positive":
            scores = [max(x, 0.0) for x in phi]

        elif self.cfg.allocation_mode == "absolute":
            scores = [abs(x) for x in phi]

        elif self.cfg.allocation_mode == "signed":
            scores = list(phi)

        else:
            raise ValueError(
                f"unknown allocation_mode: "
                f"{self.cfg.allocation_mode}"
            )

        total = sum(scores)

        if abs(total) < 1e-12:
            if self.cfg.fallback_to_size:
                scores = [
                    float(max(len(player.edges), 1))
                    for player in players
                ]
            else:
                scores = [1.0 for _ in players]

            total = sum(scores)

        parent_value = float(parent.contribution)
        contributions: Dict[str, float] = {}

        allocated_sum = 0.0

        for player, score in zip(players[:-1], scores[:-1]):
            contribution = parent_value * float(score) / float(total)
            contributions[player.name] = contribution
            allocated_sum += contribution

        # 最后一个块使用差值补齐浮点误差
        last_player = players[-1]
        contributions[last_player.name] = parent_value - allocated_sum

        print(
            f"[Block attribution] normalized contribution: "
            f"parent={parent.name}, "
            f"parent_value={parent_value:.6f}, "
            f"children_sum={sum(contributions.values()):.6f}",
            flush=True,
        )

        return contributions

    def attribute(
            self,
            parent: Block,
            children: List[Block],
            model: CountingModelAdapter,
            query_graph,
            data_graph,
            context_blocks: Optional[List[Block]] = None,
    ) -> Dict[str, float]:

        if model is None:
            raise ValueError(
                "ExactBlockShapleyAttributor "
                "需要传入训练好的 GNN 子图计数模型。"
            )

        if context_blocks is None:
            context_blocks = []

        if self.fixed_edges is None:
            self.init_explanation_space(
                root=parent,
                data_graph=data_graph,
            )

        players = list(children)

        if not players:
            return {}

        n = len(players)

        if n <= self.cfg.max_exact_players:
            print(
                f"[Block attribution] player 数量为 {n}，"
                f"使用精确 Shapley，需要计算 {1 << n} 个联盟。",
                flush=True,
            )

            coalition_values = self.compute_coalition_values(
                players=players,
                context_blocks=context_blocks,
                model=model,
                query_graph=query_graph,
                data_graph=data_graph,
                group_name=parent.name,
            )

            phi = self.exact_shapley(
                players=players,
                coalition_values=coalition_values,
            )

        else:
            print(
                f"[Block attribution] player 数量为 {n}，"
                f"超过 max_exact_players="
                f"{self.cfg.max_exact_players}，"
                f"切换到 {self.cfg.large_player_mode} 近似归因。",
                flush=True,
            )

            if self.cfg.large_player_mode == "leave_one_out":
                phi = self.approximate_leave_one_out(
                    players=players,
                    context_blocks=context_blocks,
                    model=model,
                    query_graph=query_graph,
                    data_graph=data_graph,
                    group_name=parent.name,
                )

            elif self.cfg.large_player_mode == "size":
                phi = [
                    float(max(len(player.edges), 1))
                    for player in players
                ]

            else:
                raise ValueError(
                    f"未知 large_player_mode: "
                    f"{self.cfg.large_player_mode}"
                )

        return self.shapley_to_contribution(
            parent=parent,
            players=players,
            phi=phi,
        )

