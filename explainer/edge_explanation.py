import time
import csv
import os
import random
import sys
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import gc
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))

for _path in (_PROJECT_ROOT, _THIS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from hierarchical_partition import Block, Edge, edge_key
from model_adapter import get_all_graph_edges, make_graph_with_edges

@dataclass
class HCERedundantExplainerConfig:
    top_r_per_block: int = 5
    block_stop_ratio: float = 0.9
    max_rounds: int = 100
    max_edges_per_block: int = 50
    min_block_edges: int = 1
    min_block_cf_drop: float = 1e-8
    min_edge_drop: float = 0.0

    positive_grad_only: bool = True

    # 梯度筛选只在叶子块边构成的当前解释图上进行。
    # 初始过滤掉的边、层次分块切边、以及已经选中的删边，都不作为梯度背景边。
    gradient_on_leaf_edge_universe: bool = True

    # 在层次分块剪枝后的精简图上做边解释（等价于 resume 脚本的 G = hierarchy/root.graph）
    explain_on_pruned_graph: bool = True

    # Stage 2 尺寸缓存：边数小于该值的叶子块按 (|V|,|E|) 只算一次；0 关闭
    block_target_size_cache_max_edges: int = 10

    run_all_one_mask_check: bool = True
    all_one_rtol: float = 1e-6

    random_seed: int = 0
    eps: float = 1e-8
    output_dir: Optional[str] = None
    checkpoint_every: int = 1  # 每几轮落盘一次，1就是每轮都存
    incremental_save: bool = True  # 开关，不想用了设False就回到原来行为

    verbose: bool = True

@dataclass
class EdgeExplanationRecord:
    round_id: int
    block_name: str
    edge: Edge
    gradient_score: float
    prediction_before: float
    prediction_after_single: float
    conditional_drop: float
    block_cumulative_drop: float
    block_target_drop: float
    block_drop_ratio: float

@dataclass
class RoundRecord:
    round_id: int
    selected_edges: List[Edge]
    predicted_drop_sum: float
    true_prediction_before: float
    true_prediction_after: float
    true_round_drop: float
    interaction_error: float
    interaction_relative_error: float

@dataclass
class HCERedundantExplainerResult:
    leaf_blocks: List[Block]
    candidate_edges: List[Edge]
    edge_to_block: Dict[Edge, str]
    block_target_drop: Dict[str, float]
    initial_gradient_score: Dict[Edge, float]
    explained_edges: List[Edge]
    edge_records: List[EdgeExplanationRecord]
    round_records: List[RoundRecord]
    diagnostics: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 基础工具函数
# ---------------------------------------------------------------------------

def normalize_edges(edges: Iterable[Edge]) -> List[Edge]:
    """
    规范化无向边，并去重。
    """
    seen = set()
    result: List[Edge] = []

    for u, v in edges:
        e = edge_key(int(u), int(v))
        if e not in seen:
            seen.add(e)
            result.append(e)

    return result

def collect_leaf_blocks(block: Block) -> List[Block]:
    if not block.children:
        return [block]

    leaves = []
    for child in block.children:
        leaves.extend(collect_leaf_blocks(child))
    return leaves

def build_leaf_candidate_edges(root: Block, cfg: HCERedundantExplainerConfig):
    leaves = [block for block in collect_leaf_blocks(root) if len(block.edges) >= cfg.min_block_edges]

    candidate_edges = []
    edge_to_block = {}
    block_map = {block.name: block for block in leaves}

    for block in leaves:
        for edge in normalize_edges(block.edges):
            if edge not in edge_to_block:
                candidate_edges.append(edge)
                edge_to_block[edge] = block.name
            else:
                old_block = block_map[edge_to_block[edge]]
                if float(block.contribution) > float(old_block.contribution):
                    edge_to_block[edge] = block.name

    block_edges = {block.name: [] for block in leaves}
    for edge in candidate_edges:
        block_edges[edge_to_block[edge]].append(edge)

    return leaves, candidate_edges, edge_to_block, block_edges

def adapter_device(model) -> torch.device:
    device = getattr(model, "torch_device", None)

    if device is not None:
        return torch.device(device)

    wrapped = getattr(model, "model", model)

    try:
        return next(wrapped.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")

def zero_model_grads_for_explainer(model) -> None:
    """
    清理模型参数梯度。

    边解释只需要 edge mask 的梯度，不需要训练 GNN 参数。
    如果不清理，反复 backward 后模型参数 grad 可能持续占用显存。
    """
    candidates = [model]

    for attr in ("model", "net", "gnn", "module", "count_model"):
        if hasattr(model, attr):
            candidates.append(getattr(model, attr))

    seen = set()

    for obj in candidates:
        if obj is None:
            continue

        obj_id = id(obj)

        if obj_id in seen:
            continue

        seen.add(obj_id)

        if hasattr(obj, "zero_grad"):
            try:
                obj.zero_grad(set_to_none=True)
            except TypeError:
                obj.zero_grad()


def cuda_cleanup_for_explainer(
    force_empty_cache: bool = False,
    synchronize: bool = False,
) -> None:
    """
    清理 Python 引用和可选 CUDA 缓存。

    默认不 synchronize、不 empty_cache，速度更快；
    每隔若干轮或解释结束时再做深度清理。
    """
    gc.collect()

    if torch.cuda.is_available():
        if synchronize:
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass

        if force_empty_cache:
            torch.cuda.empty_cache()

def clear_masked_adapter_cache(model, clear_batch: bool = False) -> None:
    """
    清理 masked FlowSC adapter 中为梯度解释临时建立的缓存。

    edge explanation 每一轮的 current_graph 和 candidate_edges 都在变化，
    layout cache 几乎不会复用；长期保留会持续占用 CUDA 显存。
    """
    if hasattr(model, "clear_explainer_cache"):
        model.clear_explainer_cache(clear_batch=clear_batch)
        return

    if hasattr(model, "_masked_layout_cache"):
        model._masked_layout_cache.clear()

    if clear_batch and hasattr(model, "_masked_batch_cache"):
        model._masked_batch_cache.clear()


def freeze_model_parameters_for_explainer(model):
    """
    边解释只对 edge_mask 求梯度，不需要训练或归因到 FlowSC 参数。

    返回被修改过的参数及其原 requires_grad 状态，便于结束后恢复。
    """
    changed = []
    candidates = []

    for obj in (model, getattr(model, "model", None)):
        if obj is not None and hasattr(obj, "parameters"):
            candidates.append(obj)

    seen = set()

    for obj in candidates:
        for param in obj.parameters():
            param_id = id(param)

            if param_id in seen:
                continue

            seen.add(param_id)
            changed.append((param, bool(param.requires_grad)))
            param.requires_grad_(False)

    return changed

def restore_model_parameters_after_explainer(changed) -> None:
    for param, requires_grad in changed:
        param.requires_grad_(requires_grad)

def gradient_edge_scores(
    model,
    graph,
    query_graph,
    candidate_edges: Sequence[Edge],
    positive_only: bool = True,
):
    if not hasattr(model, "forward_count_with_edge_mask"):
        raise TypeError("当前模型不支持 forward_count_with_edge_mask，不能使用梯度边筛选。")

    edges = normalize_edges(candidate_edges)

    if hasattr(model, "effective_candidate_edges"):
        edges = normalize_edges(model.effective_candidate_edges(graph, query_graph, edges))

    if not edges:
        return {}, 0.0, []

    device = adapter_device(model)
    zero_model_grads_for_explainer(model)

    edge_mask = torch.ones(
        len(edges),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )

    pred = None
    pred_scalar = None

    try:
        pred = model.forward_count_with_edge_mask(
            graph=graph,
            query_graph=query_graph,
            candidate_edges=edges,
            edge_mask=edge_mask,
        )

        pred_scalar = pred.reshape(-1)[0]

        # 只取 pred 对 edge_mask 的梯度。
        # 不使用 backward()，避免给 FlowSC 参数累积 grad，也减少长轮次 CUDA 压力。
        grad_tensor = torch.autograd.grad(
            outputs=pred_scalar,
            inputs=edge_mask,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )[0]

        if grad_tensor is None:
            grad_tensor = torch.zeros_like(edge_mask)

        grad = grad_tensor.detach().cpu()
        pred_value = float(pred_scalar.detach().cpu().item())

    finally:
        # 释放本轮 autograd graph 和 sparse layout GPU tensor。
        # 注意：这里不 empty_cache，不 synchronize，避免每轮都被 CUDA 同步拖慢。
        del pred
        del pred_scalar
        zero_model_grads_for_explainer(model)
        clear_masked_adapter_cache(model, clear_batch=True)
        cuda_cleanup_for_explainer(force_empty_cache=False, synchronize=False)

    if positive_only:
        scores = {edge: max(float(grad[i]), 0.0) for i, edge in enumerate(edges)}
    else:
        scores = {edge: abs(float(grad[i])) for i, edge in enumerate(edges)}

    return scores, pred_value, edges

def top_r_edges_for_block(
    block_name: str,
    block_edges: Dict[str, List[Edge]],
    selected_edges: Set[Edge],
    gradient_score: Dict[Edge, float],
    r: int,
) -> List[Edge]:
    edges = [edge for edge in block_edges.get(block_name, []) if edge not in selected_edges]
    edges.sort(key=lambda e: (-gradient_score.get(e, 0.0), e[0], e[1]))
    return edges[:r]


def collect_pruned_graph_edges(root: Block) -> Set[Edge]:
    """root 下所有块内部边 + 切边的并集，即 hierarchy/root.graph 的边集。"""
    edges: Set[Edge] = set()

    def walk(block: Block):
        edges.update(normalize_edges(block.edges))
        edges.update(normalize_edges(getattr(block, "boundary_edges", set())))
        for child in block.children:
            walk(child)

    walk(root)
    return edges


def make_pruned_data_graph(data_graph, root: Block):
    return make_graph_with_edges(data_graph, collect_pruned_graph_edges(root))


def compute_block_target_drops_cached(
    model,
    data_graph,
    query_graph,
    original_pred: float,
    leaves: Sequence[Block],
    cfg: HCERedundantExplainerConfig,
    reliability_auditor=None,
) -> Dict[str, float]:
    """compute_block_target_drops 的加速版：小块按 (|V|,|E|) 尺寸缓存。"""
    target: Dict[str, float] = {}
    cache: Dict[Tuple[int, int], float] = {}
    max_cached_edges = int(cfg.block_target_size_cache_max_edges)

    for block in leaves:
        edges = normalize_edges(block.edges)

        if not edges:
            target[block.name] = 0.0
            continue

        key = (len(block.nodes), len(edges))
        use_cache = max_cached_edges > 0 and len(edges) < max_cached_edges

        if use_cache and key in cache:
            target[block.name] = cache[key]
            if cfg.verbose:
                print(f"[BlockTarget] HIT {block.name} key={key} reuse={cache[key]:.6g}")
            continue

        after = model.predict_without_edges(
            graph=data_graph,
            query_graph=query_graph,
            removed_edges=set(edges),
        )

        if reliability_auditor is not None:
            reliability_auditor.audit_removed_edges(
                stage="edge_block_target",
                case_id=f"{block.name}/delete_leaf_block",
                reference_removed_edges=set(),
                perturbed_removed_edges=set(edges),
                reference_prediction=float(original_pred),
                perturbed_prediction=float(after),
                metadata={"block_name": block.name, "block_edge_count": len(edges)},
            )

        target[block.name] = max(float(original_pred) - float(after), 0.0)

        if use_cache:
            cache[key] = target[block.name]

        if cfg.verbose:
            print(f"[BlockTarget] MISS {block.name}: |E|={len(edges)} target_drop={target[block.name]:.6g}")

    return target

def save_incremental_edge_outputs(
    *,
    output_dir: str,
    data_graph,
    candidate_edges,
    edge_to_block,
    block_target_drop,
    initial_gradient_score,
    explained_edges,
    edge_records,
    round_records,
    original_pred: float,
    current_pred: float,
    round_id: int,
) -> None:
    """每轮结束调一次，全量重写6个文件，不是append。"""
    os.makedirs(output_dir, exist_ok=True)
    true_total_drop = float(original_pred) - float(current_pred)
    phi_sum = float(sum(r.conditional_drop for r in edge_records))
    diagnostics = {
        "original_pred": float(original_pred),
        "after_pred": float(current_pred),
        "true_total_drop": float(true_total_drop),
        "sum_edge_contribution": float(phi_sum),
        "sum_edge_contribution_error": float(abs(phi_sum - true_total_drop)),
        "sum_edge_contribution_relative_error": float(
            abs(phi_sum - true_total_drop) / (abs(true_total_drop) + 1e-8)),
        "explained_edge_count": float(len(explained_edges)),
        "round_count": float(len(round_records)),
        "last_completed_round": float(round_id),
        "runtime_sec": -1.0,  # 中间快照不可恢复，最终版会重算
    }
    partial = HCERedundantExplainerResult(
        leaf_blocks=[],
        candidate_edges=list(candidate_edges),
        edge_to_block=dict(edge_to_block),
        block_target_drop=dict(block_target_drop),
        initial_gradient_score=dict(initial_gradient_score),
        explained_edges=list(explained_edges),
        edge_records=list(edge_records),
        round_records=list(round_records),
        diagnostics=diagnostics,
    )
    # 直接复用最后的save_outputs，保证6个文件格式和最终版完全一样
    save_outputs(partial, data_graph, output_dir)
    # 第7个小文件：只写一个数字，标记跑到第几轮
    tmp = os.path.join(output_dir, "last_completed_round.txt.tmp")
    final = os.path.join(output_dir, "last_completed_round.txt")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(int(round_id)))
    os.replace(tmp, final)
    print(f"[Checkpoint] round {round_id} saved to {output_dir}")

def block_synchronous_counterfactual_greedy(
    model,
    data_graph,
    query_graph,
    candidate_edges: Sequence[Edge],
    edge_to_block: Dict[Edge, str],
    block_edges: Dict[str, List[Edge]],
    block_target_drop: Dict[str, float],
    original_pred: float,
    cfg: HCERedundantExplainerConfig,
    reliability_auditor=None,
):
    all_graph_edges = get_all_graph_edges(data_graph)
    candidate_edges = [edge for edge in normalize_edges(candidate_edges) if edge in all_graph_edges]

    # 反事实计数仍然在原始完整数据图背景下做；
    # 但梯度筛选要在“当前解释图”上做。
    # 当前解释图的边宇宙 = 所有叶子块候选边。
    # 因此初始过滤掉的边、层次切边、以及后续已选中的删边都不会作为梯度背景边。
    gradient_universe_edges: Set[Edge] = set(candidate_edges)

    if not cfg.gradient_on_leaf_edge_universe:
        # 保留一个开关，便于和旧版本做消融对比。
        gradient_universe_edges = set(all_graph_edges)

    selected_global: Set[Edge] = set()
    explained_edges: List[Edge] = []
    edge_records: List[EdgeExplanationRecord] = []
    round_records: List[RoundRecord] = []
    initial_gradient_score: Dict[Edge, float] = {}

    block_cum_drop = {name: 0.0 for name in block_edges}
    block_selected_count = {name: 0 for name in block_edges}
    active_blocks = {
        name
        for name, edges in block_edges.items()
        if edges and block_target_drop.get(name, 0.0) > cfg.min_block_cf_drop
    }

    current_pred = float(original_pred)
    round_id = 0

    # 记录初始梯度图预测，方便判断“原图解释目标”和“梯度筛选背景”的差距。
    initial_gradient_graph_pred: Optional[float] = None

    while (
            active_blocks
            and
            round_id
            <
            cfg.max_rounds
    ):

        round_id += 1

        # 本轮开始之前已经删除的边。
        # 所有本轮 single-edge CF 都以此为 reference。
        selected_before_round = set(
            selected_global
        )

        # 本轮梯度图：只保留还没有被选中的梯度宇宙边。
        # 默认梯度宇宙是叶子块候选边，因此不包含过滤边和分块切边。
        current_gradient_edges = gradient_universe_edges - selected_global
        current_graph = make_graph_with_edges(data_graph, current_gradient_edges)

        remaining_edges = [
            edge
            for edge in candidate_edges
            if edge not in selected_global and edge_to_block.get(edge, "") in active_blocks
        ]

        if not remaining_edges:
            break

        gradient_score, masked_pred, effective_edges = gradient_edge_scores(
            model=model,
            graph=current_graph,
            query_graph=query_graph,
            candidate_edges=remaining_edges,
            positive_only=cfg.positive_grad_only,
        )

        if round_id == 1:
            initial_gradient_score = dict(gradient_score)

        # 注意：masked_pred 是“当前梯度图 + 全 1 mask”的预测，
        # 不是原始完整数据图背景下的 current_pred。
        # 因此一致性检查必须和 current_graph 的普通预测比较。
        gradient_graph_pred = None

        if cfg.run_all_one_mask_check:
            gradient_graph_pred = float(model.predict(
                graph=current_graph,
                query_graph=query_graph,
            ))

            if initial_gradient_graph_pred is None:
                initial_gradient_graph_pred = gradient_graph_pred

            rel_err = abs(masked_pred - gradient_graph_pred) / (abs(gradient_graph_pred) + cfg.eps)

            if rel_err > cfg.all_one_rtol:
                warnings.warn(
                    "Gradient mask prediction is inconsistent with the gradient graph prediction: "
                    f"relative_error={rel_err:.6g}, tolerance={cfg.all_one_rtol:.6g}. "
                    "This check should compare against the leaf-edge gradient graph, not the full original graph. "
                    "Continuing with masked_pred for downstream evaluation.",
                    RuntimeWarning,
                )
        else:
            if initial_gradient_graph_pred is None:
                initial_gradient_graph_pred = float(masked_pred)

        effective_set = set(effective_edges)
        proposals = []

        for block_name in sorted(list(active_blocks)):
            pool = [
                edge
                for edge in top_r_edges_for_block(block_name, block_edges, selected_global, gradient_score, cfg.top_r_per_block)
                if edge in effective_set
            ]

            if not pool:
                active_blocks.remove(block_name)
                continue

            best_edge, best_after, best_drop = None, None, -float("inf")

            for edge in pool:
                after = model.predict_without_edges(
                    graph=data_graph,
                    query_graph=query_graph,
                    removed_edges=selected_global | {edge},
                )

                if reliability_auditor is not None:
                    (
                        reliability_auditor
                        .audit_removed_edges(

                            stage=(
                                "edge_cf_candidate"
                            ),

                            case_id=(

                                f"round_{round_id}/"

                                f"{block_name}/"

                                f"edge_"
                                f"{edge[0]}_"
                                f"{edge[1]}"
                            ),

                            reference_removed_edges=(
                                set(
                                    selected_global
                                )
                            ),

                            perturbed_removed_edges=(

                                    set(
                                        selected_global
                                    )

                                    |

                                    {
                                        edge
                                    }
                            ),

                            reference_prediction=float(
                                current_pred
                            ),

                            perturbed_prediction=float(
                                after
                            ),

                            metadata={

                                "round_id": (
                                    round_id
                                ),

                                "block_name": (
                                    block_name
                                ),

                                "edge_u": int(
                                    edge[0]
                                ),

                                "edge_v": int(
                                    edge[1]
                                ),

                                "gradient_score": float(
                                    gradient_score.get(
                                        edge,
                                        0.0,
                                    )
                                ),

                                "pool_size": (
                                    len(
                                        pool
                                    )
                                ),
                            },
                        )
                    )

                drop = current_pred - float(after)
                grad = gradient_score.get(edge, 0.0)
                best_grad = gradient_score.get(best_edge, 0.0) if best_edge is not None else -float("inf")

                if best_edge is None or drop > best_drop or (abs(drop - best_drop) <= cfg.eps and (grad, edge) > (best_grad, best_edge)):
                    best_edge, best_after, best_drop = edge, float(after), float(drop)

            if best_edge is None or best_drop <= cfg.min_edge_drop:
                active_blocks.remove(block_name)
                continue

            proposals.append((block_name, best_edge, best_after, best_drop, gradient_score.get(best_edge, 0.0)))

        if not proposals:
            break

        round_pred_before = current_pred
        round_drop_sum = sum(x[3] for x in proposals)

        for block_name, edge, after_single, drop, grad_score in proposals:
            selected_global.add(edge)
            explained_edges.append(edge)
            block_cum_drop[block_name] += drop
            block_selected_count[block_name] += 1

            target = block_target_drop.get(block_name, 0.0)
            ratio = block_cum_drop[block_name] / (target + cfg.eps)

            edge_records.append(EdgeExplanationRecord(
                round_id=round_id,
                block_name=block_name,
                edge=edge,
                gradient_score=float(grad_score),
                prediction_before=round_pred_before,
                prediction_after_single=float(after_single),
                conditional_drop=float(drop),
                block_cumulative_drop=float(block_cum_drop[block_name]),
                block_target_drop=float(target),
                block_drop_ratio=float(ratio),
            ))

        current_pred = float(model.predict_without_edges(
            graph=data_graph,
            query_graph=query_graph,
            removed_edges=selected_global,
        ))

        if reliability_auditor is not None:
            (
                reliability_auditor
                .audit_removed_edges(

                    stage=(
                        "edge_round_state"
                    ),

                    case_id=(
                        f"round_{round_id}/"
                        "cumulative_state"
                    ),

                    reference_removed_edges=(
                        selected_before_round
                    ),

                    perturbed_removed_edges=(
                        set(
                            selected_global
                        )
                    ),

                    reference_prediction=float(
                        round_pred_before
                    ),

                    perturbed_prediction=float(
                        current_pred
                    ),

                    metadata={

                        "round_id": (
                            round_id
                        ),

                        "selected_this_round": [

                            [
                                int(
                                    edge[0]
                                ),

                                int(
                                    edge[1]
                                ),
                            ]

                            for _, edge, _, _, _
                            in proposals
                        ],

                        "selected_total_count": (
                            len(
                                selected_global
                            )
                        ),
                    },
                )
            )

        true_round_drop = round_pred_before - current_pred
        interaction_error = abs(round_drop_sum - true_round_drop)

        round_records.append(RoundRecord(
            round_id=round_id,
            selected_edges=[edge for _, edge, _, _, _ in proposals],
            predicted_drop_sum=float(round_drop_sum),
            true_prediction_before=float(round_pred_before),
            true_prediction_after=float(current_pred),
            true_round_drop=float(true_round_drop),
            interaction_error=float(interaction_error),
            interaction_relative_error=float(interaction_error / (abs(true_round_drop) + cfg.eps)),
        ))

        for block_name in list(active_blocks):
            target = block_target_drop.get(block_name, 0.0)

            if target <= cfg.min_block_cf_drop:
                active_blocks.remove(block_name)
            elif block_cum_drop[block_name] / (target + cfg.eps) >= cfg.block_stop_ratio:
                active_blocks.remove(block_name)
            elif block_selected_count[block_name] >= cfg.max_edges_per_block:
                active_blocks.remove(block_name)
            elif all(edge in selected_global for edge in block_edges.get(block_name, [])):
                active_blocks.remove(block_name)

        if cfg.verbose:
            print(
                f"[Round {round_id}] selected={len(proposals)} "
                f"predicted_drop_sum={round_drop_sum:.6g} "
                f"true_round_drop={true_round_drop:.6g} "
                f"interaction_error={interaction_error:.6g} "
                f"active_blocks={len(active_blocks)}"
            )
        
        # 新增：本轮已完成，立即落盘。核心选边逻辑在上面已走完，这里只读内存。
        if cfg.output_dir is not None and cfg.incremental_save:
            try:
                if int(round_id) % max(int(cfg.checkpoint_every), 1) == 0:
                    save_incremental_edge_outputs(
                        output_dir=cfg.output_dir,
                        data_graph=data_graph,
                        candidate_edges=candidate_edges,
                        edge_to_block=edge_to_block,
                        block_target_drop=block_target_drop,
                        initial_gradient_score=initial_gradient_score,
                        explained_edges=explained_edges,
                        edge_records=edge_records,
                        round_records=round_records,
                        original_pred=original_pred,
                        current_pred=current_pred,
                        round_id=round_id,
                    )
            except Exception as e:
                print(f"[Checkpoint][Warn] round {round_id} save failed: {e!r}")

        # 速度优化：每轮只清 Python 引用；每 20 轮做一次深度 CUDA 清理。
        deep_cleanup = (round_id % 20 == 0)
        clear_masked_adapter_cache(model, clear_batch=True)
        cuda_cleanup_for_explainer(
            force_empty_cache=deep_cleanup,
            synchronize=deep_cleanup,
        )

    true_total_drop = float(original_pred) - current_pred
    phi_sum = sum(record.conditional_drop for record in edge_records)

    diagnostics = {
        "original_pred": float(original_pred),
        "after_pred": float(current_pred),
        "true_total_drop": float(true_total_drop),

        "gradient_on_leaf_edge_universe": float(bool(cfg.gradient_on_leaf_edge_universe)),
        "gradient_universe_edge_count": float(len(gradient_universe_edges)),
        "initial_gradient_graph_pred": float(
            initial_gradient_graph_pred if initial_gradient_graph_pred is not None else 0.0
        ),
        "initial_gradient_graph_residual": float(
            original_pred - (initial_gradient_graph_pred if initial_gradient_graph_pred is not None else 0.0)
        ),

        "sum_edge_contribution": float(phi_sum),
        "sum_edge_contribution_error": float(abs(phi_sum - true_total_drop)),
        "sum_edge_contribution_relative_error": float(
            abs(phi_sum - true_total_drop) / (abs(true_total_drop) + cfg.eps)),
        "explained_edge_count": float(len(explained_edges)),
        "round_count": float(len(round_records)),
        "max_rounds": float(cfg.max_rounds),
        "max_edges_per_block": float(cfg.max_edges_per_block),
        "max_round_interaction_relative_error": float(
            max([r.interaction_relative_error for r in round_records], default=0.0)),
        "mean_round_interaction_relative_error": float(
            sum(r.interaction_relative_error for r in round_records) / max(len(round_records), 1)),
    }

    return explained_edges, edge_records, round_records, initial_gradient_score, diagnostics


def build_edge_scores(
    edge_records,
    data_graph,
):
    """
    把 edge_records 按"全局边序列"规则排好序：

        主键 : conditional_drop 降序
        约束 : 同一个 block_name 内部 round_id 必须严格递增
               （不同 block 之间则按 score 降序自由交叉）

    这个排序解释：
        同一个叶子块内的边是贪心按 round 算出来的，
        后面的 round 依赖前面 round 已经删掉的边，所以必须先排前面 round；
        不同叶子块互相不连通，删边互不影响，因此不同块之间可以
        按 conditional_drop 自由交叉排序。

    返回 : List[Tuple[int, dict, float, int, str]]
        (rank, edge_row_dict, score, round_id, block_name)

        edge_row_dict : {"edge_u", "edge_v", "orig_u", "orig_v"}
                        （与 save_outputs 里 row_edge() 字段一致，
                          内部节点 id -> 原始节点 id 的映射由
                          get_original_node_id 处理）

    实现 : 堆多路归并。
        1) 按 block_name 分组；每组先按 (-score, round_id, edge) 排序。
        2) 把每个 block 的"首条"压入 max-heap（按 -score）。
        3) 反复 pop 当前 score 最大的记录，并把该 block 的下一条压回去。
    """
    import heapq
    from collections import defaultdict

    if not edge_records:
        return []

    def _row_edge(edge):
        u, v = edge
        return {
            "edge_u": int(u),
            "edge_v": int(v),
            "orig_u": get_original_node_id(data_graph, int(u)),
            "orig_v": get_original_node_id(data_graph, int(v)),
        }

    # 1) 收集
    raw = []
    for rec in edge_records:
        raw.append((
            rec.block_name,
            int(rec.round_id),
            rec.edge,
            float(rec.conditional_drop),
        ))

    # 2) 分组并组内排序：主键 -score，tie 用 (round_id, edge_u, edge_v) 升序稳定
    by_block = defaultdict(list)
    for blk, rnd, edge, sc in raw:
        by_block[blk].append((sc, rnd, edge))

    for blk in by_block:
        by_block[blk].sort(
            key=lambda t: (t[1], -t[0], t[2][0], t[2][1])
        )

    # 3) k-way merge：max-heap by -score
    heap = []
    for blk, lst in by_block.items():
        if lst:
            sc, rnd, edge = lst[0]
            heapq.heappush(heap, (-sc, rnd, edge[0], edge[1], blk, 0))

    out = []
    while heap:
        neg_sc, rnd, eu, ev, blk, idx = heapq.heappop(heap)
        sc = -neg_sc
        edge = by_block[blk][idx][2]
        out.append((edge, sc, rnd, blk))
        if idx + 1 < len(by_block[blk]):
            nxt_sc, nxt_rnd, nxt_edge = by_block[blk][idx + 1]
            heapq.heappush(
                heap,
                (-nxt_sc, nxt_rnd, nxt_edge[0], nxt_edge[1], blk, idx + 1),
            )

    # 4) 写 rank / 边行
    final = []
    for rank_idx, (edge, sc, rnd, blk) in enumerate(out, start=1):
        final.append((rank_idx, _row_edge(edge), sc, rnd, blk))
    return final


def get_original_node_id(data_graph, node_id: int):
    """
    内部节点 id -> 原始节点 id。
    如果图里没有映射，就直接返回 node_id。
    """
    if isinstance(data_graph, dict) and "internal_to_orig" in data_graph:
        return data_graph["internal_to_orig"].get(
            int(node_id),
            int(node_id),
        )
    return int(node_id)

def save_outputs(result: HCERedundantExplainerResult, data_graph, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    def row_edge(edge):
        u, v = edge
        return {
            "edge_u": int(u),
            "edge_v": int(v),
            "orig_u": get_original_node_id(data_graph, int(u)),
            "orig_v": get_original_node_id(data_graph, int(v)),
        }

    with open(os.path.join(output_dir, "candidate_edges.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["edge_u", "edge_v", "orig_u", "orig_v", "block_name", "initial_gradient_score"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for edge in result.candidate_edges:
            row = row_edge(edge)
            row.update({
                "block_name": result.edge_to_block.get(edge, ""),
                "initial_gradient_score": result.initial_gradient_score.get(edge, 0.0),
            })
            writer.writerow(row)

    with open(os.path.join(output_dir, "edge_contributions.csv"), "w", newline="", encoding="utf-8") as f:
        fields = [
            "round_id",
            "block_name",
            "edge_u",
            "edge_v",
            "orig_u",
            "orig_v",
            "gradient_score",
            "prediction_before",
            "prediction_after_single",
            "conditional_drop",
            "block_cumulative_drop",
            "block_target_drop",
            "block_drop_ratio",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for record in result.edge_records:
            row = row_edge(record.edge)
            row.update({
                "round_id": record.round_id,
                "block_name": record.block_name,
                "gradient_score": record.gradient_score,
                "prediction_before": record.prediction_before,
                "prediction_after_single": record.prediction_after_single,
                "conditional_drop": record.conditional_drop,
                "block_cumulative_drop": record.block_cumulative_drop,
                "block_target_drop": record.block_target_drop,
                "block_drop_ratio": record.block_drop_ratio,
            })
            writer.writerow(row)

    with open(os.path.join(output_dir, "edge_scores.csv"), "w", newline="", encoding="utf-8") as f:
        fields = [
            "rank",
            "edge_u",
            "edge_v",
            "orig_u",
            "orig_v",
            "score",
            "round_id",
            "block_name",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for rank, edge_row, score, round_id, block_name in build_edge_scores(
            result.edge_records, data_graph,
        ):
            writer.writerow({
                "rank": rank,
                "edge_u": edge_row["edge_u"],
                "edge_v": edge_row["edge_v"],
                "orig_u": edge_row["orig_u"],
                "orig_v": edge_row["orig_v"],
                "score": f"{score:.6f}",
                "round_id": round_id,
                "block_name": block_name,
            })

    with open(os.path.join(output_dir, "round_records.csv"), "w", newline="", encoding="utf-8") as f:
        fields = [
            "round_id",
            "selected_edge_count",
            "predicted_drop_sum",
            "true_prediction_before",
            "true_prediction_after",
            "true_round_drop",
            "interaction_error",
            "interaction_relative_error",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for record in result.round_records:
            writer.writerow({
                "round_id": record.round_id,
                "selected_edge_count": len(record.selected_edges),
                "predicted_drop_sum": record.predicted_drop_sum,
                "true_prediction_before": record.true_prediction_before,
                "true_prediction_after": record.true_prediction_after,
                "true_round_drop": record.true_round_drop,
                "interaction_error": record.interaction_error,
                "interaction_relative_error": record.interaction_relative_error,
            })

    with open(os.path.join(output_dir, "block_target_drop.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["block_name", "target_drop"])
        writer.writeheader()

        for block_name, value in sorted(result.block_target_drop.items()):
            writer.writerow({"block_name": block_name, "target_drop": value})

    with open(os.path.join(output_dir, "diagnostics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()

        for metric, value in sorted(result.diagnostics.items()):
            writer.writerow({"metric": metric, "value": value})

def run_edge_explanation(
    root: Block,
    data_graph,
    query_graph,
    model,
    original_pred: float,
    cfg: Optional[HCERedundantExplainerConfig] = None,
    reliability_auditor=None,
):
    total_t0 = time.time()
    cfg = cfg if cfg is not None else HCERedundantExplainerConfig()

    random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)
    stage_t0 = time.time()

    print("\n[Stage 1] Collecting leaf blocks and candidate edges...")

    leaf_blocks, candidate_edges, edge_to_block, block_edges = build_leaf_candidate_edges(root, cfg)

    if not candidate_edges:
        raise ValueError("No edge found in leaf blocks.")

    if cfg.explain_on_pruned_graph:
        data_graph = make_pruned_data_graph(data_graph, root)
        original_pred = float(model.predict(graph=data_graph, query_graph=query_graph))
        print(f"[PrunedGraph] prediction on pruned graph = {original_pred:.6g}")

    stage1_sec = time.time() - stage_t0
    stage_t0 = time.time()

    if hasattr(model, "effective_candidate_edges"):
        # 和梯度筛选的背景保持一致：
        # 默认用叶子块边构成的图来判断哪些候选边实际进入 FlowSC 的计算图，
        # 而不是用完整原图。
        effective_graph = data_graph

        if cfg.gradient_on_leaf_edge_universe:
            effective_graph = make_graph_with_edges(
                data_graph,
                set(normalize_edges(candidate_edges)),
            )

        effective_edges = normalize_edges(model.effective_candidate_edges(
            effective_graph,
            query_graph,
            candidate_edges,
        ))

        effective_set = set(effective_edges)
        candidate_edges = effective_edges
        edge_to_block = {edge: edge_to_block.get(edge, "") for edge in candidate_edges}
        block_edges = {
            block_name: [edge for edge in edges if edge in effective_set]
            for block_name, edges in block_edges.items()
        }

    if not candidate_edges:
        raise ValueError("No leaf-block edge reaches the model computation graph.")

    print(f"leaf_blocks={len(leaf_blocks)} | candidate_edges={len(candidate_edges)}")

    print("\n[Stage 2] Computing block counterfactual target drops...")

    block_target_drop = compute_block_target_drops_cached(
        model=model,
        data_graph=data_graph,
        query_graph=query_graph,
        original_pred=original_pred,
        leaves=leaf_blocks,
        cfg=cfg,
        reliability_auditor=reliability_auditor,
    )
    stage2_sec = time.time() - stage_t0

    print("\n[Stage 3] Block-synchronous gradient-screened counterfactual selection...")

    stage_t0 = time.time()
    changed_requires_grad = freeze_model_parameters_for_explainer(model)

    try:
        explained_edges, edge_records, round_records, initial_gradient_score, diagnostics = (
            block_synchronous_counterfactual_greedy(
                model=model,
                data_graph=data_graph,
                query_graph=query_graph,
                candidate_edges=candidate_edges,
                edge_to_block=edge_to_block,
                block_edges=block_edges,
                block_target_drop=block_target_drop,
                original_pred=original_pred,
                cfg=cfg,
                reliability_auditor=reliability_auditor,
            )
        )
    finally:
        restore_model_parameters_after_explainer(changed_requires_grad)
        zero_model_grads_for_explainer(model)
        clear_masked_adapter_cache(model, clear_batch=True)
        cuda_cleanup_for_explainer(force_empty_cache=True, synchronize=True)

    stage3_sec = time.time() - stage_t0

    diagnostics.update({
        "leaf_block_count": float(len(leaf_blocks)),
        "candidate_edge_count": float(len(candidate_edges)),
        "active_block_count": float(sum(1 for v in block_target_drop.values() if v > cfg.min_block_cf_drop)),
        "top_r_per_block": float(cfg.top_r_per_block),
        "block_stop_ratio": float(cfg.block_stop_ratio),
        "explain_on_pruned_graph": float(bool(cfg.explain_on_pruned_graph)),
        "block_target_cache_max_edges": float(cfg.block_target_size_cache_max_edges),
        "stage1_sec": float(stage1_sec),
        "stage2_sec": float(stage2_sec),
        "stage3_sec": float(stage3_sec),
        "runtime_sec": -1.0,  # 端到端时间在结果文件保存完成后回填
    })
    print(
        f"[Timing] stage1={stage1_sec:.2f}s stage2={stage2_sec:.2f}s stage3={stage3_sec:.2f}s "
        f"total={time.time() - total_t0:.2f}s"
    )

    result = HCERedundantExplainerResult(
        leaf_blocks=leaf_blocks,
        candidate_edges=candidate_edges,
        edge_to_block=edge_to_block,
        block_target_drop=block_target_drop,
        initial_gradient_score=initial_gradient_score,
        explained_edges=explained_edges,
        edge_records=edge_records,
        round_records=round_records,
        diagnostics=diagnostics,
    )

    if cfg.output_dir is not None:
        print("\n[Stage 4] Saving outputs...")
        save_outputs(result, data_graph, cfg.output_dir)
    
    # 到这里所有边解释结果文件（含 edge_scores.csv 的排序）都已写出，
    # 这里才是真正端到端的边解释耗时。
    diagnostics["runtime_sec"] = float(time.time() - total_t0)

    if cfg.output_dir is not None:
        with open(os.path.join(cfg.output_dir, "diagnostics.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()
            for metric, value in sorted(diagnostics.items()):
                writer.writerow({"metric": metric, "value": value})

    print(f"[Timing] edge explanation total (incl. result saving) = {diagnostics['runtime_sec']:.2f}s")

    print("\n[Total done] total time={:.2f}s".format(time.time() - total_t0))

    return result
