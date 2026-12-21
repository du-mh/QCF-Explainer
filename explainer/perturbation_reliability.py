# -*- coding: utf-8 -*-

"""
在线反事实扰动可靠性审计。

职责（清晰划分）：
    ✓ 记录所有扰动操作
    ✓ 按 stage 的扰动数量限制（sampling）
    ✓ embedding 距离字段记录
    ✓ 保存扰动操作总数到 perturbation_operation_count.txt
    ✗ 不画图（画图由 evaluation/trust_region_calibration.py 负责）
"""

import csv
import json
import math
import os
import random
import statistics
import zlib

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


Edge = Tuple[int, int]


def edge_key(u: int, v: int) -> Edge:
    u = int(u)
    v = int(v)
    return (u, v) if u <= v else (v, u)


def normalize_edges(edges: Iterable[Edge]) -> Set[Edge]:

    result = set()

    for u, v in edges:
        u = int(u)
        v = int(v)
        if u == v:
            continue
        result.add(edge_key(u, v))

    return result


@dataclass
class PerturbationReliabilityConfig:

    # 同一个扰动总共预测多少次
    repeat_times: int = 3

    # Monotonicity tolerance
    monotonic_rel_tol: float = 0.02
    monotonic_abs_tol: float = 1e-6

    # Repeat tolerance
    repeat_rel_tol: float = 1e-5
    repeat_abs_tol: float = 1e-5

    # count 应该 >= 0
    negative_tol: float = 1e-6

    # Shapley 不全部审计，只抽样
    shapley_sample_ratio: float = 0.10
    shapley_max_samples: int = 20

    random_seed: int = 42

    audit_only: bool = True
    auto_flush: bool = True

    # ====== 新增字段 ======
    record_embedding: bool = True
    record_candidate_stats: bool = False
    max_records_per_stage: int = 500
    sampling_strategy: str = "stride"


@dataclass
class PerturbationReliabilityRecord:

    stage: str
    case_id: str
    perturbation_mode: str

    reference_edge_count: int
    perturbed_edge_count: int
    changed_edge_count: int

    reference_prediction: float
    perturbed_prediction: float

    raw_drop: float
    relative_drop: float
    relative_increase: float

    repeat_count: int
    repeat_mean: float
    repeat_std: float
    repeat_min: float
    repeat_max: float
    repeat_relative_range: float

    nested_relation_valid: bool

    reference_finite: bool
    perturbed_finite: bool
    nonnegative_prediction: bool

    repeat_stable: bool
    monotonic_violation: bool
    prediction_exception: bool

    reliable: bool
    fail_reasons: str

    changed_edges_internal: str
    changed_edges_original: str

    metadata_json: str

    embedding_distance: float = 0.0
    sampled: bool = True
    sample_index: int = 0

    # ====== 新增：记录扰动图的 hidden embedding 向量 ======
    # 解释过程中记录，用于验证阶段直接比对
    perturbed_embedding: str = ""  # 存为 ";".join(str(x) for x in embedding)


class PerturbationReliabilityAuditor:

    def __init__(
        self,
        model,
        data_graph,
        query_graph,
        output_dir: str,
        cfg: Optional[PerturbationReliabilityConfig] = None,
    ):

        self.model = model
        self.data_graph = data_graph
        self.query_graph = query_graph
        self.output_dir = output_dir

        self.cfg = (
            cfg if cfg is not None else PerturbationReliabilityConfig()
        )

        self.records: List[PerturbationReliabilityRecord] = []

        os.makedirs(self.output_dir, exist_ok=True)

        self.all_edges = normalize_edges(
            data_graph.get(
                "edge_set",
                data_graph.get("edges", []),
            )
        )

        self.internal_to_orig = (
            data_graph.get("internal_to_orig", {}) or {}
        )

        # ====== 新增：缓存原始 embedding ======
        self._original_embedding = None
        self._original_prediction = None
        self._emb_dist_debug_printed = False
        self._cache_original_embedding()

        # ====== 新增：按 stage 计数 ======
        self.stage_total_count = {}
        self.stage_record_count = {}
        self.stage_sample_index = {}

    # ========================================================
    # 新增辅助方法
    # ========================================================

    def _cache_original_embedding(self):
        try:
            emb = self.model.get_embedding(
                self.data_graph, self.query_graph
            )
            if emb is not None:
                self._original_embedding = np.asarray(emb, dtype=np.float32)
                print(
                    f"[PerturbationReliability] cached original "
                    f"embedding: shape={self._original_embedding.shape}, "
                    f"norm={float(np.linalg.norm(self._original_embedding)):.4f}"
                )
            else:
                print(
                    "[PerturbationReliability] WARNING: "
                    "model.get_embedding returned None for original graph. "
                    "embedding_distance will be 0 for all records."
                )
        except Exception as e:
            print(
                f"[PerturbationReliability] WARNING: "
                f"failed to cache original embedding: {e!r}"
            )
            self._original_embedding = None

    def set_original_prediction(self, value):
        self._original_prediction = float(value)

    # ========================================================
    # 记录 G0 和 G 的 embedding（在 perturbation CSV 里）
    # ========================================================

    def record_original_graph_embedding(self, original_prediction=None):
        """
        记录 G0 的 embedding 和 prediction。

        在解释最开始调用。生成一条 G0 vs G0 的记录，
        perturbed_embedding 字段即为 G0 的 embedding，
        embedding_distance = 0。

        original_prediction: 已计算好的 G0 预测值，避免重复调用模型。
        如果为 None，则自动调用 model.predict。
        """
        _emb = self.model.get_embedding(self.data_graph, self.query_graph)
        if original_prediction is None:
            _pred = self.model.predict(self.data_graph, self.query_graph)
        else:
            _pred = float(original_prediction)

        if _emb is not None:
            _emb = np.asarray(_emb, dtype=np.float32)
            print(
                f"[PerturbationReliability] G0 embedding: "
                f"shape={_emb.shape}, norm={float(np.linalg.norm(_emb)):.4f}"
            )
        else:
            print("[PerturbationReliability] WARNING: G0 embedding is None")

        self._audit(
            stage="original_graph",
            case_id="G0",
            perturbation_mode="none",
            reference_edges=self.all_edges,
            perturbed_edges=self.all_edges,
            changed_edges=set(),
            nested_relation_valid=True,
            reference_prediction=float(_pred),
            perturbed_prediction=float(_pred),
            repeat_predict_fn=lambda: self.model.predict(
                self.data_graph, self.query_graph
            ),
            metadata={"description": "G0 baseline embedding and prediction"},
        )

    def record_reduced_graph_embedding(self, graph_G):
        """
        记录 G（过滤后的相关图）的 embedding 和 prediction，
        并与 G0 对比。

        在 initial_partition 结束后、hierarchical_partition 开始前调用。
        生成一条 G0 vs G 的记录，embedding_distance 即为两者 embedding 的距离。
        """
        _emb_g = self.model.get_embedding(graph_G, self.query_graph)
        _pred_g = self.model.predict(graph_G, self.query_graph)
        if _emb_g is not None:
            _emb_g = np.asarray(_emb_g, dtype=np.float32)
            print(
                f"[PerturbationReliability] G embedding: "
                f"shape={_emb_g.shape}, norm={float(np.linalg.norm(_emb_g)):.4f}"
            )
        else:
            print("[PerturbationReliability] WARNING: G embedding is None")

        # G 的边数（真正的 G 是 block_0.graph，132条边）
        _g_edges = normalize_edges(graph_G.get("edge_set", graph_G.get("edges", [])))
        _g_edge_count = len(_g_edges)
        # G0 边数：优先用已记录的 G0 行 reference_edge_count，否则用 self.all_edges
        _g0_edge_count = len(self.all_edges)
        for _r in self.records:
            if _r.stage == "original_graph" and _r.case_id == "G0":
                _g0_edge_count = int(_r.reference_edge_count)
                break
        # changed = G0边数 - G边数（这是被过滤掉的无相关边数）
        _changed_count = _g0_edge_count - _g_edge_count
        # 注意：G0 的边使用 hprd 原始 ID，G 的边使用 block_0 重新编号的 ID，
        # 两套 ID 体系不同，无法直接做集合差集。所以传 changed_edges=None，
        # 在 _audit 里用 metadata 传递 changed_edge_count。
        _metadata_extra = {
            "G0_edge_count": _g0_edge_count,
            "G_edge_count": _g_edge_count,
            "irrelevant_edge_count": _changed_count,
        }

        self._audit(
            stage="reduced_graph",
            case_id="G",
            perturbation_mode="irrelevant_edges_removed",
            reference_edges=self.all_edges,
            perturbed_edges=_g_edges,
            changed_edges=None,  # ID体系不同，由 metadata 传 changed_edge_count
            nested_relation_valid=True,
            reference_prediction=float(self._original_prediction),
            perturbed_prediction=float(_pred_g),
            repeat_predict_fn=lambda: self.model.predict(
                graph_G, self.query_graph
            ),
            override_perturbed_graph=graph_G,
            metadata={
                "description": "G (reduced graph) embedding vs G0",
            },
            _reduced_graph_meta=_metadata_extra,
        )

    def _should_record_for_stage(self, stage):
        """策略A（stride）：每 stage 最多保留 max_records_per_stage 条"""
        self.stage_total_count[stage] = (
            self.stage_total_count.get(stage, 0) + 1
        )
        max_records = self.cfg.max_records_per_stage
        current = self.stage_record_count.get(stage, 0)
        if current < max_records:
            return True
        if self.cfg.sampling_strategy == "stride":
            total = self.stage_total_count[stage]
            stride = max(1, total // max_records)
            return (total % stride) == 0
        elif self.cfg.sampling_strategy == "random":
            prob = max_records / max(self.stage_total_count[stage], 1)
            return random.random() < prob
        return False

    def _compute_embedding_distance(self, perturbed_active_edges):
        """
        计算扰动图与原始图的 embedding 距离。
        返回 (distance, perturbed_embedding)。
        如果 record_embedding=False 或出错，返回 (0.0, None)。
        """
        if not self.cfg.record_embedding:
            return 0.0, None
        if self._original_embedding is None:
            return 0.0, None
        try:
            perturbed_graph = _make_graph_with_active_edges(
                self.data_graph, perturbed_active_edges
            )
            perturbed_emb = self.model.get_embedding(
                perturbed_graph, self.query_graph
            )
            if perturbed_emb is None:
                return 0.0, None
            perturbed_emb = np.asarray(perturbed_emb, dtype=np.float32)
            distance = float(np.linalg.norm(perturbed_emb - self._original_embedding))
            return distance, perturbed_emb
        except Exception as e:
            if not self._emb_dist_debug_printed:
                print(
                    f"[PerturbationReliability] embedding_distance "
                    f"computation failed: {e!r}. "
                    "This message prints once."
                )
                self._emb_dist_debug_printed = True
            return 0.0, None

    def _compute_embedding_for_graph(self, perturbed_graph):
        """
        直接对传入的扰动图（不是基于 data_graph 的边子集）算 embedding，
        并返回与 _original_embedding（G0 embedding）的 L2 距离。
        用于 reduced_graph 等场景：G 是从 block_0.graph 加载的图，
        跟 data_graph 的顶点编号体系不同，不能简单用 _make_graph_with_active_edges。
        """
        if not self.cfg.record_embedding:
            return 0.0, None
        if self._original_embedding is None:
            return 0.0, None
        try:
            perturbed_emb = self.model.get_embedding(
                perturbed_graph, self.query_graph
            )
            if perturbed_emb is None:
                return 0.0, None
            perturbed_emb = np.asarray(perturbed_emb, dtype=np.float32)
            distance = float(np.linalg.norm(perturbed_emb - self._original_embedding))
            return distance, perturbed_emb
        except Exception as e:
            print(
                f"[PerturbationReliability] WARNING: "
                f"_compute_embedding_for_graph failed: {e!r}"
            )
            return 0.0, None

    # ========================================================
    # Shapley 固定随机抽样
    # ========================================================

    def sample_items(
        self,
        items: Sequence[int],
        group_key: str,
        ratio: Optional[float] = None,
        max_samples: Optional[int] = None,
    ) -> Set[int]:

        items = list(items)
        if not items:
            return set()

        if ratio is None:
            ratio = self.cfg.shapley_sample_ratio
        if max_samples is None:
            max_samples = self.cfg.shapley_max_samples

        sample_num = int(math.ceil(len(items) * max(float(ratio), 0.0)))
        sample_num = max(1, sample_num)
        sample_num = min(sample_num, int(max_samples), len(items))

        stable_offset = zlib.crc32(str(group_key).encode("utf-8")) & 0xFFFFFFFF
        rng = random.Random(int(self.cfg.random_seed) + stable_offset)

        return set(rng.sample(items, sample_num))

    # ========================================================
    # active-edge 模式
    # ========================================================

    def audit_active_edges(
        self,
        stage: str,
        case_id: str,
        reference_active_edges,
        perturbed_active_edges,
        reference_prediction: float,
        perturbed_prediction: float,
        metadata: Optional[Dict[str, Any]] = None,
    ):

        reference_edges = normalize_edges(reference_active_edges)
        perturbed_edges = normalize_edges(perturbed_active_edges)
        nested_relation_valid = perturbed_edges.issubset(reference_edges)
        changed_edges = reference_edges - perturbed_edges

        return self._audit(
            stage=stage,
            case_id=case_id,
            perturbation_mode="active_edges",
            reference_edges=reference_edges,
            perturbed_edges=perturbed_edges,
            changed_edges=changed_edges,
            nested_relation_valid=nested_relation_valid,
            reference_prediction=float(reference_prediction),
            perturbed_prediction=float(perturbed_prediction),
            repeat_predict_fn=lambda: self.model.predict_with_edges(
                graph=self.data_graph,
                query_graph=self.query_graph,
                active_edges=set(perturbed_edges),
            ),
            metadata=metadata,
        )

    # ========================================================
    # removed-edge 模式
    # ========================================================

    def audit_removed_edges(
        self,
        stage: str,
        case_id: str,
        reference_removed_edges,
        perturbed_removed_edges,
        reference_prediction: float,
        perturbed_prediction: float,
        metadata: Optional[Dict[str, Any]] = None,
    ):

        reference_removed = normalize_edges(reference_removed_edges)
        perturbed_removed = normalize_edges(perturbed_removed_edges)
        nested_relation_valid = reference_removed.issubset(perturbed_removed)
        changed_edges = perturbed_removed - reference_removed

        reference_active = self.all_edges - reference_removed
        perturbed_active = self.all_edges - perturbed_removed

        return self._audit(
            stage=stage,
            case_id=case_id,
            perturbation_mode="removed_edges",
            reference_edges=reference_active,
            perturbed_edges=perturbed_active,
            changed_edges=changed_edges,
            nested_relation_valid=nested_relation_valid,
            reference_prediction=float(reference_prediction),
            perturbed_prediction=float(perturbed_prediction),
            repeat_predict_fn=lambda: self.model.predict_without_edges(
                graph=self.data_graph,
                query_graph=self.query_graph,
                removed_edges=set(perturbed_removed),
            ),
            metadata=metadata,
        )

    # ========================================================
    # 核心检查
    # ========================================================

    def _audit(
        self,
        stage,
        case_id,
        perturbation_mode,
        reference_edges,
        perturbed_edges,
        changed_edges,
        nested_relation_valid,
        reference_prediction,
        perturbed_prediction,
        repeat_predict_fn,
        metadata,
        override_perturbed_graph=None,
        override_perturbed_embedding=None,
        override_embedding_distance=None,
        _reduced_graph_meta=None,
    ):

        # changed_edge_count: 对于 reduced_graph（G vs G0），两者的 ID 体系不同，
        # 无法做集合差集，改由 _reduced_graph_meta 传递差异数。
        if changed_edges is None and _reduced_graph_meta is not None:
            _computed_changed = _reduced_graph_meta.get("irrelevant_edge_count", 0)
        elif changed_edges is None:
            _computed_changed = 0
        else:
            _computed_changed = len(changed_edges)

        # ====== 新增：采样判断 ======
        if not self._should_record_for_stage(stage):
            return PerturbationReliabilityRecord(
                stage=str(stage),
                case_id=str(case_id),
                perturbation_mode=str(perturbation_mode),
                reference_edge_count=len(reference_edges),
                perturbed_edge_count=len(perturbed_edges),
                changed_edge_count=_computed_changed,
                reference_prediction=float(reference_prediction),
                perturbed_prediction=float(perturbed_prediction),
                raw_drop=0.0,
                relative_drop=0.0,
                relative_increase=0.0,
                repeat_count=0,
                repeat_mean=0.0,
                repeat_std=0.0,
                repeat_min=0.0,
                repeat_max=0.0,
                repeat_relative_range=0.0,
                nested_relation_valid=bool(nested_relation_valid),
                reference_finite=True,
                perturbed_finite=True,
                nonnegative_prediction=True,
                repeat_stable=True,
                monotonic_violation=False,
                prediction_exception=False,
                reliable=True,
                fail_reasons="",
                changed_edges_internal="",
                changed_edges_original="",
                metadata_json="",
                embedding_distance=0.0,
                perturbed_embedding="",
                sampled=False,
                sample_index=0,
            )

        # ----------------------------------------------------
        # Repeatability
        # ----------------------------------------------------

        repeat_values = [float(perturbed_prediction)]
        prediction_exception = False
        repeat_errors = []
        repeat_times = max(1, int(self.cfg.repeat_times))

        for _ in range(1, repeat_times):
            try:
                value = float(repeat_predict_fn())
                repeat_values.append(value)
            except Exception as exc:
                prediction_exception = True
                repeat_errors.append(f"{type(exc).__name__}: {exc}")
                repeat_values.append(float("nan"))

        finite_repeat_values = [
            v for v in repeat_values if math.isfinite(v)
        ]

        if finite_repeat_values:
            repeat_mean = float(statistics.mean(finite_repeat_values))
            repeat_min = float(min(finite_repeat_values))
            repeat_max = float(max(finite_repeat_values))
            if len(finite_repeat_values) > 1:
                repeat_std = float(statistics.pstdev(finite_repeat_values))
            else:
                repeat_std = 0.0
        else:
            repeat_mean = float("nan")
            repeat_min = float("nan")
            repeat_max = float("nan")
            repeat_std = float("nan")

        if math.isfinite(repeat_mean):
            repeat_relative_range = float(
                (repeat_max - repeat_min) / max(abs(repeat_mean), 1.0)
            )
        else:
            repeat_relative_range = float("inf")

        # ----------------------------------------------------
        # Basic validity
        # ----------------------------------------------------

        reference_finite = math.isfinite(reference_prediction)
        perturbed_finite = math.isfinite(perturbed_prediction)
        nonnegative_prediction = (
            perturbed_finite
            and perturbed_prediction >= -float(self.cfg.negative_tol)
        )

        # ----------------------------------------------------
        # Repeatability threshold
        # ----------------------------------------------------

        if math.isfinite(repeat_mean):
            repeat_tolerance = (
                float(self.cfg.repeat_abs_tol)
                + float(self.cfg.repeat_rel_tol) * max(abs(repeat_mean), 1.0)
            )
        else:
            repeat_tolerance = -1.0

        repeat_stable = (
            not prediction_exception
            and len(finite_repeat_values) == repeat_times
            and math.isfinite(repeat_mean)
            and (repeat_max - repeat_min) <= repeat_tolerance
        )

        # ----------------------------------------------------
        # Monotonicity
        # ----------------------------------------------------

        monotonic_tolerance = (
            float(self.cfg.monotonic_abs_tol)
            + float(self.cfg.monotonic_rel_tol) * max(abs(reference_prediction), 1.0)
        )

        monotonic_violation = bool(
            nested_relation_valid
            and reference_finite
            and perturbed_finite
            and perturbed_prediction > reference_prediction + monotonic_tolerance
        )

        # ----------------------------------------------------
        # Prediction change
        # ----------------------------------------------------

        raw_drop = float(reference_prediction - perturbed_prediction)
        reference_scale = max(abs(reference_prediction), 1.0)
        relative_drop = float(raw_drop / reference_scale)
        relative_increase = float(max(-raw_drop, 0.0) / reference_scale)

        # ====== 新增：embedding 距离和扰动图 embedding ======
        perturbed_active = set(perturbed_edges)
        if override_embedding_distance is not None and override_perturbed_embedding is not None:
            emb_dist = float(override_embedding_distance)
            perturbed_emb = override_perturbed_embedding
        elif override_perturbed_graph is not None:
            emb_dist, perturbed_emb = self._compute_embedding_for_graph(
                override_perturbed_graph
            )
        else:
            emb_dist, perturbed_emb = self._compute_embedding_distance(perturbed_active)
        # 将 embedding 转为字符串存储，验证阶段直接读取使用
        emb_str = ""
        if perturbed_emb is not None and len(perturbed_emb) > 0:
            emb_str = ";".join(f"{float(x):.10f}" for x in perturbed_emb)

        self.stage_record_count[stage] = (
            self.stage_record_count.get(stage, 0) + 1
        )
        self.stage_sample_index[stage] = (
            self.stage_sample_index.get(stage, 0) + 1
        )

        # ----------------------------------------------------
        # Failure reason
        # ----------------------------------------------------

        fail_reasons = []
        if not nested_relation_valid:
            fail_reasons.append("invalid_nested_deletion")
        if not reference_finite:
            fail_reasons.append("non_finite_reference_prediction")
        if not perturbed_finite:
            fail_reasons.append("non_finite_perturbed_prediction")
        if not nonnegative_prediction:
            fail_reasons.append("negative_prediction")
        if not repeat_stable:
            fail_reasons.append("repeat_unstable")
        if monotonic_violation:
            fail_reasons.append("monotonicity_violation")
        if prediction_exception:
            fail_reasons.append("repeat_prediction_exception")

        reliable = len(fail_reasons) == 0

        metadata_payload = dict(metadata or {})
        if repeat_errors:
            metadata_payload["repeat_errors"] = repeat_errors

        record = PerturbationReliabilityRecord(
            stage=str(stage),
            case_id=str(case_id),
            perturbation_mode=str(perturbation_mode),
            reference_edge_count=len(reference_edges),
            perturbed_edge_count=len(perturbed_edges),
            changed_edge_count=_computed_changed,
            reference_prediction=float(reference_prediction),
            perturbed_prediction=float(perturbed_prediction),
            raw_drop=raw_drop,
            relative_drop=relative_drop,
            relative_increase=relative_increase,
            repeat_count=repeat_times,
            repeat_mean=repeat_mean,
            repeat_std=repeat_std,
            repeat_min=repeat_min,
            repeat_max=repeat_max,
            repeat_relative_range=repeat_relative_range,
            nested_relation_valid=bool(nested_relation_valid),
            reference_finite=bool(reference_finite),
            perturbed_finite=bool(perturbed_finite),
            nonnegative_prediction=bool(nonnegative_prediction),
            repeat_stable=bool(repeat_stable),
            monotonic_violation=bool(monotonic_violation),
            prediction_exception=bool(prediction_exception),
            reliable=bool(reliable),
            fail_reasons=";".join(fail_reasons),
            changed_edges_internal=self._format_edges(changed_edges, original=False),
            changed_edges_original=self._format_edges(changed_edges, original=True),
            metadata_json=json.dumps(
                metadata_payload, ensure_ascii=False, sort_keys=True
            ),
            # ====== 新增字段 ======
            embedding_distance=emb_dist,
            perturbed_embedding=emb_str,
            sampled=True,
            sample_index=self.stage_sample_index[stage],
        )

        self.records.append(record)

        status = "PASS" if record.reliable else "WARN"

        print(
            f"[Reliability][{status}] "
            f"stage={record.stage} "
            f"case={record.case_id} "
            f"changed={record.changed_edge_count} "
            f"ref={record.reference_prediction:.6g} "
            f"after={record.perturbed_prediction:.6g} "
            f"drop={record.raw_drop:.6g} "
            f"repeat_std={record.repeat_std:.3g} "
            f"mono_violation={record.monotonic_violation} "
            f"reasons={record.fail_reasons or '-'}",
            flush=True,
        )

        if self.cfg.auto_flush:
            self.save()

        return record

    # ========================================================
    # Output
    # ========================================================

    def _format_edges(self, edges, original: bool) -> str:

        if edges is None:
            return ""
        values = []
        for u, v in sorted(normalize_edges(edges)):
            if original:
                u = int(self.internal_to_orig.get(int(u), int(u)))
                v = int(self.internal_to_orig.get(int(v), int(v)))
                u, v = edge_key(u, v)
            values.append(f"{u}-{v}")
        return ";".join(values)

    def summary(self) -> Dict[str, Any]:

        total = len(self.records)
        sampled_records = [r for r in self.records if r.sampled]

        if total == 0:
            return {
                "case_count": 0,
                "reliable_count": 0,
                "reliable_rate": None,
                "by_stage": {},
            }

        reliable_count = sum(int(r.reliable) for r in sampled_records)
        monotonic_count = sum(int(r.monotonic_violation) for r in sampled_records)
        repeat_bad_count = sum(int(not r.repeat_stable) for r in sampled_records)

        by_stage = {}
        stages = sorted({r.stage for r in sampled_records})

        for stage in stages:
            rows = [r for r in sampled_records if r.stage == stage]
            n = len(rows)
            stage_reliable = sum(int(row.reliable) for row in rows)
            stage_monotonic = sum(int(row.monotonic_violation) for row in rows)
            stage_repeat_bad = sum(int(not row.repeat_stable) for row in rows)

            by_stage[stage] = {
                "case_count": n,
                "reliable_count": stage_reliable,
                "reliable_rate": stage_reliable / n,
                "monotonic_violation_count": stage_monotonic,
                "monotonic_violation_rate": stage_monotonic / n,
                "repeat_unstable_count": stage_repeat_bad,
            }

        return {
            "case_count": total,
            "sampled_case_count": len(sampled_records),
            "reliable_count": reliable_count,
            "reliable_rate": reliable_count / max(len(sampled_records), 1),
            "monotonic_violation_count": monotonic_count,
            "monotonic_violation_rate": monotonic_count / max(len(sampled_records), 1),
            "repeat_unstable_count": repeat_bad_count,
            "repeat_unstable_rate": repeat_bad_count / max(len(sampled_records), 1),
            "by_stage": by_stage,
            "stage_total_count": dict(self.stage_total_count),
            "stage_record_count": dict(self.stage_record_count),
        }

    def save(self) -> None:

        os.makedirs(self.output_dir, exist_ok=True)

        csv_path = os.path.join(
            self.output_dir, "perturbation_reliability_records.csv"
        )

        json_path = os.path.join(
            self.output_dir, "perturbation_reliability_summary.json"
        )

        # ====== 新增：保存扰动操作总数 ======
        self.save_perturbation_operation_count()

        fieldnames = list(
            PerturbationReliabilityRecord.__dataclass_fields__.keys()
        )

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(asdict(record))

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": asdict(self.cfg),
                    "summary": self.summary(),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def save_perturbation_operation_count(self):
        """保存扰动操作总数统计"""
        total_attempted = sum(self.stage_total_count.values())
        total_recorded = len(self.records)
        sampled_recorded = sum(self.stage_record_count.values())
        count_path = os.path.join(
            self.output_dir, "perturbation_operation_count.txt"
        )
        with open(count_path, "w", encoding="utf-8") as f:
            f.write(f"total_perturbation_attempted: {total_attempted}\n")
            f.write(f"total_perturbation_recorded: {total_recorded}\n")
            f.write(f"sampled_perturbation_recorded: {sampled_recorded}\n")
            if total_attempted > 0:
                f.write(f"sampling_rate: {sampled_recorded / total_attempted:.4f}\n")
            else:
                f.write("sampling_rate: 0.0000\n")
            f.write("\nby_stage_attempted:\n")
            for stage in sorted(self.stage_total_count):
                f.write(f"  {stage}: {self.stage_total_count[stage]}\n")
            f.write("\nby_stage_recorded (sampled):\n")
            for stage in sorted(self.stage_record_count):
                f.write(f"  {stage}: {self.stage_record_count[stage]}\n")
        print(f"[Count] saved {count_path}")

    def print_summary(self) -> None:

        print(
            "\n========== Perturbation Reliability Summary ==========",
            flush=True,
        )

        print(
            json.dumps(self.summary(), ensure_ascii=False, indent=2),
            flush=True,
        )

        print(
            "reliability output dir:",
            self.output_dir,
            flush=True,
        )


# ========================================================
# 工具函数（供 evaluation/trust_region_calibration.py 复用）
# ========================================================

def _make_graph_with_active_edges(data_graph, active_edges):
    """从活跃边集合构造扰动图（供 evaluation 模块复用）"""
    new_graph = dict(data_graph)
    edge_set = set(active_edges)
    n = int(data_graph.get("num_vertices", 0))
    neighbors = [set() for _ in range(n)]
    for u, v in edge_set:
        u, v = int(u), int(v)
        if u < n and v < n:
            neighbors[u].add(v)
            neighbors[v].add(u)
    new_graph["edges"] = sorted(edge_set)
    new_graph["edge_set"] = edge_set
    new_graph["num_edges"] = len(edge_set)
    new_graph["neighbors"] = [sorted(x) for x in neighbors]
    new_graph["degrees"] = [len(x) for x in neighbors]
    return new_graph


# ========================================================
# numpy 导入（放在文件最后，避免循环依赖）
# ========================================================
import numpy as np