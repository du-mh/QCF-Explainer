# -*- coding: utf-8 -*-

import os
from dataclasses import dataclass
from typing import List, Optional


def project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def strip_graph_suffix(name: str) -> str:
    base = os.path.basename(str(name))
    if base.endswith(".graph"):
        base = base[:-6]
    return base


def infer_query_size_from_query_name(query_name: str) -> str:
    """
    query_dense_4_42 -> 4
    query_sparse_8_12 -> 8
    """
    parts = str(query_name).split("_")
    for p in parts:
        if p.isdigit():
            return p
    return "unknown"


def experiment_name(dataset_name: str, query_name: str) -> str:
    return f"{dataset_name}_{query_name}"


@dataclass
class ExperimentPaths:
    project_root: str
    model_name: str
    dataset_name: str
    query_name: str

    @property
    def query_size(self) -> str:
        return infer_query_size_from_query_name(self.query_name)

    # -------------------------
    # model / checkpoint
    # -------------------------

    @property
    def model_dir(self) -> str:
        return os.path.join(self.project_root, "models", self.model_name)

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.project_root, "checkpoints", f"{self.model_name}.pt")

    # -------------------------
    # datasets
    # -------------------------

    @property
    def datasets_root(self) -> str:
        return os.path.join(self.project_root, "datasets")

    @property
    def dataset_dir(self) -> str:
        return os.path.join(self.datasets_root, self.dataset_name)

    @property
    def data_graph_path(self) -> str:
        return os.path.join(
            self.dataset_dir,
            "data_graph",
            f"{self.dataset_name}.graph",
        )

    @property
    def query_graph_path(self) -> str:
        return os.path.join(
            self.dataset_dir,
            "query_graph",
            f"query_{self.query_size}",
            f"{self.query_name}.graph",
        )

    # -------------------------
    # groundtruth
    # -------------------------

    @property
    def groundtruth_root(self) -> str:
        return os.path.join(self.datasets_root, "groundtruth")

    @property
    def groundtruth_dataset_dir(self) -> str:
        return os.path.join(self.groundtruth_root, self.dataset_name)

    def groundtruth_candidates(self) -> List[str]:
        """
        兼容几种可能的真值文件命名方式。
        你现在 groundtruth 放在 datasets/groundtruth/ 下，
        后续具体文件名不统一时，这里会自动尝试。
        """
        return [
            os.path.join(self.groundtruth_dataset_dir, f"{self.query_name}.csv"),
            os.path.join(self.groundtruth_dataset_dir, f"{self.query_name}.txt"),
            os.path.join(self.groundtruth_dataset_dir, f"{self.query_name}.json"),
            os.path.join(self.groundtruth_dataset_dir, f"{self.query_name}.pkl"),
            os.path.join(self.groundtruth_root, f"{self.dataset_name}_{self.query_name}.csv"),
            os.path.join(self.groundtruth_root, f"{self.dataset_name}_{self.query_name}.txt"),
            os.path.join(self.groundtruth_root, f"{self.dataset_name}_{self.query_name}.json"),
            os.path.join(self.groundtruth_root, f"{self.dataset_name}_{self.query_name}.pkl"),
        ]

    @property
    def groundtruth_path(self) -> Optional[str]:
        for path in self.groundtruth_candidates():
            if os.path.exists(path):
                return path
        return None

    # -------------------------
    # results
    # -------------------------

    @property
    def result_root(self) -> str:
        return os.path.join(
            self.project_root,
            "results",
            self.model_name,
            experiment_name(self.dataset_name, self.query_name),
        )

    @property
    def initial_partition_dir(self) -> str:
        return os.path.join(self.result_root, "initial_partition")

    @property
    def hierarchy_partition_dir(self) -> str:
        return os.path.join(self.result_root, "hierarchy_partition")

    @property
    def edge_explainer_dir(self) -> str:
        return os.path.join(self.result_root, "edge_redundant_explainer")

    @property
    def baseline_dir(self) -> str:
        return os.path.join(self.result_root, "baseline")

    def baseline_method_dir(self, method_name: str) -> str:
        return os.path.join(self.baseline_dir, method_name)

    @property
    def evaluation_dir(self) -> str:
        return os.path.join(self.result_root, "evaluation")

    @property
    def boundary_edges_path(self) -> str:
        return os.path.join(self.hierarchy_partition_dir, "boundary_edges.txt")

    @property
    def edge_contributions_path(self) -> str:
        return os.path.join(self.edge_explainer_dir, "edge_contributions.csv")

    def ensure_result_dirs(self) -> None:
        for path in [
            self.initial_partition_dir,
            self.hierarchy_partition_dir,
            self.edge_explainer_dir,
            self.baseline_dir,
            self.evaluation_dir,
        ]:
            os.makedirs(path, exist_ok=True)

    def print_summary(self) -> None:
        print("=" * 80)
        print("[ExperimentPaths]")
        print("model_name           :", self.model_name)
        print("dataset_name         :", self.dataset_name)
        print("query_name           :", self.query_name)
        print("model_dir            :", self.model_dir)
        print("checkpoint_path      :", self.checkpoint_path)
        print("data_graph_path      :", self.data_graph_path)
        print("query_graph_path     :", self.query_graph_path)
        print("groundtruth_path     :", self.groundtruth_path)
        print("result_root          :", self.result_root)
        print("initial_partition_dir:", self.initial_partition_dir)
        print("hierarchy_partition  :", self.hierarchy_partition_dir)
        print("edge_explainer_dir   :", self.edge_explainer_dir)
        print("baseline_dir         :", self.baseline_dir)
        print("evaluation_dir       :", self.evaluation_dir)
        print("=" * 80)


def get_experiment_paths(
    model_name: str = "FlowSC",
    dataset_name: str = "wordnet",
    query_name: str = "query_dense_4_42",
) -> ExperimentPaths:
    return ExperimentPaths(
        project_root=project_root(),
        model_name=model_name,
        dataset_name=dataset_name,
        query_name=query_name,
    )