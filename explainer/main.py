import time
import csv
import os
import torch
import argparse
import sys
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
_SCRIPTS_DIR = os.path.join(_PROJECT_ROOT, "scripts")

for p in [_CURRENT_DIR, _PROJECT_ROOT, _SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
from initial_partition import initial_partition
from hierarchical_partition import (
    HierConfig,
    run_hierarchical_partition,
    save_hierarchy_tree,
    print_tree,
)

from block_shapely import (
    BlockShapleyConfig,
    ExactBlockShapleyAttributor,
)

from masked_model_adapter import build_masked_counting_model_adapter
from model_adapter import (
    build_counting_model_adapter,
)
from edge_explanation import HCERedundantExplainerConfig, run_edge_explanation
from perturbation_reliability import (
    PerturbationReliabilityAuditor,
    PerturbationReliabilityConfig,
)

def abs_from_project_root(path, project_root):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(project_root, path))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run hierarchical and edge explanation for GNN subgraph counting."
    )

    parser.add_argument("--project_root", default=_PROJECT_ROOT)

    parser.add_argument("--model_name", default="FlowSC")
    parser.add_argument(
        "--count_model_name",
        default=None,
        help=(
            "Counting model adapter name. "
            "If omitted, model_name is used."
        ),
    )

    parser.add_argument("--dataset_name", default="wordnet")
    parser.add_argument("--query_name", default="query_dense_4_42")

    parser.add_argument("--data_graph_path", default=None)
    parser.add_argument("--query_graph_path", default=None)
    parser.add_argument("--checkpoint_path", default="checkpoints/flowsc_wordnet_q4_fold4.pt")

    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--run_edge_explanation", action="store_true")
    parser.add_argument(
        "--run_reliability_audit",
        action="store_true",
    )

    parser.add_argument(
        "--reliability_repeat_times",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--reliability_monotonic_rel_tol",
        type=float,
        default=0.02,
    )

    parser.add_argument(
        "--reliability_repeat_rel_tol",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--reliability_shapley_sample_ratio",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--reliability_shapley_max_samples",
        type=int,
        default=20,
    )

    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--min_node_ratio",type=float,default=0.001)
    parser.add_argument("--min_node_abs", type=int, default=300)
    parser.add_argument("--max_rounds", type=int, default=200)
    parser.add_argument("--max_edges_per_block", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)

    return parser

def main():
    total_t0 = time.time()
    runtime = {}
    args = build_parser().parse_args()

    project_root = os.path.abspath(args.project_root)

    from project_paths import ExperimentPaths

    paths = ExperimentPaths(
        project_root=project_root,
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        query_name=args.query_name,
    )
    paths.ensure_result_dirs()

    data_graph_path = (
        abs_from_project_root(args.data_graph_path, project_root)
        if args.data_graph_path is not None
        else paths.data_graph_path
    )

    query_graph_path = (
        abs_from_project_root(args.query_graph_path, project_root)
        if args.query_graph_path is not None
        else paths.query_graph_path
    )

    count_model_name = (
        args.count_model_name
        if args.count_model_name
           is not None
        else args.model_name
    )
    checkpoint_path = abs_from_project_root(args.checkpoint_path, project_root)
    device = args.device

    print("\n========== Explanation Config ==========")
    print("project_root      :", project_root)
    print("model_name        :", args.model_name)
    print("count_model_name  :", count_model_name)
    print("dataset_name      :", args.dataset_name)
    print("query_name        :", args.query_name)
    print("data_graph_path   :", data_graph_path)
    print("query_graph_path  :", query_graph_path)
    print("checkpoint_path   :", checkpoint_path)
    print("device            :", device)
    print("result_root       :", paths.result_root)
    print("========================================\n")

    output_dir = paths.initial_partition_dir

    # ////
    t0 = time.time()
    print("[Timer] start initial partition", flush=True)
    initial_result = initial_partition(
        data_graph_path=data_graph_path,
        query_graph_path=query_graph_path,
        output_dir=output_dir,
        print_result=True,
    )
    runtime["initial_partition_sec"] = time.time() - t0
    print(f"[Timer] initial partition done: {runtime['initial_partition_sec']:.2f}s", flush=True)
    # ////

    data_graph = initial_result["data_graph"]
    query_graph = initial_result["query_graph"]

    if args.run_edge_explanation:
        model = (
            build_masked_counting_model_adapter(
                model_name=count_model_name,
                checkpoint_path=(
                    checkpoint_path
                ),
                device=device,
            )
        )
    else:
        model = build_counting_model_adapter(
            model_name=count_model_name,
            checkpoint_path=checkpoint_path,
            device=device,
        )

    # ////
    t0 = time.time()
    print("[Timer] start original prediction", flush=True)
    original_prediction = model.predict(
        graph=data_graph,
        query_graph=query_graph,
    )
    reliability_auditor = None


    if args.run_reliability_audit:
        reliability_output_dir = os.path.join(
            paths.result_root,
            "perturbation_reliability",
        )

        reliability_cfg = (
            PerturbationReliabilityConfig(

                repeat_times=(
                    args.reliability_repeat_times
                ),

                monotonic_rel_tol=(
                    args.reliability_monotonic_rel_tol
                ),

                repeat_rel_tol=(
                    args.reliability_repeat_rel_tol
                ),

                shapley_sample_ratio=(
                    args.reliability_shapley_sample_ratio
                ),

                shapley_max_samples=(
                    args.reliability_shapley_max_samples
                ),

                random_seed=args.seed,

                audit_only=True,

                auto_flush=True,

                record_embedding=True,
                record_candidate_stats=True,
                max_records_per_stage=500,
                sampling_strategy="stride",

            )
        )

        reliability_auditor = (
            PerturbationReliabilityAuditor(

                model=model,

                data_graph=data_graph,

                query_graph=query_graph,

                output_dir=(
                    reliability_output_dir
                ),

                cfg=reliability_cfg,
            )
        )
        reliability_auditor.set_original_prediction(
            original_prediction
        )
        reliability_auditor.record_original_graph_embedding(
            original_prediction=original_prediction
        )

        print(
            "[Reliability] "
            "online audit enabled, "
            "output_dir=",
            reliability_output_dir,
            flush=True,
        )
    runtime["original_prediction_sec"] = time.time() - t0
    print(
        f"[Timer] original prediction done: {runtime['original_prediction_sec']:.2f}s, "
        f"pred={original_prediction}",
        flush=True,
    )
    # ////

    cfg = HierConfig(
        max_depth=args.max_depth,

        min_node_ratio=args.min_node_ratio,
        min_node_abs=args.min_node_abs,
        max_node_ratio=0.95,
        max_split_child_ratio=0.80,

        min_contribution_ratio=0.01,
        min_contribution_abs=1.0,

        k_max=5,

        candidate_partitions=50,
        num_trees=5,
        tree_noise=0.2,
        max_cross_ratio=0.5,

        split_score_tolerance=0.09,
        balance_lambda=0.05,
        model_eval_top_r=4,
        lambda_model=0.1,
        max_leaf_edges=10000,

        alpha_cn=1.0,
        beta_candidate=1.0,

        random_seed=args.seed,
        verbose=False,
    )

    shapley_cfg = BlockShapleyConfig(
        # 后续层每次通常最多 k_max=5 个子块，
        # 因此仍可以精确计算 Shapley
        max_exact_players=20,

        # 初始层有大量初始块时使用删除单块近似
        large_player_mode="leave_one_out",

        allocation_mode="positive",
        fallback_to_size=True,
        use_cache=False,
    )

    attributor = ExactBlockShapleyAttributor(
        cfg=shapley_cfg,
        reliability_auditor=reliability_auditor,
    )
    attributor.set_original_prediction(
        original_prediction
    )

    # ////
    t0 = time.time()
    print("[Timer] start hierarchical partition", flush=True)
    root = run_hierarchical_partition(
        initial_result=initial_result,
        model=model,
        attributor=attributor,
        original_prediction=original_prediction,
        cfg=cfg,
        reliability_auditor=reliability_auditor,
    )
    runtime["hierarchical_partition_sec"] = time.time() - t0
    print(f"[Timer] hierarchical partition done: {runtime['hierarchical_partition_sec']:.2f}s", flush=True)
    # ////

    # ====== 记录 G（过滤后相关图）的 embedding ======
    # 从 block_0.graph 加载 G（G0 经过 initial_partition 过滤后的相关图）
    if reliability_auditor is not None:
        from initial_partition import load_tve_graph as _load_tve
        _block_g_path = os.path.join(paths.initial_partition_dir, "block_0.graph")
        if os.path.exists(_block_g_path):
            _g_internal = _load_tve(_block_g_path)
            _g_n = _g_internal["num_vertices"]
            _graph_G = {
                "num_vertices": _g_n,
                "num_edges": _g_internal["num_edges"],
                "labels": _g_internal["labels"],
                "degrees": [len(_g_internal["neighbors"][i]) for i in range(_g_n)],
                "edges": _g_internal["edges"],
                "edge_set": _g_internal["edge_set"],
                "neighbors": _g_internal["neighbors"],
            }
            reliability_auditor.record_reduced_graph_embedding(_graph_G)
        else:
            print(f"[Warning] block_0.graph not found at {_block_g_path}, skipping G recording")
    # ////

    hierarchy_output_dir = paths.hierarchy_partition_dir

    save_hierarchy_tree(
        root=root,
        output_dir=hierarchy_output_dir,
        data_graph=data_graph,
        use_original_id=True,
    )

    print("\n========== 层次分块结果 ==========")
    print_tree(root)
    print("\n层次分块结果已保存到：", hierarchy_output_dir)

    edge_result = None

    if args.run_edge_explanation:
        edge_output_dir = paths.edge_explainer_dir

        edge_cfg = HCERedundantExplainerConfig(
            top_r_per_block=3,
            block_stop_ratio=1,   #（block_stop_ratio=0.9）
            max_rounds=args.max_rounds,
            max_edges_per_block=args.max_edges_per_block,
            min_block_edges=1,
            min_block_cf_drop=1e-8,
            min_edge_drop=0.0,
            positive_grad_only=True,
            run_all_one_mask_check=True,
            all_one_rtol=1e-6,
            output_dir=edge_output_dir,
            verbose=True,
        )

        t0 = time.time()
        print("[Timer] start edge explanation", flush=True)

        edge_result = run_edge_explanation(
            root=root,
            data_graph=data_graph,
            query_graph=query_graph,
            model=model,
            original_pred=original_prediction,
            cfg=edge_cfg,
            reliability_auditor=reliability_auditor,
        )

        runtime["edge_explanation_sec"] = time.time() - t0
        print(f"[Timer] edge explanation done: {runtime['edge_explanation_sec']:.2f}s", flush=True)

        print("\n========== 边贡献解释结果 ==========")
        print("leaf block count:", len(edge_result.leaf_blocks))
        print("candidate edge count:", len(edge_result.candidate_edges))
        print("explained edge count:", len(edge_result.explained_edges))
        print("edge output dir:", edge_output_dir)
    else:
        print("\n[Info] 未运行边解释。如果要运行边解释，请在终端命令后加 --run_edge_explanation")

    total_runtime = time.time() - total_t0
    runtime_path = os.path.join(hierarchy_output_dir, "runtime_summary.csv")

    runtime["total_runtime_sec"] = total_runtime
    runtime["original_prediction"] = original_prediction

    with open(runtime_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        for k, v in runtime.items():
            writer.writerow({"metric": k, "value": v})

    print("\n========== 运行时间 ==========")
    print("total runtime: {:.2f}s".format(total_runtime))
    print("runtime saved to:", runtime_path)

    if reliability_auditor is not None:
        reliability_auditor.save()

        reliability_auditor.print_summary()

    # edge_result = None #运行边解释，这一行就不要了
    return root, edge_result

if __name__ == "__main__":
    main()