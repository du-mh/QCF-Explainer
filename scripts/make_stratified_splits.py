import argparse
import json
import math
import os
from collections import Counter, defaultdict
import numpy as np


DATASETS = [
    "dblp",
    "eu2005",
    "hprd",
    "human",
    "patents",
    "wordnet",
    "yeast",
    "youtube",
]


def load_groundtruth(gt_file):
    gt = {}

    with open(gt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            line = line.replace(":", " ")
            parts = line.split()

            if len(parts) < 2:
                continue

            query_name = parts[0]
            true_count = float(parts[-1])
            gt[query_name] = true_count

    return gt


def parse_graph(graph_file):
    labels = {}
    edges = []

    with open(graph_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if not parts:
                continue

            if parts[0] == "v":
                node = int(parts[1])
                label = int(parts[2])
                labels[node] = label

            elif parts[0] == "e":
                u = int(parts[1])
                v = int(parts[2])
                edges.append((u, v))

    deg = Counter()

    for u, v in edges:
        deg[u] += 1
        deg[v] += 1

    n = len(labels)
    m = len(edges)

    degree_seq = tuple(sorted([deg[i] for i in labels.keys()], reverse=True))

    label_counter = Counter(labels.values())
    label_multiplicity = tuple(sorted(label_counter.values(), reverse=True))
    label_num = len(label_counter)

    return {
        "n": n,
        "m": m,
        "degree_seq": degree_seq,
        "label_num": label_num,
        "label_multiplicity": label_multiplicity,
    }


def count_bin(value, quantiles):
    """
    根据 log10(true_count + 1) 的分位点分箱。
    """
    x = math.log10(value + 1.0)

    b = 0
    for q in quantiles:
        if x > q:
            b += 1

    return b


def build_item(
    dataset_name,
    query_size,
    query_name,
    query_dir,
    gt,
    quantiles,
):
    graph_file = os.path.join(
        query_dir,
        query_name,
    )

    info = parse_graph(
        graph_file
    )

    true_count = gt[
        query_name
    ]

    bin_id = count_bin(
        true_count,
        quantiles,
    )

    # 查询文件中本身就区分了
    # dense / sparse。
    # 这里只把它作为非常粗的结构类别，
    # 不再使用完整 degree sequence 做硬分层。
    if "_dense_" in query_name:
        query_family = "dense"
    elif "_sparse_" in query_name:
        query_family = "sparse"
    else:
        query_family = "other"

    # 只保留一个非常粗的密度信息，
    # 主要用于后面的 explain query 选择，
    # 不作为主要 count 分层条件。
    max_possible_edges = (
        info["n"]
        * (info["n"] - 1)
        / 2.0
    )

    if max_possible_edges > 0:
        density = (
            info["m"]
            / max_possible_edges
        )
    else:
        density = 0.0

    density_bin = min(
        4,
        int(density * 5.0),
    )

    label_diversity = (
        info["label_num"]
        / max(info["n"], 1)
    )

    label_diversity_bin = min(
        4,
        int(label_diversity * 5.0),
    )

    # 注意：
    # count_bin 才是划分时最重要的分层变量。
    #
    # 不再把完整 degree_seq、
    # label_multiplicity 放进 coarse_signature。
    coarse_signature = (
        bin_id,
        query_family,
    )

    # structure_signature 只服务于
    # explain query 的选择，
    # 因此也改成较粗的结构描述。
    structure_signature = (
        query_family,
        density_bin,
        label_diversity_bin,
    )

    return {
        "dataset": dataset_name,
        "query_size": str(
            query_size
        ),
        "query": query_name,
        "true_count": true_count,
        "log_count": math.log10(
            true_count + 1.0
        ),

        "count_bin": bin_id,
        "query_family": (
            query_family
        ),
        "density": density,
        "density_bin": (
            density_bin
        ),
        "label_diversity_bin": (
            label_diversity_bin
        ),

        "coarse_signature": (
            coarse_signature
        ),
        "structure_signature": (
            structure_signature
        ),
    }


def allocate_group_quotas(
    group_sizes,
    target_sizes,
):
    """
    在保持各个分层比例尽量一致的前提下，
    计算每个 group 应该分给
    pretrain / train / test 多少个样本。

    与原来的 rebalance 不同：
    这里是在正式划分之前就确定精确配额，
    因此后面不需要再 pop() 搬样本。
    """
    split_names = (
        "pretrain",
        "train",
        "test",
    )

    total_num = sum(
        group_sizes.values()
    )

    if total_num != sum(
        target_sizes.values()
    ):
        raise ValueError(
            "group size and target size "
            "do not match"
        )

    allocation = {}
    fractional = {}
    row_remaining = {}

    column_used = {
        split_name: 0
        for split_name
        in split_names
    }

    # 第一轮：
    # 每个 group 先按照目标比例取 floor。
    for group_key, group_num in sorted(
        group_sizes.items(),
        key=lambda kv: str(kv[0]),
    ):
        raw = {
            split_name: (
                group_num
                * target_sizes[
                    split_name
                ]
                / total_num
            )
            for split_name
            in split_names
        }

        base = {
            split_name: int(
                math.floor(
                    raw[split_name]
                )
            )
            for split_name
            in split_names
        }

        allocation[
            group_key
        ] = base

        fractional[
            group_key
        ] = {
            split_name: (
                raw[split_name]
                - base[split_name]
            )
            for split_name
            in split_names
        }

        row_remaining[
            group_key
        ] = (
            group_num
            - sum(base.values())
        )

        for split_name in (
            split_names
        ):
            column_used[
                split_name
            ] += base[
                split_name
            ]

    needs = {
        split_name: (
            target_sizes[
                split_name
            ]
            - column_used[
                split_name
            ]
        )
        for split_name
        in split_names
    }

    # 当小数部分相同时，
    # test / pretrain 稍优先于 train。
    # train 本身占60%，floor 后通常不会缺。
    priority = {
        "test": 2,
        "pretrain": 1,
        "train": 0,
    }

    # 第二轮：
    # 把 floor 后剩余的名额按照
    # 最大余数原则分出去。
    while sum(
        row_remaining.values()
    ) > 0:

        candidates = []

        for (
            group_key,
            remain_num,
        ) in (
            row_remaining.items()
        ):
            if remain_num <= 0:
                continue

            for split_name in (
                split_names
            ):
                if (
                    needs[
                        split_name
                    ]
                    <= 0
                ):
                    continue

                candidates.append(
                    (
                        fractional[
                            group_key
                        ][
                            split_name
                        ],
                        needs[
                            split_name
                        ]
                        / max(
                            target_sizes[
                                split_name
                            ],
                            1,
                        ),
                        priority[
                            split_name
                        ],
                        str(
                            group_key
                        ),
                        group_key,
                        split_name,
                    )
                )

        if not candidates:
            raise RuntimeError(
                "Unable to allocate "
                "split quotas."
            )

        best = max(
            candidates,
            key=lambda x: (
                x[0],
                x[1],
                x[2],
                x[3],
            ),
        )

        group_key = best[4]
        split_name = best[5]

        allocation[
            group_key
        ][
            split_name
        ] += 1

        row_remaining[
            group_key
        ] -= 1

        needs[
            split_name
        ] -= 1

    if any(
        value != 0
        for value
        in needs.values()
    ):
        raise RuntimeError(
            f"Unfilled split quotas: "
            f"{needs}"
        )

    return allocation


def deterministic_group_split(
    items,
    seed,
    pretrain_ratio,
    train_ratio,
    test_ratio,
):
    """
    固定的一次性 20/60/20 分层划分。

    第一目标：
        保持 log-count 分布一致。

    第二目标：
        当样本量足够，而且 dense/sparse
        子层不会产生 singleton 时，
        同时保持 dense/sparse 分布。

    不使用五折交叉验证。
    """

    ratio_sum = (
        pretrain_ratio
        + train_ratio
        + test_ratio
    )

    if not np.isclose(
        ratio_sum,
        1.0,
    ):
        raise ValueError(
            "pretrain_ratio + "
            "train_ratio + "
            "test_ratio must equal 1."
        )

    total_num = len(
        items
    )

    target_pretrain = int(
        round(
            total_num
            * pretrain_ratio
        )
    )

    target_test = int(
        round(
            total_num
            * test_ratio
        )
    )

    target_train = (
        total_num
        - target_pretrain
        - target_test
    )

    target_sizes = {
        "pretrain": (
            target_pretrain
        ),
        "train": (
            target_train
        ),
        "test": (
            target_test
        ),
    }

    rng = np.random.default_rng(
        seed
    )

    # ---------------------------------
    # 第一层：永远按照 count bin 分层
    # ---------------------------------
    count_groups = defaultdict(
        list
    )

    # ---------------------------------
    # 第二套候选分层：
    # count bin + dense/sparse
    # ---------------------------------
    family_groups = defaultdict(
        list
    )

    query_families = set()

    for item in items:
        count_groups[
            item["count_bin"]
        ].append(
            item
        )

        family_key = (
            item["count_bin"],
            item["query_family"],
        )

        family_groups[
            family_key
        ].append(
            item
        )

        query_families.add(
            item["query_family"]
        )

    # 只有在：
    # 1. 总样本不少于100；
    # 2. 确实同时存在 dense/sparse；
    # 3. 每个 count-bin × family
    #    至少有2个样本；
    #
    # 才把 dense/sparse 也作为硬分层。
    #
    # 这样 Yeast-Q8/Q16 可以兼顾结构，
    # 但不会重新制造大量 singleton。
    use_family_stratification = (
        total_num >= 100
        and len(
            query_families
        ) > 1
        and min(
            len(group)
            for group
            in family_groups.values()
        ) >= 2
    )

    if use_family_stratification:
        groups = family_groups
        stratify_mode = (
            "count_bin+query_family"
        )
    else:
        groups = count_groups
        stratify_mode = (
            "count_bin_only"
        )

    print(
        "    stratify_mode="
        f"{stratify_mode}"
    )

    group_sizes = {
        group_key: len(
            group_items
        )
        for (
            group_key,
            group_items,
        ) in groups.items()
    }

    group_quotas = (
        allocate_group_quotas(
            group_sizes,
            target_sizes,
        )
    )

    split_names = (
        "pretrain",
        "train",
        "test",
    )

    result = {
        "pretrain": [],
        "train": [],
        "test": [],
    }

    # 对每个 count 层分别处理。
    for group_key in sorted(
        groups.keys(),
        key=str,
    ):
        group_items = groups[
            group_key
        ]

        # 仍然以 log_count 排序，
        # 但对于相同/非常接近的位置，
        # seed 可以真正产生可重复随机性。
        decorated = [
            (
                item[
                    "log_count"
                ],
                rng.random(),
                item[
                    "query"
                ],
                item,
            )
            for item
            in group_items
        ]

        decorated.sort(
            key=lambda x: (
                x[0],
                x[1],
                x[2],
            )
        )

        ranked_items = [
            x[3]
            for x
            in decorated
        ]

        quotas = group_quotas[
            group_key
        ]

        assigned = {
            split_name: 0
            for split_name
            in split_names
        }

        # 当几个 split 的需求完全相同时，
        # seed 用来决定 tie-breaking。
        tie_order = list(
            split_names
        )

        rng.shuffle(
            tie_order
        )

        tie_priority = {
            split_name: (
                len(tie_order)
                - index
            )
            for index, split_name
            in enumerate(
                tie_order
            )
        }

        group_num = len(
            ranked_items
        )

        # 不是把前20%整个扔给pretrain，
        # 中60%扔给train，
        # 后20%扔给test。
        #
        # 而是在排序后的低、中、高位置
        # 都按比例分配给三个 split。
        for position, item in enumerate(
            ranked_items,
            start=1,
        ):
            available = [
                split_name
                for split_name
                in split_names
                if assigned[
                    split_name
                ] < quotas[
                    split_name
                ]
            ]

            if not available:
                raise RuntimeError(
                    "No available split "
                    "while assigning item."
                )

            split_name = max(
                available,
                key=lambda name: (
                    (
                        position
                        * quotas[
                            name
                        ]
                        / group_num
                    )
                    - assigned[
                        name
                    ],
                    tie_priority[
                        name
                    ],
                ),
            )

            result[
                split_name
            ].append(
                item
            )

            assigned[
                split_name
            ] += 1

        if assigned != quotas:
            raise RuntimeError(
                "Group quota mismatch: "
                f"group={group_key}, "
                f"assigned={assigned}, "
                f"quota={quotas}"
            )

    if (
        len(
            result["pretrain"]
        )
        != target_pretrain
        or len(
            result["train"]
        )
        != target_train
        or len(
            result["test"]
        )
        != target_test
    ):
        raise RuntimeError(
            "Final split size "
            "does not match target."
        )

    return (
        result["pretrain"],
        result["train"],
        result["test"],
    )


def validate_and_report_split(
    items,
    pretrain,
    train,
    test,
):
    """
    检查：
    1. 三个 split 是否完全互斥；
    2. 有没有 query 丢失；
    3. log-count 分布是否明显错位；
    4. dense/sparse 是否出现明显偏移。
    """

    split_map = {
        "pretrain": pretrain,
        "train": train,
        "test": test,
    }

    all_queries = {
        item["query"]
        for item
        in items
    }

    split_query_sets = {
        split_name: {
            item["query"]
            for item
            in split_items
        }
        for (
            split_name,
            split_items,
        ) in split_map.items()
    }

    # -----------------------------
    # 检查 split 之间是否重叠
    # -----------------------------
    if (
        split_query_sets[
            "pretrain"
        ]
        & split_query_sets[
            "train"
        ]
    ):
        raise RuntimeError(
            "pretrain/train overlap"
        )

    if (
        split_query_sets[
            "pretrain"
        ]
        & split_query_sets[
            "test"
        ]
    ):
        raise RuntimeError(
            "pretrain/test overlap"
        )

    if (
        split_query_sets[
            "train"
        ]
        & split_query_sets[
            "test"
        ]
    ):
        raise RuntimeError(
            "train/test overlap"
        )

    union_queries = (
        split_query_sets[
            "pretrain"
        ]
        | split_query_sets[
            "train"
        ]
        | split_query_sets[
            "test"
        ]
    )

    if (
        union_queries
        != all_queries
    ):
        missing = (
            all_queries
            - union_queries
        )

        raise RuntimeError(
            "Some queries are missing "
            f"from splits: {missing}"
        )

    print(
        "    distribution check:"
    )

    log_means = {}

    for (
        split_name,
        split_items,
    ) in split_map.items():

        if not split_items:
            print(
                f"      {split_name}: "
                "EMPTY"
            )
            continue

        true_counts = np.array(
            [
                item[
                    "true_count"
                ]
                for item
                in split_items
            ],
            dtype=float,
        )

        log_counts = np.array(
            [
                item[
                    "log_count"
                ]
                for item
                in split_items
            ],
            dtype=float,
        )

        log_means[
            split_name
        ] = float(
            np.mean(
                log_counts
            )
        )

        bin_counter = Counter(
            item["count_bin"]
            for item
            in split_items
        )

        family_counter = Counter(
            item[
                "query_family"
            ]
            for item
            in split_items
        )

        print(
            f"      {split_name}: "
            f"n={len(split_items)}, "
            f"median_count="
            f"{np.median(true_counts):.3f}, "
            f"log_mean="
            f"{np.mean(log_counts):.4f}, "
            f"log_std="
            f"{np.std(log_counts):.4f}"
        )

        print(
            "        count_bins="
            f"{dict(sorted(bin_counter.items()))}"
        )

        print(
            "        query_family="
            f"{dict(family_counter.items())}"
        )

    if len(
        log_means
    ) == 3:
        log_mean_gap = (
            max(
                log_means.values()
            )
            - min(
                log_means.values()
            )
        )

        print(
            "      max_log_mean_gap="
            f"{log_mean_gap:.4f}"
        )

        # 这里只报警，不自动终止。
        #
        # 0.35 log10 大约对应
        # 2.24 倍的几何平均数量级差异。
        if log_mean_gap > 0.35:
            print(
                "      [WARN] "
                "The log-count "
                "distributions are still "
                "noticeably different."
            )

    if len(items) < 50:
        print(
            "      [WARN] "
            "Very small query set; "
            "stable stratification "
            "cannot be guaranteed."
        )


def choose_explain_from_test(test_items, train_items, pretrain_items, explain_num):
    """
    explain 是 test 子集。
    目标：
    1. 覆盖低、中、高 true_count；
    2. 结构尽量不同；
    3. 优先选择 train/pretrain 中有相似 structure_signature 的 query。
    """
    if len(test_items) == 0:
        return []

    explain_num = min(explain_num, len(test_items))

    train_structure_set = set(
        item["structure_signature"] for item in train_items + pretrain_items
    )

    sorted_test = sorted(test_items, key=lambda x: (x["log_count"], x["query"]))

    # 选择 5 个分位位置
    if explain_num == 1:
        target_positions = [len(sorted_test) // 2]
    else:
        target_positions = [
            int(round(p))
            for p in np.linspace(0, len(sorted_test) - 1, explain_num)
        ]

    selected = []
    selected_queries = set()
    selected_structures = set()

    def score(candidate, target_log):
        has_seen_structure = candidate["structure_signature"] in train_structure_set
        structure_new = candidate["structure_signature"] not in selected_structures

        return (
            0 if has_seen_structure else 1,
            0 if structure_new else 1,
            abs(candidate["log_count"] - target_log),
            candidate["query"],
        )

    for pos in target_positions:
        target = sorted_test[pos]
        target_log = target["log_count"]

        candidates = [
            item for item in sorted_test
            if item["query"] not in selected_queries
        ]

        if not candidates:
            break

        best = sorted(candidates, key=lambda x: score(x, target_log))[0]

        selected.append(best)
        selected_queries.add(best["query"])
        selected_structures.add(best["structure_signature"])

    return selected


def process_dataset_query_size(dataset_name, query_size, root_path, groundtruth_path, args):
    query_dir = os.path.join(
        root_path,
        dataset_name,
        "query_graph",
        f"query_{query_size}",
    )

    gt_file = os.path.join(groundtruth_path, f"{dataset_name}.txt")

    if not os.path.isdir(query_dir):
        print(f"[SKIP] {dataset_name} q{query_size}: query dir not found")
        return None

    if not os.path.exists(gt_file):
        print(f"[SKIP] {dataset_name} q{query_size}: groundtruth file not found")
        return None

    gt = load_groundtruth(gt_file)

    query_files = sorted(
        f for f in os.listdir(query_dir)
        if f.endswith(".graph") and f in gt
    )

    if len(query_files) == 0:
        print(f"[SKIP] {dataset_name} q{query_size}: no query files with groundtruth")
        return None

    true_values = np.array([gt[q] for q in query_files], dtype=float)
    log_values = np.log10(true_values + 1.0)

    # 样本多时使用更细的 log-count 分层。
    #
    # N >= 100:
    #     10 个区间（decile）
    #
    # 50 <= N < 100:
    #     5 个区间
    #
    # N < 50:
    #     2 个区间
    #
    # 小数据集不能切太细，
    # 否则又会重新产生 singleton strata。
    if len(query_files) >= 100:
        count_bin_num = 10
    elif len(query_files) >= 50:
        count_bin_num = 5
    else:
        count_bin_num = 2

    percentile_points = (
        np.linspace(
            0,
            100,
            count_bin_num + 1,
        )[1:-1]
    )

    quantiles = np.percentile(
        log_values,
        percentile_points,
    )

    items = [
        build_item(
            dataset_name,
            query_size,
            q,
            query_dir,
            gt,
            quantiles,
        )
        for q in query_files
    ]

    # 每个 dataset / query-size 使用一个
    # 不同但完全可重复的 local seed。
    #
    # 避免所有数据集都从完全相同的随机序列
    # 开始划分。
    local_seed = (
            args.seed
            + int(query_size)
            * 1009
            + sum(
        ord(ch)
        for ch
        in dataset_name
    )
            * 9176
    )

    pretrain, train, test = (
        deterministic_group_split(
            items,
            seed=local_seed,
            pretrain_ratio=(
                args.pretrain_ratio
            ),
            train_ratio=(
                args.train_ratio
            ),
            test_ratio=(
                args.test_ratio
            ),
        )
    )

    validate_and_report_split(
        items=items,
        pretrain=pretrain,
        train=train,
        test=test,
    )

    explain = choose_explain_from_test(
        test_items=test,
        train_items=train,
        pretrain_items=pretrain,
        explain_num=args.explain_num,
    )

    def names(xs):
        return sorted([x["query"] for x in xs])

    result = {
        "pretrain": names(pretrain),
        "train": names(train),
        "val": [],
        "test": names(test),
        "explain": names(explain),
    }

    print(
        f"[OK] {dataset_name} q{query_size}: "
        f"total={len(items)}, "
        f"pretrain={len(result['pretrain'])}, "
        f"train={len(result['train'])}, "
        f"test={len(result['test'])}, "
        f"explain={len(result['explain'])}"
    )

    return result


def find_query_sizes(root_path, dataset_name):
    query_root = os.path.join(root_path, dataset_name, "query_graph")

    if not os.path.isdir(query_root):
        return []

    sizes = []

    for name in os.listdir(query_root):
        if name.startswith("query_"):
            size = name.replace("query_", "")
            if size.isdigit():
                sizes.append(int(size))

    return sorted(sizes)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root_path", type=str, default="datasets")
    parser.add_argument("--groundtruth_path", type=str, default="datasets/groundtruth")
    parser.add_argument("--old_split_file", type=str, default="datasets/splits.json")
    parser.add_argument("--save_split_file", type=str, default="datasets/splits_stratified.json")

    parser.add_argument("--dataset_name_list", nargs="+", default=DATASETS)
    parser.add_argument("--query_size_list", nargs="+", default=["auto"])

    parser.add_argument("--pretrain_ratio", type=float, default=0.2)
    parser.add_argument("--train_ratio", type=float, default=0.6)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--explain_num", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if os.path.exists(args.old_split_file):
        with open(args.old_split_file, "r", encoding="utf-8") as f:
            old_splits = json.load(f)
    else:
        old_splits = {}

    new_splits = {
        "version": (
            "stratified_v2_count_balanced"
        ),
        "seed": args.seed,
        "usage_note": (
            "Fixed split for counting-model "
            "training and explanation. "
            "Primary stratification uses "
            "log-count bins; query family is "
            "also used when strata are large "
            "enough. pretrain/train/test are "
            "disjoint, and explain is a subset "
            "of test."
        ),
        "count_bin_policy": (
            "10 bins if N>=100; "
            "5 bins if 50<=N<100; "
            "2 bins if N<50"
        ),
        "split_ratio": {
            "pretrain": args.pretrain_ratio,
            "train": args.train_ratio,
            "val": 0.0,
            "test": args.test_ratio,
        },
        "explain_per_query_size": args.explain_num,
        "datasets": {},
    }

    for dataset_name in args.dataset_name_list:
        if args.query_size_list == ["auto"]:
            query_sizes = find_query_sizes(args.root_path, dataset_name)
        else:
            query_sizes = [int(x) for x in args.query_size_list]

        new_splits["datasets"][dataset_name] = {
            "query_groups": {}
        }

        for query_size in query_sizes:
            split = process_dataset_query_size(
                dataset_name=dataset_name,
                query_size=query_size,
                root_path=args.root_path,
                groundtruth_path=args.groundtruth_path,
                args=args,
            )

            if split is None:
                continue

            new_splits["datasets"][dataset_name]["query_groups"][str(query_size)] = split

    save_dir = os.path.dirname(args.save_split_file)

    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)

    with open(args.save_split_file, "w", encoding="utf-8") as f:
        json.dump(new_splits, f, indent=2, ensure_ascii=False)

    print("\nSaved stratified split to:", args.save_split_file)


if __name__ == "__main__":
    main()