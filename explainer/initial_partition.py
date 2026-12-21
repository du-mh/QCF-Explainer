import os
from collections import defaultdict, deque

DEFAULT_BASE_OUTPUT_DIR = r"output_initial_partition"

def norm_edge(u, v):
# 无向边标准化
    return (u, v) if u <= v else (v, u)

def file_stem(path):
# 从路径里取文件名不带后缀
    return os.path.splitext(os.path.basename(path))[0]

def orig_id(graph, i):
# 把代码内部编号转回原始数据图编号
    return graph["internal_to_orig"].get(i, i)

def load_tve_graph(path):
# 读取数据.graph文件
    vertices = {}
    edge_records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            p = line.split()

            if p[0] == "v":
                vertices[int(p[1])] = p[2]

            elif p[0] == "e":
                u = int(p[1])
                v = int(p[2])
                edge_label = p[3] if len(p) > 3 else None
                edge_records.append((u, v, edge_label))

    original_ids = sorted(vertices)
    orig_to_internal = {x: i for i, x in enumerate(original_ids)}
    internal_to_orig = {i: x for x, i in orig_to_internal.items()}

    n = len(original_ids)
    labels = [vertices[internal_to_orig[i]] for i in range(n)]

    neighbors = [set() for _ in range(n)]
    edges = []
    edge_set = set()
    edge_labels = {}

    for ou, ov, edge_label in edge_records:
        if ou not in orig_to_internal or ov not in orig_to_internal:
            continue

        u = orig_to_internal[ou]
        v = orig_to_internal[ov]

        if u == v:
            continue

        e = norm_edge(u, v)

        if e not in edge_set:
            edge_set.add(e)
            edges.append(e)
            neighbors[u].add(v)
            neighbors[v].add(u)

        if edge_label is not None:
            edge_labels[(u, v)] = edge_label
            edge_labels[(v, u)] = edge_label

    neighbors = [sorted(x) for x in neighbors]

    return {
        "num_vertices": n,
        "num_edges": len(edges),
        "vertices": list(range(n)),
        "labels": labels,
        "degrees": [len(x) for x in neighbors],
        "edges": sorted(edges),
        "edge_set": edge_set,
        "edge_labels": edge_labels,
        "neighbors": neighbors,
        "orig_to_internal": orig_to_internal,
        "internal_to_orig": internal_to_orig,
    }


class InitialPartition:
    def __init__(self, query_graph, data_graph, check_edge_label=False, remove_isolated=True):
    # 保存数据图和查询图
        self.q = query_graph
        self.g = data_graph
        self.check_edge_label = check_edge_label
        self.remove_isolated = remove_isolated
        self.candidate_history = []

    def neighbor_label_count(self, graph, u):
    # 统计每个点邻居的标签分布
        cnt = defaultdict(int)
        for v in graph["neighbors"][u]:
            cnt[graph["labels"][v]] += 1
        return cnt

    def label_count_cover(self, data_cnt, query_cnt):
    # 用邻居标签数量过滤
        for label, num in query_cnt.items():
            if data_cnt[label] < num:
                return False
        return True

    def build_initial_candidates(self):
    # 建立初始候选集
        candidates = []

        for qu in range(self.q["num_vertices"]):
            q_label = self.q["labels"][qu]
            q_degree = self.q["degrees"][qu]
            q_nlf = self.neighbor_label_count(self.q, qu)

            cur = []

            for dv in range(self.g["num_vertices"]):     # 标签是否一致
                if self.g["labels"][dv] != q_label:
                    continue

                if self.g["degrees"][dv] < q_degree:       # 数据点度数是否不小于查询点度数
                    continue

                d_nlf = self.neighbor_label_count(self.g, dv)

                if not self.label_count_cover(d_nlf, q_nlf):    # 数据点的邻居标签频率是否覆盖查询点的邻居标签频率
                    continue

                cur.append(dv)

            candidates.append(cur)

        self.record_candidates("local_filter", candidates)
        return candidates

    def edge_compatible(self, qu, qv, du, dv):
    # 考虑边标签是否一致
        if not self.check_edge_label:
            return True

        q_label = self.q["edge_labels"].get((qu, qv))
        d_label = self.g["edge_labels"].get((du, dv))

        return q_label is None or q_label == d_label

    def maximum_matching(self, adj):
    # 二部图最大匹配
        match_right = {}

        def dfs(left, visited):
            for right in adj[left]:
                if right in visited:
                    continue

                visited.add(right)

                if right not in match_right or dfs(match_right[right], visited):
                    match_right[right] = left
                    return True

            return False

        matched = 0

        for left in range(len(adj)):
            if dfs(left, set()):
                matched += 1

        return matched

    def has_full_neighbor_support(self, qu, dv, valid):
    # 用最大匹配过滤
        q_neighbors = self.q["neighbors"][qu]
        d_neighbors = self.g["neighbors"][dv]

        if len(d_neighbors) < len(q_neighbors):
            return False

        adj = []

        for qn in q_neighbors:
            possible = []

            for dn in d_neighbors:
                if not valid[qn][dn]:
                    continue

                if not self.edge_compatible(qu, qn, dv, dn):
                    continue

                possible.append(dn)

            if not possible:
                return False

            adj.append(possible)

        return self.maximum_matching(adj) == len(q_neighbors)

    def refine_candidates(self):
    # 全局候选点精简，迭代实现
        candidates = [set(x) for x in self.build_initial_candidates()]

        query_n = self.q["num_vertices"]
        data_n = self.g["num_vertices"]
        round_id = 0

        while True:
            round_id += 1

            valid = [[False] * data_n for _ in range(query_n)]

            for qu in range(query_n):
                for dv in candidates[qu]:
                    valid[qu][dv] = True

            removed_count = 0

            for qu in range(query_n):
                to_remove = set()

                for dv in candidates[qu]:
                    if not self.has_full_neighbor_support(qu, dv, valid):
                        to_remove.add(dv)

                candidates[qu] -= to_remove
                removed_count += len(to_remove)

            candidates_list = [sorted(x) for x in candidates]
            self.record_candidates(f"global_refine_{round_id}", candidates_list)

            terminated, _ = self.early_stop(candidates_list)

            if terminated or removed_count == 0:
                return candidates_list

    def early_stop(self, candidates):
    # 提前终止
        for qu, cand in enumerate(candidates):
            if len(cand) == 0:
                return True, f"query vertex {orig_id(self.q, qu)} has empty candidate set"

        union = set()

        for cand in candidates:
            union.update(cand)

        if len(union) < self.q["num_vertices"]:
            return True, "candidate union size is smaller than query vertex count"

        return False, ""

    def query_edges(self):
    # 从查询图里提取查询边
        edges = set()

        for u in range(self.q["num_vertices"]):
            for v in self.q["neighbors"][u]:
                if u != v:
                    edges.add(norm_edge(u, v))

        return sorted(edges)

    def query_connected(self):
    # 查询图连通性判断
        n = self.q["num_vertices"]

        if n == 0:
            return False

        visited = {0}
        queue = deque([0])

        while queue:
            u = queue.popleft()

            for v in self.q["neighbors"][u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)

        return len(visited) == n

    def build_reduced_graph(self, candidates):
    # 构造精简图
        candidate_sets = [set(x) for x in candidates]

        reduced_vertices = set()
        vertex_to_query = defaultdict(set)

        for qu, cand in enumerate(candidate_sets):
            for dv in cand:
                reduced_vertices.add(dv)
                vertex_to_query[dv].add(qu)

        reduced_edges = set()
        edge_to_query_edges = defaultdict(list)

        for qu, qv in self.query_edges():
            for du in candidate_sets[qu]:
                for dv in candidate_sets[qv]:
                    if du == dv:
                        continue

                    e = norm_edge(du, dv)

                    if e not in self.g["edge_set"]:
                        continue

                    if not self.edge_compatible(qu, qv, du, dv):
                        continue

                    reduced_edges.add(e)
                    edge_to_query_edges[e].append((qu, qv))

        reduced_neighbors = {v: set() for v in reduced_vertices}

        for u, v in reduced_edges:
            reduced_neighbors.setdefault(u, set()).add(v)
            reduced_neighbors.setdefault(v, set()).add(u)

        removed_isolated = []

        if self.remove_isolated and self.query_connected() and len(self.query_edges()) > 0:
            removed_isolated = [v for v in reduced_vertices if len(reduced_neighbors.get(v, set())) == 0]

            for v in removed_isolated:
                reduced_vertices.remove(v)
                reduced_neighbors.pop(v, None)
                vertex_to_query.pop(v, None)

        return {
            "vertices": sorted(reduced_vertices),
            "edges": sorted(reduced_edges),
            "neighbors": {
                v: sorted(reduced_neighbors.get(v, set()))
                for v in sorted(reduced_vertices)
            },
            "vertex_to_query": {
                v: sorted(vertex_to_query.get(v, set()))
                for v in sorted(reduced_vertices)
            },
            "edge_to_query_edges": {
                e: edge_to_query_edges[e]
                for e in sorted(reduced_edges)
            },
            "removed_isolated": sorted(removed_isolated),
        }

    def connected_blocks(self, reduced_graph, candidates):
    # 每个连通分量就是一个块
        vertices = set(reduced_graph["vertices"])
        edges = set(reduced_graph["edges"])
        neighbors = reduced_graph["neighbors"]

        visited = set()
        blocks = []

        for start in sorted(vertices):
            if start in visited:
                continue

            component = []
            queue = deque([start])
            visited.add(start)

            while queue:
                u = queue.popleft()
                component.append(u)

                for v in neighbors.get(u, []):
                    if v not in visited:
                        visited.add(v)
                        queue.append(v)

            component_set = set(component)
            component_edges = []

            for u, v in edges:
                if u in component_set and v in component_set:
                    component_edges.append((u, v))

            block_neighbors = {v: [] for v in component}

            for u, v in component_edges:
                block_neighbors[u].append(v)
                block_neighbors[v].append(u)

            query_candidates = []
            query_candidate_count = []

            for cand in candidates:
                cur = sorted(set(cand) & component_set)
                query_candidates.append(cur)
                query_candidate_count.append(len(cur))

            blocks.append({
                "id": len(blocks),
                "vertices": sorted(component),
                "edges": sorted(component_edges),
                "neighbors": {
                    v: sorted(ns)
                    for v, ns in block_neighbors.items()
                },
                "query_candidates": query_candidates,
                "query_candidate_count": query_candidate_count,
            })

        blocks.sort(
            key=lambda b: (len(b["vertices"]), len(b["edges"])),
            reverse=True,
        )

        for i, block in enumerate(blocks):
            block["id"] = i

        return blocks

    def run(self):
        candidates = self.refine_candidates()

        terminated, reason = self.early_stop(candidates)

        if terminated:
            return self.make_result(
                terminated=True,
                reason=reason,
                candidates=candidates,
                reduced_graph=None,
                blocks=[],
            )

        reduced_graph = self.build_reduced_graph(candidates)

        if len(reduced_graph["vertices"]) == 0:
            return self.make_result(
                terminated=True,
                reason="reduced graph is empty",
                candidates=candidates,
                reduced_graph=reduced_graph,
                blocks=[],
            )

        blocks = self.connected_blocks(reduced_graph, candidates)

        return self.make_result(
            terminated=False,
            reason="success",
            candidates=candidates,
            reduced_graph=reduced_graph,
            blocks=blocks,
        )

    def make_result(self, terminated, reason, candidates, reduced_graph, blocks):
        induced_subgraph_list = []
        subgraph_offset = [0]

        for block in blocks:
            induced_subgraph_list.extend(block["vertices"])
            subgraph_offset.append(len(induced_subgraph_list))

        return {
            "terminated": terminated,
            "reason": reason,
            "candidates": candidates,
            "candidate_count": [len(x) for x in candidates],
            "reduced_graph": reduced_graph,
            "blocks": blocks,
            "substructures": blocks,
            "candidate_history": self.candidate_history,
            "induced_subgraph_list": induced_subgraph_list,
            "subgraph_offset": subgraph_offset,
        }

    def record_candidates(self, stage, candidates):
        snapshot = [sorted(x) for x in candidates]

        self.candidate_history.append({
            "stage": stage,
            "candidates": snapshot,
            "candidate_count": [len(x) for x in snapshot],
        })


def write_block_graph(data_graph, block, path, use_original_id=True):
    vertices = sorted(block["vertices"])
    edges = sorted(norm_edge(u, v) for u, v in block["edges"])

    degree = {v: 0 for v in vertices}

    for u, v in edges:
        degree[u] += 1
        degree[v] += 1

    if use_original_id:
        id_map = {
            v: orig_id(data_graph, v)
            for v in vertices
        }
    else:
        id_map = {
            v: i
            for i, v in enumerate(vertices)
        }

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"t {len(vertices)} {len(edges)}\n")

        for v in vertices:
            f.write(f"v {id_map[v]} {data_graph['labels'][v]} {degree[v]}\n")

        for u, v in edges:
            edge_label = data_graph["edge_labels"].get((u, v))

            if edge_label is None:
                f.write(f"e {id_map[u]} {id_map[v]}\n")
            else:
                f.write(f"e {id_map[u]} {id_map[v]} {edge_label}\n")


def save_summary(result, query_graph, data_graph, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("========== 初始分块摘要 ==========\n")
        f.write(f"terminated: {result['terminated']}\n")
        f.write(f"reason: {result['reason']}\n")
        f.write(f"block count: {len(result['blocks'])}\n\n")

        f.write("========== 候选集历史 ==========\n")

        for history in result["candidate_history"]:
            f.write(f"\n--- {history['stage']} ---\n")

            for qu, cand in enumerate(history["candidates"]):
                cand_orig = [orig_id(data_graph, x) for x in cand]

                f.write(
                    f"query vertex {orig_id(query_graph, qu)}: "
                    f"count={len(cand_orig)}, "
                    f"candidates={cand_orig}\n"
                )

        reduced_graph = result["reduced_graph"]

        if reduced_graph is not None:
            f.write("\n========== reduced graph ==========\n")

            reduced_vertices_orig = [
                orig_id(data_graph, x)
                for x in reduced_graph["vertices"]
            ]

            reduced_edges_orig = [
                (orig_id(data_graph, u), orig_id(data_graph, v))
                for u, v in reduced_graph["edges"]
            ]

            f.write(f"reduced vertex count: {len(reduced_vertices_orig)}\n")
            f.write(f"reduced edge count: {len(reduced_edges_orig)}\n")
            f.write(f"reduced vertices original ids: {reduced_vertices_orig}\n")
            f.write(f"reduced edges original ids: {reduced_edges_orig}\n")

            # 计算并记录无关边（全集边 - 相关边）
            data_edge_set = set(data_graph.get("edge_set", []))
            reduced_edge_set = set(reduced_graph["edges"])
            irrelevant_edges = data_edge_set - reduced_edge_set
            irrelevant_edges_orig = [
                (orig_id(data_graph, u), orig_id(data_graph, v))
                for u, v in sorted(irrelevant_edges)
            ]
            f.write(f"irrelevant edge count: {len(irrelevant_edges_orig)}\n")
            f.write(f"irrelevant edges original ids: {irrelevant_edges_orig}\n")

            # 记录无关边涉及的顶点的标签（每个顶点只记录一次）
            irr_vertex_ids = set()
            for u, v in irrelevant_edges:
                irr_vertex_ids.add(orig_id(data_graph, u))
                irr_vertex_ids.add(orig_id(data_graph, v))
            irr_vertex_labels = {
                vid: int(data_graph["labels"][data_graph["orig_to_internal"][vid]])
                for vid in sorted(irr_vertex_ids)
            }
            f.write(f"irrelevant vertex labels: {irr_vertex_labels}\n")

        f.write("\n========== 初始数据块详情 ==========\n")

        for block in result["blocks"]:
            vertices_orig = [
                orig_id(data_graph, x)
                for x in block["vertices"]
            ]

            edges_orig = [
                (orig_id(data_graph, u), orig_id(data_graph, v))
                for u, v in block["edges"]
            ]

            f.write(f"\nblock {block['id']}\n")
            f.write(f"  node count: {len(block['vertices'])}\n")
            f.write(f"  edge count: {len(block['edges'])}\n")
            f.write(f"  vertices original ids: {vertices_orig}\n")
            f.write(f"  edges original ids: {edges_orig}\n")
            f.write(f"  query candidate count: {block['query_candidate_count']}\n")


def print_final_result(result, output_dir):
    print("\n========== 初始分块结果 ==========")
    print("terminated:", result["terminated"])
    print("reason:", result["reason"])
    print("block count:", len(result["blocks"]))
    print("output dir:", output_dir)

    for block in result["blocks"]:
        print(
            f"block {block['id']}: "
            f"nodes={len(block['vertices'])}, "
            f"edges={len(block['edges'])}, "
            #f"query_candidate_count={block['query_candidate_count']}"
        )


def get_output_dir(data_graph_path, query_graph_path, output_dir=None, base_output_dir=None):
    if output_dir is not None:
        return output_dir

    if base_output_dir is None:
        base_output_dir = DEFAULT_BASE_OUTPUT_DIR

    return os.path.join(
        base_output_dir,
        file_stem(data_graph_path),
        file_stem(query_graph_path),
    )


def initial_partition(
    data_graph_path,
    query_graph_path,
    output_dir=None,
    base_output_dir=None,
    check_edge_label=False,
    remove_isolated=True,
    use_original_id=True,
    save_result=True,
    print_result=True,
):
    data_graph = load_tve_graph(data_graph_path)
    query_graph = load_tve_graph(query_graph_path)

    partitioner = InitialPartition(
        query_graph=query_graph,
        data_graph=data_graph,
        check_edge_label=check_edge_label,
        remove_isolated=remove_isolated,
    )

    result = partitioner.run()

    output_dir = get_output_dir(
        data_graph_path=data_graph_path,
        query_graph_path=query_graph_path,
        output_dir=output_dir,
        base_output_dir=base_output_dir,
    )

    block_files = []

    if save_result:
        os.makedirs(output_dir, exist_ok=True)

        summary_path = os.path.join(output_dir, "summary.txt")
        save_summary(result, query_graph, data_graph, summary_path)

        for block in result["blocks"]:
            block_path = os.path.join(output_dir, f"block_{block['id']}.graph")

            write_block_graph(
                data_graph=data_graph,
                block=block,
                path=block_path,
                use_original_id=use_original_id,
            )

            block_files.append(block_path)

        run_info_path = os.path.join(output_dir, "run_info.txt")

        with open(run_info_path, "w", encoding="utf-8") as f:
            f.write(f"data_graph_path: {data_graph_path}\n")
            f.write(f"query_graph_path: {query_graph_path}\n")
            f.write(f"output_dir: {output_dir}\n")
            f.write(f"use_original_id: {use_original_id}\n")
            f.write(f"terminated: {result['terminated']}\n")
            f.write(f"reason: {result['reason']}\n")
            f.write(f"block_count: {len(result['blocks'])}\n")

    if print_result:
        print_final_result(result, output_dir)

    result["data_graph"] = data_graph
    result["query_graph"] = query_graph
    result["output_dir"] = output_dir
    result["block_files"] = block_files

    return result


if __name__ == "__main__":
    import sys

    DATA_GRAPH_PATH = r"D:\download\dataset\dataset\wordnet\data_graph\wordnet.graph"
    QUERY_GRAPH_PATH = r"D:\download\dataset\dataset\wordnet\query_graph\query_dense_4_110.graph"

    if len(sys.argv) >= 3:
        DATA_GRAPH_PATH = sys.argv[1]
        QUERY_GRAPH_PATH = sys.argv[2]

    if len(sys.argv) >= 4:
        initial_partition(
            data_graph_path=DATA_GRAPH_PATH,
            query_graph_path=QUERY_GRAPH_PATH,
            output_dir=sys.argv[3],
        )
    else:
        initial_partition(
            data_graph_path=DATA_GRAPH_PATH,
            query_graph_path=QUERY_GRAPH_PATH,
        )