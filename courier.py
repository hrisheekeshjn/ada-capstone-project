"""
Smart Courier Planner - Capstone prototype
Integrates: Merge Sort, 0/1 Knapsack (DP), Dijkstra, Nearest-Neighbor TSP.

Pipeline:
  1. Sort parcels by (deadline, -priority)          -> merge sort  O(n log n)
  2. Pick the best subset that fits the van          -> 0/1 knapsack DP  O(n*W)
  3. Build a road graph of delivery points           -> adjacency list
  4. All-pairs shortest paths among stops            -> Dijkstra  O(V * E log V)
  5. Order the stops                                 -> nearest-neighbor TSP  O(k^2)
"""
import heapq
import random
from dataclasses import dataclass

DEPOT = 0  # node id of the depot / warehouse


# --------------------------------------------------------------------------
# Phase 1: data design
# --------------------------------------------------------------------------
@dataclass
class Parcel:
    pid: int          # parcel id
    weight: int       # kg (integer so the DP table can be indexed by it)
    priority: int     # 1 (low) .. 5 (urgent)
    deadline: int     # hours from now, smaller = more urgent
    dest: int         # delivery point (graph node id)

    @property
    def value(self):
        """Knapsack value: urgent parcels with tight deadlines are worth more."""
        return self.priority * 10 + max(0, 48 - self.deadline)


# Graph format: dict {node: [(neighbor, distance_km), ...]}  (undirected)

# --------------------------------------------------------------------------
# Phase 2a: merge sort (stable, guaranteed O(n log n))
# --------------------------------------------------------------------------
def merge_sort(items, key):
    if len(items) <= 1:
        return items[:]
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):   # <= keeps the sort stable
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:]); out.extend(right[j:])
    return out


def sort_parcels(parcels):
    """Earliest deadline first; ties broken by higher priority."""
    return merge_sort(parcels, key=lambda p: (p.deadline, -p.priority))


# --------------------------------------------------------------------------
# Phase 2b: 0/1 knapsack with dynamic programming
# --------------------------------------------------------------------------
def knapsack(parcels, capacity):
    """Return (best_value, chosen_parcels, dp_table)."""
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p = parcels[i - 1]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]                       # skip parcel
            if p.weight <= w:                              # take parcel
                dp[i][w] = max(dp[i][w], dp[i - 1][w - p.weight] + p.value)
    # backtrack to recover the chosen set
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(parcels[i - 1])
            w -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


# --------------------------------------------------------------------------
# Phase 3a: graph + Dijkstra (binary heap)
# --------------------------------------------------------------------------
def make_graph(num_nodes, extra_edges=None, seed=1, max_w=20):
    """Random connected undirected graph: a spanning chain plus extra edges."""
    rng = random.Random(seed)
    g = {i: [] for i in range(num_nodes)}

    def add(u, v, w):
        g[u].append((v, w)); g[v].append((u, w))

    nodes = list(range(num_nodes))
    rng.shuffle(nodes)
    for a, b in zip(nodes, nodes[1:]):          # guarantees connectivity
        add(a, b, rng.randint(1, max_w))
    extra = extra_edges if extra_edges is not None else num_nodes * 2
    for _ in range(extra):
        u, v = rng.sample(range(num_nodes), 2)
        add(u, v, rng.randint(1, max_w))
    return g


def dijkstra(graph, src):
    """Return (dist, prev) from src to every node."""
    dist = {n: float("inf") for n in graph}
    prev = {n: None for n in graph}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def path_to(prev, target):
    path = []
    while target is not None:
        path.append(target)
        target = prev[target]
    return path[::-1]


# --------------------------------------------------------------------------
# Phase 3b: nearest-neighbor TSP approximation
# --------------------------------------------------------------------------
def nearest_neighbor_route(graph, stops, depot=DEPOT):
    """Visit every stop starting and ending at depot.
    Distances between stops are real shortest-path distances (Dijkstra).
    Returns (stop_order, total_distance, full_node_path)."""
    targets = set(stops) - {depot}
    cache = {}                                    # Dijkstra results per node

    def sp(n):
        if n not in cache:
            cache[n] = dijkstra(graph, n)
        return cache[n]

    order, total, full_path, cur = [depot], 0, [depot], depot
    while targets:
        dist, prev = sp(cur)
        nxt = min(targets, key=lambda t: dist[t])
        total += dist[nxt]
        full_path += path_to(prev, nxt)[1:]
        order.append(nxt)
        targets.remove(nxt)
        cur = nxt
    dist, prev = sp(cur)                          # return to depot
    total += dist[depot]
    full_path += path_to(prev, depot)[1:]
    order.append(depot)
    return order, total, full_path


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def make_parcels(n, num_nodes, seed=7):
    rng = random.Random(seed)
    return [Parcel(i + 1, rng.randint(1, 15), rng.randint(1, 5),
                   rng.randint(2, 48), rng.randint(1, num_nodes - 1))
            for i in range(n)]


def plan(parcels, graph, capacity):
    ordered = sort_parcels(parcels)
    best, chosen, _ = knapsack(ordered, capacity)
    stops = {p.dest for p in chosen} | {DEPOT}
    order, dist, path = nearest_neighbor_route(graph, stops)
    return ordered, best, chosen, order, dist, path


if __name__ == "__main__":
    NODES, N_PARCELS, CAP = 12, 15, 40
    graph = make_graph(NODES, seed=3)
    parcels = make_parcels(N_PARCELS, NODES)

    print("=== Phase 1: input parcels ===")
    print(f"{'ID':>3} {'kg':>3} {'prio':>4} {'dl(h)':>5} {'dest':>4} {'value':>5}")
    for p in parcels:
        print(f"{p.pid:>3} {p.weight:>3} {p.priority:>4} {p.deadline:>5} {p.dest:>4} {p.value:>5}")

    ordered, best, chosen, order, dist, path = plan(parcels, graph, CAP)

    print("\n=== Phase 2a: sorted by deadline (merge sort) ===")
    print([f"P{p.pid}(dl={p.deadline},pr={p.priority})" for p in ordered])

    print(f"\n=== Phase 2b: knapsack, capacity {CAP} kg ===")
    print("Selected parcels:", [p.pid for p in chosen])
    print("Total weight:", sum(p.weight for p in chosen), "kg | Total value:", best)

    print("\n=== Phase 3a: Dijkstra from depot ===")
    d, prev = dijkstra(graph, DEPOT)
    for t in sorted({p.dest for p in chosen}):
        print(f"depot -> {t}: {d[t]} km via {path_to(prev, t)}")

    print("\n=== Phase 3b: nearest-neighbor route ===")
    print("Stop order:", order)
    print("Full path :", path)
    print("Total route length:", dist, "km")
