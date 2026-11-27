"""Correctness tests + runtime benchmarks for the courier planner."""
import itertools
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from courier import (DEPOT, Parcel, dijkstra, knapsack, make_graph,
                     make_parcels, merge_sort, nearest_neighbor_route,
                     sort_parcels)


# ----------------------------- correctness -----------------------------
def test_sort():
    for n in (0, 1, 2, 50, 500):
        ps = make_parcels(n, 20, seed=n) if n else []
        assert sort_parcels(ps) == sorted(ps, key=lambda p: (p.deadline, -p.priority))
    print("PASS merge sort matches Python sorted() on 5 sizes")


def test_knapsack():
    for seed in range(20):
        ps = make_parcels(10, 10, seed=seed)
        cap = 30
        best, chosen, _ = knapsack(ps, cap)
        brute = 0
        for r in range(len(ps) + 1):
            for c in itertools.combinations(ps, r):
                if sum(p.weight for p in c) <= cap:
                    brute = max(brute, sum(p.value for p in c))
        assert best == brute, (seed, best, brute)
        assert sum(p.weight for p in chosen) <= cap
        assert sum(p.value for p in chosen) == best
    print("PASS knapsack DP equals brute force on 20 random instances")


def test_dijkstra():
    # Bellman-Ford as an independent reference
    g = make_graph(40, seed=5)
    d, _ = dijkstra(g, 0)
    ref = {n: float("inf") for n in g}; ref[0] = 0
    for _ in range(len(g)):
        for u in g:
            for v, w in g[u]:
                ref[v] = min(ref[v], ref[u] + w)
    assert d == ref
    print("PASS Dijkstra equals Bellman-Ford on a 40-node graph")


def test_tsp_quality():
    # compare NN to exact optimum (brute force) on small instances
    ratios = []
    for seed in range(10):
        g = make_graph(15, seed=seed)
        stops = random.Random(seed).sample(range(1, 15), 6)
        _, nn, _ = nearest_neighbor_route(g, stops)
        sp = {n: dijkstra(g, n)[0] for n in stops + [DEPOT]}
        best = min(
            sp[DEPOT][perm[0]] + sum(sp[a][b] for a, b in zip(perm, perm[1:])) + sp[perm[-1]][DEPOT]
            for perm in itertools.permutations(stops))
        assert nn >= best
        ratios.append(nn / best)
    print(f"PASS NN route >= optimum; NN/optimal ratio avg {sum(ratios)/len(ratios):.3f}, "
          f"worst {max(ratios):.3f} (10 instances, 6 stops)")


# ------------------------------ benchmarks ------------------------------
def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t)
    return best, out


def benchmark():
    sizes = [50, 100, 200, 400, 800]
    rows = []
    for n in sizes:
        nodes = max(20, n // 2)
        cap = n * 4                       # van scales with the workload
        g = make_graph(nodes, seed=1)
        ps = make_parcels(n, nodes)
        t_sort, ordered = timeit(lambda: sort_parcels(ps))
        t_knap, (_, chosen, _) = timeit(lambda: knapsack(ordered, cap), repeat=1)
        stops = {p.dest for p in chosen} | {DEPOT}
        t_dij, _ = timeit(lambda: dijkstra(g, DEPOT))
        t_tsp, (_, dist, _) = timeit(lambda: nearest_neighbor_route(g, stops), repeat=1)
        rows.append((n, nodes, len(chosen), len(stops), t_sort, t_knap, t_dij, t_tsp, dist))
    return rows


if __name__ == "__main__":
    test_sort(); test_knapsack(); test_dijkstra(); test_tsp_quality()
    rows = benchmark()
    print("\n n   nodes chosen stops  sort(ms) knap(ms) dijk(ms) tsp(ms)  route(km)")
    for n, nodes, ch, st, a, b, c, d, dist in rows:
        print(f"{n:>4} {nodes:>5} {ch:>6} {st:>5} {a*1e3:>8.2f} {b*1e3:>8.2f} {c*1e3:>8.2f} {d*1e3:>8.2f} {dist:>8}")

    xs = [r[0] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for idx, name in ((4, "Merge sort"), (5, "Knapsack DP"), (6, "Dijkstra (1 source)"), (7, "NN-TSP (all stops)")):
        ax[0].plot(xs, [r[idx] * 1e3 for r in rows], marker="o", label=name)
        ax[1].plot(xs, [r[idx] * 1e3 for r in rows], marker="o", label=name)
    ax[0].set_title("Runtime vs parcels (linear)"); ax[1].set_title("Runtime vs parcels (log scale)")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("Number of parcels"); a.set_ylabel("Time (ms)"); a.grid(alpha=.3); a.legend()
    plt.tight_layout(); plt.savefig("runtime_chart.png", dpi=150)
    print("\nSaved runtime_chart.png")
