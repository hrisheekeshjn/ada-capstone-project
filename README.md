# Smart Courier Planner (Capstone)

Given parcels and delivery points, the program picks which parcels fit in the van and plans the delivery route.

| Stage | Algorithm | File / function |
|---|---|---|
| Prioritise parcels | Merge sort (deadline, then priority) | `courier.py` / `sort_parcels` |
| Choose the load | 0/1 knapsack, dynamic programming | `knapsack` |
| Shortest paths | Dijkstra with a min-heap | `dijkstra` |
| Visit order | Nearest-neighbor TSP approximation | `nearest_neighbor_route` |

## Run
```
python courier.py      # demo with printed output for every phase
python benchmark.py    # correctness tests, runtime table, runtime_chart.png (needs matplotlib)
```

## Tests
- Merge sort equals Python `sorted()`.
- Knapsack equals brute force on 20 random instances.
- Dijkstra equals Bellman-Ford.
- Nearest-neighbor route compared with the brute-force optimum (avg ratio about 1.04).

See `Courier_Capstone_Report.pdf` for design, output traces, runtime chart and optimisation notes.
