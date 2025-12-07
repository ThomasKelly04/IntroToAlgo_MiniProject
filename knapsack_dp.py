import random
import time
from dataclasses import dataclass
from typing import List, Callable, Tuple
import matplotlib.pyplot as plt


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Item:
    weight: int
    value: int


# -----------------------------
# 0/1 Knapsack (Dynamic Programming)
# -----------------------------
def knapsack_01(items: List[Item], capacity: int) -> int:
    """
    0/1 Knapsack using bottom-up DP.
    Time complexity: O(n * C)
    Space complexity: O(n * C) in this version.
    """
    n = len(items)
    # dp[i][w] = max value using first i items with capacity w
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w_i = items[i - 1].weight
        v_i = items[i - 1].value
        for w in range(capacity + 1):
            # Not taking item i
            dp[i][w] = dp[i - 1][w]
            # Taking item i (if it fits)
            if w_i <= w:
                dp[i][w] = max(dp[i][w],
                               v_i + dp[i - 1][w - w_i])
    return dp[n][capacity]


# -----------------------------
# Unbounded Knapsack (Dynamic Programming)
# -----------------------------
def knapsack_unbounded(items: List[Item], capacity: int) -> int:
    """
    Unbounded Knapsack using bottom-up DP.
    Each item can be taken multiple times.
    Time complexity: O(n * C)
    Space complexity: O(C).
    """
    n = len(items)
    # dp[w] = max value for capacity w
    dp = [0] * (capacity + 1)

    for w in range(capacity + 1):
        for i in range(n):
            w_i = items[i].weight
            v_i = items[i].value
            if w_i <= w:
                dp[w] = max(dp[w], dp[w - w_i] + v_i)
    return dp[capacity]


# -----------------------------
# Random test case generator
# -----------------------------
def generate_random_items(num_items: int,
                          max_weight: int = 50,
                          max_value: int = 100) -> List[Item]:
    """
    Generate a list of random items with given bounds.
    """
    items = []
    for _ in range(num_items):
        weight = random.randint(1, max_weight)
        value = random.randint(1, max_value)
        items.append(Item(weight=weight, value=value))
    return items


def generate_capacity_for_items(items: List[Item],
                                capacity_factor: float = 0.5) -> int:
    """
    Generate a reasonable knapsack capacity based on items.
    capacity ≈ capacity_factor * sum(weights)
    """
    total_weight = sum(item.weight for item in items)
    capacity = max(1, int(total_weight * capacity_factor))
    return capacity


# -----------------------------
# Benchmarking utilities
# -----------------------------
def time_algorithm(
    algo: Callable[[List[Item], int], int],
    items: List[Item],
    capacity: int,
    num_runs: int = 3
) -> float:
    """
    Time a knapsack algorithm over several runs and return
    the average execution time in milliseconds.
    """
    start = time.perf_counter()
    for _ in range(num_runs):
        _ = algo(items, capacity)
    end = time.perf_counter()
    avg_time_ms = (end - start) * 1000.0 / num_runs
    return avg_time_ms


def benchmark_knapsack(
    algo: Callable[[List[Item], int], int],
    sizes: List[int],
    variant_name: str,
    max_weight: int = 50,
    max_value: int = 100,
    capacity_factor: float = 0.5,
    num_runs: int = 3
) -> List[Tuple[int, int, float]]:
    """
    Benchmark a knapsack algorithm for various numbers of items.
    Returns a list of tuples: (num_items, capacity, avg_time_ms).
    """
    print(f"Benchmarking {variant_name} Knapsack...")
    results = []

    for n in sizes:
        items = generate_random_items(n, max_weight, max_value)
        capacity = generate_capacity_for_items(items, capacity_factor)

        avg_time_ms = time_algorithm(algo, items, capacity, num_runs)
        results.append((n, capacity, avg_time_ms))

        print(f"  n={n}, capacity={capacity} -> {avg_time_ms:.3f} ms")

    return results


# -----------------------------
# Plotting
# -----------------------------
def plot_results(
    results_01: List[Tuple[int, int, float]],
    results_unbounded: List[Tuple[int, int, float]],
    output_path: str = "results/knapsack_timings.png"
):
    """
    Plot execution time vs number of items for 0/1 and Unbounded knapsack.
    """
    import os
    os.makedirs("results", exist_ok=True)

    n_01 = [r[0] for r in results_01]
    t_01 = [r[2] for r in results_01]

    n_unb = [r[0] for r in results_unbounded]
    t_unb = [r[2] for r in results_unbounded]

    plt.figure()
    plt.plot(n_01, t_01, marker="o", label="0/1 Knapsack (DP)")
    plt.plot(n_unb, t_unb, marker="s", label="Unbounded Knapsack (DP)")
    plt.xlabel("Number of items (n)")
    plt.ylabel("Average execution time (ms)")
    plt.title("Execution Time vs Number of Items for Knapsack Variants")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")


def save_results_csv(
    results: List[Tuple[int, int, float]],
    filename: str
):
    """
    Save results as CSV: n, capacity, time_ms
    """
    import os
    os.makedirs("results", exist_ok=True)

    path = f"results/{filename}"
    with open(path, "w") as f:
        f.write("num_items,capacity,time_ms\n")
        for n, cap, t in results:
            f.write(f"{n},{cap},{t:.6f}\n")
    print(f"Results saved to {path}")


# -----------------------------
# Main experiment
# -----------------------------
def main():
    # Choose the input sizes you want to test
    # You can adjust these depending on how slow/fast it is.
    sizes = [10, 20, 30, 40, 50, 60, 80, 100]

    # Benchmark 0/1 knapsack
    results_01 = benchmark_knapsack(
        algo=knapsack_01,
        sizes=sizes,
        variant_name="0/1",
        num_runs=3
    )

    # Benchmark unbounded knapsack
    results_unbounded = benchmark_knapsack(
        algo=knapsack_unbounded,
        sizes=sizes,
        variant_name="Unbounded",
        num_runs=3
    )

    # Save results
    save_results_csv(results_01, "timings_01.csv")
    save_results_csv(results_unbounded, "timings_unbounded.csv")

    # Plot
    plot_results(results_01, results_unbounded)


if __name__ == "__main__":
    main()
