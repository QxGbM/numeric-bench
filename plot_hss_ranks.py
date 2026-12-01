"""Plot an HSS rank CSV and estimate fixed-rank RSVD parameters."""

import argparse
import csv
import math
from pathlib import Path
import statistics


def read_ranks(path):
    ranks = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            # The root has no U or V basis.
            if int(row["cell_index"]) == 0:
                continue
            level = int(row["level_from_leaves"])
            rank_u, rank_v = int(row["rank_u"]), int(row["rank_v"])
            if level < 0 or min(rank_u, rank_v) < 0:
                raise ValueError("Levels and ranks must be nonnegative")
            ranks.setdefault(level, []).append((rank_u, rank_v))
    if not ranks:
        raise ValueError("The CSV contains no non-root cells to fit")
    if sorted(ranks) != list(range(len(ranks))):
        raise ValueError("Expected contiguous levels starting with the leaves at level 0")
    return [ranks[level] for level in range(len(ranks))]


def rank_rmse(targets, schedule):
    return math.sqrt(statistics.mean((rank - target) ** 2 for rank, target in zip(schedule, targets)))


def fit_maximum(targets):
    """Fit gamma + beta * alpha**level above every measured level maximum."""
    if len(targets) < 3 or min(targets) == max(targets):
        return max(1, max(targets)), 0.0, 1.0

    def fit_at_growth(log_alpha):
        # This basis has x[0] = 0 and x[1] = 1, even when alpha is close to 1.
        delta = math.expm1(log_alpha)
        x = [math.expm1(level * log_alpha) / delta for level in range(len(targets))]
        root_x = math.expm1(len(targets) * log_alpha) / delta
        constraints = [(xi, max(1, rank)) for xi, rank in zip(x, targets)] + [(root_x, 1)]

        # The minimum intercept for a slope is max(y - slope*x) over the constraints.
        # This gives a piecewise quadratic error in slope. Check each stationary
        # slope and each point where the active constraint can change.
        slopes = [
            sum((xi - xj) * (yi - yj) for xi, yi in zip(x, targets))
            / sum((xi - xj) ** 2 for xi in x)
            for xj, yj in constraints
        ]
        slopes.extend((yj - yi) / (xj - xi)
                      for j, (xj, yj) in enumerate(constraints)
                      for xi, yi in constraints[:j] if xj != xi)

        candidates = []
        for slope in slopes:
            leaf = max(yj - slope * xj for xj, yj in constraints)
            predictions = [leaf + slope * xi for xi in x]
            candidates.append((rank_rmse(targets, predictions), leaf, slope / delta))
        return min(candidates)

    # Search both growing and saturating curves, then refine around the best growth.
    # A small gap at alpha=1 avoids the unidentifiable constant parameterization.
    bound = min(4.0, 32.0 / (len(targets) - 1))
    step = bound / 64

    def score(log_alpha):
        return fit_at_growth(log_alpha), log_alpha

    best = min(score(i * step) for i in range(-64, 65) if i)
    best = min(best, score(-1e-4), score(1e-4))
    for _ in range(5):
        center = best[1]
        step /= 8
        best = min(best, *(score(center + i * step) for i in range(-8, 9)
                           if 1e-4 <= abs(center + i * step) <= bound))

    (_, leaf, beta), log_alpha = best
    return max(1, math.ceil(leaf)), beta, math.exp(log_alpha)


def rank_schedule(leaf_rank, beta, alpha, level_count):
    schedule = [leaf_rank]
    for level in range(1, level_count):
        rank = leaf_rank + beta * math.expm1(level * math.log(alpha))
        # Match the benchmark's treatment of roundoff at integer boundaries.
        schedule.append(math.ceil(rank - 8 * math.ulp(1.0) * max(1.0, abs(rank))))
    return schedule


def print_maximum_fit(targets):
    leaf_rank, beta, alpha = fit_maximum(targets)
    schedule = rank_schedule(leaf_rank, beta, alpha, len(targets))
    print("Maximum fit (shifted exponential)")
    print(f"  RSVD arguments:   K={leaf_rank} alpha={alpha!r} beta={beta!r}")
    print(f"  Gamma:            {leaf_rank - beta!r}")
    print("  targets by level:", ", ".join(map(str, targets)))
    print("  RSVD ranks:      ", ", ".join(map(str, schedule)))
    print(f"  rank RMSE:        {rank_rmse(targets, schedule):.2f}")
    return schedule


def plot_ranks(ranks, maximum_schedule, output):
    from matplotlib.figure import Figure

    # Spread cells within each series so tied ranks and overlapping U/V pairs stay visible.
    points = []
    for level, pairs in enumerate(ranks):
        for index, (u, v) in enumerate(pairs):
            offset = 0.0 if len(pairs) == 1 else 0.20 * (index / (len(pairs) - 1) - 0.5)
            points.append((level + offset, u, v))
    positions, rank_u, rank_v = zip(*points)
    levels = range(len(ranks))

    figure = Figure(figsize=(10.5, 6.4), constrained_layout=True)
    ax = figure.subplots()
    ax.set_axisbelow(True)
    ax.grid(color="#e2e8f0")
    ax.scatter([x - 0.20 for x in positions], rank_u, s=22, color="#16589e", label="U rank")
    ax.scatter([x + 0.20 for x in positions], rank_v, s=22, marker="s", color="#ca5627", label="V rank")
    ax.scatter(levels, maximum_schedule, s=65, marker="^", color="#13704a", label="Maximum fit")
    ax.set(title="HSS basis ranks by level", xlabel="Level from leaves (leaf = 0)", ylabel="Basis rank")
    ax.set_xticks(levels)
    ax.set_xlim(-0.5, len(ranks) - 0.5)
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
    ax.legend(loc="upper left", ncol=2)
    figure.savefig(output, dpi=140, format="png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV exported by an HSS benchmark")
    parser.add_argument("-o", "--output", type=Path, help="PNG path (default: <CSV stem>.png)")
    args = parser.parse_args()
    output = args.output if args.output is not None else args.csv.with_suffix(".png")
    if output.resolve() == args.csv.resolve():
        parser.error("The PNG output must differ from the input CSV")

    try:
        ranks = read_ranks(args.csv)
        maxima = [max(rank for pair in pairs for rank in pair) for pairs in ranks]
        maximum_schedule = print_maximum_fit(maxima)
        plot_ranks(ranks, maximum_schedule, output)
    except ImportError as error:
        parser.exit(1, f"Matplotlib is required to save the plot ({error})\n")
    except (ValueError, KeyError, OSError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Scatter plot: {output}")


if __name__ == "__main__":
    main()
