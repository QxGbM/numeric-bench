"""Fit fixed-rank RSVD parameters from an HSS rank CSV and optionally plot them."""

import argparse
import csv
from itertools import combinations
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


def round_rank_up(rank):
  # Match the benchmark's treatment of roundoff at integer boundaries.
  return math.ceil(rank - 8 * math.ulp(1.0) * max(1.0, abs(rank)))


def first_round_fit(targets, *, guarded=False):
  """Fit alpha + beta*level + gamma*2**level above all level maxima."""
  depth = len(targets)
  if depth == 2 and not guarded:
    leaf_rank, parent_rank = (max(1, rank) for rank in targets)
    return leaf_rank, float(parent_rank - leaf_rank), 0.0

  constant = max(1, max(targets))
  if depth == 1 or min(targets) == max(targets):
    return constant, 0.0, 0.0

  import numpy as np

  levels = np.arange(depth + 1, dtype=float)
  dyadic = np.exp2(levels) - 1
  design = np.column_stack((np.ones_like(levels), levels / depth, dyadic / dyadic[-1]))
  observed = design[:-1]
  fit_targets = targets
  if guarded:
    # Add a zero-rank observation one level before the leaf.
    anchor_row = [1.0, -1.0 / depth, -0.5 / dyadic[-1]]
    observed = np.vstack((observed, anchor_row))
    fit_targets = [*targets, 0]
  lower = np.array([max(1, rank) for rank in targets] + [1])
  bounds = design
  if guarded:
    # A one-rank margin allows for rounding each level up independently.
    bounds = np.vstack((design, 2 * design[:-2] - design[1:-1]))
    lower = np.concatenate((lower, np.ones(depth - 1)))
  best = np.array([constant, 0.0, 0.0])
  best_error = rank_rmse(fit_targets, observed @ best)

  for count in range(4):
    for indices in combinations(range(len(bounds)), count):
      active = bounds[list(indices)]
      q, r = np.linalg.qr(active.T, mode="complete")
      if guarded and count and np.linalg.matrix_rank(r[:count]) < count:
        continue
      coeff = q[:, :count] @ np.linalg.solve(r[:count].T, lower[list(indices)])
      free = q[:, count:]
      coeff += free @ np.linalg.lstsq(observed @ free, fit_targets - observed @ coeff, rcond=None)[0]
      if np.any(bounds @ coeff < lower - 1e-8):
        continue
      error = rank_rmse(fit_targets, observed @ coeff)
      if error < best_error:
        if guarded:
          params = (max(1, round_rank_up(coeff[0])), float(coeff[1] / depth),
                    float(coeff[2] / dyadic[-1]))
          ranks = linear_dyadic_schedule(*params, depth)
          if (any(rank < max(1, target) for rank, target in zip(ranks, targets))
              or any(parent > 2 * child - 1 for child, parent in zip(ranks, ranks[1:]))):
            continue
        best, best_error = coeff, error

  return max(1, round_rank_up(best[0])), float(best[1] / depth), float(best[2] / dyadic[-1])


def linear_dyadic_schedule(leaf_rank, beta, gamma, level_count):
  return [round_rank_up(leaf_rank + beta * level + gamma * (2**level - 1))
          for level in range(level_count)]


def fit_linear_dyadic(targets):
  leaf_rank, beta, gamma = first_round_fit(targets)
  ranks = linear_dyadic_schedule(leaf_rank, beta, gamma, len(targets))
  if (any(rank < max(1, target) for rank, target in zip(ranks, targets))
      or any(parent > 2 * child - 1 for child, parent in zip(ranks, ranks[1:]))):
    return first_round_fit(targets, guarded=True)
  return leaf_rank, beta, gamma


def print_rank_fit(targets, schedule):
  print("  ranks by level:  ", ", ".join(map(str, schedule)))
  print(f"  rank RMSE:        {rank_rmse(targets, schedule):.2f}")
  print(f"  sum excess ranks: {sum(rank - target for rank, target in zip(schedule, targets))}")


def print_linear_dyadic_fit(targets, schedule, leaf_rank, beta, gamma):
  print("Maximum fit (linear plus dyadic)")
  print(f"  RSVD arguments:   K={leaf_rank} beta={beta!r} gamma={gamma!r}")
  print(f"  Alpha:            {leaf_rank - gamma!r}")
  print_rank_fit(targets, schedule)


def plot_ranks(ranks, schedule, output):
  from matplotlib.figure import Figure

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
  ax.scatter(levels, schedule, s=65, marker="^", color="#13704a", label="Maximum fit")
  ax.set(title="HSS basis ranks by level", xlabel="Level from leaves (leaf = 0)", ylabel="Basis rank")
  ax.set_xticks(levels)
  ax.set_xlim(-0.5, len(ranks) - 0.5)
  ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
  ax.legend(loc="upper left", ncol=2)
  figure.savefig(output, dpi=140, format="png")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("csv", type=Path, help="CSV exported by an HSS benchmark")
  parser.add_argument("config", nargs="?", type=Path, help="Write the fitted model for hss_rsvd.app")
  parser.add_argument("-o", "--output", type=Path, help="Write a rank scatter plot to this PNG path")
  args = parser.parse_args()
  paths = [path.resolve() for path in (args.csv, args.config, args.output) if path is not None]
  if len(set(paths)) != len(paths):
    parser.error("The input CSV and requested outputs must use distinct paths")

  try:
    ranks = read_ranks(args.csv)
    maxima = [max(rank for pair in pairs for rank in pair) for pairs in ranks]
    print("Measured maxima:   ", ", ".join(map(str, maxima)))
    leaf_rank, beta, gamma = fit_linear_dyadic(maxima)
    schedule = linear_dyadic_schedule(leaf_rank, beta, gamma, len(maxima))
    print_linear_dyadic_fit(maxima, schedule, leaf_rank, beta, gamma)
    if args.config is not None:
      args.config.write_text(f"K={leaf_rank}\nbeta={beta!r}\ngamma={gamma!r}\n", encoding="utf-8")
      print(f"RSVD config: {args.config}")
    if args.output is not None:
      plot_ranks(ranks, schedule, args.output)
      print(f"Scatter plot: {args.output}")
  except ImportError as error:
    parser.exit(1, f"Missing Python dependency: {error}\n")
  except (ValueError, KeyError, OSError, csv.Error) as error:
    parser.exit(1, f"{error}\n")


if __name__ == "__main__":
  main()
