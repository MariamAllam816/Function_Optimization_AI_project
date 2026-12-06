"""Run GA and MA on all benchmark functions and summarise the results."""
from __future__ import annotations

import csv
import os
from typing import Dict, List

import numpy as np

from functions import BENCHMARKS
from genetic_algorithm import GeneticAlgorithm, OptimisationResult
from memetic_algorithm import MemeticAlgorithm

try:
    from scipy.stats import mannwhitneyu
except Exception:  # scipy is optional
    mannwhitneyu = None


def run_experiments(function_names, dim=10, runs=30, pop_size=100, max_evals=50_000,
                    ga_kwargs=None, ma_kwargs=None, seed0=0, verbose=True):
    """Return {function: {"GA": [results], "MA": [results]}}.

    GA and MA use the same seed for run k, hence the same initial population,
    the same population size and the same evaluation budget.
    """
    ga_kwargs, ma_kwargs = ga_kwargs or {}, ma_kwargs or {}
    results: Dict[str, Dict[str, List[OptimisationResult]]] = {}
    for name in function_names:
        bf = BENCHMARKS[name]
        results[name] = {"GA": [], "MA": []}
        for k in range(runs):
            common = dict(objective=bf.func, lower=bf.lower, upper=bf.upper, dim=dim,
                          pop_size=pop_size, max_evals=max_evals, seed=seed0 + k)
            results[name]["GA"].append(GeneticAlgorithm(**common, **ga_kwargs).run())
            results[name]["MA"].append(MemeticAlgorithm(**common, **ma_kwargs).run())
        if verbose:
            g = np.mean([r.best_f for r in results[name]["GA"]])
            m = np.mean([r.best_f for r in results[name]["MA"]])
            print(f"  {name:11s} mean best  GA = {g:.3e}   MA = {m:.3e}")
    return results


def resample(result: OptimisationResult, grid: np.ndarray) -> np.ndarray:
    """Best-so-far value of a run at each evaluation count in `grid`."""
    idx = np.searchsorted(result.evals_history, grid, side="right") - 1
    return result.best_history[np.clip(idx, 0, None)]


def summarise(results, dim: int, tol: float = 1e-3) -> List[dict]:
    rows = []
    for name, per_alg in results.items():
        f_star = BENCHMARKS[name].optimum_value
        stats = {}
        for alg, runs in per_alg.items():
            err = np.array([r.best_f - f_star for r in runs])
            to_tol = []
            for r in runs:
                hit = np.where(r.best_history - f_star <= tol)[0]
                if len(hit):
                    to_tol.append(r.evals_history[hit[0]])
            best_run = runs[int(np.argmin(err))]
            stats[alg] = err
            rows.append({
                "function": name, "algorithm": alg, "dim": dim,
                "best": err.min(), "mean": err.mean(), "median": np.median(err),
                "std": err.std(), "worst": err.max(),
                "success_rate": float(np.mean(err <= tol)),
                "mean_evals_to_tol": float(np.mean(to_tol)) if to_tol else float("nan"),
                "mean_time_s": float(np.mean([r.runtime for r in runs])),
                "best_x": best_run.best_x,
            })
        p = float("nan")
        if mannwhitneyu is not None:
            try:
                p = float(mannwhitneyu(stats["GA"], stats["MA"], alternative="two-sided").pvalue)
            except ValueError:
                pass
        for row in rows[-2:]:
            row["p_value_GA_vs_MA"] = p
    return rows


def save_tables(rows, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    cols = ["function", "algorithm", "dim", "best", "mean", "median", "std", "worst",
            "success_rate", "mean_evals_to_tol", "mean_time_s", "p_value_GA_vs_MA"]
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.6e}" if isinstance(r[c], float) else r[c] for c in cols])

    with open(os.path.join(outdir, "summary.md"), "w") as f:       # paste into the report
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{r[c]:.3e}" if isinstance(r[c], float) else str(r[c])
                                      for c in cols) + " |\n")

    with open(os.path.join(outdir, "best_solutions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["function", "algorithm", "best_error", "best_x"])
        for r in rows:
            w.writerow([r["function"], r["algorithm"], f"{r['best']:.6e}",
                        " ".join(f"{v:.6f}" for v in r["best_x"])])


def print_table(rows) -> None:
    head = f"{'function':11s} {'alg':3s} {'best':>10s} {'mean':>10s} {'std':>10s} {'success':>8s} {'evals@tol':>10s} {'time(s)':>8s} {'p-value':>9s}"
    print(head + "\n" + "-" * len(head))
    for r in rows:
        print(f"{r['function']:11s} {r['algorithm']:3s} {r['best']:10.2e} {r['mean']:10.2e} "
              f"{r['std']:10.2e} {r['success_rate']:8.0%} {r['mean_evals_to_tol']:10.0f} "
              f"{r['mean_time_s']:8.3f} {r['p_value_GA_vs_MA']:9.2e}")
