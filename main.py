"""Entry point:  python main.py [--dim 10] [--runs 30] [--pop 100] [--budget 50000] [--quick]"""
import argparse
import os
import pickle

from experiments import print_table, run_experiments, save_tables, summarise
from functions import BENCHMARKS
from visualisation import plot_comparison, plot_convergence, plot_generations, plot_landscapes


def main():
    ap = argparse.ArgumentParser(description="GA vs Memetic Algorithm on benchmark functions")
    ap.add_argument("--dim", type=int, default=10, help="number of variables")
    ap.add_argument("--runs", type=int, default=30, help="independent runs per algorithm/function")
    ap.add_argument("--pop", type=int, default=100, help="population size")
    ap.add_argument("--budget", type=int, default=50_000, help="function evaluations per run")
    ap.add_argument("--tol", type=float, default=1e-3, help="error threshold counted as success")
    ap.add_argument("--functions", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    ap.add_argument("--quick", action="store_true", help="fast smoke test (5 runs, small budget)")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    if args.quick:
        args.runs, args.budget = 5, 10_000

    tables, graphs = os.path.join(args.outdir, "tables"), os.path.join(args.outdir, "graphs")
    print(f"d={args.dim}, runs={args.runs}, pop={args.pop}, budget={args.budget} evaluations")
    results = run_experiments(args.functions, args.dim, args.runs, args.pop, args.budget)
    rows = summarise(results, args.dim, args.tol)

    print()
    print_table(rows)
    save_tables(rows, tables)
    with open(os.path.join(args.outdir, "raw_results.pkl"), "wb") as f:
        pickle.dump(results, f)

    plot_landscapes(graphs)
    plot_convergence(results, graphs, args.budget, args.dim)
    plot_comparison(results, rows, graphs, args.dim)
    plot_generations(results, graphs, args.dim)
    print(f"\nTables  -> {tables}\nGraphs  -> {graphs}")


if __name__ == "__main__":
    main()
