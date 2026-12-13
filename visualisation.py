"""Plots: function landscapes, convergence curves and GA-vs-MA comparisons."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import resample
from functions import BENCHMARKS

COLORS = {"GA": "tab:blue", "MA": "tab:red"}
EPS = 1e-16   # floor so that zero error can be drawn on a log axis


def plot_landscapes(outdir: str, resolution: int = 200) -> None:
    os.makedirs(outdir, exist_ok=True)
    for name, bf in BENCHMARKS.items():
        xs = np.linspace(bf.lower, bf.upper, resolution)
        X, Y = np.meshgrid(xs, xs)
        Z = bf.func(np.stack([X, Y], axis=-1))
        fig = plt.figure(figsize=(11, 4.5))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True)
        ax.set(title=f"{name} (d=2)", xlabel="x1", ylabel="x2", zlabel="f")
        ax2 = fig.add_subplot(1, 2, 2)
        cs = ax2.contourf(X, Y, Z, levels=40, cmap="viridis")
        fig.colorbar(cs, ax=ax2)
        opt = bf.optimum_x(2)
        ax2.plot(*opt, "r*", markersize=14, label="global minimum")
        ax2.set(title="Contour", xlabel="x1", ylabel="x2")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"landscape_{name.lower()}.png"), dpi=150)
        plt.close(fig)


def _curve(ax, runs, alg, f_star, max_evals):
    grid = np.linspace(0, max_evals, 300)
    curves = np.array([resample(r, grid) for r in runs]) - f_star
    curves = np.maximum(curves, EPS)
    med = np.median(curves, axis=0)
    ax.plot(grid, med, color=COLORS[alg], label=f"{alg} (median)")
    ax.fill_between(grid, np.percentile(curves, 25, axis=0), np.percentile(curves, 75, axis=0),
                    color=COLORS[alg], alpha=0.2)


def plot_convergence(results, outdir: str, max_evals: int, dim: int) -> None:
    os.makedirs(outdir, exist_ok=True)
    names = list(results)
    fig_all, axes_all = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8))
    axes_all = np.atleast_1d(axes_all)
    for ax_all, name in zip(axes_all, names):
        f_star = BENCHMARKS[name].optimum_value
        fig, ax = plt.subplots(figsize=(6, 4))
        for target in (ax, ax_all):
            for alg in ("GA", "MA"):
                _curve(target, results[name][alg], alg, f_star, max_evals)
            target.set_yscale("log")
            target.set(title=f"{name} (d={dim})", xlabel="function evaluations",
                       ylabel="error  f(x) - f*")
            target.grid(alpha=0.3)
            target.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"convergence_{name.lower()}.png"), dpi=150)
        plt.close(fig)
    fig_all.tight_layout()
    fig_all.savefig(os.path.join(outdir, "convergence_all.png"), dpi=150)
    plt.close(fig_all)


def plot_comparison(results, rows, outdir: str, dim: int) -> None:
    os.makedirs(outdir, exist_ok=True)
    names = list(results)

    # Box plots of the final error over all runs
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 4))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        f_star = BENCHMARKS[name].optimum_value
        data = [np.maximum([r.best_f - f_star for r in results[name][a]], EPS) for a in ("GA", "MA")]
        bp = ax.boxplot(data, patch_artist=True)
        for patch, alg in zip(bp["boxes"], ("GA", "MA")):
            patch.set_facecolor(COLORS[alg]); patch.set_alpha(0.5)
        ax.set_xticks([1, 2], ["GA", "MA"])
        ax.set_yscale("log")
        ax.set(title=name, ylabel="final error")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Final error over independent runs (d={dim})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "boxplots.png"), dpi=150)
    plt.close(fig)

    # Grouped bars: mean error and mean runtime
    x = np.arange(len(names)); w = 0.38
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for j, alg in enumerate(("GA", "MA")):
        sel = {r["function"]: r for r in rows if r["algorithm"] == alg}
        a1.bar(x + (j - 0.5) * w, [max(sel[n]["mean"], EPS) for n in names], w,
               label=alg, color=COLORS[alg])
        a2.bar(x + (j - 0.5) * w, [sel[n]["mean_time_s"] for n in names], w,
               label=alg, color=COLORS[alg])
    a1.set_yscale("log"); a1.set(title="Mean final error", ylabel="error (log)")
    a2.set(title="Mean execution time", ylabel="seconds")
    for a in (a1, a2):
        a.set_xticks(x, names); a.legend(); a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "ga_vs_ma_summary.png"), dpi=150)
    plt.close(fig)


def plot_generations(results, outdir: str, dim: int) -> None:
    """Best error per GENERATION, GA and MA in separate panels (median and 25-75% band)."""
    os.makedirs(outdir, exist_ok=True)
    names = list(results)
    fig_all, axes_all = plt.subplots(2, len(names), figsize=(4.2 * len(names), 6.6), squeeze=False)
    for j, name in enumerate(names):
        f_star = BENCHMARKS[name].optimum_value
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for i, alg in enumerate(("GA", "MA")):
            runs = results[name][alg]
            n = min(len(r.best_history) for r in runs)
            curves = np.maximum(np.array([r.best_history[:n] - f_star for r in runs]), EPS)
            gen = np.arange(n)
            q25, med, q75 = np.percentile(curves, [25, 50, 75], axis=0)
            for ax in (axes[i], axes_all[i][j]):
                ax.plot(gen, med, color=COLORS[alg], label=f"{alg} (median)")
                ax.fill_between(gen, q25, q75, color=COLORS[alg], alpha=0.2)
                ax.set_yscale("log")
                ax.set(title=f"{alg} on {name} (d={dim}): {n - 1} generations",
                       xlabel="generation", ylabel="error  f(x) - f*")
                ax.grid(alpha=0.3)
                ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"generations_{name.lower()}.png"), dpi=150)
        plt.close(fig)
    fig_all.tight_layout()
    fig_all.savefig(os.path.join(outdir, "generations_all.png"), dpi=150)
    plt.close(fig_all)
