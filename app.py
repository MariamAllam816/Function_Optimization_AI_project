"""Streamlit UI for the GA vs Memetic Algorithm function-optimisation project.

Run from the project folder (the one that contains main.py):
    pip install streamlit pandas
    streamlit run app.py
"""
from __future__ import annotations

import inspect

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from experiments import resample, run_experiments, summarise
from functions import BENCHMARKS
from memetic_algorithm import MemeticAlgorithm

matplotlib.rcParams.update({"figure.dpi": 110})
GA_COLOUR, MA_COLOUR = "#1f77b4", "#d95f02"
FLOOR = 1e-16          # errors below this are drawn at this height on log axes

# The delayed-local-search option only exists if memetic_algorithm.py was patched.
HAS_LS_START = "ls_start" in inspect.signature(MemeticAlgorithm.__init__).parameters


# --------------------------------------------------------------------------- helpers
def run_function(name, dim, runs, pop, budget, ga_kw, ma_kw, seed0):
    """Run GA and MA `runs` times on one function; returns {"GA": [...], "MA": [...]}."""
    return run_experiments([name], dim, runs, pop, budget, ga_kwargs=ga_kw,
                           ma_kwargs=ma_kw, seed0=seed0, verbose=False)[name]


def rows_to_table(rows) -> pd.DataFrame:
    """Turn summarise() rows into a readable, pre-formatted table."""
    def sci(v):
        return f"{v:.3e}"

    out = []
    for r in rows:
        evals = r["mean_evals_to_tol"]
        out.append({
            "Function": r["function"], "Algorithm": r["algorithm"],
            "Best": sci(r["best"]), "Median": sci(r["median"]), "Mean": sci(r["mean"]),
            "Std": sci(r["std"]), "Worst": sci(r["worst"]),
            "Success": f"{r['success_rate']:.0%}",
            "Evals to tol": "-" if np.isnan(evals) else f"{evals:,.0f}",
            "Time/run (s)": f"{r['mean_time_s']:.2f}",
            "p-value (GA vs MA)": "n/a" if np.isnan(r["p_value_GA_vs_MA"])
                                  else f"{r['p_value_GA_vs_MA']:.2e}",
        })
    return pd.DataFrame(out)


def convergence_fig(name, results, budget):
    f_star = BENCHMARKS[name].optimum_value
    grid = np.linspace(0, budget, 300)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for alg, colour in (("GA", GA_COLOUR), ("MA", MA_COLOUR)):
        curves = np.array([resample(r, grid) - f_star for r in results[alg]])
        curves = np.maximum(curves, FLOOR)
        med = np.median(curves, axis=0)
        lo, hi = np.percentile(curves, 25, axis=0), np.percentile(curves, 75, axis=0)
        ax.plot(grid, med, color=colour, label=f"{alg} (median)")
        ax.fill_between(grid, lo, hi, color=colour, alpha=0.2)
    ax.set_yscale("log")
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Error  f(x) - f*")
    ax.set_title(f"Convergence on {name} (band = 25th-75th percentile)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    return fig


def generation_fig(name, results):
    """Best error per generation; GA and MA in separate panels."""
    f_star = BENCHMARKS[name].optimum_value
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (alg, colour) in zip(axes, (("GA", GA_COLOUR), ("MA", MA_COLOUR))):
        n = min(len(r.best_history) for r in results[alg])
        curves = np.maximum(np.array([r.best_history[:n] - f_star for r in results[alg]]), FLOOR)
        lo, med, hi = np.percentile(curves, [25, 50, 75], axis=0)
        ax.plot(np.arange(n), med, color=colour, label=f"{alg} (median)")
        ax.fill_between(np.arange(n), lo, hi, color=colour, alpha=0.2)
        ax.set_yscale("log")
        ax.set_xlabel("Generation")
        ax.set_title(f"{alg}: {n - 1} generations")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    axes[0].set_ylabel("Error  f(x) - f*")
    fig.tight_layout()
    return fig


def boxplot_fig(name, results):
    f_star = BENCHMARKS[name].optimum_value
    data = [np.maximum([r.best_f - f_star for r in results[a]], FLOOR) for a in ("GA", "MA")]
    fig, ax = plt.subplots(figsize=(4.4, 4))
    bp = ax.boxplot(data, patch_artist=True)
    for patch, colour in zip(bp["boxes"], (GA_COLOUR, MA_COLOUR)):
        patch.set_facecolor(colour)
        patch.set_alpha(0.5)
    ax.set_xticklabels(["GA", "MA"])
    ax.set_yscale("log")
    ax.set_ylabel("Final error")
    ax.set_title("Final error over all runs")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def landscape_fig(name, results):
    """2-D only: contour of the function with the final best point of every run."""
    bf = BENCHMARKS[name]
    xs = np.linspace(bf.lower, bf.upper, 250)
    X, Y = np.meshgrid(xs, xs)
    Z = bf.func(np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(X.shape)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cs = ax.contourf(X, Y, np.log10(Z - bf.optimum_value + 1e-3), levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="log10(error)")
    for alg, colour, marker in (("GA", GA_COLOUR, "o"), ("MA", MA_COLOUR, "^")):
        pts = np.array([r.best_x for r in results[alg]])
        ax.scatter(pts[:, 0], pts[:, 1], c=colour, marker=marker, edgecolor="white", label=alg)
    opt = bf.optimum_coord
    ax.scatter([opt], [opt], marker="*", s=220, c="red", edgecolor="white", label="optimum")
    ax.set_title("Final best point of each run")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def show_single(saved):
    name, results, dim, budget, tol = saved["name"], saved["results"], saved["dim"], \
        saved["budget"], saved["tol"]
    rows = summarise({name: results}, dim, tol)
    st.subheader(f"Results on {name} (d={dim}, {len(results['GA'])} runs, "
                 f"budget {budget:,}, success tolerance {tol:g})")
    st.dataframe(rows_to_table(rows), hide_index=True, use_container_width=True)

    left, right = st.columns([3, 2])
    with left:
        st.pyplot(convergence_fig(name, results, budget))
    with right:
        st.pyplot(boxplot_fig(name, results))
    st.pyplot(generation_fig(name, results))
    if dim == 2:
        st.pyplot(landscape_fig(name, results))

    with st.expander("Best solution found by each algorithm"):
        for row in rows:
            st.write(f"**{row['algorithm']}**  error = {row['best']:.3e}")
            st.code(np.array2string(row["best_x"], precision=5, max_line_width=100))


# --------------------------------------------------------------------------- page
st.set_page_config(page_title="GA vs MA - Function Optimisation", layout="wide")
st.title("Genetic Algorithm vs Memetic Algorithm")
st.caption("Find the global minimum of benchmark functions. GA and MA get the same "
           "population size, starting population and evaluation budget.")

with st.sidebar:
    st.header("Problem")
    fname = st.selectbox("Benchmark function", list(BENCHMARKS), index=0)
    dim = st.number_input("Dimensions (d)", min_value=2, max_value=100, value=10, step=1)
    st.header("Experiment")
    pop = st.number_input("Population size", min_value=10, max_value=1000, value=100, step=10)
    budget = st.number_input("Evaluation budget", min_value=1000, max_value=1_000_000,
                             value=50_000, step=5000)
    runs = st.slider("Independent runs", min_value=1, max_value=30, value=10)
    seed0 = st.number_input("Base random seed", min_value=0, max_value=100_000, value=0, step=1)
    tol = st.selectbox("Success tolerance", [1e-1, 1e-2, 1e-3, 1e-4, 1e-6], index=2,
                       format_func=lambda v: f"{v:g}")

    st.header("GA settings (used by GA and MA)")
    mut_sigma = st.slider("Mutation step (fraction of range)", 0.01, 0.5, 0.10, 0.01)
    cx_rate = st.slider("Crossover rate", 0.0, 1.0, 0.9, 0.05)
    tour = st.slider("Tournament size", 2, 10, 3)
    blx = st.slider("BLX-alpha", 0.0, 1.0, 0.3, 0.05)
    sel = st.selectbox("Parent selection", ["tournament", "rank", "roulette"], index=0)
    cx = st.selectbox("Crossover", ["blx", "arithmetic", "uniform"], index=0)
    mut = st.selectbox("Mutation", ["gaussian", "uniform"], index=0)
    sdec = st.checkbox("Decay the Gaussian mutation step", value=True)
    repl = st.selectbox("Survivor selection", ["generational", "mu_plus_lambda"], index=0)
    elite = st.slider("Elite size (generational only)", 0, 20, 2)

    st.header("Memetic local search (MA only)")
    ls_frac = st.slider("Share of population refined", 0.01, 0.5, 0.05, 0.01)
    ls_iters = st.slider("Local-search iterations per individual", 5, 300, 40, 5)
    ls_sel = st.selectbox("Individuals chosen", ["best", "random"], index=0)
    if HAS_LS_START:
        ls_start = st.slider("Start local search after (share of budget)", 0.0, 0.95, 0.0, 0.05)
    else:
        ls_start = 0.0
        st.caption("Delayed local search is not available: add `ls_start` to "
                   "memetic_algorithm.py to enable this slider.")

bf = BENCHMARKS[fname]
st.markdown(f"**{fname}**:  `{bf.formula}`  \n{bf.description}  \n"
            f"Search domain [{bf.lower}, {bf.upper}]^d, global minimum f* = {bf.optimum_value}.")

ga_kw = dict(mutation_sigma=mut_sigma, crossover_rate=cx_rate,
             tournament_size=int(tour), blx_alpha=blx, selection=sel, crossover=cx,
             mutation=mut, sigma_decay=sdec, replacement=repl, elite_size=int(elite))
ma_kw = dict(ga_kw, ls_fraction=ls_frac, ls_iters=int(ls_iters), ls_selection=ls_sel)
if HAS_LS_START:
    ma_kw["ls_start"] = ls_start

tab_single, tab_all = st.tabs(["Single function", "All functions"])

with tab_single:
    if st.button("Run GA vs MA", type="primary"):
        with st.spinner(f"Running {runs} runs of GA and MA on {fname}..."):
            res = run_function(fname, int(dim), int(runs), int(pop), int(budget),
                               ga_kw, ma_kw, int(seed0))
        st.session_state["single"] = dict(name=fname, results=res, dim=int(dim),
                                          budget=int(budget), tol=tol)
    if "single" in st.session_state:
        show_single(st.session_state["single"])
    else:
        st.info("Choose settings in the sidebar and press **Run GA vs MA**.")

with tab_all:
    st.write("Runs every benchmark function with the sidebar settings. "
             "With 30 runs and d=10 this can take several minutes.")
    if st.button("Run all functions"):
        names = list(BENCHMARKS)
        bar = st.progress(0.0)
        all_res = {}
        for i, n in enumerate(names):
            bar.progress(i / len(names), text=f"Running {n}...")
            all_res[n] = run_function(n, int(dim), int(runs), int(pop), int(budget),
                                      ga_kw, ma_kw, int(seed0))
        bar.progress(1.0, text="Done")
        st.session_state["all"] = dict(results=all_res, dim=int(dim), tol=tol,
                                       runs=int(runs), budget=int(budget))
    if "all" in st.session_state:
        saved = st.session_state["all"]
        st.subheader(f"All functions (d={saved['dim']}, {saved['runs']} runs, "
                     f"budget {saved['budget']:,}, tolerance {saved['tol']:g})")
        rows = summarise(saved["results"], saved["dim"], saved["tol"])
        st.dataframe(rows_to_table(rows), hide_index=True, use_container_width=True)
        csv = rows_to_table(rows).to_csv(index=False).encode("utf-8")
        st.download_button("Download table as CSV", csv, "ui_results.csv", "text/csv")