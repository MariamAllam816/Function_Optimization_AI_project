"""Effect of parent selection, crossover, mutation and survivor selection / elitism.
Run from the project root:  python extra/approaches.py"""
import json, sys, time
sys.path.insert(0, '.')
import numpy as np
from experiments import run_experiments
from functions import BENCHMARKS

FUNCS = ["Rastrigin", "Rosenbrock", "Ackley", "Griewank"]
RUNS, BUDGET, DIM, POP = 30, 20000, 10, 100
CFG = {   # name: options passed to BOTH the GA and the MA (same operators for both)
 "baseline (tournament 3, BLX, Gaussian decaying, elite 2)": {},
 "selection: rank":               {"selection": "rank"},
 "selection: roulette":           {"selection": "roulette"},
 "selection: tournament size 2":  {"tournament_size": 2},
 "selection: tournament size 5":  {"tournament_size": 5},
 "crossover: arithmetic":         {"crossover": "arithmetic"},
 "crossover: uniform":            {"crossover": "uniform"},
 "mutation: uniform reset":       {"mutation": "uniform"},
 "mutation: Gaussian, fixed sigma": {"sigma_decay": False},
 "survivors: no elitism":         {"elite_size": 0},
 "survivors: elite 10":           {"elite_size": 10},
 "survivors: (mu+lambda)":        {"replacement": "mu_plus_lambda"},
}
out, t0 = {}, time.time()
for name, kw in CFG.items():
    res = run_experiments(FUNCS, DIM, RUNS, POP, BUDGET, kw, kw, verbose=False)
    out[name] = {f: {a: float(np.mean([r.best_f - BENCHMARKS[f].optimum_value for r in res[f][a]]))
                     for a in ("GA", "MA")} for f in FUNCS}
    print(f"{name:58s}", " | ".join(f"{f[:4]} {out[name][f]['GA']:.3g}/{out[name][f]['MA']:.3g}" for f in FUNCS),
          f"[{time.time()-t0:.0f}s]", flush=True)
json.dump(out, open("extra/approaches.json", "w"), indent=1)
