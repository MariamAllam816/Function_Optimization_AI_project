import json, os, sys, time
sys.path.insert(0, '.')
import numpy as np
from experiments import run_experiments
from functions import BENCHMARKS

FUNCS = ["Rastrigin", "Rosenbrock", "Ackley", "Griewank"]
RUNS, BUDGET, DIM = 30, 20000, 10
# name: (pop, ga_kwargs, ma_kwargs, algs)
CFG = {
 "baseline":  (100, {}, {}),
 "pop50":     (50, {}, {}),
 "pop200":    (200, {}, {}),
 "mut0.5/d":  (100, {"mutation_rate": 0.5/DIM}, {"mutation_rate": 0.5/DIM}),
 "mut2/d":    (100, {"mutation_rate": 2.0/DIM}, {"mutation_rate": 2.0/DIM}),
 "ls_frac0.02": (100, {}, {"ls_fraction": 0.02}),
 "ls_frac0.10": (100, {}, {"ls_fraction": 0.10}),
 "ls_iters10":  (100, {}, {"ls_iters": 10}),
 "ls_iters100": (100, {}, {"ls_iters": 100}),
}
out = "extra/sweep.json"
data = json.load(open(out)) if os.path.exists(out) else {}
t0 = time.time()
for name, (pop, gk, mk) in CFG.items():
    if name in data: continue
    if time.time() - t0 > 170: break
    res = run_experiments(FUNCS, DIM, RUNS, pop, BUDGET, gk, mk, verbose=False)
    d = {}
    for f in FUNCS:
        fs = BENCHMARKS[f].optimum_value
        d[f] = {a: {"mean": float(np.mean([r.best_f-fs for r in res[f][a]])),
                    "median": float(np.median([r.best_f-fs for r in res[f][a]])),
                    "time": float(np.mean([r.runtime for r in res[f][a]]))} for a in ("GA","MA")}
    data[name] = d
    json.dump(data, open(out, "w"), indent=1)
    print(name, "done", round(time.time()-t0), "s", flush=True)
