# GA vs Memetic Algorithm for Function Optimisation

Benchmarks (SFU): Sphere, Rastrigin, Rosenbrock, Ackley, Griewank.
Requirements: Python 3.9+, numpy, matplotlib (scipy optional, used for the p-values).

    python main.py                 # full experiment: d=10, 30 runs, 50,000 evaluations per run
    python main.py --quick         # fast smoke test
    python main.py --dim 30 --runs 30 --budget 150000

Outputs: results/tables (summary.csv, summary.md, best_solutions.csv), results/graphs (landscapes,
convergence curves, box plots, GA-vs-MA summary), results/raw_results.pkl.

| File | Purpose |
|---|---|
| functions.py | the 5 benchmark functions with bounds, formulas and known minima |
| genetic_algorithm.py | real-coded GA: tournament selection, BLX-alpha crossover, Gaussian mutation, elitism |
| memetic_algorithm.py | GA + Lamarckian local search (coordinate-wise hill climber) on the fittest individuals |
| experiments.py | repeated runs, statistics, tables |
| visualisation.py | all plots |
| main.py | command-line entry point |

Fairness: GA and MA share the population size, operators, random seeds (same initial population per run)
and the same budget of function evaluations. Local-search evaluations count against the MA's budget.
To add a function, add a BenchmarkFunction entry to BENCHMARKS in functions.py.
