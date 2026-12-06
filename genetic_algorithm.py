"""Real-coded Genetic Algorithm, reusable for any objective function and bounds.

Components
----------
* Initialisation : uniform random population inside the bounds
* Selection      : tournament selection
* Crossover      : BLX-alpha (blend) crossover
* Mutation       : per-gene Gaussian mutation, step size decays during the run
* Replacement    : generational with elitism
* Stopping       : budget of objective-function evaluations (same for GA and MA)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class OptimisationResult:
    algorithm: str
    best_x: np.ndarray
    best_f: float
    n_evals: int
    runtime: float
    evals_history: np.ndarray   # cumulative evaluations at the end of each generation
    best_history: np.ndarray    # best-so-far fitness at the end of each generation


class GeneticAlgorithm:
    name = "GA"

    def __init__(self, objective: Callable, lower: float, upper: float, dim: int,
                 pop_size: int = 100, max_evals: int = 50_000,
                 crossover_rate: float = 0.9, mutation_rate: Optional[float] = None,
                 mutation_sigma: float = 0.1, tournament_size: int = 3,
                 elite_size: int = 2, blx_alpha: float = 0.3, seed: Optional[int] = None):
        self.objective = objective          # must accept an array of shape (n, dim)
        self.lower, self.upper, self.dim = float(lower), float(upper), int(dim)
        self.span = self.upper - self.lower
        self.pop_size = pop_size
        self.max_evals = max_evals
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate if mutation_rate is not None else 1.0 / dim
        self.mutation_sigma = mutation_sigma
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.blx_alpha = blx_alpha
        self.rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- helpers
    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        self.n_evals += len(X)
        return np.asarray(self.objective(X), dtype=float)

    def _update_best(self, pop: np.ndarray, fit: np.ndarray) -> None:
        i = int(np.argmin(fit))
        if fit[i] < self.best_f:
            self.best_f, self.best_x = float(fit[i]), pop[i].copy()

    def _log(self) -> None:
        self._evals_hist.append(self.n_evals)
        self._best_hist.append(self.best_f)

    # ------------------------------------------------------ evolutionary ops
    def _select(self, fit: np.ndarray) -> np.ndarray:
        n = len(fit)
        cand = self.rng.integers(0, n, size=(n, self.tournament_size))
        return cand[np.arange(n), np.argmin(fit[cand], axis=1)]

    def _reproduce(self, pop: np.ndarray, fit: np.ndarray, progress: float) -> np.ndarray:
        n, d = pop.shape
        parents = pop[self._select(fit)]
        mates = parents[self.rng.permutation(n)]

        # BLX-alpha crossover
        lo, hi = np.minimum(parents, mates), np.maximum(parents, mates)
        ext = self.blx_alpha * (hi - lo)
        children = self.rng.uniform(lo - ext, hi + ext)
        do_cross = self.rng.random(n) < self.crossover_rate
        children = np.where(do_cross[:, None], children, parents)

        # Gaussian mutation with decaying step size (10% of range -> ~0.1% of range)
        sigma = self.mutation_sigma * self.span * (1.0 - 0.99 * progress)
        mask = self.rng.random((n, d)) < self.mutation_rate
        children = children + mask * self.rng.normal(0.0, sigma, size=(n, d))
        return np.clip(children, self.lower, self.upper)

    def _apply_elitism(self, pop, fit, off, off_fit):
        e = self.elite_size
        if e > 0:
            elite = np.argsort(fit)[:e]
            worst = np.argsort(off_fit)[-e:]
            off[worst], off_fit[worst] = pop[elite], fit[elite]
        return off, off_fit

    def _improve(self, pop: np.ndarray, fit: np.ndarray):
        """Hook for local search. The plain GA does nothing here."""
        return pop, fit

    # -------------------------------------------------------------------- run
    def run(self) -> OptimisationResult:
        t0 = time.perf_counter()
        self.n_evals, self.best_f, self.best_x = 0, np.inf, None
        self._evals_hist, self._best_hist = [], []

        pop = self.rng.uniform(self.lower, self.upper, size=(self.pop_size, self.dim))
        fit = self._evaluate(pop)
        self._update_best(pop, fit)
        self._log()

        while self.n_evals < self.max_evals:
            progress = min(self.n_evals / self.max_evals, 1.0)
            off = self._reproduce(pop, fit, progress)
            off_fit = self._evaluate(off)
            pop, fit = self._apply_elitism(pop, fit, off, off_fit)
            self._update_best(pop, fit)
            pop, fit = self._improve(pop, fit)
            self._update_best(pop, fit)
            self._log()

        return OptimisationResult(self.name, self.best_x, self.best_f, self.n_evals,
                                  time.perf_counter() - t0,
                                  np.array(self._evals_hist), np.array(self._best_hist))
