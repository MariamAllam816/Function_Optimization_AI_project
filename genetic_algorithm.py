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
                 elite_size: int = 2, blx_alpha: float = 0.3, seed: Optional[int] = None,
                 selection: str = "tournament", crossover: str = "blx",
                 mutation: str = "gaussian", sigma_decay: bool = True,
                 replacement: str = "generational"):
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
        # Alternative operators. The defaults reproduce the original GA exactly.
        #   selection   : 'tournament' | 'rank' | 'roulette'      (parent selection)
        #   crossover   : 'blx' | 'arithmetic' | 'uniform'
        #   mutation    : 'gaussian' | 'uniform'; sigma_decay=False keeps the Gaussian step fixed
        #   replacement : 'generational' (with elite_size elites) | 'mu_plus_lambda' (survivors = best of parents + children)
        for name, value, allowed in (
                ("selection", selection, ("tournament", "rank", "roulette")),
                ("crossover", crossover, ("blx", "arithmetic", "uniform")),
                ("mutation", mutation, ("gaussian", "uniform")),
                ("replacement", replacement, ("generational", "mu_plus_lambda"))):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        self.selection, self.crossover, self.mutation = selection, crossover, mutation
        self.sigma_decay, self.replacement = sigma_decay, replacement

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
    def _select_rank(self, fit: np.ndarray) -> np.ndarray:
        """Linear ranking: the best gets weight n, the worst weight 1 (minimisation)."""
        n = len(fit)
        order = np.argsort(fit)
        p = np.arange(n, 0, -1, dtype=float)
        p /= p.sum()
        return order[self.rng.choice(n, size=n, p=p)]

    def _select_roulette(self, fit: np.ndarray) -> np.ndarray:
        """Fitness-proportionate selection; weights = (worst - fit) so lower f gets more weight."""
        n = len(fit)
        w = fit.max() - fit
        total = w.sum()
        p = w / total if total > 0 else np.full(n, 1.0 / n)
        return self.rng.choice(n, size=n, p=p)

    def _select(self, fit: np.ndarray) -> np.ndarray:
        if self.selection == "rank":
            return self._select_rank(fit)
        if self.selection == "roulette":
            return self._select_roulette(fit)
        n = len(fit)
        cand = self.rng.integers(0, n, size=(n, self.tournament_size))
        return cand[np.arange(n), np.argmin(fit[cand], axis=1)]

    def _cross(self, parents: np.ndarray, mates: np.ndarray) -> np.ndarray:
        if self.crossover == "arithmetic":
            w = self.rng.random((len(parents), 1))
            return w * parents + (1.0 - w) * mates
        if self.crossover == "uniform":
            take = self.rng.random(parents.shape) < 0.5
            return np.where(take, parents, mates)
        lo, hi = np.minimum(parents, mates), np.maximum(parents, mates)   # BLX-alpha (default)
        ext = self.blx_alpha * (hi - lo)
        return self.rng.uniform(lo - ext, hi + ext)

    def _reproduce(self, pop: np.ndarray, fit: np.ndarray, progress: float) -> np.ndarray:
        n, d = pop.shape
        parents = pop[self._select(fit)]
        mates = parents[self.rng.permutation(n)]

        # BLX-alpha crossover
        children = self._cross(parents, mates)
        do_cross = self.rng.random(n) < self.crossover_rate
        children = np.where(do_cross[:, None], children, parents)

        # Gaussian mutation with decaying step size (10% of range -> ~0.1% of range)
        decay = (1.0 - 0.99 * progress) if self.sigma_decay else 1.0
        sigma = self.mutation_sigma * self.span * decay
        mask = self.rng.random((n, d)) < self.mutation_rate
        if self.mutation == "uniform":
            children = np.where(mask, self.rng.uniform(self.lower, self.upper, size=(n, d)), children)
        else:
            children = children + mask * self.rng.normal(0.0, sigma, size=(n, d))
        return np.clip(children, self.lower, self.upper)

    def _apply_elitism(self, pop, fit, off, off_fit):
        e = self.elite_size
        if e > 0:
            elite = np.argsort(fit)[:e]
            worst = np.argsort(off_fit)[-e:]
            off[worst], off_fit[worst] = pop[elite], fit[elite]
        return off, off_fit

    def _survivors(self, pop, fit, off, off_fit):
        if self.replacement == "mu_plus_lambda":
            all_x, all_f = np.vstack([pop, off]), np.concatenate([fit, off_fit])
            keep = np.argsort(all_f)[:len(pop)]
            return all_x[keep].copy(), all_f[keep].copy()
        return self._apply_elitism(pop, fit, off, off_fit)   # generational + elitism (default)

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
            pop, fit = self._survivors(pop, fit, off, off_fit)
            self._update_best(pop, fit)
            pop, fit = self._improve(pop, fit)
            self._update_best(pop, fit)
            self._log()

        return OptimisationResult(self.name, self.best_x, self.best_f, self.n_evals,
                                  time.perf_counter() - t0,
                                  np.array(self._evals_hist), np.array(self._best_hist))
