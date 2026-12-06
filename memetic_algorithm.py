"""Memetic Algorithm = Genetic Algorithm + local search (Lamarckian learning).

After every generation a subset of the population is refined by a local search
(a (1+1)-style coordinate-wise hill climber: each trial perturbs ONE randomly
chosen variable, and the step size grows on success and shrinks on failure).
The improved individuals are written back into the population.
Local-search evaluations are counted in the same budget as the GA's, so the
comparison between GA and MA is fair.
"""
from __future__ import annotations

import numpy as np

from genetic_algorithm import GeneticAlgorithm


class MemeticAlgorithm(GeneticAlgorithm):
    name = "MA"

    def __init__(self, *args, ls_fraction: float = 0.05, ls_iters: int = 40,
                 ls_step: float = 0.02, ls_selection: str = "best", **kwargs):
        """ls_fraction : share of the population refined each generation
        ls_iters    : local-search iterations (evaluations) per refined individual
        ls_step     : initial local-search step, as a fraction of the search range
        ls_selection: 'best' (refine the fittest) or 'random' (always includes the best)
        """
        super().__init__(*args, **kwargs)
        self.ls_fraction, self.ls_iters = ls_fraction, ls_iters
        self.ls_step, self.ls_selection = ls_step, ls_selection

    def _choose(self, fit: np.ndarray) -> np.ndarray:
        n = len(fit)
        m = max(1, int(round(self.ls_fraction * n)))
        if self.ls_selection == "best":
            return np.argsort(fit)[:m]
        idx = self.rng.choice(n, size=m, replace=False)
        best = int(np.argmin(fit))
        if best not in idx:
            idx[0] = best
        return idx

    def _local_search(self, X: np.ndarray, F: np.ndarray, iters: int):
        m, d = X.shape
        step = np.full(m, self.ls_step)
        rows = np.arange(m)
        for _ in range(iters):
            mask = np.zeros((m, d), dtype=bool)
            mask[rows, self.rng.integers(0, d, size=m)] = True     # one variable per trial
            noise = self.rng.normal(size=X.shape) * (step * self.span)[:, None] * mask
            cand = np.clip(X + noise, self.lower, self.upper)
            cf = self._evaluate(cand)
            better = cf < F
            X[better], F[better] = cand[better], cf[better]
            step = np.where(better, step * 1.5, step * 0.9)
        return X, F

    def _improve(self, pop, fit):
        idx = self._choose(fit)
        iters = min(self.ls_iters, (self.max_evals - self.n_evals) // len(idx))
        if iters <= 0:
            return pop, fit
        X, F = self._local_search(pop[idx].copy(), fit[idx].copy(), iters)
        pop[idx], fit[idx] = X, F
        return pop, fit
