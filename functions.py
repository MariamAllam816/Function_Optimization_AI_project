"""Benchmark optimisation functions (SFU: https://www.sfu.ca/~ssurjano/optimization.html).

Every function is vectorised: it accepts an array of shape (..., d) and returns
an array of shape (...). A single point of shape (d,) returns a scalar.
All five functions have a global minimum value of 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np


def sphere(x):
    x = np.asarray(x, dtype=float)
    return np.sum(x ** 2, axis=-1)


def rastrigin(x):
    x = np.asarray(x, dtype=float)
    d = x.shape[-1]
    return 10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1)


def rosenbrock(x):
    x = np.asarray(x, dtype=float)
    return np.sum(100.0 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (x[..., :-1] - 1.0) ** 2, axis=-1)


def ackley(x, a=20.0, b=0.2, c=2.0 * np.pi):
    x = np.asarray(x, dtype=float)
    term1 = -a * np.exp(-b * np.sqrt(np.mean(x ** 2, axis=-1)))
    term2 = -np.exp(np.mean(np.cos(c * x), axis=-1))
    return term1 + term2 + a + np.e


def griewank(x):
    x = np.asarray(x, dtype=float)
    i = np.arange(1, x.shape[-1] + 1)
    return np.sum(x ** 2, axis=-1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=-1) + 1.0


@dataclass(frozen=True)
class BenchmarkFunction:
    name: str
    func: Callable
    lower: float
    upper: float
    optimum_value: float
    optimum_coord: float          # every coordinate of the global minimiser
    formula: str
    description: str

    def optimum_x(self, dim: int) -> np.ndarray:
        return np.full(dim, self.optimum_coord)

    def __call__(self, x):
        return self.func(x)


BENCHMARKS: Dict[str, BenchmarkFunction] = {
    "Sphere": BenchmarkFunction(
        "Sphere", sphere, -5.12, 5.12, 0.0, 0.0,
        "f(x) = sum_i x_i^2",
        "Smooth, convex, unimodal. Sanity check for the algorithms."),
    "Rastrigin": BenchmarkFunction(
        "Rastrigin", rastrigin, -5.12, 5.12, 0.0, 0.0,
        "f(x) = 10d + sum_i [x_i^2 - 10 cos(2 pi x_i)]",
        "Highly multimodal with a regular grid of local minima."),
    "Rosenbrock": BenchmarkFunction(
        "Rosenbrock", rosenbrock, -5.0, 10.0, 0.0, 1.0,
        "f(x) = sum_i [100 (x_{i+1} - x_i^2)^2 + (x_i - 1)^2]",
        "Narrow curved valley: easy to find, hard to follow to the minimum."),
    "Ackley": BenchmarkFunction(
        "Ackley", ackley, -32.768, 32.768, 0.0, 0.0,
        "f(x) = -20 exp(-0.2 sqrt(mean x_i^2)) - exp(mean cos(2 pi x_i)) + 20 + e",
        "Nearly flat outer region with many local minima and a deep central hole."),
    "Griewank": BenchmarkFunction(
        "Griewank", griewank, -600.0, 600.0, 0.0, 0.0,
        "f(x) = sum_i x_i^2/4000 - prod_i cos(x_i / sqrt(i)) + 1",
        "Very wide search range with many shallow regularly spaced local minima."),
}


if __name__ == "__main__":
    for name, bf in BENCHMARKS.items():
        print(f"{name:11s} f(optimum, d=10) = {float(bf(bf.optimum_x(10))):.3e}")
