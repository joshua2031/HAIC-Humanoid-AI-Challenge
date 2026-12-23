"""Seeded covariance matrix adaptation for small motion policies."""

import math

import numpy as np


class CMA:
    def __init__(self, x0, sigma, seed, lam):
        self.rng = np.random.default_rng(seed)
        self.x = x0.copy()
        n = len(x0)
        self.pop = lam
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        m = self.m = 1.0 / (self.w @ self.w)
        self.cc = (4 + m / n) / (n + 4 + 2 * m / n)
        self.cs = (m + 2) / (n + m + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + m)
        self.cm = min(1 - self.c1, 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.damping = 1 + 2 * max(0, math.sqrt((m - 1) / (n + 1)) - 1) + self.cs
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.sigma = sigma
        self.C = np.eye(n)
        self.g = 0

    def ask(self):
        val, U = np.linalg.eigh(self.C)
        s = np.sqrt(np.maximum(val, 1e-14))
        self.invs = (U / s) @ U.T
        self.Y = self.rng.normal(size=(self.pop, len(s))) @ (U * s).T
        return self.x + self.sigma * self.Y

    def tell(self, scores):
        self.g += 1
        good = self.Y[np.argsort(scores)[: len(self.w)]]
        step = self.w @ good
        self.x = self.x + self.sigma * step
        cs, cc = self.cs, self.cc
        self.ps = (1.0 - cs) * self.ps + math.sqrt(cs * (2 - cs) * self.m) * (self.invs @ step)
        norm = np.linalg.norm(self.ps)
        h = norm / (self.chi * math.sqrt(1 - (1 - cs) ** (2 * self.g))) < 1.4 + 2 / (len(step) + 1.0)
        self.pc = (1.0 - cc) * self.pc + h * math.sqrt(cc * (2 - cc) * self.m) * step
        self.C = (
            (1.0 - self.c1 - self.cm + self.c1 * (1 - h) * cc * (2 - cc)) * self.C
            + self.c1 * np.outer(self.pc, self.pc)
            + self.cm * (good.T * self.w) @ good
        )
        self.sigma *= math.exp(cs / self.damping * (norm / self.chi - 1))
