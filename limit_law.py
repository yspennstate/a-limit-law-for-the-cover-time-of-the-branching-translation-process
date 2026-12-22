"""Simulation of the limit variable X = R^-1 log(H/B) from Yule trees.

usage: python limit_law.py [time] [number of trees]     (defaults 6.5 and 3000)

T(a) = sum over particles v of R^dist(a,v) is computed for every particle a by
D(v) = 1 + R * sum of D over the children of v, T(root) = D(root),
T(child) = R * T(parent) - D(child).
"""
import sys
from math import exp, log, sqrt

import numpy as np

R = sqrt(2.0)
H = 3 / R**3


def yule_tree(rng, s):
    """Parents of the particles present at time s, in order of birth."""
    parent = [-1]
    t = 0.0
    while True:
        n = len(parent)
        t += rng.exponential(1.0 / n)
        if t > s:
            return parent
        parent.append(int(rng.integers(n)))


def minimum(parent):
    """Smallest value of T and the generation of the particle attaining it."""
    n = len(parent)
    D = [1.0] * n
    for i in range(n - 1, 0, -1):
        D[parent[i]] += R * D[i]
    T = [D[0]] + [0.0] * (n - 1)
    generation = [0] * n
    best = 0
    for i in range(1, n):
        T[i] = R * T[parent[i]] - D[i]
        generation[i] = generation[parent[i]] + 1
        if T[i] < T[best]:
            best = i
    return T[best], generation[best]


s = float(sys.argv[1]) if len(sys.argv) > 1 else 6.5
trees = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
rng = np.random.default_rng(116)
X, gen = [], []
for _ in range(trees):
    T, g = minimum(yule_tree(rng, s))
    X.append(log(H / (T * exp(-R * s))) / R)
    gen.append(g)
X, gen = np.array(X), np.array(gen)
print("mean %.3f  standard deviation %.3f" % (X.mean(), X.std()))
print("quantiles 5, 25, 50, 75, 95 percent:", np.round(np.quantile(X, [0.05, 0.25, 0.5, 0.75, 0.95]), 3))
print("generation of the minimizer:", [round(float((gen == k).mean()), 3) for k in range(6)])
for u in (1, 1.5, 2, 2.5, 3):
    print("u = %.1f  exp(u) P(X > u) = %.3f" % (u, exp(u) * (X > u).mean()))
print("distribution function:")
for x in np.arange(-2.6, 4.41, 0.2):
    print("%.1f %.4f" % (x, (X <= x).mean()))
