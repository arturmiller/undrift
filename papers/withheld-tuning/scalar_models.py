# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Exact results for two scalar filters that only know white noise (Section 5, Figure 2).

Both filters believe in a random walk with process noise q, measured with white noise r.
In truth one error lasts: that of the motion, or that of the measurement. For every (q, r)
the steady gain, the true covariance and the expected score follow from linear algebra.
At the end a simulation checks the formulas.

Run with: uv run papers/withheld-tuning/scalar_models.py    takes about a minute
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize

DT = 0.2  # seconds between measurements
TAU = 60.0  # seconds, how long the errors last
A = np.exp(-DT / TAU)


def steady(q, r):
    """Gain and stated variance after an update, once they no longer change."""
    predicted = (q * DT + np.sqrt((q * DT) ** 2 + 4 * q * DT * r)) / 2
    gain = predicted / (predicted + r)
    return gain, (1 - gain) * predicted


class Motion:
    """The dead reckoning has a velocity error that lasts, the measurements are honest."""

    withheld = (0, 3, 10, 30, 60, 120)
    velocity, white = 0.05, 1.0  # m/s, m
    drift = 0.0  # variance per second of a true random walk

    def truth(self, q, r):
        """Covariance of (true - estimated position, velocity error) after an update."""
        k, _ = steady(q, r)
        F = np.array([[1 - k, (1 - k) * DT], [0, A]])
        N = np.diag([(k * self.white) ** 2, self.velocity**2 * (1 - A * A)])
        return solve_discrete_lyapunov(F, N)

    def ahead(self, C, h):
        """Variance of the position error after h seconds without measurements."""
        m = TAU * (1 - np.exp(-h / TAU))
        new = self.velocity**2 * (2 * TAU * h - 2 * TAU * m - m * m)
        return C[0, 0] + 2 * m * C[0, 1] + m * m * C[1, 1] + new

    def innovation(self, C, h):
        return self.ahead(C, h) + self.white**2


class Measurement:
    """The motion is a random walk as assumed, the error of the measurements lasts."""

    withheld = (0, 1, 3, 10, 30, 60, 120, 300)
    lasting, white = 3.0, 0.3  # m, m
    drift = 0.05**2

    def truth(self, q, r):
        """Covariance of (true - estimated position, measurement error) after an update."""
        k, _ = steady(q, r)
        new = self.lasting**2 * (1 - A * A)
        F = np.array([[1 - k, -k * A], [0, A]])
        corner = (1 - k) ** 2 * self.drift * DT + k * k * (new + self.white**2)
        return solve_discrete_lyapunov(F, np.array([[corner, -k * new], [-k * new, new]]))

    def ahead(self, C, h):
        return C[0, 0] + self.drift * h

    def innovation(self, C, h):
        error = self.lasting**2 + self.white**2
        return self.ahead(C, h) + 2 * np.exp(-h / TAU) * C[0, 1] + error


def score(model, q, r, seconds) -> float:
    """Expected Gaussian score of the measurements that are withheld, 0 for the next one."""
    h = np.arange(1.0, seconds + 0.5) if seconds else np.array([DT])
    _, stated = steady(q, r)
    S = stated + q * h + r
    return float(np.mean(model.innovation(model.truth(q, r), h) / S + np.log(S)))


def tune(model, seconds):
    def cost(v):
        return score(model, *np.exp(v), seconds)

    starts = [(q, r) for q in (-12, -9, -5, -1) for r in (-3, -1, 0, 1, 3)]
    options = {"xatol": 1e-7, "fatol": 1e-12, "maxiter": 6000}
    tries = [minimize(cost, s, method="Nelder-Mead", options=options) for s in starts]
    q, r = np.exp(min(tries, key=lambda t: t.fun).x)
    C, (_, stated) = model.truth(q, r), steady(q, r)
    ratio = {h: float(model.ahead(C, h) / (stated + q * h)) for h in (0.0, 30.0, 60.0, 120.0)}
    return {
        "withheld": seconds,
        "q": float(q),
        "r": float(r),
        "rms": float(np.sqrt(C[0, 0])),
        "stated": float(np.sqrt(stated)),
        "ratio": ratio,  # true / stated variance after an outage of h seconds
    }


def simulate(model, q, r, runs=4000, steps=6000) -> float:
    """The same ratio while measurements arrive, by brute force."""
    random = np.random.default_rng(0)
    size = model.velocity if isinstance(model, Motion) else model.lasting
    x, estimate, P = np.zeros(runs), np.zeros(runs), 1.0
    error, ratios = size * random.normal(size=runs), []
    for step in range(steps):
        if isinstance(model, Motion):
            x += error * DT
        x += np.sqrt(model.drift * DT) * random.normal(size=runs)
        error = A * error + size * np.sqrt(1 - A * A) * random.normal(size=runs)
        z = x + model.white * random.normal(size=runs)
        if isinstance(model, Measurement):
            z += error
        P += q * DT
        gain = P / (P + r)
        estimate += gain * (z - estimate)
        P *= 1 - gain
        if step > steps - 2000:
            ratios.append(np.mean((x - estimate) ** 2) / P)
    return float(np.mean(ratios))


if __name__ == "__main__":
    result = {}
    for name, model in (("motion", Motion()), ("measurement", Measurement())):
        result[name] = [tune(model, seconds) for seconds in model.withheld]
        for row in result[name]:
            print(name, row["withheld"], {k: round(v, 2) for k, v in row["ratio"].items()}, end="")
            check = row["withheld"] in (0, 30)
            print(f"  simulated {simulate(model, row['q'], row['r']):.2f}" if check else "")
    path = Path(__file__).parent / "results/scalar_models.json"
    path.write_text(json.dumps(result, indent=1))
