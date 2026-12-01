#!/usr/bin/env python3
"""Standalone verification suite for balanced anisotropic walk parity-tail bounds.

Checks exact rational 2-step and homogeneous return identities, finite-support
Nash/Dirichlet inequalities, one-site killing lifetime Laplace transforms,
alternating-sign conjugation J(I+P)J = I-P+2R, single-defect exact spectral
density normalization and sharp sqrt(n)*A_n limit, and nonperiodic environments.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as F
import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, eigh_tridiagonal


def check_exact_small_returns():
    # Exact 2-step planar return identity: P(C_2=0) = 2(1/2-p_0)^2 + p_0(p_1 + p_{-1})
    for p0, p1, pm1 in [(F(1, 4), F(1, 4), F(1, 4)), (F(1, 2), F(1, 4), F(1, 3)),
                        (F(2, 5), F(1, 6), F(1, 2)), (F(1, 3), F(1, 5), F(2, 5))]:
        def pfun(y):
            return p0 if y == 0 else (p1 if y == 1 else (pm1 if y == -1 else F(1, 4)))
        dist = {(0, 0): F(1)}
        for _ in range(2):
            nxt = defaultdict(F)
            for (x, y), mass in dist.items():
                p = pfun(y)
                h = F(1, 2) - p
                nxt[(x, y + 1)] += mass * p
                nxt[(x, y - 1)] += mass * p
                nxt[(x + 1, y)] += mass * h
                nxt[(x - 1, y)] += mass * h
            dist = nxt
        formula = 2 * (F(1, 2) - p0) ** 2 + p0 * (p1 + pm1)
        assert dist[(0, 0)] == formula
    # Homogeneous walk exact binomial formula for p = 2/5, n = 1, 2, 3
    p = F(2, 5)
    h = F(1, 2) - p
    hom = []
    for n in range(1, 4):
        val = sum(F(math.comb(2 * n, 2 * k) * math.comb(2 * k, k) * math.comb(2 * n - 2 * k, n - k))
                  * (h ** (2 * k)) * (p ** (2 * n - 2 * k)) for k in range(n + 1))
        hom.append(val)
    assert hom == [F(17, 50), F(963, 5000), F(1309, 10000)]
    print("check_exact_small_returns: PASS")


def check_nash_and_conjugation():
    rng = np.random.default_rng(527)
    checked = 0
    for trial in range(120):
        L = 25
        omega = float(rng.uniform(0.08, 0.45))
        p = rng.uniform(omega, 0.5, size=L)
        r = 1.0 - 2.0 * p
        m = 1.0 / (2.0 * p)
        M = 1.0 / (2.0 * omega)
        # Finite-volume Nash inequality with zero boundary outside [0, L-1]
        for _ in range(4):
            f = rng.normal(size=L)
            l2m = np.sum(m * f * f)
            l1m = np.sum(m * np.abs(f))
            diffs = np.diff(np.r_[0.0, f, 0.0])
            en = 0.5 * np.sum(diffs * diffs)
            assert l2m ** 3 <= 8.0 * (M ** 3) * en * (l1m ** 4) + 1e-10
            checked += 1
        # Check J(I+P)J = I - P + 2R on finite truncation
        P = np.diag(r)
        for j in range(L - 1):
            P[j, j + 1] = p[j]
            P[j + 1, j] = p[j + 1]
        J = np.diag([(-1.0) ** j for j in range(L)])
        I = np.eye(L)
        lhs = J @ (I + P) @ J
        rhs = I - P + 2.0 * np.diag(r)
        assert np.max(np.abs(lhs - rhs)) < 1e-14
        # Check Feynman-Kac domination: exp(-t(I-P+2R)) <= exp(-t(I-P+2 r_a e_a))
        a = int(np.argmax(r))
        if r[a] > 0:
            Ra = np.zeros((L, L))
            Ra[a, a] = 2.0 * r[a]
            for t in (0.5, 2.0):
                K_full = expm(-t * (I - P + 2.0 * np.diag(r)))
                K_one = expm(-t * (I - P + Ra))
                assert np.all(K_full <= K_one + 1e-12)
    print(f"check_nash_and_conjugation: PASS ({checked} Nash checks + 120 conjugation/FK checks)")


def check_lifetime_transform_and_bounds():
    checked = 0
    for omega in (0.05, 0.15, 0.25, 0.4, 0.5):
        for kappa in (1e-3, 0.05, 0.3, 1.0, 4.0):
            for pa in (omega, min(0.49, omega + 0.1)):
                q = kappa / (kappa + 2.0 * pa)
                for d in (0, 1, 2, 5, 15):
                    for lam in (1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0):
                        s = (2.0 * omega) / (lam + 2.0 * omega)
                        rho = (lam + 2.0 * omega - math.sqrt(lam * (lam + 4.0 * omega))) / (2.0 * omega)
                        lt = (s * (rho ** d) * q) / (1.0 - (1.0 - q) * s * rho)
                        ub = ((d + (1.0 - q) / q) / math.sqrt(omega) + 1.0 / (2.0 * omega * q)) * math.sqrt(lam)
                        assert 1.0 - lt <= ub + 1e-12
                        checked += 1
    print(f"check_lifetime_transform_and_bounds: PASS ({checked} parameter checks)")


def check_single_defect_spectral():
    for p in (0.15, 0.25, 1.0 / 3.0, 0.42):
        r = 1.0 - 2.0 * p
        def v(lam):
            return 2.0 * p * math.sqrt(max(0.0, 1.0 - lam * lam)) / (
                math.pi * (r * r * (1.0 - lam) ** 2 + 4.0 * p * p * (1.0 - lam * lam))
            )
        mass, _ = quad(v, -1.0, 1.0, epsabs=1e-11, epsrel=1e-11, limit=200)
        assert abs(mass - 1.0) < 1e-10
    # Check exact sharp limit sqrt(n)*A_n -> (4p-1)/(8p sqrt(pi) (1-2p)^2) at p = 1/3
    p = 1.0 / 3.0
    r = 1.0 - 2.0 * p
    exact_lim = (4.0 * p - 1.0) / (8.0 * p * math.sqrt(math.pi) * r * r)
    assert abs(exact_lim - 9.0 / (8.0 * math.sqrt(math.pi))) < 1e-14
    n = 50000
    def integrand_neg(x):
        # lam = -1 + x, x in (0, 1)
        lam = -1.0 + x
        val = 2.0 * p * math.sqrt(x * (2.0 - x)) / (
            math.pi * (r * r * (2.0 - x) ** 2 + 4.0 * p * p * x * (2.0 - x))
        )
        return ((1.0 - x) ** (2 * n + 1) / x) * val
    def integrand_pos(x):
        # lam = 1 - x, x in (0, 1)
        val = 2.0 * p * math.sqrt(x * (2.0 - x)) / (
            math.pi * (r * r * x * x + 4.0 * p * p * x * (2.0 - x))
        )
        return ((1.0 - x) ** (2 * n + 1) / (2.0 - x)) * val
    part_neg, _ = quad(integrand_neg, 0.0, 20.0 / n, epsabs=1e-12, epsrel=1e-10)
    part_pos, _ = quad(integrand_pos, 0.0, 20.0 / n, epsabs=1e-12, epsrel=1e-10)
    approx = math.sqrt(n) * (part_neg - part_pos)
    assert abs(approx - exact_lim) < 1e-4
    print(f"check_single_defect_spectral: PASS (sqrt(n)*A_n={approx:.6f} vs exact {exact_lim:.6f})")


def check_parity_bound_on_nonperiodic():
    # Mirrored logarithmic-block environment (p_0 = 1/2, holding site a = 2, p_a = 1/4)
    horizon = 1024
    steps = 2 * horizon + 2
    radius = steps // 2
    vals = []
    k = 1
    while len(vals) < radius:
        ell = k.bit_length()
        vals.extend([0.5] * ell + [0.25] * ell)
        k += 1
    blocks = np.array(vals[:radius])
    js = np.arange(-radius, radius + 1)
    jj = np.abs(js)
    pp = np.where(jj == 0, 0.5, blocks[np.maximum(jj - 1, 0)])
    state = np.zeros(len(js))
    state[radius] = 1.0
    u = np.empty(steps + 1)
    u[0] = 1.0
    for step in range(1, steps + 1):
        nxt = (1.0 - 2.0 * pp) * state
        nxt[1:] += state[:-1] * pp[:-1]
        nxt[:-1] += state[1:] * pp[1:]
        state = nxt
        u[step] = state[radius]
    delta = u[2::2] - u[1:-1:2]
    omega, pa, d = 0.25, 0.25, 2
    M = 1.0 / (2.0 * omega)
    kappa = 2.0 * (1.0 - 2.0 * pa)
    q = kappa / (kappa + 2.0 * pa)
    B = ((d + (1.0 - q) / q) / math.sqrt(omega) + 1.0 / (2.0 * omega * q)) / (1.0 - math.exp(-1.0))
    D0 = 6.0 * math.sqrt(3.0) * 1.0 * (M ** 1.5) * (B ** 2)
    for n in (0, 1, 2, 10, 50, 200, 512):
        sup_val = float(np.max(np.cumsum(delta[n:horizon])))
        assert sup_val <= 2.0 * D0 / math.sqrt(2 * n + 1)
    print(f"check_parity_bound_on_nonperiodic: PASS (D0={D0:.4f}, all signed tails bounded)")


def main():
    check_exact_small_returns()
    check_nash_and_conjugation()
    check_lifetime_transform_and_bounds()
    check_single_defect_spectral()
    check_parity_bound_on_nonperiodic()
    print("ALL STANDALONE CHECKS PASSED")


if __name__ == "__main__":
    main()
