"""Property-tilted priors over model forms (exponential tilting of a tree prior).

Biological and ecological forms share semantic properties (positive,
monotone, saturating, finite at x -> 0, ...) more than syntax. Given a proper
tree prior P_tree (hsr.pyp, hsr.adaptor, fnprior) and a bounded property
vector phi(T) in [0, 1]^d of each tree, the tilted prior

    P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta),
    Z(beta)   = E_{P_tree}[exp(beta . phi(T))]

is proper for every beta: 0 < exp(-|beta|_1) <= Z(beta) <= exp(|beta|_1)
because 0 <= phi <= 1, and the sum over all trees of P_beta is
E_{P_tree}[exp(beta . phi)] / Z = 1. Mass that P_tree puts outside the
one-variable tree space (fnprior's second variable, trees that never
terminate) is part of the expectation with phi = 0, so P_beta keeps the same
support as P_tree. beta = 0 is P_tree itself.

Z is estimated by Monte Carlo from forward samples T_1..T_N of P_tree
(hsr.treecheck.sample_tree): log Z^ = log mean_i exp(beta . phi(T_i)), with
delta-method standard error sd(w) / (sqrt(N) mean(w)), w_i = exp(beta . phi(T_i)),
and the effective sample size (sum w)^2 / sum w^2 of the tilted weights.

The properties
--------------
phi is a function of the coded tree only (hsr.treecode: every constant leaf
"a" is its own free constant, as the tree prior sees it). For each tree,
D draws of positive constants (log-uniform on [c_lo, c_hi], one fixed set of
draws shared by every tree; leaf i in pre-order uses column i) are combined
with x on a log-spaced grid of n_x points on [x_lo, x_hi] and with probe
points towards 0 (1e-4, 1e-8, 1e-12, 1e-16) and infinity (1e4, 1e8, 1e12, 1e16).
phi_k is the fraction of the D draws for which property k holds:

  varies      finite on the grid and not constant (range > 1e-8 max|f|)
  finite      real and finite on the whole grid, and no singularity: no
              denominator (of / or inv) and no base of a power with a negative
              exponent is zero or changes sign on the grid (a pole between
              grid points), no NaN (log, sqrt, pow of a negative number) or
              overflow
  positive    finite and f > 0 on the grid
  monotone    varies, and f non-decreasing or non-increasing on the grid
              (steps of size <= 1e-9 max|f| ignored)
  unimodal    varies, and the steps of f change sign exactly once (one
              interior maximum or minimum on the grid)
  saturating  monotone, |f| non-decreasing on the grid, and a finite,
              nonzero limit at infinity (liminf, and |f(1e16)| > tol s)
  lim0        a finite limit as x -> 0+: f(1e-12), f(1e-16) finite and
              |f(1e-16) - f(1e-12)| <= tol (|f(1e-12)| + s)
  zero0       lim0 and the limit is 0: f(1e-16) = 0 or |f(1e-16)| <= 2 tol |f(1e-4)|
              (f falls at least tenfold from x = 1e-4 to 1e-16)
  liminf      a finite limit as x -> infinity: f(1e12), f(1e16) finite and
              |f(1e16) - f(1e12)| <= tol (|f(1e12)| + s)
  polygrowth  at most polynomial growth at infinity: f(1e4), f(1e8) finite
              and the log-log slope of |f| between them <= slope_max

where s is the median |f| on the grid (1 when f is not finite there) and
tol = 0.05. Trees with more than max_nodes nodes, and the outside-the-space
outcomes of sampling (None), get phi = 0. Results are cached by the tree's
prefix code.

Signs. Corpus keys absorb signs into constants (an exponential decay is
c0*exp(c1*x1) with c1 < 0), so positive constants misread some forms. With
``signed=True`` (default) phi has a second block of the same ten properties
(names with suffix "_s") over the same magnitudes with independent random
signs (each constant negative with probability 1/2; one fixed set of sign
draws). The first block alone is the "positive" model; both blocks together
the "signed" model.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np

from . import treecode as tc

PROPS = ("varies", "finite", "positive", "monotone", "unimodal", "saturating", "lim0", "zero0", "liminf",
         "polygrowth")
PROPS_S = tuple(p + "_s" for p in PROPS)
X0_PROBES = (1e-4, 1e-8, 1e-12, 1e-16)
XINF_PROBES = (1e4, 1e8, 1e12, 1e16)


@dataclass(frozen=True)
class PhiConfig:
    n_draws: int = 64
    c_lo: float = 0.1
    c_hi: float = 10.0
    x_lo: float = 1e-2
    x_hi: float = 30.0
    n_x: int = 200
    seed: int = 0
    max_nodes: int = 200
    tol: float = 0.05
    slope_max: float = 5.0
    signed: bool = True

    @property
    def names(self):
        return PROPS + PROPS_S if self.signed else PROPS

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def as_dict(self):
        return asdict(self)


def tree_key(tree):
    return " ".join(tc.to_prefix(tree))


# ------------------------------------------------------------- evaluation
def _sign_change(v, grid):
    """(D,) True where v is zero or changes sign on the grid columns."""
    s = np.sign(v[:, grid])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")        # all-NaN rows: NaN comparisons are False
        return (s == 0).any(axis=1) | ((np.nanmin(s, axis=1) < 0) & (np.nanmax(s, axis=1) > 0))


def evaluate(tree, C, x, grid):
    """Values (D, len(x)) of a coded tree at constants C (D, >= number of
    constant leaves; leaf i in pre-order uses column i) and points x, and the
    (D,) singularity flags on the columns ``grid`` (see module docstring)."""
    D = C.shape[0]
    bad = np.zeros(D, bool)
    k = [0]
    X = np.broadcast_to(x[None, :], (D, len(x)))

    def rec(t):
        s = t[0]
        if s == "a":
            k[0] += 1
            return np.broadcast_to(C[:, k[0] - 1][:, None], (D, len(x)))
        if s == "x":
            return X
        if s in tc.UNARY:
            a = rec(t[1])
            if s == "sqrt":
                return np.sqrt(a)
            if s == "exp":
                return np.exp(a)
            if s == "log":
                return np.log(a)
            if s == "sin":
                return np.sin(a)
            if s == "tanh":
                return np.tanh(a)
            if s == "inv":
                bad[:] |= _sign_change(a, grid)
                return 1.0 / a
            raise ValueError(s)
        a, b = rec(t[1]), rec(t[2])
        if s == "+":
            return a + b
        if s == "-":
            return a - b
        if s == "*":
            return a * b
        if s == "/":
            bad[:] |= _sign_change(b, grid)
            return a / b
        if s == "pow":
            neg = (b[:, grid] < 0).any(axis=1)
            bad[:] |= neg & _sign_change(a, grid)
            return np.power(a, b)
        raise ValueError(s)

    with np.errstate(all="ignore"):
        v = rec(tree)
    return np.asarray(v, float), bad


class PhiComputer:
    """phi(tree) -> (d,) property fractions, cached by prefix code."""

    def __init__(self, cfg: PhiConfig | None = None):
        self.cfg = cfg or PhiConfig()
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        self.C = np.exp(rng.uniform(np.log(c.c_lo), np.log(c.c_hi), size=(c.n_draws, c.max_nodes)))
        self.C_signed = self.C * np.where(rng.random(self.C.shape) < 0.5, -1.0, 1.0)
        self.grid_x = np.geomspace(c.x_lo, c.x_hi, c.n_x)
        self.x = np.concatenate([self.grid_x, X0_PROBES, XINF_PROBES])
        self.grid = np.arange(c.n_x)
        self.names = c.names
        self.cache = {}

    def draws(self, tree, signed=False):
        """(D, 10) property indicators per constant draw (positive constants, or
        the same magnitudes with random signs)."""
        c = self.cfg
        D, G = c.n_draws, c.n_x
        v, bad = evaluate(tree, self.C_signed if signed else self.C, self.x, self.grid)
        v = np.broadcast_to(v, (D, len(self.x)))
        g = v[:, :G]
        z = {p: v[:, G + i] for i, p in enumerate(X0_PROBES)}
        w = {p: v[:, G + len(X0_PROBES) + i] for i, p in enumerate(XINF_PROBES)}
        with np.errstate(all="ignore"):
            fin = np.isfinite(g).all(axis=1) & ~bad
            ag = np.abs(g)
            mx = np.where(fin, ag.max(axis=1), 1.0)
            s = np.where(fin, np.median(ag, axis=1), 1.0)
            varies = fin & (np.ptp(g, axis=1) > 1e-8 * mx)
            d = np.diff(g, axis=1)
            eps = (1e-9 * mx)[:, None]
            up, dn = (d >= -eps).all(axis=1), (d <= eps).all(axis=1)
            monotone = varies & (up | dn)
            sg = np.where(d > eps, 1, np.where(d < -eps, -1, 0))
            changes = np.zeros(D, int)
            for i in range(D):
                r = sg[i][sg[i] != 0]
                changes[i] = int(np.sum(r[1:] != r[:-1])) if r.size else 0
            unimodal = varies & (changes == 1)
            positive = fin & (g > 0).all(axis=1)
            tol = c.tol
            z12, z16 = z[1e-12], z[1e-16]
            lim0 = np.isfinite(z12) & np.isfinite(z16) & (np.abs(z16 - z12) <= tol * (np.abs(z12) + s))
            z4 = z[1e-4]
            zero0 = lim0 & ((z16 == 0) | (np.isfinite(z4) & (np.abs(z16) <= 2 * tol * np.abs(z4))))
            w12, w16 = w[1e12], w[1e16]
            liminf = np.isfinite(w12) & np.isfinite(w16) & (np.abs(w16 - w12) <= tol * (np.abs(w12) + s))
            absup = (np.diff(ag, axis=1) >= -eps).all(axis=1)
            saturating = monotone & absup & liminf & (np.abs(w16) > tol * s)
            w4, w8 = w[1e4], w[1e8]
            tiny = 1e-300
            slope = (np.log(np.abs(w8) + tiny) - np.log(np.abs(w4) + tiny)) / np.log(1e4)
            polygrowth = np.isfinite(w4) & np.isfinite(w8) & (slope <= c.slope_max)
        out = dict(varies=varies, finite=fin, positive=positive, monotone=monotone, unimodal=unimodal,
                   saturating=saturating, lim0=lim0, zero0=zero0, liminf=liminf, polygrowth=polygrowth)
        return np.stack([out[p] for p in PROPS], axis=1)

    def __call__(self, tree):
        d = len(self.names)
        if tree is None:
            return np.zeros(d)
        key = tree_key(tree)
        if key not in self.cache:
            if tc.size(tree) > self.cfg.max_nodes:
                self.cache[key] = np.zeros(d)
            else:
                v = [self.draws(tree).mean(axis=0)]
                if self.cfg.signed:
                    v.append(self.draws(tree, signed=True).mean(axis=0))
                self.cache[key] = np.concatenate(v)
        return self.cache[key]

    def many(self, trees):
        return np.array([self(t) for t in trees]).reshape(len(trees), len(self.names))


# ------------------------------------------------------- normalising constant
def _tilt(beta, Phi, counts):
    a = Phi @ np.asarray(beta, float)
    m = a.max()
    w = counts * np.exp(a - m)
    return a, m, w


def log_z(beta, Phi, counts=None):
    """log Z^(beta) = log mean_i exp(beta . phi_i) over samples (rows of Phi,
    with multiplicities counts)."""
    Phi = np.asarray(Phi, float)
    counts = np.ones(len(Phi)) if counts is None else np.asarray(counts, float)
    _, m, w = _tilt(beta, Phi, counts)
    return float(m + np.log(w.sum() / counts.sum()))


def z_stats(beta, Phi, counts=None):
    """log Z^, its delta-method standard error, the tilted-weight effective
    sample size and the number of samples."""
    Phi = np.asarray(Phi, float)
    counts = np.ones(len(Phi)) if counts is None else np.asarray(counts, float)
    a, m, w = _tilt(beta, Phi, counts)
    N = counts.sum()
    e = np.exp(a - m)                         # per distinct sample
    mean = (counts * e).sum() / N
    var = (counts * (e - mean) ** 2).sum() / max(N - 1, 1)
    return {"log_z": float(m + np.log(mean)), "se": float(np.sqrt(var / N) / mean),
            "ess": float(w.sum() ** 2 / (counts * e ** 2).sum()), "n": float(N)}


def tilted_moments(beta, Phi, counts=None):
    """(log Z^, E_tilt[phi], Cov_tilt[phi]) under the sample estimate."""
    Phi = np.asarray(Phi, float)
    counts = np.ones(len(Phi)) if counts is None else np.asarray(counts, float)
    _, m, w = _tilt(beta, Phi, counts)
    p = w / w.sum()
    mu = p @ Phi
    dev = Phi - mu
    cov = (dev * p[:, None]).T @ dev
    return float(m + np.log(w.sum() / counts.sum())), mu, cov


def tilt_logp(lp, phi, beta, logz):
    """log P_beta per form: lp + beta . phi - log Z."""
    return np.asarray(lp, float) + np.asarray(phi, float) @ np.asarray(beta, float) - logz


# ----------------------------------------------------------------- fitting
def objective(beta, groups, ridge=0.0):
    """Mean over groups of the mean log P_beta per (finite) pair, minus
    ridge |beta|^2; with gradient and Hessian. ``groups``: list of dicts with
    lp (n,), phi (n, d), Phi (N, d) sample properties, counts (N,)."""
    beta = np.asarray(beta, float)
    d = len(beta)
    val, grad, hess = 0.0, np.zeros(d), np.zeros((d, d))
    for g in groups:
        ok = np.isfinite(g["lp"])
        phibar = np.asarray(g["phi"], float)[ok].mean(axis=0)
        lz, mu, cov = tilted_moments(beta, g["Phi"], g.get("counts"))
        val += float(np.mean(np.asarray(g["lp"])[ok])) + beta @ phibar - lz
        grad += phibar - mu
        hess -= cov
    n = len(groups)
    return (val / n - ridge * beta @ beta, grad / n - 2 * ridge * beta, hess / n - 2 * ridge * np.eye(d))


def fit_beta(groups, ridge=1e-3, iters=100, tol=1e-10, beta0=None):
    """Maximise ``objective`` (concave: a mean of linear terms minus log-sum-exps,
    minus a ridge) by damped Newton steps. Returns (beta, objective value)."""
    d = np.asarray(groups[0]["phi"]).shape[1]
    beta = np.zeros(d) if beta0 is None else np.asarray(beta0, float).copy()
    f, g, H = objective(beta, groups, ridge)
    for _ in range(iters):
        try:
            step = -np.linalg.solve(H - 1e-12 * np.eye(d), g)
        except np.linalg.LinAlgError:
            step = g
        t = 1.0
        while t > 1e-10:
            nb = beta + t * step
            nf, ng, nH = objective(nb, groups, ridge)
            if nf >= f - 1e-15:
                break
            t /= 2
        if t <= 1e-10:
            break
        done = nf - f < tol
        beta, f, g, H = nb, nf, ng, nH
        if done:
            break
    return beta, float(f)
