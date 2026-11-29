"""Equivalent trees: how much of a tree prior's mass sits on trees that are
not the canonical code of their own form, and three proper ways to score a
form rather than one tree.

The tree priors (hsr.pyp, hsr.adaptor, fnprior) are distributions over
expression trees in fnprior's 13-symbol coding (hsr.treecode). A test form
(a canonical key, x1 and c0, c1, ...) is scored by the probability of one
tree, its code C(K) (hsr.fixed_prior.key_to_tree: fnprior's parser on the
sympy-printed key). Many trees denote the same form: a + x and x + a,
a/x and a * inv(x), (a*x)*a and a*(x*a), a + a*x and a*x + a, ...

Definitions (all in tree space):

  F(T)   the form of a tree: its infix string (a fresh constant per leaf a)
         canonicalised exactly as a corpus law is (hsr.canonical.canonicalise
         with no cap on constants, then hsr.grammar_compare.generalise), or
         None (no variable, infinite, unsupported, or over the CPU limit);
  R(T)   = C(F(T)), the code of the tree's form;
  R*(T)  R iterated to a fixed point (at most ``MAX_ITER`` steps; a cycle
         keeps its smallest member): the canonical tree of T's class.

T is *canonical* if R(T) = T. Two trees are equivalent if they have the same
R*; the class of a test form K is that of R*(C(K)). The mass a prior puts on
the class, P(class) = sum of P(T) over the class, is what the prior gives
the form; P(C(K)) alone is what the scores use.

Estimating P(class) without bias:

  P(class) = E(K) + P(class minus N(K)),

where N(K) is a finite set of trees, fixed before sampling, all in the class
(here: every tree reachable from the form's codes by exact algebraic
rearrangements, see ``rearrangements``), E(K) = sum over N(K) of P(T),
computed exactly, and the remainder is estimated from forward samples of
the prior (the fraction of samples in the class but not in N(K)).

Three proper fixes:

  (i)   form-level prior P_i(K) = P(class(K)) / P(valid), P(valid) the mass on
        trees that have a form (estimated from forward samples, with
        unclassified samples counted as valid so that the normaliser is an
        upper bound and the prior sums to at most one);
  (ii)  the prior conditioned on canonical trees: P_ii(K) = P(R*(C(K))) / Z,
        Z = P(R(T) = T) (again an upper bound from forward samples);
  (iii) local constraints in the coding: at every node, symbols forbidden in
        that position (``learn_forbidden``) get probability zero and the
        rest are renormalised (``ConstrainedPrior``). Proper by construction
        (every node's choice is a probability distribution; finiteness is
        checked with hsr.treecheck.termination).
"""
from __future__ import annotations

import math
import re
import signal
from collections import Counter

import numpy as np

from . import treecheck
from . import treecode as tc

MAX_ITER = 4
CPU_LIMIT = 10.0          # seconds of CPU per canonicalisation (ITIMER_PROF)
MAX_NODES = 60            # larger trees are not canonicalised (status "large")
WALL_FACTOR = 6           # child-process backstop: killed after WALL_FACTOR * CPU_LIMIT wall seconds


# ------------------------------------------------------------ tree <-> key
def tree_key(t) -> str:
    """Infix key of a tree in the corpus convention (x1, c0, c1, ...; a fresh
    constant per leaf a, in prefix order)."""
    s = tc.to_string(t)
    s = re.sub(r"\bx0\b", "x1", s)
    return re.sub(r"\ba(\d+)\b", r"c\1", s)


def prefix(t) -> str:
    return " ".join(tc.to_prefix(t))


def unprefix(s: str):
    return tc.from_prefix(s.split())


class _Timeout(Exception):
    pass


def _on_prof(signum, frame):
    raise _Timeout


def form_of(t, cpu_limit=CPU_LIMIT, max_nodes=MAX_NODES):
    """(status, key): status "ok", "nox" (no variable), "large" (more than
    max_nodes nodes), "timeout" or "invalid"."""
    if not tc.has_x(t):
        return "nox", None
    if tc.size(t) > max_nodes:
        return "large", None
    from .canonical import canonicalise
    from .grammar_compare import generalise
    old = signal.signal(signal.SIGPROF, _on_prof)
    signal.setitimer(signal.ITIMER_PROF, cpu_limit)
    try:
        sk = canonicalise(tree_key(t), 1, max_consts=None)
        key = None if sk is None else generalise(sk.key)
    except _Timeout:
        return "timeout", None
    except (Exception, RecursionError):
        return "invalid", None
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)
    return ("ok", key) if key is not None else ("invalid", None)


def code_of(key):
    from .fixed_prior import key_to_tree
    return key_to_tree(key)


def classify(t, cpu_limit=CPU_LIMIT, max_nodes=MAX_NODES):
    """(status, prefix of R(T) or None, key): the form (``form_of``) and its
    code, each under the CPU-time limit (fnprior's parser can also stall)."""
    st, key = form_of(t, cpu_limit, max_nodes)
    if st != "ok":
        return st, None, None
    old = signal.signal(signal.SIGPROF, _on_prof)
    signal.setitimer(signal.ITIMER_PROF, cpu_limit)
    try:
        c = code_of(key)
    except _Timeout:
        return "timeout", None, key
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)
    if c is None:
        return "uncodable", None, key
    return "ok", prefix(c), key


def _classify_prefix(p, cpu_limit, max_nodes):
    return classify(unprefix(p), cpu_limit, max_nodes)


class _Worker:
    """``classify`` in a child process, killed after ``wall`` seconds: a
    backstop for sympy work that the CPU-time signal cannot interrupt."""

    def __init__(self, wall):
        self.wall = wall
        self.pool = None

    def __call__(self, t, cpu_limit, max_nodes):
        import multiprocessing as mp
        if self.pool is None:
            self.pool = mp.get_context("fork").Pool(1)
        res = self.pool.apply_async(_classify_prefix, (prefix(t), cpu_limit, max_nodes))
        try:
            return res.get(timeout=self.wall)
        except mp.TimeoutError:
            self.pool.terminate()
            self.pool = None
            return "timeout", None, None

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


class Classifier:
    """Memoised R and R* (trees as prefix strings in the cache). With
    ``wall`` set, each canonicalisation runs in a child process that is
    killed after ``wall`` seconds (status "timeout")."""

    def __init__(self, cpu_limit=CPU_LIMIT, max_nodes=MAX_NODES, wall=None):
        self.cpu_limit = cpu_limit
        self.max_nodes = max_nodes
        self.R = {}          # prefix -> (status, prefix of R(T) or None, key)
        self.worker = _Worker(wall) if wall else None

    def r(self, t):
        p = prefix(t)
        if p not in self.R:
            if self.worker is not None and tc.has_x(t) and tc.size(t) <= self.max_nodes:
                self.R[p] = tuple(self.worker(t, self.cpu_limit, self.max_nodes))
            else:
                self.R[p] = classify(t, self.cpu_limit, self.max_nodes)
        return self.R[p]

    def rstar(self, t):
        """(status, prefix of R*(T)): status as form_of, or "uncodable"."""
        seen = [prefix(t)]
        cur = t
        for _ in range(MAX_ITER):
            st, nxt, _ = self.r(cur)
            if st != "ok":
                if len(seen) == 1:
                    return st, None
                break                 # R(T) has a form, R(R(T)) not: stop at R(T)
            if nxt == seen[-1]:
                return "ok", nxt
            if nxt in seen:           # a cycle: its smallest member
                cyc = seen[seen.index(nxt):]
                return "ok", min(cyc, key=lambda s: (len(s.split()), s))
            seen.append(nxt)
            cur = unprefix(nxt)
        return "ok", seen[-1]

    def is_canonical(self, t):
        st, nxt, _ = self.r(t)
        return st == "ok" and nxt == prefix(t)


# ------------------------------------------------------------ rearrangements
# Leaves are labelled so that a rearranged tree can be checked to be the
# same sympy expression as the original (same constant names).
def label(t, k=None):
    k = k if k is not None else [0]
    if t[0] == "a":
        k[0] += 1
        return (f"a#{k[0] - 1}",)
    return (t[0],) + tuple(label(c, k) for c in t[1:])


def unlabel(t):
    if t[0].startswith("a#"):
        return ("a",)
    return (t[0],) + tuple(unlabel(c) for c in t[1:])


def labelled_string(t):
    s = t[0]
    if s.startswith("a#"):
        return "c" + s[2:]
    if s == "x":
        return "x1"
    if s == "inv":
        return f"(1/({labelled_string(t[1])}))"
    if s in tc.UNARY:
        return f"{s}({labelled_string(t[1])})"
    a, b = labelled_string(t[1]), labelled_string(t[2])
    return f"(({a})**({b}))" if s == "pow" else f"(({a}){s}({b}))"


def _local(t):
    """Trees obtained from t by one exact rewrite at its root."""
    out = []
    s = t[0]
    if s in ("+", "*"):
        A, B = t[1], t[2]
        out.append((s, B, A))                                    # commutativity
        if A[0] == s:
            out.append((s, A[1], (s, A[2], B)))                  # (A1 s A2) s B -> A1 s (A2 s B)
        if B[0] == s:
            out.append((s, (s, A, B[1]), B[2]))
    inv_op = {"+": "-", "*": "/"}
    for op, iop in inv_op.items():
        if s == op and t[2][0] == iop:                          # A + (B - C) -> (A + B) - C
            out.append((iop, (op, t[1], t[2][1]), t[2][2]))
        if s == iop and t[1][0] == op:                          # (A + B) - C -> A + (B - C)
            out.append((op, t[1][1], (iop, t[1][2], t[2])))
        if s == iop and t[2][0] == op:                          # A - (B + C) -> (A - B) - C
            out.append((iop, (iop, t[1], t[2][1]), t[2][2]))
        if s == iop and t[1][0] == iop:                         # (A - B) - C -> A - (B + C)
            out.append((iop, t[1][1], (op, t[1][2], t[2])))
        if s == iop and t[2][0] == iop:                         # A - (B - C) -> (A - B) + C
            out.append((op, (iop, t[1], t[2][1]), t[2][2]))
        if s == op and t[1][0] == iop:                          # (A - B) + C -> A - (B - C)
            out.append((iop, t[1][1], (iop, t[1][2], t[2])))
    if s == "/":
        out.append(("*", t[1], ("inv", t[2])))                  # A / B -> A * inv(B)
    if s == "*":
        for A, B in ((t[1], t[2]), (t[2], t[1])):
            if B[0] == "inv":
                out.append(("/", A, B[1]))                      # A * inv(B) -> A / B
    if s == "inv":
        A = t[1]
        if A[0] == "inv":
            out.append(A[1])                                    # inv(inv(A)) -> A
        if A[0] == "/":
            out.append(("/", A[2], A[1]))                       # inv(A / B) -> B / A
    return out


def _neighbours(t):
    out = list(_local(t))
    s = t[0]
    if len(t) > 1:
        for c in _neighbours(t[1]):
            out.append((s, c) + t[2:])
    if len(t) > 2:
        for c in _neighbours(t[2]):
            out.append((s, t[1], c))
    return out


def rearrangements(t, cap=2000, extra_nodes=2):
    """The trees reachable from t by exact rearrangements (commutativity and
    associativity of + and *, A - (B + C) = (A - B) - C and the like,
    A / B = A * inv(B), inv(inv(A)) = A, inv(A / B) = B / A), with at most
    size(t) + extra_nodes nodes; breadth first, at most ``cap`` trees
    (t itself included). Returns (trees, complete): labelled trees, and
    whether the closure was exhausted before the cap."""
    lt = label(t)
    limit = tc.size(t) + extra_nodes
    seen = {lt: None}
    frontier = [lt]
    while frontier:
        nxt = []
        for u in frontier:
            for v in _neighbours(u):
                if v in seen or tc.size(v) > limit:
                    continue
                if len(seen) >= cap:
                    return list(seen), False
                seen[v] = None
                nxt.append(v)
        frontier = nxt
    return list(seen), True


def _replace_at(t, path, new):
    if not path:
        return new
    i = path[0]
    return t[:i] + (_replace_at(t[i], path[1:], new),) + t[i + 1:]


def _paths(t, path=()):
    out = [(path, t)]
    for i, c in enumerate(t[1:], start=1):
        out += _paths(c, path + (i,))
    return out


def insertions(t):
    """Candidate trees one redundant step away from t: a constant leaf
    replaced by a variable-free subtree ((s a a) for every binary s, (u a)
    for every unary u), a subtree A replaced by a*A, A/a, a + A or A - a, and
    + / - or * / / swapped at one node. Most are not in t's class; callers
    keep those whose class (``Classifier.rstar``) is t's."""
    out = []
    for path, sub in _paths(t):
        if sub == ("a",):
            out += [_replace_at(t, path, (s, ("a",), ("a",))) for s in tc.BINARY]
            out += [_replace_at(t, path, (u, ("a",))) for u in tc.UNARY]
            continue
        if tc.has_x(sub):
            out += [_replace_at(t, path, new) for new in
                    (("*", ("a",), sub), ("/", sub, ("a",)), ("+", ("a",), sub), ("-", sub, ("a",)))]
        swap = {"+": "-", "-": "+", "*": "/", "/": "*"}.get(sub[0])
        if swap:
            out.append(_replace_at(t, path, (swap,) + sub[1:]))
    seen, uniq = {t}, []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def same_expression(t1, t2) -> bool:
    """Labelled trees t1, t2 are the same sympy expression (exact check of a
    rearrangement)."""
    from .canonical import _reparse
    try:
        return _reparse(labelled_string(t1)) == _reparse(labelled_string(t2))
    except Exception:  # pragma: no cover
        return False


# ------------------------------------------------------------------- priors
def logmeanexp(v):
    v = np.asarray(v, float)
    m = np.max(v)
    if not np.isfinite(m):
        return float(m)
    return float(m + np.log(np.mean(np.exp(v - m))))


class FnpriorTable:
    """fnprior's next-symbol probabilities as a table over positions (the
    contexts of hsr.treecode's fnprior_events at n = 2), so that it can be
    scored and sampled as a tree prior. Mass on fnprior's second variable y
    is mass outside the space (the symbol vector sums to less than one)."""

    def __init__(self, kp):
        code = kp.coder.code
        cv = [code[s] for s in tc.V]

        def c(s):
            return code["None"] if s is None else code[s]
        ops = [None] + list(tc.UNARY + tc.BINARY)
        self.L, self.R = {}, {}
        for g in ops:
            for p in ops:
                ctx = (c(g), c(p))
                self.L[(g, p)] = np.array([kp.backoff_left.get_pbo(w, ctx) for w in cv])
        for g in ops:
            for p in tc.BINARY:
                for sib in tc.V:
                    ctx = (c(g), c(p), c(sib))
                    self.R[(g, p, sib)] = np.array([kp.backoff_right.get_pbo(w, ctx) for w in cv])

    def vec(self, pos):
        if pos.side == "L":
            return self.L[(pos.anc[-2], pos.anc[-1])]
        return self.R[(pos.anc[-2], pos.anc[-1], pos.sib)]


class Prior:
    """A fitted tree prior as a mixture over its retained snapshots, with a
    uniform interface: ``logp(T)`` (log of the posterior predictive),
    ``node_dist(i)`` (for hsr.treecheck) and ``key`` (positions with the same
    node distribution)."""

    def __init__(self, name, kind, snaps, spec=None):
        self.name, self.kind, self.snaps, self.spec = name, kind, list(snaps), spec

    @classmethod
    def from_model(cls, name, model):
        from .adaptor import TreeAdaptor
        kind = "adaptor" if isinstance(model, TreeAdaptor) else "hpy"
        p = cls(name, kind, model.samples, model.spec)
        if kind == "adaptor":
            p.mode = model.mode
        return p

    @classmethod
    def from_fnprior(cls, name, kp):
        return cls(name, "fnprior", [FnpriorTable(kp)])

    def adapted(self, pos):
        return self.kind == "adaptor" and (self.mode == "all" or pos.depth == 0)

    def logp_snap(self, i, T):
        s = self.snaps[i]
        if self.kind == "adaptor":
            p = s.p_tree(tc.ROOT, None, T)
            return math.log(p) if p > 0 else -math.inf
        lp = 0.0
        for pos, sym in tc.events(T):
            v = s.vec(pos) if self.kind == "fnprior" else s.vec(self.spec.key(pos, None))
            q = v[tc.V.index(sym)]
            if q <= 0:
                return -math.inf
            lp += math.log(q)
        return lp

    def logp(self, T):
        return logmeanexp([self.logp_snap(i, T) for i in range(len(self.snaps))])

    def node_dist(self, i):
        s = self.snaps[i]
        if self.kind == "adaptor":
            cache = {}

            def f(pos):
                k = self.key(pos)
                if k not in cache:
                    cache[k] = s.node_dist(pos, None)
                return cache[k]
            return f
        if self.kind == "fnprior":
            return lambda pos: ([], 1.0, s.vec(pos))
        return lambda pos: ([], 1.0, s.vec(self.spec.key(pos, None)))

    def key(self, pos):
        if self.kind == "fnprior":
            return (pos.side, pos.anc[-2:], pos.sib if pos.side == "R" else None)
        k = self.spec.key(pos, None)
        return (k, self.adapted(pos)) if self.kind == "adaptor" else k

    def sample(self, n, seed=0, cap=200):
        """n forward samples (None: over ``cap`` nodes or a symbol outside the
        space); snapshot i % len(snaps) for draw i, i.e. the mixture."""
        rng = np.random.default_rng(seed)
        dists = [self.node_dist(i) for i in range(len(self.snaps))]
        return [treecheck.sample_tree(dists[i % len(dists)], rng, cap=cap) for i in range(n)]

    def clear_memo(self):
        for s in self.snaps:
            if hasattr(s, "_memo"):
                s._memo.clear()


# ------------------------------------------------------ (iii) constraints
def config(pos, sym):
    """The local configuration of a node: (side, parent, left sibling, symbol)."""
    return (pos.side, pos.anc[-1], pos.sib, sym)


def configs(T):
    return [config(p, s) for p, s in tc.events(T)]


def learn_forbidden(canonical_trees, noncanonical_counts, min_count=20):
    """Configurations to forbid: seen in at least ``min_count`` sampled
    non-canonical trees (counted once per tree) and in no canonical tree.
    canonical_trees: iterable of canonical trees (training codes and
    canonical forward samples); noncanonical_counts: {tree: weight} of
    non-canonical samples."""
    ok = set()
    for t in canonical_trees:
        ok.update(configs(t))
    bad = Counter()
    for t, n in noncanonical_counts.items():
        for c in set(configs(t)):
            if c not in ok:
                bad[c] += n
    return {c for c, n in bad.items() if n >= min_count}


class ConstrainedPrior:
    """A prior with forbidden local configurations: at every node the
    original choice (reuse of a cached subtree or a fresh symbol) is
    conditioned on the node's symbol being allowed. Each choice is a proper
    distribution, so the prior is proper whenever it generates finite trees
    with probability one (checked with ``termination``)."""

    def __init__(self, base: Prior, forbidden):
        self.base = base
        self.name = base.name
        self.forbidden = frozenset(forbidden)
        self._mask = {}
        self._memo = [dict() for _ in base.snaps]

    def mask(self, pos):
        k = (pos.side, pos.anc[-1], pos.sib)
        m = self._mask.get(k)
        if m is None:
            m = np.array([(pos.side, pos.anc[-1], pos.sib, s) not in self.forbidden for s in tc.V], float)
            self._mask[k] = m
        return m

    def node_dist(self, i):
        nd = self.base.node_dist(i)
        mask = self.mask

        def f(pos):
            cached, fresh, sym = nd(pos)
            m = mask(pos)
            cached = [(T, p) for T, p in cached if m[tc.V.index(T[0])]]
            sym = sym * m
            z = sum(p for _, p in cached) + fresh * sym.sum()
            return [(T, p / z) for T, p in cached], fresh / z, sym
        return f

    def key(self, pos):
        return (self.base.key(pos), pos.side, pos.anc[-1], pos.sib)

    def _p(self, i, pos, T):
        """P'(T at pos) under snapshot i."""
        b = self.base
        s = b.snaps[i]
        m = self.mask(pos)
        w = tc.V.index(T[0])
        if not m[w]:
            return 0.0
        if b.kind == "adaptor":
            memo = self._memo[i]
            sk = b.spec.key(pos, None)
            mk = (sk, b.adapted(pos), pos.side, pos.anc[-1], pos.sib, T)
            if mk in memo:
                return memo[mk]
            dk = ("dist", sk, b.adapted(pos), pos.side, pos.anc[-1], pos.sib)
            if dk not in memo:
                cached, fresh, sym = s.node_dist(pos, None)
                z = sum(p for U, p in cached if m[tc.V.index(U[0])]) + fresh * float((sym * m).sum())
                memo[dk] = (dict(cached), fresh, sym, z)
            cached, fresh, sym, z = memo[dk]
            reuse = cached.get(T, 0.0)
            B = sym[w]
            for cp, Tc in zip(_kids_pos(pos, T), T[1:]):
                if B == 0:
                    break
                B *= self._p(i, cp, Tc)
            p = (reuse + fresh * B) / z
            memo[mk] = p
            return p
        v = s.vec(pos) if b.kind == "fnprior" else s.vec(b.spec.key(pos, None))
        p = v[w] / float((v * m).sum())
        for cp, Tc in zip(_kids_pos(pos, T), T[1:]):
            if p == 0:
                break
            p *= self._p(i, cp, Tc)
        return p

    def logp(self, T):
        v = []
        for i in range(len(self.base.snaps)):
            p = self._p(i, tc.ROOT, T)
            v.append(math.log(p) if p > 0 else -math.inf)
        return logmeanexp(v)

    def termination(self, i=0):
        return treecheck.termination(self.node_dist(i), self.key)

    def clear_memo(self):
        for d in self._memo:
            d.clear()


def _kids_pos(pos, T):
    if len(T) == 1:
        return []
    out = [tc.child_pos(pos, T[0], 0)]
    if len(T) == 3:
        out.append(tc.child_pos(pos, T[0], 1, T[1][0]))
    return out
