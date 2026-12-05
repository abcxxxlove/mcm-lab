"""Exact distribution of the frozen anchored event under deterministic point dynamics."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from batch5.events import End, Target, label_future
from batch5.labels import eligibility
from batch8b.portable import score_graph
from runtime_platform import compile_shared


@lru_cache
def native():
    tmp = TemporaryDirectory(prefix="tennis p12 ", ignore_cleanup_errors=True)
    root = Path(tmp.name)
    source = root / "src" / "exact.cc"
    source.parent.mkdir()
    # Runtime compiler stages an ASCII file name on Windows. Embed the exact
    # verified r3 primitives so compiler include paths never cross that boundary.
    from batch5 import pointfit
    common = Path(pointfit.__file__).with_name("path.cc").read_bytes()
    source.write_bytes(common + b"\n" + Path(__file__).with_suffix(".cc").read_bytes())
    build = root / "build"
    build.mkdir()
    dll = ct.CDLL(str(compile_shared(source, build, "p12_exact")))
    fun = dll.p12_exact_batch
    i, p = ct.c_int, ct.c_void_p
    fun.argtypes = [i, p, p, i] + [p]*13 + [ct.c_double] + [i]*7 + [p, p]
    fun.restype = None
    return fun, dll, tmp


def _validate(prefix, t, horizon, enforce_issuance):
    g = prefix.game
    if not 1 <= horizon <= 10 or len(t) == 0 or np.any((t < 1) | (t > len(g.y))):
        raise ValueError("Origins or horizon outside exact solver contract.")
    d = np.array([g.states[i-1].confirmed for i in t], dtype=np.int32)
    if np.any(abs(d) != 1) or np.any(g.position[t] < 0):
        raise ValueError("Unconfirmed or closed origin.")
    if enforce_issuance:
        for i in t:
            if eligibility("anchor", g.states[i-1], g.sign[i-1], True, horizon, g.cfg[-1]):
                raise ValueError(f"Unpublishable anchored origin {i}")
    return d


def distribution(prefix, origins, horizon=10, *, enforce_issuance=True):
    """Return row-wise probabilities, coverage, conditional risk, support and leaf counts."""
    start = perf_counter()
    g, s = prefix.game, prefix.spec
    t = np.ascontiguousarray(origins, np.int32)
    if np.asarray(origins).ndim!=1 or not np.array_equal(t,origins):
        raise ValueError("Origins must be integer-valued one-dimensional indices.")
    d = _validate(prefix, t, horizon, enforce_issuance)
    _, arcs, _, servers, breakers, _ = score_graph(g.rule)
    ip = [np.ascontiguousarray(a, dtype=np.int32)
          for a in (g.position, g.y, g.s, g.streak, g.breaks)]
    fp = [np.ascontiguousarray(a, dtype=float) for a in (prefix.resid, prefix.m)]
    graph = [np.ascontiguousarray(a, dtype=np.int32) for a in (arcs, servers, breakers)]
    logits = [np.ascontiguousarray(a, dtype=float) for a in (prefix.offset, g.base, prefix.theta)]
    mass = np.empty((len(t), 4))
    tree = np.empty((len(t), 7), dtype=np.int32)
    ptr = lambda a: a.ctypes.data
    native()[0](len(t), ptr(t), ptr(d), horizon, *[ptr(a) for a in (*ip, *fp, *graph, *logits)],
                s.phi, s.length, s.family, s.events, *g.cfg, ptr(mass), ptr(tree))
    p = mass[:, :3]
    leaves = tree[:, :3]
    support = leaves > 0
    model_support = tree[:, 3:6] > 0
    if (not np.isfinite(p).all() or np.min(p) < 0 or np.any(model_support != (p > 0))
            or not np.allclose(p.sum(1), 1., atol=3e-13, rtol=0)):
        raise ArithmeticError("Probability mass loss or reachable underflow.")
    p = p/p.sum(1,keepdims=True)
    known = p[:, :2].sum(1)
    q = np.where(p[:,2]==0.,1.,np.minimum(known,1.))
    r = np.divide(p[:, 0], known, out=np.full(len(q), np.nan), where=known > 0)
    return dict(p=p, q=q, r=r, support=support, model_support=model_support, leaves=leaves,
                terminal=mass[:, 3], terminal_leaves=tree[:, 6],
                elapsed=perf_counter()-start)


def reference(prefix, origin, horizon):
    """Reviewed Python DFS. Lists and canonical label semantics give an independent oracle."""
    g, s = prefix.game, prefix.spec
    _validate(prefix, np.asarray([origin]), horizon, False)
    _, arcs, _, servers, breaks, _ = score_graph(g.rule)
    window, minimum, tau, run = g.cfg
    state = g.states[origin-1]
    # The canonical API needs horizon >= run. Tiny trees use the same
    # classifier with an artificially extended no-op suffix.
    target = Target(g.key, "anchor", "observed", "P12-reference", origin,
                    state.confirmed, max(horizon, run), run)
    summary = np.zeros(3)
    count = np.zeros(3, dtype=int)
    cats = ("event", "no_event", "unknown")

    def visit(pos, y, srv, rr, bc, streak, m, signs, tallies, w):
        if len(signs) == horizon or pos < 0:
            end = End.NORMAL if pos < 0 or horizon < run else End.HORIZON
            klass = cats.index(str(label_future(target, state, signs, end).status))
            summary[klass] += w
            count[klass] += 1
            return
        for outcome in (0, 1):
            y1, srv1 = (y+[outcome])[-window:], (srv+[servers[pos]])[-window:]
            a = srv1.count(0)
            b = len(srv1)-a
            c = sum(v for v, j in zip(y1, srv1) if j == 0)
            d = sum(y1)-c
            v = 100*(c*b+d*a-a*b)
            sign = None if a+b < window or min(a,b) < minimum else int(v >= tau*a*b)-int(v <= -tau*a*b)
            eta = prefix.offset[pos]+m
            m1, rr1, bc1, st = m, rr, bc, streak
            t1=tallies.copy()
            if s.family == 4:
                j=servers[pos]
                k=prefix.theta[5]
                q=(k*expit(g.base[pos])+tallies[1,j])/(k+tallies[0,j])
                eta=logit(q)+prefix.offset[pos]-g.base[pos]
                t1[0,j]+=1
                t1[1,j]+=outcome
            elif s.family >= 0:
                base = g.base if s.family in (2,3) else prefix.offset
                rr1 = (rr+[outcome-expit(base[pos])])[-max(s.length,40):]
                if s.family == 3:
                    m1 = prefix.theta[5]*np.mean(rr1[-10:])
                    if len(rr1) == 40:
                        m1 += prefix.theta[6]*np.mean(rr1[:-10])
                else:
                    d1 = 2*outcome-1
                    st = np.clip(streak+d1,-5,5) if streak*d1 > 0 else d1
                    bc1 = (bc+[d1 if breaks[pos] == d1 else 0])[-10:]
                    m1 = s.phi*m+prefix.theta[5]*np.mean(rr1[-s.length:])
                    if s.events:
                        m1 += prefix.theta[6]*st+prefix.theta[7]*np.mean(bc1)
            visit(arcs[pos,1-outcome], y1,srv1,rr1,bc1,st,m1,signs+[sign],t1,
                  w*expit(eta if outcome else -eta))

    t = origin
    visit(g.position[t], list(g.y[max(0,t-window):t]), list(g.s[max(0,t-window):t]),
          list(prefix.resid[max(0,t-40):t]), list(g.breaks[max(0,t-10):t]),
          g.streak[t-1], prefix.m[t], [],
          np.array([[sum(g.s[:t]==j) for j in (0,1)],
                    [sum(g.y[:t][g.s[:t]==j]) for j in (0,1)]]), 1.)
    return summary, count
