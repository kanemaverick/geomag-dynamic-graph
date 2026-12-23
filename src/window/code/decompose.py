"""Arithmetic for two adjacent 12-sample windows. All pair masks are upper triangular."""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

EPS = 1e-12
EDGE = 0.7


def check(condition, message):
    if not condition:
        raise ValueError(message)


def graph(x, minimum, original):
    """Pairwise-deleted Pearson. Only original windows impose a station-level mask."""
    finite = np.isfinite(x)
    m = finite.astype(float)
    counts = m.sum(axis=0)
    mu = np.where(finite, x, 0.).sum(axis=0) / np.maximum(1, counts)
    z = np.where(finite, x-mu, 0.)
    # Direct reductions on the short time axis, without threaded BLAS kernels.
    n = np.einsum("ti,tj->ij", m, m)
    scale = np.maximum(1, n)
    sx = np.einsum("ti,tj->ij", z, m)
    ss = np.einsum("ti,tj->ij", z*z, m) - sx*sx / scale
    sp = np.einsum("ti,tj->ij", z, z) - sx*sx.T / scale
    ok = (ss > EPS*scale)
    if original:
        active = (counts >= minimum) & ((z*z).sum(axis=0) > EPS*counts)
        ok &= active[:, None]
    valid = np.triu((n >= minimum) & ok & ok.T, k=1)
    corr = sp / np.sqrt(np.maximum(ss*ss.T, 1e-300))
    return valid, valid & (corr >= EDGE)


def explicit_graph(x, minimum, original):
    """Independent direct centering on each pair's common samples for trigger audits."""
    size = x.shape[1]
    i, j = np.triu_indices(size, k=1)
    a, b = x[:, i], x[:, j]
    paired = np.isfinite(a) & np.isfinite(b)
    n = np.maximum(1, paired.sum(axis=0))
    def center(y):
        mean = np.where(paired, y, 0.).sum(axis=0) / n
        return np.where(paired, y-mean, 0.)
    a, b = center(a), center(b)
    aa, bb = (a*a).sum(axis=0), (b*b).sum(axis=0)
    keep = (n >= minimum) & (aa/n > EPS) & (bb/n > EPS)
    if original:
        active = np.array([len(y) >= minimum and np.var(y) > EPS
                           for col in x.T for y in [col[np.isfinite(col)]]])
        keep &= active[i] & active[j]
    valid = np.zeros((size, size), dtype=bool)
    valid[i, j] = keep
    edges = np.zeros_like(valid)
    edges[i, j] = keep & ((a*b).sum(axis=0) / np.sqrt(np.maximum(aa*bb, 1e-300)) >= EDGE)
    return valid, edges


def four_graphs(block, old=None, audit=False):
    """Rows are ΔH(t-12), ..., ΔH(t). Core and union never select extra pairs."""
    check(block.shape[0] == 13, "expected exactly 13 differences")
    views = [(block[:-1], 10, True), (block[1:], 10, True),
             (block[1:-1], 9, False), (block, 10, False)]
    graphs = [old if old is not None and k == 0 else graph(*view)
              for k, view in enumerate(views)]
    if audit:
        for k, view in enumerate(views):
            direct = explicit_graph(*view)
            check(all(np.array_equal(x, y) for x, y in zip(graphs[k], direct)),
                  f"disagreement on exact pair/edge masks for view {k}")
    return graphs


def counts(graphs):
    (u, eu), (v, ev), (core, e0), (union, euv) = graphs
    overlap = u & v
    shared = overlap & core & union
    num = np.count_nonzero
    return dict(p_old=num(u), e_old=num(eu), p_new=num(v), e_new=num(ev),
                p_intersection=num(overlap), drop_core=num(overlap & ~core),
                drop_union=num(overlap & ~union), p_shared=num(shared),
                e_u=num(eu & shared), e_v=num(ev & shared),
                e_0=num(e0 & shared), e_uv=num(euv & shared))


def terms(row):
    """Use integer edge counts for strict comparisons, even at exact half ties."""
    pu, pv, m = row["p_old"], row["p_new"], row["p_shared"]
    a, b = row["e_old"], row["e_new"]
    u, v, c, w = (row["e_"+key] for key in ("u", "v", "0", "uv"))
    check(0 < m <= row["p_intersection"] <= min(pu, pv), "invalid pair intersection")
    check(all(0 <= x <= m for x in (u, v, c, w)), "invalid shared edge count")
    check(0 <= a-u <= pu-m and 0 <= b-v <= pv-m, "invalid nonshared edges")
    i2 = (v-c) + (w-u)
    o2 = (c-u) + (v-w)
    j_num, j_den = b*pu-a*pv, pu*pv
    r_num = j_num*m-(v-u)*j_den
    check((i2+o2)*j_den + 2*r_num == 2*j_num*m, "integer identity")
    rho_old, rho_new = a/pu, b/pv
    j, i, o, r = rho_new-rho_old, i2/(2*m), o2/(2*m), r_num/(m*j_den)
    check(abs(j-i-o-r) < 1e-14, "floating identity")
    return dict(rho_old=rho_old, rho_new=rho_new, d_u=u/m, d_v=v/m, d_0=c/m, d_uv=w/m,
                J=j, I=i, O=o, R=r, I_gt_O=int(i2 > o2),
                I_gt_half=int(i2*j_den > j_num*m), O_gt_half=int(o2*j_den > j_num*m),
                abs_R_gt_half=int(2*abs(r_num) > j_num*m))
