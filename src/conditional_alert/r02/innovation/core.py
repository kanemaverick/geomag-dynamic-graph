"""Conditional station innovations, expanding quarterly fits and damped Newton steps."""
import numpy as np

from .config import CFG

CONTEXT = CFG['w'] + CFG['m']
DRIVE = CONTEXT.index(CFG['drive_slot'])
ARMS = tuple(CFG['arms'])
PRIMARY = CFG['primary']
CHUNK = CFG['chunk']


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def targets(t, events):
    # First crossing in one or two future hours only. Zero-hour is not positive.
    e = np.r_[events, 10**8][np.searchsorted(events, t+1)]
    return np.where(e <= t+2, e, -1)


class Prior:
    """Ridge with one intercept and 35 covariates, each response has its own support."""
    def __init__(self):
        self.gram = np.zeros((14, 36, 36))
        self.rhs = np.zeros((14, 36))
        self.last = -1

    def update(self, x, s, valid, quarter):
        require(quarter > self.last, 'fit block order')
        self.last = int(quarter)
        # Group equal valid masks only to share a matrix product.
        for start in range(0, len(x), CHUNK):
            z = slice(start, start+CHUNK)
            groups = {}
            for j in range(14):
                groups.setdefault(valid[z, j].tobytes(), []).append(j)
            for cols in groups.values():
                ok = valid[z, cols[0]]
                if not ok.any():
                    continue
                a = np.column_stack((np.ones(int(ok.sum())), x[z][ok]))
                self.gram[cols] += a.T @ a
                self.rhs[cols] += (a.T @ s[z][ok][:, cols]).T

    def weights(self):
        coeff = np.zeros((36, 14))
        for j, g in enumerate(self.gram):
            n = g[0, 0]
            if n:
                penalty = np.diag(np.r_[0., np.full(35, CFG['ridge_mean_l2']*n)])
                coeff[:, j] = np.linalg.solve(g + penalty, self.rhs[j])
        require(np.isfinite(coeff).all(), 'nonfinite conditional coefficients')
        return coeff


def pseudo(year, t):
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([CFG['pseudo_seed'], int(year)])))
    return generator.standard_normal((int(t[-1])+1, 14))[t]


def new_rows(x49, valid, year, t, utc, *, state=None, frozen=None):
    """No label argument. One year of selected fit rows or all inference hours."""
    require((state is None) != (frozen is None), 'choose one prior')
    require(x49.shape == (len(t), 49) and valid.shape == (len(t), 14) and valid.dtype == bool,
            'bad model inputs')
    require(np.isfinite(x49).all() and (np.diff(t)>0).all(), 'input order or value')
    require(np.array_equal(utc, np.datetime64(str(year), 'h') + t.astype('timedelta64[h]')), 'UTC mismatch')
    # 0:35 common, 35:49 raw, 49:63 innovations, 63:77 pseudo. Label separate.
    out = np.empty((len(t), 77), dtype=np.float64)
    x = out[:, :35]
    x[:] = x49[:, CONTEXT]
    s = x49[:, CFG['s']]
    out[:, 35:49] = np.where(valid, s, 0.)
    out[:, 63:77] = np.where(valid, pseudo(year, t), 0.)
    block = utc.astype('datetime64[M]').astype(np.int64)//3
    for q in np.unique(block):
        a,b = np.searchsorted(block, [q,q+1])
        ix = slice(a,b)
        if state is not None:
            require(state.last < q, 'same or future quarter in prior')
            coeff = state.weights()
        else:
            coeff = frozen
        residual = s[ix] - (x[ix] @ coeff[1:] + coeff[0])
        out[ix, 49:63] = np.where(valid[ix], residual, 0.)
        if state is not None:
            state.update(x[ix], s[ix], valid[ix], q)
    return out


def design(rows, arm):
    """Intercept, W, M, saturated signal, driver interaction. All arms 64 slots."""
    require(arm in ARMS, 'unknown arm')
    z = np.zeros((len(rows), 64))
    z[:, 0] = 1.
    z[:, 1:30] = rows[:, :29]
    if arm == 'wind':
        return z
    z[:, 30:36] = rows[:, 29:35]
    if arm == 'coverage':
        return z
    start = {'raw':35, 'pseudo':63}.get(arm, 49)
    sat = np.tanh(rows[:, start:start+14] / CFG['response_scale'])
    z[:, 36:50] = sat
    if arm != 'innovation_no_interaction':
        g = np.tanh(np.maximum(rows[:, DRIVE], 0.) / CFG['drive_scale'])
        z[:, 50:64] = sat * g[:, None]
    return z


def sigmoid(u):
    return np.exp(-np.logaddexp(0., -u))


def objective(z, y, beta, derivatives=True):
    n = len(y)
    lam = CFG['logistic_mean_l2']
    loss = 0.
    grad = np.zeros(64)
    hess = np.zeros((64,64))
    for k in range(0,n,CHUNK):
        x = z[k:k+CHUNK]
        v = y[k:k+CHUNK]
        a = x @ beta
        loss += float((np.logaddexp(0.,a) - v*a).sum())
        if derivatives:
            p = sigmoid(a)
            grad += x.T @ (p-v)
            hess += x.T @ (x * (p*(1.-p))[:,None])
    loss = loss/n + lam/2 * float(beta[1:] @ beta[1:])
    if not derivatives:
        return loss
    grad /= n
    grad[1:] += lam*beta[1:]
    hess /= n
    hess[1:,1:] += np.eye(63)*lam
    return loss, grad, hess


def train(z, y, n_positive_events):
    require(n_positive_events >= CFG['min_positive_events'] and 0 < y.sum() < len(y), 'insufficient_events')
    require(z.shape == (len(y),64) and np.isin(y, [0,1]).all(), 'bad fit matrix')
    beta = np.zeros(64)
    p0 = float(y.mean())
    beta[0] = np.log(p0/(1.-p0))
    for i in range(CFG['maxiter']+1):
        loss, grad, hess = objective(z, y, beta)
        err = float(abs(grad).max())
        require(np.isfinite(loss+err), 'nonfinite objective')
        if err <= CFG['gtol']:
            return beta, dict(iterations=i, objective=loss, max_abs_grad=err)
        if i == CFG['maxiter']:
            break
        step = np.linalg.solve(hess, grad)
        for k in range(CFG['halvings']+1):
            alpha = 2.**(-k)
            candidate = beta-alpha*step
            if objective(z, y, candidate, False) <= loss - CFG['armijo']*alpha*(grad @ step):
                beta = candidate
                break
        else:
            raise ValueError('line_search_failed')
    raise ValueError('not_converged')


def predict(rows, arm, beta):
    score = np.empty(len(rows))
    for i in range(0,len(rows),CHUNK):
        score[i:i+CHUNK] = sigmoid(design(rows[i:i+CHUNK], arm) @ beta)
    require(np.isfinite(score).all() and (score>=0).all() and (score<=1).all(), 'bad probability')
    return score
