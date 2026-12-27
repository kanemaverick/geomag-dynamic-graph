"""Physical continuous risk score for Dst <= -50 nT onset (no station data).

features(D) returns [N, 6]; column 0 is the risk score (higher = more dangerous).
fit(X, Y) returns None: this is a fixed physical model, not a fitted classifier.
All features are computed independently per row from columns 0..23 (0 = hour t).
"""
import numpy as np

_TAU = 8.0       # ring-current decay time (h)
_BP = 7.26       # dynamic pressure coefficient (nT / sqrt(nPa))
_CP = 11.0       # dynamic pressure offset (nT)
_E0 = 0.5        # injection threshold (mV/m)
_KQ = 4.4        # injection coefficient (nT h^-1 per mV/m)
_THR = -50.0     # storm threshold (nT)
_SCALE = 8.0     # soft margin scale (nT)


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def features(D):
    dst = np.asarray(D["dst"], dtype=np.float64)
    bz = np.asarray(D["bz"], dtype=np.float64)
    speed = np.asarray(D["speed"], dtype=np.float64)
    pressure = np.asarray(D["pressure"], dtype=np.float64)

    # Broad physical bounds only; protects the score from extreme fill values.
    dst = np.clip(dst, -1000.0, 200.0)
    bz = np.clip(bz, -200.0, 200.0)
    speed = np.clip(speed, 0.0, 3000.0)
    pressure = np.clip(pressure, 0.0, 200.0)

    # Dynamic-pressure correction: Dst* = Dst - b*sqrt(P) + c.
    sqrt_p = np.sqrt(pressure)
    pcorr = _BP * sqrt_p - _CP
    dst_star = dst - pcorr

    # Solar-wind injection proxy: Q = -4.4*(V*Bs*1e-3 - 0.5), Bs = max(-Bz, 0).
    bs = np.maximum(-bz, 0.0)
    e_field = speed * bs * 1e-3
    q = -_KQ * np.maximum(e_field - _E0, 0.0)
    q_recent = 0.6 * q[:, 0] + 0.25 * q[:, 1] + 0.15 * q[:, 2]

    # Recent trend of pressure-corrected Dst (negative = ring current strengthening).
    trend = (dst_star[:, 0] - dst_star[:, 3]) / 3.0
    q_eff = q_recent + 0.5 * np.minimum(trend, 0.0)

    # Forecast Dst* at 1-3 h; convert back to observed Dst with current pressure.
    d0 = dst_star[:, 0]
    pc0 = pcorr[:, 0]
    pred = []
    for h in (1.0, 2.0, 3.0):
        decay = np.exp(-h / _TAU)
        pred.append(d0 * decay + q_eff * _TAU * (1.0 - decay) + pc0)
    min_pred = np.minimum(np.minimum(pred[0], pred[1]), pred[2])

    # Continuous risk score: logistic of the margin to the -50 nT threshold.
    score = _sigmoid((_THR - min_pred) / _SCALE)

    # Column 0 is the risk score; remaining columns are physical diagnostics.
    return np.column_stack([
        score,
        -q_recent / 50.0,
        -dst_star[:, 0] / 50.0,
        -min_pred / 50.0,
        -trend / 10.0,
        pc0 / 20.0,
    ])


def fit(X, Y):
    """Physical model: no training; X[:, 0] is the risk score."""
    return None
