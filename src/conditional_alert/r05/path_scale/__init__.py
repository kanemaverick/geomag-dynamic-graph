"""State-dependent scales for paired trajectories."""
from .core import (
    PENALTY, LOG_BOUND, TOLERANCE, QUERY_BATCH, STRIDE, ScaleFit, ScaledPaths,
    fit_scale, bounded_scale, standardize, direct_counts,
)
