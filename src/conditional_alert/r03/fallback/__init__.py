"""Fixed-offset station augmentation with an observable availability switch."""
from .core import (FitFailure, available_counts, no_station, fit_wind, fit_addition,
                   predict, switch, cooldown)

__all__ = ["FitFailure", "available_counts", "no_station", "fit_wind", "fit_addition",
           "predict", "switch", "cooldown"]
