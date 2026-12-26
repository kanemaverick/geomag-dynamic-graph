"""Fixed model parameters shared by all four input views."""

from types import MappingProxyType

SKLEARN_VERSION = "1.6.1"

PARAMETERS = MappingProxyType({
    "loss": "log_loss",
    "learning_rate": 0.075,
    "max_iter": 56,
    "max_depth": 2,
    "max_leaf_nodes": 4,
    "min_samples_leaf": 96,
    "l2_regularization": 5.0,
    "max_features": 1.0,
    "max_bins": 128,
    "categorical_features": None,
    "early_stopping": False,
    "validation_fraction": None,
    "warm_start": False,
    "class_weight": None,
    "random_state": 42,
})
