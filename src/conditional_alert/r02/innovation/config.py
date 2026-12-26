"""Feature positions and fixed numerical settings."""

CFG = {
    'primary': 'innovation',
    'arms': ['wind', 'coverage', 'raw', 'innovation_no_interaction', 'pseudo', 'innovation'],
    'w': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 35, 36, 37, 38],
    'm': [43, 44, 45, 46, 47, 48],
    's': [25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 39, 40, 41, 42],
    'ridge_mean_l2': 0.01,
    'response_scale': 2.0,
    'drive_slot': 36,
    'drive_scale': 2.0,
    'pseudo_seed': 42,
    'logistic_mean_l2': 0.0003,
    'gtol': 1e-08,
    'maxiter': 60,
    'chunk': 1024,
    'armijo': 0.0001,
    'halvings': 30,
    'min_positive_events': 5,
}
