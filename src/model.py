"""One model that answers: will this vehicle complete a mission of H cycles?

Mission length H is an input, and the model is constrained so that a longer
mission can never look safer than a shorter one.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import FEATURES

MAX_MISSION = 120
SEED = 7


def expand(x, left, per_row=6, seed=SEED):
    """Pair each moment with random mission lengths and label: completed or not."""
    rng = np.random.default_rng(seed)
    h = rng.integers(1, MAX_MISSION + 1, size=(len(x), per_row))
    xx = np.column_stack([np.repeat(x, per_row, axis=0), h.ravel()])
    return xx, (left[:, None] >= h).ravel().astype(int)


def make_model(trees=160, leaves=12):
    return HistGradientBoostingClassifier(
        max_iter=trees, max_leaf_nodes=leaves, learning_rate=0.06,
        min_samples_leaf=300, l2_regularization=5.0, early_stopping=False,
        monotonic_cst=[0] * len(FEATURES) + [-1], random_state=SEED)


def fit(x, left):
    return make_model().fit(*expand(x, left))


def p_complete(model, x, h):
    x = np.atleast_2d(x)
    return model.predict_proba(np.column_stack([x, np.full(len(x), h)]))[:, 1]
