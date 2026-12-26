"""Run the paired replay without a server, remote data or saved model files."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


SEED = 42
OFFSETS = (0, 0.25, 0.5, 0.75, 1.0)
ALPHA = 0.10


def split_rows(y, seed=SEED):
    """Keep reference/calibration and evaluation observations out of training."""
    train, other = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed
    )
    reference, test = train_test_split(
        other, test_size=0.5, stratify=y[other], random_state=seed + 1
    )
    return train, reference, test


def translate(x, offset):
    """Interpolate a fractional step right along each 8-cell row. Zero-fill at left."""
    if not 0 <= offset <= 1:
        raise ValueError("offset must be in [0, 1]")
    grid = np.asarray(x, dtype=float).reshape(-1, 8, 8)
    previous = np.zeros_like(grid)
    previous[:, :, 1:] = grid[:, :, :-1]
    return ((1 - offset) * grid + offset * previous).reshape(-1, 64)


def remap(y):
    """Simulate a downstream label dictionary error, leaving every input intact."""
    y = np.asarray(y)
    return np.where(y == 3, 8, np.where(y == 8, 3, y))


def domain_auc(reference, batch, seed=SEED):
    """Average test-fold AUROC for predicting source membership from features."""
    x = np.vstack((reference, batch))
    source = np.repeat([0, 1], [len(reference), len(batch)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(
        LogisticRegression(max_iter=1000), x, source, cv=cv, scoring="roc_auc"
    )
    return float(scores.mean())


def conformal_cutoff(proba, y, alpha=ALPHA):
    """Smallest included probability from the corrected nonconformity quantile."""
    if not 0 < alpha < 1 or len(y) == 0:
        raise ValueError("expected 0 < alpha < 1 and nonempty calibration data")
    k = ceil((len(y) + 1) * (1 - alpha))
    if k > len(y):
        return 0.0
    # k-th smallest 1-p is the k-th largest p. Sort p to avoid cancellation.
    return float(np.sort(proba[np.arange(len(y)), y])[-k])


def selective_metrics(p, truth, cutoff, threshold):
    """Separate the review policy from the conformal set coverage diagnostic."""
    pred = p.argmax(axis=1)
    correct = pred == truth
    accepted = p.max(axis=1) >= threshold
    included = p >= cutoff
    return {
        "accuracy": float(correct.mean()),
        "confidence": float(p.max(axis=1).mean()),
        "coverage": float(included[np.arange(len(truth)), truth].mean()),
        "mean_set_size": float(included.sum(axis=1).mean()),
        "accepted": int(accepted.sum()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "wrong_accepted": int((accepted & ~correct).sum()),
    }


@dataclass
class Lab:
    classifier: LogisticRegression
    reference: np.ndarray
    cutoff: float
    test: np.ndarray
    truth: np.ndarray
    ids: np.ndarray
    train_size: int

    def replay(self, offset):
        shifted = translate(self.test, offset)
        p = self.classifier.predict_proba(shifted)
        return {
            "offset": offset,
            "auc": domain_auc(self.reference, shifted),
            "pred": p.argmax(axis=1).tolist(),
            "conf": p.max(axis=1).tolist(),
            "sets": [np.flatnonzero(row >= self.cutoff).tolist() for row in p],
        }

    def report(self):
        return {
            "train": self.train_size, "reference": len(self.reference),
            "seed": SEED, "cutoff": self.cutoff, "alpha": ALPHA,
            "ids": self.ids.tolist(), "truth": self.truth.tolist(),
            "swapped": remap(self.truth).tolist(),
            "pixels": (self.test * 16).astype(int).tolist(),
            "runs": [self.replay(offset) for offset in OFFSETS],
        }


def fit():
    x, y = load_digits(return_X_y=True)
    x = x / 16.0
    train, ref, test = split_rows(y)
    model = LogisticRegression(C=8.0, max_iter=2000, tol=1e-7)
    model.fit(x[train], y[train])
    cutoff = conformal_cutoff(model.predict_proba(x[ref]), y[ref])
    return Lab(model, x[ref], cutoff, x[test], y[test], test, len(train))
