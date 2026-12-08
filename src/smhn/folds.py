"""Patient-level repeated stratified cross-validation folds with a fixed seed (WP1, gate G1).

All models of the ladder are trained and scored on the same folds; tuning (penalty weights) happens in
inner folds of each training set only (nested validation).
"""
from __future__ import annotations

import numpy as np


def stratified_folds(labels, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Fold number (0..n_folds-1) for every patient, balanced within every label group."""
    labels = np.asarray(labels)
    fold = np.empty(len(labels), dtype=int)
    offset = 0
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        idx = idx[rng.permutation(len(idx))]
        fold[idx] = (np.arange(len(idx)) + offset) % n_folds
        offset += len(idx)               # rotate so small groups do not all land in fold 0
    return fold


def repeated_folds(labels, n_folds: int = 5, n_repeats: int = 10, seed: int = 20261208):
    """List of (repeat, fold, train_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n_repeats):
        f = stratified_folds(labels, n_folds, rng)
        for k in range(n_folds):
            out.append((r, k, np.flatnonzero(f != k), np.flatnonzero(f == k)))
    return out


def combined_labels(*cols) -> np.ndarray:
    """One label per patient from several columns (e.g. event status and stage), for stratification."""
    return np.array(["|".join(map(str, t)) for t in zip(*cols)])
