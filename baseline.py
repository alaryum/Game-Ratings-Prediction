"""A NumPy baseline with identical tag sets kept on the same side of the split."""

from pathlib import Path

import numpy as np


def load(folder: Path):
    x = np.load(folder / "input.npy", allow_pickle=False)
    y = np.load(folder / "output.npy", allow_pickle=False)
    if x.ndim != 2 or y.shape not in ((len(x),), (len(x), 1)):
        raise ValueError("Expected one rating per row of the feature matrix")
    if not np.isfinite(y).all() or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected finite ratings and binary tag indicators")
    return x.astype(float, copy=False), y.reshape(-1).astype(float, copy=False)


def held_out(x, *, seed=11, fraction=0.15):
    """Return a test mask, sampling combinations instead of individual games."""
    if not 0 < fraction < 1:
        raise ValueError("Expected a fraction between zero and one")
    groups, ids = np.unique(
        np.packbits(x.astype(bool), axis=1), axis=0, return_inverse=True
    )
    if len(groups) < 2:
        raise ValueError("Need at least two distinct tag sets")
    n = min(len(groups) - 1, max(1, round(fraction * len(groups))))
    chosen = np.random.default_rng(seed).permutation(len(groups))[:n]
    return np.isin(ids.reshape(-1), chosen)


def ridge(train_x, train_y, test_x, *, penalty=10.0):
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Regularization must be finite and positive")
    center = train_x.mean(0)
    features = train_x - center
    target = train_y.mean()
    gram = features.T @ features + penalty * np.eye(features.shape[1])
    weight = np.linalg.solve(gram, features.T @ (train_y - target))
    return target + (test_x - center) @ weight


def metrics(truth, prediction):
    if truth.ndim != 1 or truth.shape != prediction.shape or not len(truth):
        raise ValueError("Expected matching nonempty vectors")
    error = np.abs(truth - prediction)
    return error.mean(), np.mean(error <= 5)


def main():
    x, y = load(Path(__file__).parent)
    test = held_out(x)
    train = ~test
    estimates = {
        "Train mean": np.full(test.sum(), y[train].mean()),
        "Tag ridge": ridge(x[train], y[train], x[test]),
    }
    print(f"{len(x)} rows, {x.shape[1]} tags, {test.sum()} held-out rows")
    for name, pred in estimates.items():
        error, within = metrics(y[test], pred)
        print(f"{name:10s} | MAE {error:.2f} | within five points {within:.1%}")


if __name__ == "__main__":
    main()
