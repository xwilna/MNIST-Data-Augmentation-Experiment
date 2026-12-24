"""MNIST data-augmentation experiment: does augmentation help?

Two models with identical architecture and hyperparameters are trained on
the *same* original training images:

* **baseline**   -- the original images only;
* **augmented**  -- the originals plus two randomly transformed copies of
  each image (small rotation, scaling, translation and Gaussian noise,
  implemented in NumPy with bilinear interpolation).

Both are evaluated on the same held-out test subsample, so the only
difference is the augmented training data.  A deliberately small training
set is used, because augmentation matters most when data is scarce; exact
sizes are recorded in ``artifacts/metrics.json`` and in the README.

Data: canonical MNIST split (60,000 train / 10,000 test), downloaded once
as ``mnist.npz`` and cached outside the repository.

Usage:
    python MNIST-Data-Augmentation-Experiment.py
    python MNIST-Data-Augmentation-Experiment.py --train-size 6000 --copies 3
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
ROOT = Path(__file__).resolve().parent


def load_mnist(cache_dir: str | Path | None = None):
    """Download (once) and load MNIST. Returns uint8 images and int labels."""
    cache = Path(
        cache_dir or os.environ.get("MNIST_DATA_HOME", Path.home() / ".cache" / "mnist")
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "mnist.npz"
    if not path.exists():
        print(f"Downloading MNIST to {path} ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def subsample(X, y, n, rng):
    idx = rng.permutation(len(X))[:n]
    return X[idx], y[idx]


def flatten_scale(X):
    """uint8 (N, 28, 28) -> float32 (N, 784) in [0, 1] (used by predict.py)."""
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


# --------------------------------------------------------------------------
# Augmentation (NumPy only)
# --------------------------------------------------------------------------
def affine_transform(image, angle_deg=0.0, scale=1.0, dx=0.0, dy=0.0):
    """Rotate/scale/translate a 2-D float image with bilinear interpolation.

    Positive ``dx`` moves the digit right, positive ``dy`` moves it down.
    Pixels that map outside the image are filled with 0 (background).
    """
    h, w = image.shape
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta) / scale, np.sin(theta) / scale
    # Inverse mapping: for each output pixel, where did it come from?
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    xs_c, ys_c = xs - (w - 1) / 2 - dx, ys - (h - 1) / 2 - dy
    src_x = cos_t * xs_c + sin_t * ys_c + (w - 1) / 2
    src_y = -sin_t * xs_c + cos_t * ys_c + (h - 1) / 2
    x0, y0 = np.floor(src_x).astype(int), np.floor(src_y).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    wx, wy = src_x - x0, src_y - y0

    def sample(xx, yy):
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        return np.where(valid, image[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0.0)

    return (
        sample(x0, y0) * (1 - wx) * (1 - wy)
        + sample(x1, y0) * wx * (1 - wy)
        + sample(x0, y1) * (1 - wx) * wy
        + sample(x1, y1) * wx * wy
    ).astype(np.float32)


def augment_image(image, rng, max_angle=12.0, max_shift=2.0,
                  scale_range=(0.9, 1.1), noise_std=0.05):
    """One randomly transformed copy of a float image in [0, 1]."""
    out = affine_transform(
        image,
        angle_deg=rng.uniform(-max_angle, max_angle),
        scale=rng.uniform(*scale_range),
        dx=rng.uniform(-max_shift, max_shift),
        dy=rng.uniform(-max_shift, max_shift),
    )
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, image.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def augment_dataset(X, y, copies, rng):
    """Originals plus ``copies`` augmented copies of each image.

    X: float32 (N, 28, 28) in [0, 1]. Returns (X_all, y_all) shuffled.
    """
    parts, labels = [X], [y]
    for _ in range(copies):
        parts.append(np.stack([augment_image(img, rng) for img in X]))
        labels.append(y)
    X_all = np.concatenate(parts)
    y_all = np.concatenate(labels)
    order = rng.permutation(len(X_all))
    return X_all[order], y_all[order]


def build_model(seed=42):
    """Same model/hyperparameters for both arms of the experiment."""
    return MLPClassifier(
        hidden_layer_sizes=(128,), activation="relu", solver="adam",
        alpha=1e-3, batch_size=128, learning_rate_init=1e-3,
        max_iter=30, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=5, random_state=seed,
    )


def run_arm(name, X_train, y_train, X_test, y_test, seed):
    model = build_model(seed=seed)
    start = time.time()
    model.fit(X_train.reshape(len(X_train), -1), y_train)
    runtime = time.time() - start
    acc = float(accuracy_score(y_test, model.predict(X_test.reshape(len(X_test), -1))))
    print(f"{name}: train={len(X_train)}  epochs={model.n_iter_}"
          f"  test accuracy={acc:.4f}  runtime={runtime:.1f}s")
    return model, {
        "train_size": int(len(X_train)), "epochs_run": int(model.n_iter_),
        "test_accuracy": round(acc, 4), "runtime_seconds": round(runtime, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-size", type=int, default=4000,
                        help="number of original training images")
    parser.add_argument("--copies", type=int, default=2,
                        help="augmented copies per original image")
    parser.add_argument("--test-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = load_mnist()
    X_tr_raw, y_tr = subsample(x_train, y_train, args.train_size, rng)
    X_te_raw, y_te = subsample(x_test, y_test, args.test_size, rng)
    X_tr = X_tr_raw.astype(np.float32) / 255.0
    X_te = X_te_raw.astype(np.float32) / 255.0
    y_tr, y_te = y_tr.astype(int), y_te.astype(int)
    print(f"originals={len(X_tr)}  augmented copies per image={args.copies}"
          f"  test={len(X_te)}  (subsampled from 60,000 / 10,000)")

    _, baseline = run_arm("baseline ", X_tr, y_tr, X_te, y_te, args.seed)

    start = time.time()
    X_aug, y_aug = augment_dataset(X_tr, y_tr, args.copies, rng)
    print(f"augmentation generated {len(X_aug)} images in {time.time() - start:.1f}s")
    aug_model, augmented = run_arm("augmented", X_aug, y_aug, X_te, y_te, args.seed)

    delta = augmented["test_accuracy"] - baseline["test_accuracy"]
    print(f"augmentation effect: {delta:+.4f} test accuracy")

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with open(artifacts / "model_augmented.pkl", "wb") as fh:
        pickle.dump(aug_model, fh)
    metrics = {
        "experiment": "MLP 784-128-10 trained with vs without data augmentation; "
                      "same originals, same hyperparameters, same test set",
        "augmentation": "per copy: rotation U(-12,12) deg, scale U(0.9,1.1), "
                        "shift U(-2,2) px, Gaussian noise sigma=0.05 (NumPy bilinear)",
        "dataset": "MNIST canonical split (60,000 train / 10,000 test), subsampled as below",
        "original_train_size": int(len(X_tr)), "copies_per_image": args.copies,
        "test_size": int(len(X_te)), "seed": args.seed,
        "baseline": baseline, "augmented": augmented,
        "accuracy_delta_augmented_minus_baseline": round(delta, 4),
    }
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {artifacts / 'metrics.json'} and model_augmented.pkl")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 6, figsize=(9, 3.2))
        demo_rng = np.random.default_rng(0)
        for col in range(6):
            axes[0, col].imshow(X_tr[col], cmap="gray"); axes[0, col].axis("off")
            axes[0, col].set_title(str(y_tr[col]))
            axes[1, col].imshow(augment_image(X_tr[col], demo_rng), cmap="gray")
            axes[1, col].axis("off")
        axes[0, 0].set_ylabel("original"); axes[1, 0].set_ylabel("augmented")
        fig.suptitle("Original vs augmented MNIST digits")
        fig.tight_layout(); fig.savefig(artifacts / "augmentation_examples.png", dpi=120)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["baseline", "augmented"],
               [baseline["test_accuracy"], augmented["test_accuracy"]],
               color=["#888888", "#2a7f62"])
        ax.set_ylabel("test accuracy"); ax.set_ylim(0.9, 1.0); ax.grid(axis="y", alpha=0.3)
        ax.set_title("Effect of data augmentation")
        fig.tight_layout(); fig.savefig(artifacts / "comparison.png", dpi=120)
    except ImportError:
        print("matplotlib not installed; skipping plots")


if __name__ == "__main__":
    main()
