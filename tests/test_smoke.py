import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "main_module", ROOT / "MNIST-Data-Augmentation-Experiment.py")
mod = importlib.util.module_from_spec(_spec)
sys.modules["main_module"] = mod
_spec.loader.exec_module(mod)

import numpy as np


def test_affine_identity():
    img = np.random.default_rng(0).random((28, 28)).astype(np.float32)
    out = mod.affine_transform(img, angle_deg=0, scale=1.0, dx=0, dy=0)
    assert np.allclose(out, img, atol=1e-5)


def test_affine_shift_moves_pixel():
    img = np.zeros((28, 28), np.float32)
    img[14, 14] = 1.0
    out = mod.affine_transform(img, dx=3, dy=-2)  # right 3, up 2
    assert np.unravel_index(np.argmax(out), out.shape) == (12, 17)


def test_augment_image_shape_and_range():
    img = np.random.default_rng(0).random((28, 28)).astype(np.float32)
    out = mod.augment_image(img, np.random.default_rng(1))
    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_augment_dataset_counts_and_labels():
    X = np.random.default_rng(0).random((10, 28, 28)).astype(np.float32)
    y = np.arange(10)
    X_aug, y_aug = mod.augment_dataset(X, y, copies=2, rng=np.random.default_rng(0))
    assert X_aug.shape == (30, 28, 28)
    assert sorted(y_aug.tolist()) == sorted(y.tolist() * 3)
