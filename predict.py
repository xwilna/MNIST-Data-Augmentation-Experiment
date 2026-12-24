"""Demo: load the trained model and predict a few MNIST test digits.

Train first (see README), then:
    python predict.py            # first 10 test images
    python predict.py --n 25
"""

import argparse
import importlib.util
import pathlib
import pickle
import sys

ROOT = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("main_module", ROOT / "MNIST-Data-Augmentation-Experiment.py")
mod = importlib.util.module_from_spec(_spec)
sys.modules["main_module"] = mod
_spec.loader.exec_module(mod)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    model_path = ROOT / "artifacts" / "model_augmented.pkl"
    if not model_path.exists():
        raise SystemExit(f"No trained model at {model_path}. "
                         "Run the training script first (see README).")
    with open(model_path, "rb") as fh:
        model = pickle.load(fh)

    _, _, x_test, y_test = mod.load_mnist()
    X = mod.flatten_scale(x_test[: args.n])
    preds = model.predict(X)
    for i, (true, pred) in enumerate(zip(y_test[: args.n], preds)):
        mark = "OK " if true == pred else "MISS"
        print(f"test[{i:3d}]  true={true}  predicted={pred}  {mark}")
    print(f"accuracy on these {args.n} images: "
          f"{(preds == y_test[: args.n]).mean():.2f}")


if __name__ == "__main__":
    main()
