"""Report classifier behavior on generated synthetic stress cases only."""

from __future__ import annotations

import json

from training.generate_dataset import generate_dataset
from training.train_models import _evaluate_classifier_stress


def evaluate_synthetic_classifier_stress() -> dict[str, object]:
    """Evaluate both classifiers on generated synthetic stress splits."""
    return _evaluate_classifier_stress(generate_dataset(seed=42))


def main() -> None:
    print(json.dumps(evaluate_synthetic_classifier_stress(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
