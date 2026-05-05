"""Train the second CNN variant with random degradation augmentation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cnn.train_cnn import main


if __name__ == "__main__":
    if "--augmentation" not in sys.argv:
        sys.argv.extend(["--augmentation", "random_degradation"])
    if "--out" not in sys.argv:
        sys.argv.extend(["--out", "results/cnn/full_image_augmented"])
    main()
