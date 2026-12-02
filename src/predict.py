"""CLI: python src/predict.py anh1.jpg [anh2.jpg ...]"""

import sys
from pathlib import Path

from PIL import Image

from predictor import ZooPredictor, describe

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    zp = ZooPredictor()
    for p in sys.argv[1:]:
        print(f"\n[{Path(p).name}]")
        print(describe(zp.predict(Image.open(p))))
