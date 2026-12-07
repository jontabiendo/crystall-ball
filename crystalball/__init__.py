"""Crystal Ball: price forecasting with calibrated uncertainty."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CB_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("CB_MODELS_DIR", ROOT / "models"))
