import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("KOLLYWOOD_CORS_ORIGINS", "*")

from backend.app.main import app as _app

app = _app
