from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
ITERATIVE_METHODS = ROOT / "Iterative Methods"

for path in (ROOT, ITERATIVE_METHODS):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
