import sys
from pathlib import Path

# Make `fathom` (python/fathom) and `planted` (this folder) importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
