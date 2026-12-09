import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent

# Prefer this worktree's sglang over any installed copy, and let topic tests
# import shared helpers placed directly under test/phala/.
for _p in (_HERE.parents[1] / "python", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
