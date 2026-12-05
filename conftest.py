"""Make the repository root importable when pytest runs as a console script.

`pytest tests` does not put the working directory on `sys.path`; it inserts only
the first non-package directory above each test file, which is `tests/`. The
`python -m pytest` form hides the problem because `-m` prepends the working
directory. Without this file the console script fails with
`ModuleNotFoundError: No module named 'polyfold'` and exit code 2
("Interrupted: 1 error during collection").
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
