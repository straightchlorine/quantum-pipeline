"""The scripts are not a package, so their folder goes on the import path."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / 'scripts'))
