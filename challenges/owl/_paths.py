"""Make ``import owl`` work when an OWL entry point is run as a script."""

import sys
from pathlib import Path

CHALLENGES = Path(__file__).resolve().parents[1]
REPO = CHALLENGES.parent
if str(CHALLENGES) not in sys.path:
    sys.path.insert(0, str(CHALLENGES))
