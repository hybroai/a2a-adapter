"""Run the repository's offline A2A checks without requiring an editable install."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.e2e.runtime import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
