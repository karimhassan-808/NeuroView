"""Allow ``python -m neuroview``."""

from __future__ import annotations

from neuroview.main import main

if __name__ == "__main__":
    raise SystemExit(main())
