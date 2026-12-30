"""Pre-build the demo database (run at deploy build time so the free instance starts fast)."""
from __future__ import annotations

import sys

from .config import load_settings
from .service import Service


def main() -> int:
    s = load_settings()
    svc = Service(s)
    n = svc.seed_demo(force="--force" in sys.argv)
    print(f"seeded {n} demo plots into {s.db_path} (mode={svc.client.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
