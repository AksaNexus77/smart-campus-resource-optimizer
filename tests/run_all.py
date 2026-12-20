"""Run all unit tests and the end-to-end project self-check.

Usage:
    python tests/run_all.py
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
UNIT_MODULES = ("test_analytics", "test_core")


def main() -> int:
    sys.path.insert(0, str(TESTS_DIR))

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for module in UNIT_MODULES:
        suite.addTests(loader.loadTestsFromName(module))

    print("── Unit tests ────────────────────────────────────────────────────────", flush=True)
    unit_result = unittest.TextTestRunner(verbosity=2).run(suite)

    print("\n── End-to-end project self-check ─────────────────────────────────────", flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    integration = subprocess.run(
        [sys.executable, str(TESTS_DIR / "test_project.py")],
        cwd=ROOT,
        env=env,
        check=False,
    )

    if unit_result.wasSuccessful() and integration.returncode == 0:
        print("\n🎉  Unit tests and integration checks passed.")
        return 0
    print("\n❌  Test run failed — review the output above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
