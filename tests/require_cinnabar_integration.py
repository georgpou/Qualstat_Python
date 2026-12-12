"""Require the explicit Cinnabar integration test to run successfully."""

import sys
import unittest

# Import both backend dependencies before loading the optional integration test.
from cinnabar.femap import FEMap  # noqa: F401
from openff.units import unit  # noqa: F401

from tests.test_rbfe_to_abfe_reconstruction import HAS_CINNABAR


TEST_NAME = (
    "tests.test_rbfe_to_abfe_reconstruction."
    "RbfeToAbfeReconstructionTests."
    "test_explicit_cinnabar_backend_is_exercised_when_installed"
)


def main() -> int:
    """Run exactly the named backend test and reject skips or loader failures."""
    if not HAS_CINNABAR:
        print(
            "Cinnabar and openff.units imports did not enable the integration test.",
            file=sys.stderr,
        )
        return 1

    suite = unittest.defaultTestLoader.loadTestsFromName(TEST_NAME)
    if suite.countTestCases() != 1:
        print(
            f"Expected one integration test, found {suite.countTestCases()}.",
            file=sys.stderr,
        )
        return 1

    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != 1 or result.skipped:
        print(
            "The Cinnabar integration test must run exactly once without skips.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
