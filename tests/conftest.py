import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # tests/reference.py


@pytest.fixture(autouse=True, scope="module")
def _free_jax_executables():
    """Drop JAX's compiled executables after every test module. With the adversarial tests the whole suite
    compiles the engine at many shapes in one process, and XLA's CPU JIT then failed intermittently
    ("Failed to materialize symbols") in a later module."""
    yield
    try:
        import jax
    except ImportError:
        return
    jax.clear_caches()
