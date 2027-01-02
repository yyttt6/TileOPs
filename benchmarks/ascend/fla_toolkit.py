"""Give FLA's Triton compiler a full CANN installation in split-SDK runs."""

import os
import platform
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path


def _has_metadata(root):
    if not root:
        return False
    arch = Path(root) / (platform.machine() + "-linux")
    return any(
        (arch / name).is_file()
        for name in ("ascend_toolkit_install.info", "ascend_all_cann_install.info")
    )


@contextmanager
def _compiler_paths(root):
    # Only the serial benchmark worker visits this block. Do not change the
    # TileLang compiler or unrelated environment variables after the FLA call.
    compiler = root + "/tools/bisheng_compiler"
    paths = {
        "ASCEND_HOME_PATH": root,
        "ASCEND_TOOLKIT_HOME": root,
        "BISHENG_HOME": compiler,
        "PATH": os.pathsep.join((root + "/bin", compiler + "/bin", os.environ.get("PATH", ""))),
    }
    before = {k: os.environ.get(k) for k in paths}
    try:
        os.environ.update(paths)
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def fla_toolkit(implementation):
    """Scope the toolkit switch to the comparison and keep private resets intact."""
    root = os.environ.get("ASCEND_RUNTIME_ROOT")
    if _has_metadata(os.environ.get("ASCEND_HOME_PATH")) or not _has_metadata(root):
        return implementation

    def run(*args):
        with _compiler_paths(root):
            return implementation.run(*args)

    return replace(implementation, run=run)
