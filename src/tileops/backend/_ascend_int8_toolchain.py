"""Capabilities of the CANN SDK selected for the Ascend build."""

from pathlib import Path

from tilelang.env import EnvVar

# The compiler SDK may be installed separately from the running torch_npu/OPP stack.
_ASCEND_HOME = EnvVar("ASCEND_HOME_PATH", "")
_ASCEND_TOOLKIT_HOME = EnvVar("ASCEND_TOOLKIT_HOME", "")


def supports_int8_fixpipe_dequant() -> bool:
    """Return whether the selected SDK ships register-based Ascend C instructions.

    CANN 9.1 also declares the prequant intrinsic, but its dav-3510 implementation
    is a stub. The register-based instruction tree distinguishes the working SDK
    even when the installation is relocated. An unconfigured SDK uses the scale pass.
    """
    root = _ASCEND_HOME.get() or _ASCEND_TOOLKIT_HOME.get()
    return bool(root) and (Path(root) / "asc/impl/c_api/reg_base_impl").is_dir()
