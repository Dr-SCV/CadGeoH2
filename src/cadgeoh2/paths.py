"""Environment-configurable path resolution for CadGeoH2."""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def get_bop_path() -> Path:
    return Path(os.environ.get("BOP_PATH", REPO_ROOT / "datasets"))


def get_h2_detr_dir() -> Path:
    return Path(os.environ.get("H2_DETR_DIR", REPO_ROOT / "third_party" / "H2-DETR"))


def get_bop_toolkit_dir() -> Path:
    return Path(os.environ.get("BOP_TOOLKIT_DIR", REPO_ROOT / "third_party" / "bop_toolkit"))


def get_cache_dir() -> Path:
    return Path(os.environ.get("CADGEOH2_CACHE_DIR", REPO_ROOT / "outputs" / "cache"))


def get_output_dir() -> Path:
    return Path(os.environ.get("CADGEOH2_OUTPUT_DIR", REPO_ROOT / "outputs"))


def resolve_sam_path(sam_model: str) -> str:
    """Resolve SAM checkpoint path, falling back to model name for Ultralytics auto-download."""
    p = Path(sam_model)
    if p.is_file():
        return str(p)
    sam_cache = os.environ.get("SAM_CACHE_DIR", "")
    if sam_cache:
        cached = Path(sam_cache) / sam_model
        if cached.is_file():
            return str(cached)
    return sam_model


def ensure_third_party_on_path(need_h2: bool = False, need_bop: bool = True) -> None:
    """Prepend configured third_party directories to sys.path when present."""
    dirs = []
    if need_bop:
        dirs.append(get_bop_toolkit_dir())
    if need_h2:
        dirs.append(get_h2_detr_dir())
    for d in dirs:
        if d.exists():
            d_str = str(d)
            if d_str not in sys.path:
                sys.path.insert(0, d_str)
