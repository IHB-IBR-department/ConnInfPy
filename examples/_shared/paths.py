"""Repository-local defaults for reproducible examples; independent of cwd."""
from pathlib import Path
import hashlib
import os

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"


def external_dataset_path(relative: str, legacy: Path) -> Path:
    """Select an existing external copy; the operator verifies it before migration."""
    root = os.environ.get("CONNINFPY_DATA")
    base = Path(root).expanduser() if root else Path.home() / ".cache" / "conninfpy" / "data"
    candidate = base / "datasets" / relative
    return candidate if candidate.exists() else legacy


def results_path(study: str, legacy: Path) -> Path:
    """Resolve an explicitly configured results root, or preserve legacy defaults."""
    root = os.environ.get("CONNINFPY_DATA")
    if root:
        return Path(root).expanduser() / "results" / study
    candidate = Path.home() / ".cache" / "conninfpy" / "data" / "results" / study
    return candidate if candidate.exists() else legacy


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_path(value: str | Path, config: Path) -> Path:
    """Resolve a YAML path against its containing directory, never cwd."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config.resolve().parent / path).resolve()
