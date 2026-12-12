"""Air-gapped pluggable file storage backend with path traversal protection."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import Settings, get_settings

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to a safe basename without directory separators."""
    base = Path(filename).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.bin"


class StorageBackend(ABC):
    """Abstract storage interface for uploaded ETL files and generated artifacts."""

    @abstractmethod
    def save_bytes(self, relative_path: str, data: bytes) -> str:
        """Persist bytes at relative_path and return the stored relative key."""

    @abstractmethod
    def read_bytes(self, storage_path: str) -> bytes:
        """Read bytes for a previously stored relative key."""

    @abstractmethod
    def delete(self, storage_path: str) -> None:
        """Delete a stored object if it exists."""

    @abstractmethod
    def exists(self, storage_path: str) -> bool:
        """Check whether a stored object exists."""


class LocalStorageBackend(StorageBackend):
    """Cross-platform local filesystem storage rooted at a configured base directory."""

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir).expanduser().resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def base_dir(self) -> Path:
        """Return resolved root directory for stored files."""
        return self._base_dir

    def _resolve_safe_path(self, relative_path: str) -> Path:
        if not relative_path or relative_path.strip() == "":
            raise ValueError("Storage path must not be empty.")
        candidate_rel = Path(relative_path)
        if candidate_rel.is_absolute() or relative_path.startswith(("/", "\\")):
            raise ValueError("Absolute storage paths are forbidden.")
        resolved = (self._base_dir / candidate_rel).resolve()
        if not resolved.is_relative_to(self._base_dir):
            raise ValueError(f"Path traversal detected for storage path: {relative_path!r}")
        if resolved == self._base_dir:
            raise ValueError("Storage path cannot point to base directory itself.")
        return resolved

    def save_bytes(self, relative_path: str, data: bytes) -> str:
        target = self._resolve_safe_path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target.relative_to(self._base_dir).as_posix()

    def read_bytes(self, storage_path: str) -> bytes:
        target = self._resolve_safe_path(storage_path)
        if not target.is_file():
            raise FileNotFoundError(f"Stored file not found: {storage_path}")
        return target.read_bytes()

    def delete(self, storage_path: str) -> None:
        target = self._resolve_safe_path(storage_path)
        if target.is_file():
            target.unlink()

    def exists(self, storage_path: str) -> bool:
        target = self._resolve_safe_path(storage_path)
        return target.is_file()


def get_storage_backend(settings: Settings | None = None) -> StorageBackend:
    """Instantiate configured StorageBackend (defaults to LocalStorageBackend)."""
    cfg = settings if settings is not None else get_settings()
    return LocalStorageBackend(cfg.storage_dir)
