from __future__ import annotations

from pathlib import Path
from typing import Any

from core.storage import read_json, write_json


DEFAULT_LAST_SUCCESSFUL_STEP = "created"


def load_metadata(document_folder: str | Path) -> dict[str, Any]:
    return read_json(Path(document_folder) / "metadata.json", default={})


def save_metadata(document_folder: str | Path, metadata: dict[str, Any]) -> None:
    write_json(Path(document_folder) / "metadata.json", metadata)


def update_metadata(document_folder: str | Path, updates: dict[str, Any]) -> dict[str, Any]:
    metadata = load_metadata(document_folder)
    metadata.update(updates)
    save_metadata(document_folder, metadata)
    return metadata


def mark_step_success(
    document_folder: str | Path,
    step_name: str,
    outputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = load_metadata(document_folder)
    steps = metadata.setdefault("steps", {})
    steps[step_name] = {
        "status": "success",
        "outputs": outputs or {},
    }
    metadata["last_successful_step"] = step_name
    save_metadata(document_folder, metadata)
    return metadata
