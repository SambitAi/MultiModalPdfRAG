from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core.metadata import load_metadata, mark_step_success, save_metadata
from core.paths import build_formulas_dir, ensure_directory, slugify_filename
from core.storage import read_text, write_json

_MATH_RE = re.compile(r"[=<>≤≥∑∏∫√±×÷∞≠≈αβγδθλμπσΔΩ]")
_IMAGE_REF_FULL_RE = re.compile(r"!\[[^\]]*\]\(images/[^)]+\)")


def _is_formula_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _MATH_RE.search(stripped):
        return True
    non_alpha = sum(1 for c in stripped if not c.isalpha() and not c.isspace())
    return (non_alpha / max(len(stripped), 1)) > 0.40


def _extract_formulas(lines: list[str]) -> list[tuple[str, int, int]]:
    formulas: list[tuple[str, int, int]] = []
    current: list[str] = []
    start_idx = -1
    for i, line in enumerate(lines):
        if _is_formula_line(line):
            if not current:
                start_idx = i
            current.append(line)
        else:
            if current:
                formulas.append(("\n".join(current), start_idx, i - 1))
                current = []
                start_idx = -1
    if current:
        formulas.append(("\n".join(current), start_idx, len(lines) - 1))
    return formulas


def _context_around(
    lines: list[str], start: int, end: int, max_lines: int = 3
) -> tuple[str | None, str | None]:
    def _is_prose(s: str) -> bool:
        return bool(s) and not s.startswith("#") and not _IMAGE_REF_FULL_RE.search(s)

    prev_parts: list[str] = []
    for k in range(start - 1, -1, -1):
        s = lines[k].strip()
        if s.startswith("#"):
            break
        if _is_prose(s):
            prev_parts.append(s)
            if len(prev_parts) >= max_lines:
                break

    next_parts: list[str] = []
    for k in range(end + 1, len(lines)):
        s = lines[k].strip()
        if s.startswith("#"):
            break
        if _is_prose(s):
            next_parts.append(s)
            if len(next_parts) >= max_lines:
                break

    return (
        " ".join(reversed(prev_parts)) if prev_parts else None,
        " ".join(next_parts) if next_parts else None,
    )


def run(markdown_path: str | Path, document_folder: str | Path) -> list[str]:
    markdown_path = Path(markdown_path)
    document_folder = Path(document_folder)
    text = read_text(markdown_path)
    lines = text.split("\n")

    formulas_dir = ensure_directory(build_formulas_dir(document_folder)).resolve()
    doc_slug = slugify_filename(load_metadata(document_folder)["document_name"])

    txt_paths: list[str] = []
    formula_index: dict[str, Any] = {}

    for f_idx, (formula_text, f_start, f_end) in enumerate(_extract_formulas(lines), start=1):
        name = f"{doc_slug}_formula_{f_idx}"
        fpath = (formulas_dir / f"{name}.txt").resolve()
        fpath.write_text(formula_text, encoding="utf-8")
        txt_paths.append(str(fpath))
        prev_text, next_text = _context_around(lines, f_start, f_end)
        formula_index[name] = {
            "txt_path": str(fpath),
            "start_line": f_start,
            "end_line": f_end,
            "prev_text": prev_text,
            "next_text": next_text,
        }

    if formula_index:
        write_json(formulas_dir / "index.json", formula_index)

    metadata = load_metadata(document_folder)
    metadata["formula_paths"] = txt_paths
    metadata["formulas_dir"] = str(formulas_dir)
    save_metadata(document_folder, metadata)
    mark_step_success(document_folder, "extract_formulas", {
        "total_formulas": len(txt_paths),
        "formulas_dir": str(formulas_dir),
    })
    return txt_paths
