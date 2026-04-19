from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.metadata import load_metadata, mark_step_success, save_metadata
from core.paths import (
    build_chunk_name,
    build_formulas_dir,
    build_images_dir,
    build_section_path,
    build_tables_dir,
    ensure_directory,
    slugify_filename,
    slugify_heading,
)
from core.storage import read_text, write_json, write_text

# ── Patterns ────────────────────────────────────────────────────────────────

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_ROW_RE = re.compile(r"^[\s|:\-]+$")
_MATH_RE = re.compile(r"[=<>≤≥∑∏∫√±×÷∞≠≈αβγδθλμπσΔΩ]")
_IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\((images/[^)]+)\)")
_CAPTION_START_RE = re.compile(
    r"^(Figure|Fig\.|Diagram|Chart|Exhibit|Plate|Table)\b", re.IGNORECASE
)
_PAGE_IN_NAME_RE = re.compile(r"_page_(\d+)_img_\d+")


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class _Section:
    level: int
    heading_text: str
    lines: list[str] = field(default_factory=list)
    children: list["_Section"] = field(default_factory=list)


@dataclass
class _ChunkCandidate:
    h1: str | None
    h2: str | None
    h3: str | None
    text: str
    section_level: int


# ── Heading parser ───────────────────────────────────────────────────────────

def _parse_sections(markdown_text: str) -> tuple[list[str], list[_Section]]:
    root_lines: list[str] = []
    sections: list[_Section] = []
    current_h1: _Section | None = None
    current_h2: _Section | None = None
    current_h3: _Section | None = None

    for line in markdown_text.splitlines():
        m = _HEADING_RE.match(line)
        if not m:
            if current_h3:
                current_h3.lines.append(line)
            elif current_h2:
                current_h2.lines.append(line)
            elif current_h1:
                current_h1.lines.append(line)
            else:
                root_lines.append(line)
            continue

        level = len(m.group(1))
        text = m.group(2).strip()

        if level == 1:
            current_h1 = _Section(level=1, heading_text=text)
            current_h2 = None
            current_h3 = None
            sections.append(current_h1)
        elif level == 2:
            current_h2 = _Section(level=2, heading_text=text)
            current_h3 = None
            if current_h1:
                current_h1.children.append(current_h2)
            else:
                sections.append(current_h2)
        else:
            current_h3 = _Section(level=3, heading_text=text)
            if current_h2:
                current_h2.children.append(current_h3)
            elif current_h1:
                current_h1.children.append(current_h3)
            else:
                sections.append(current_h3)

    return root_lines, sections


# ── Tree flattener ───────────────────────────────────────────────────────────

def _flatten(
    section: _Section,
    parent_h1: str | None = None,
    parent_h2: str | None = None,
) -> list[_ChunkCandidate]:
    h1 = parent_h1
    h2 = parent_h2
    h3: str | None = None

    if section.level == 1:
        h1 = section.heading_text
    elif section.level == 2:
        h2 = section.heading_text
    elif section.level == 3:
        h3 = section.heading_text

    own_body = "\n".join(section.lines).strip()
    heading_line = "#" * section.level + " " + section.heading_text
    results: list[_ChunkCandidate] = []

    if section.children:
        if own_body:
            preamble = heading_line + "\n\n" + own_body
            results.append(_ChunkCandidate(h1, h2, h3, preamble, section.level))
        for child in section.children:
            results.extend(_flatten(child, h1, h2))
    else:
        full_text = heading_line + ("\n\n" + own_body if own_body else "")
        results.append(_ChunkCandidate(h1, h2, h3, full_text, section.level))

    return results


# ── Part splitter ────────────────────────────────────────────────────────────

def _split_into_parts(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    # Try to split at paragraph boundaries first
    paragraphs = re.split(r"\n\n+", text)
    parts: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current += "\n\n" + para
        else:
            if current:
                parts.append(current.strip())
            current = para
    if current.strip():
        parts.append(current.strip())

    # If any paragraph itself exceeds chunk_size, fall back to char-count split
    final: list[str] = []
    for part in parts:
        if len(part) <= chunk_size:
            final.append(part)
        else:
            start = 0
            while start < len(part):
                end = min(start + chunk_size, len(part))
                final.append(part[start:end].strip())
                if end >= len(part):
                    break
                start = max(end - chunk_overlap, 0)
    return [p for p in final if p]


# ── Table extraction ─────────────────────────────────────────────────────────

def _extract_tables(text: str) -> tuple[str, list[list[str]]]:
    lines = text.split("\n")
    tables: list[list[str]] = []
    current: list[str] = []

    for line in lines:
        if _TABLE_LINE_RE.match(line):
            current.append(line)
        else:
            if current:
                tables.append(current)
                current = []
    if current:
        tables.append(current)

    return text, tables  # text returned unchanged


def _pipe_table_to_csv(table_lines: list[str]) -> str:
    rows = []
    for line in table_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if _SEP_ROW_RE.match(line.strip().replace("|", "").replace("-", "").replace(":", "")):
            continue
        rows.append(cells)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    return buf.getvalue()


# ── Formula extraction ───────────────────────────────────────────────────────

def _is_formula_line(line: str) -> bool:
    if _MATH_RE.search(line):
        return True
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    non_alpha = sum(1 for c in stripped if not c.isalpha() and not c.isspace())
    return (non_alpha / max(len(stripped), 1)) > 0.40


def _extract_formulas(text: str) -> tuple[str, list[str]]:
    lines = text.split("\n")
    formulas: list[str] = []
    current: list[str] = []

    for line in lines:
        if _is_formula_line(line):
            current.append(line)
        else:
            if current:
                formulas.append("\n".join(current))
                current = []
    if current:
        formulas.append("\n".join(current))

    return text, formulas  # text returned unchanged


# ── Image info extraction ─────────────────────────────────────────────────────

def _extract_image_info(
    text: str, document_folder: Path
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        for ref in _IMAGE_REF_RE.findall(line):
            abs_path = str(document_folder / ref)
            # Look at the next non-empty line for a caption
            caption: str | None = None
            for j in range(i + 1, min(i + 4, len(lines))):
                next_line = lines[j].strip()
                if not next_line:
                    continue
                if next_line.startswith("#") or next_line.startswith("|"):
                    break
                if len(next_line) <= 200:
                    caption = next_line
                break
            page_m = _PAGE_IN_NAME_RE.search(ref)
            page = int(page_m.group(1)) if page_m else 0
            results.append({"abs_path": abs_path, "caption": caption, "page": page, "ref": ref})
    return results


# ── Main run ─────────────────────────────────────────────────────────────────

def run(
    input_markdown_path: str | Path,
    output_chunks_dir: str | Path,
    document_folder: str | Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    document_folder = Path(document_folder)
    markdown_text = read_text(input_markdown_path)
    chunks_dir = ensure_directory(output_chunks_dir)
    tables_dir = ensure_directory(build_tables_dir(document_folder))
    formulas_dir = ensure_directory(build_formulas_dir(document_folder))
    images_dir = build_images_dir(document_folder)

    metadata = load_metadata(document_folder)
    document_name = metadata["document_name"]
    doc_slug = slugify_filename(document_name)

    # Parse markdown into section tree, then flatten to candidates
    root_lines, sections = _parse_sections(markdown_text)
    candidates: list[_ChunkCandidate] = []

    # Preamble before first heading
    root_text = "\n".join(root_lines).strip()
    if root_text:
        candidates.append(_ChunkCandidate(None, None, None, root_text, 0))

    for section in sections:
        candidates.extend(_flatten(section))

    # Part-split, assign IDs, write JSONs
    chunk_paths: list[str] = []
    all_table_paths: list[str] = []
    all_formula_paths: list[str] = []
    image_index: dict[str, Any] = {}
    seen_ids: set[str] = set()
    global_chunk_num = 0

    for candidate in candidates:
        parts = _split_into_parts(candidate.text, chunk_size, chunk_overlap)
        for part_idx, part_text in enumerate(parts, start=1):
            global_chunk_num += 1
            part_suffix = part_idx if len(parts) > 1 else None
            chunk_id = build_chunk_name(
                doc_slug,
                slugify_heading(candidate.h1) if candidate.h1 else None,
                slugify_heading(candidate.h2) if candidate.h2 else None,
                slugify_heading(candidate.h3) if candidate.h3 else None,
                part=part_suffix,
            )
            # Collision guard
            original_id = chunk_id
            suffix_char = ord("b")
            while chunk_id in seen_ids:
                chunk_id = original_id + "_" + chr(suffix_char)
                suffix_char += 1
            seen_ids.add(chunk_id)

            section_path = build_section_path(candidate.h1, candidate.h2, candidate.h3)

            # Extract tables (text unchanged)
            _, tables = _extract_tables(part_text)
            table_paths: list[str] = []
            for t_idx, table_lines in enumerate(tables, start=1):
                csv_str = _pipe_table_to_csv(table_lines)
                if csv_str.strip():
                    tpath = tables_dir / f"{chunk_id}_table_{t_idx}.csv"
                    tpath.write_text(csv_str, encoding="utf-8")
                    table_paths.append(str(tpath))
                    all_table_paths.append(str(tpath))

            # Extract formulas (text unchanged)
            _, formulas = _extract_formulas(part_text)
            formula_paths: list[str] = []
            for f_idx, formula_text in enumerate(formulas, start=1):
                fpath = formulas_dir / f"{chunk_id}_formula_{f_idx}.txt"
                write_text(fpath, formula_text)
                formula_paths.append(str(fpath))
                all_formula_paths.append(str(fpath))

            # Extract image refs and captions
            img_infos = _extract_image_info(part_text, document_folder)
            image_paths_for_chunk: list[str] = []
            for info in img_infos:
                image_paths_for_chunk.append(info["abs_path"])
                img_filename = Path(info["ref"]).name
                if img_filename not in image_index:
                    image_index[img_filename] = {
                        "caption": info["caption"],
                        "page": info["page"],
                        "chunk_id": chunk_id,
                        "abs_path": info["abs_path"],
                    }

            chunk_path = chunks_dir / f"{chunk_id}.json"
            write_json(chunk_path, {
                "chunk_id": chunk_id,
                "document_name": document_name,
                "chunk_number": global_chunk_num,
                "section_path": section_path,
                "section_level": candidate.section_level,
                "h1": candidate.h1,
                "h2": candidate.h2,
                "h3": candidate.h3,
                "text": part_text,
                "image_paths": image_paths_for_chunk,
                "table_paths": table_paths,
                "formula_paths": formula_paths,
            })
            chunk_paths.append(str(chunk_path))

    # Write images/index.json
    if image_index:
        ensure_directory(images_dir)
        write_json(images_dir / "index.json", image_index)

    # Update metadata
    metadata["chunk_paths"] = chunk_paths
    metadata["total_chunks"] = len(chunk_paths)
    metadata["last_chunk_processed"] = len(chunk_paths)
    metadata["table_paths"] = all_table_paths
    metadata["formula_paths"] = all_formula_paths
    metadata["tables_dir"] = str(tables_dir)
    metadata["formulas_dir"] = str(formulas_dir)
    metadata["extraction_strategy"] = "section_aware"
    save_metadata(document_folder, metadata)
    mark_step_success(document_folder, "markdown_chunker", {
        "chunks_dir": str(chunks_dir),
        "total_chunks": len(chunk_paths),
        "total_tables": len(all_table_paths),
        "total_formulas": len(all_formula_paths),
        "tables_dir": str(tables_dir),
        "formulas_dir": str(formulas_dir),
    })
    return chunk_paths
