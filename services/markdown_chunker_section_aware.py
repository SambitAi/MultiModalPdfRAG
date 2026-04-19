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
    build_sections_dir,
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
_IMAGE_REF_FULL_RE = re.compile(r"!\[[^\]]*\]\(images/[^)]+\)")
_CAPTION_START_RE = re.compile(
    r"^(Figure|Fig\.|Diagram|Chart|Exhibit|Plate|Table)\b", re.IGNORECASE
)
_PAGE_IN_NAME_RE = re.compile(r"_page_(\d+)_img_\d+")
# OCR block that pymupdf4llm injects after an image ref
_OCR_BLOCK_START = "**----- Start of picture text -----**"
_OCR_BLOCK_END = "**----- End of picture text -----**"
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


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


# ── OCR cleanup ───────────────────────────────────────────────────────────────

def _clean_text_and_collect_captions(text: str) -> tuple[str, dict[str, str]]:
    """Strip OCR marker blocks from text; return cleaned text + {image_rel_path: ocr_caption}."""
    lines = text.splitlines()
    ocr_captions: dict[str, str] = {}
    output: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # Check if this line has an image ref
        refs = _IMAGE_REF_RE.findall(line)
        output.append(line)
        i += 1
        if refs:
            # Look ahead up to 5 lines for OCR start marker
            j = i
            while j < min(i + 5, len(lines)):
                peek = lines[j].strip()
                if _OCR_BLOCK_START in peek:
                    # Collect OCR content until end marker
                    ocr_lines: list[str] = []
                    j += 1
                    while j < len(lines):
                        inner = lines[j]
                        if _OCR_BLOCK_END in inner:
                            j += 1
                            break
                        cleaned = _BR_RE.sub(" ", inner).strip()
                        if cleaned:
                            ocr_lines.append(cleaned)
                        j += 1
                    caption_text = " ".join(ocr_lines).strip()
                    for ref in refs:
                        ocr_captions[ref] = caption_text
                    i = j  # skip all OCR block lines
                    break
                elif peek:
                    # Non-empty non-marker line — stop looking
                    break
                else:
                    j += 1
    return "\n".join(output), ocr_captions


# ── Isolated image filter ─────────────────────────────────────────────────────

def _filter_isolated_images(text: str) -> tuple[str, set[str]]:
    """Remove image refs that have no surrounding text (decorative images)."""
    lines = text.splitlines()
    isolated: set[str] = set()

    def _is_text_line(ln: str) -> bool:
        s = ln.strip()
        return bool(s) and not _IMAGE_REF_FULL_RE.search(s) and not s.startswith("#")

    for idx, line in enumerate(lines):
        if not _IMAGE_REF_FULL_RE.search(line):
            continue
        refs = _IMAGE_REF_RE.findall(line)
        # Scan backward for text (up to 3 non-empty non-image lines)
        has_before = False
        checked = 0
        for k in range(idx - 1, max(idx - 10, -1), -1):
            if _is_text_line(lines[k]):
                has_before = True
                break
            if lines[k].strip():
                checked += 1
                if checked >= 3:
                    break
        # Scan forward for text (up to 3 non-empty non-image lines)
        has_after = False
        checked = 0
        for k in range(idx + 1, min(idx + 10, len(lines))):
            if _is_text_line(lines[k]):
                has_after = True
                break
            if lines[k].strip():
                checked += 1
                if checked >= 3:
                    break
        if not has_before or not has_after:
            isolated.update(refs)

    # Remove isolated image lines from text
    output: list[str] = []
    for line in lines:
        refs_in_line = _IMAGE_REF_RE.findall(line)
        if refs_in_line and all(r in isolated for r in refs_in_line):
            continue
        output.append(line)
    return "\n".join(output), isolated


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


# ── Context helper ───────────────────────────────────────────────────────────

def _context_around(
    lines: list[str], start: int, end: int, max_lines: int = 3
) -> tuple[str | None, str | None]:
    """Up to max_lines of prose before start and after end; stops at section headings."""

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

    prev_text = " ".join(reversed(prev_parts)) if prev_parts else None
    next_text = " ".join(next_parts) if next_parts else None
    return prev_text, next_text


# ── Table extraction ─────────────────────────────────────────────────────────

def _extract_tables(text: str) -> tuple[str, list[tuple[list[str], int, int]]]:
    lines = text.split("\n")
    tables: list[tuple[list[str], int, int]] = []
    current: list[str] = []
    start_idx: int = -1

    for i, line in enumerate(lines):
        if _TABLE_LINE_RE.match(line):
            if not current:
                start_idx = i
            current.append(line)
        else:
            if current:
                tables.append((current, start_idx, i - 1))
                current = []
                start_idx = -1
    if current:
        tables.append((current, start_idx, len(lines) - 1))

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


def _extract_formulas(text: str) -> tuple[str, list[tuple[str, int, int]]]:
    lines = text.split("\n")
    formulas: list[tuple[str, int, int]] = []
    current: list[str] = []
    start_idx: int = -1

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

    return text, formulas  # text returned unchanged


# ── Image info extraction ─────────────────────────────────────────────────────

def _extract_image_info(
    text: str,
    document_folder: Path,
    ocr_captions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Returns list of {abs_path, caption, prev_text, next_text, page, ref} per image.
    - caption: OCR caption (from ocr_captions dict) or next-line heuristic, else null
    - prev_text: nearest non-empty non-image line BEFORE the ref (1 line)
    - next_text: nearest non-empty non-image line AFTER the ref/caption (1 line)
    """
    if ocr_captions is None:
        ocr_captions = {}

    results: list[dict[str, Any]] = []
    lines = text.splitlines()

    def _nearest_text_before(idx: int) -> str | None:
        for k in range(idx - 1, -1, -1):
            s = lines[k].strip()
            if s and not _IMAGE_REF_FULL_RE.search(s) and not s.startswith("#"):
                return s
        return None

    def _nearest_text_after(idx: int) -> str | None:
        for k in range(idx + 1, len(lines)):
            s = lines[k].strip()
            if s and not _IMAGE_REF_FULL_RE.search(s) and not s.startswith("#"):
                return s
        return None

    for i, line in enumerate(lines):
        for ref in _IMAGE_REF_RE.findall(line):
            abs_path = str(document_folder.resolve() / ref)

            # Caption: prefer OCR caption, fall back to next-line heuristic
            caption: str | None = ocr_captions.get(ref)
            caption_line_idx: int | None = None

            if caption is None:
                # Next-line heuristic
                for j in range(i + 1, min(i + 4, len(lines))):
                    next_line = lines[j].strip()
                    if not next_line:
                        continue
                    if next_line.startswith("#") or next_line.startswith("|"):
                        break
                    if len(next_line) <= 200:
                        caption = next_line
                        caption_line_idx = j
                    break

            prev_text = _nearest_text_before(i)

            # next_text: if caption was on caption_line_idx, look after that line
            if caption_line_idx is not None:
                next_text = _nearest_text_after(caption_line_idx)
            else:
                next_text = _nearest_text_after(i)

            page_m = _PAGE_IN_NAME_RE.search(ref)
            page = int(page_m.group(1)) if page_m else 0
            results.append({
                "abs_path": abs_path,
                "caption": caption,
                "prev_text": prev_text,
                "next_text": next_text,
                "page": page,
                "ref": ref,
            })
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
    sections_dir = ensure_directory(build_sections_dir(document_folder))

    metadata = load_metadata(document_folder)
    document_name = metadata["document_name"]
    doc_slug = slugify_filename(document_name)

    # Parse markdown into section tree, then flatten to candidates
    root_lines, sections = _parse_sections(markdown_text)
    candidates: list[_ChunkCandidate] = []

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
    table_index: dict[str, Any] = {}
    formula_index: dict[str, Any] = {}
    seen_ids: set[str] = set()
    global_chunk_num = 0

    # Registry for section files: h1_slug → section data
    h1_section_registry: dict[str, dict[str, Any]] = {}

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
            suffix_num = 2
            while chunk_id in seen_ids:
                chunk_id = f"{original_id}_dup{suffix_num}"
                suffix_num += 1
            seen_ids.add(chunk_id)

            section_path = build_section_path(candidate.h1, candidate.h2, candidate.h3)

            # Phase 2: OCR cleanup → isolated image filter
            part_text, ocr_captions = _clean_text_and_collect_captions(part_text)
            part_text, _isolated = _filter_isolated_images(part_text)

            # Extract tables (text unchanged)
            part_lines = part_text.split("\n")
            _, tables_with_pos = _extract_tables(part_text)
            table_paths: list[str] = []
            for t_idx, (table_lines, t_start, t_end) in enumerate(tables_with_pos, start=1):
                csv_str = _pipe_table_to_csv(table_lines)
                if csv_str.strip():
                    tpath = tables_dir / f"{chunk_id}_table_{t_idx}.csv"
                    tpath.write_text(csv_str, encoding="utf-8")
                    table_paths.append(str(tpath))
                    all_table_paths.append(str(tpath))
                    t_prev, t_next = _context_around(part_lines, t_start, t_end)
                    header_row = csv_str.splitlines()[0].strip()
                    table_index[tpath.name] = {
                        "header_row": header_row,
                        "prev_text": t_prev,
                        "next_text": t_next,
                        "chunk_id": chunk_id,
                        "abs_path": str(tpath),
                    }

            # Extract formulas (text unchanged)
            _, formulas_with_pos = _extract_formulas(part_text)
            formula_paths: list[str] = []
            for f_idx, (formula_text, f_start, f_end) in enumerate(formulas_with_pos, start=1):
                fpath = formulas_dir / f"{chunk_id}_formula_{f_idx}.txt"
                write_text(fpath, formula_text)
                formula_paths.append(str(fpath))
                all_formula_paths.append(str(fpath))
                f_prev, f_next = _context_around(part_lines, f_start, f_end)
                formula_index[fpath.name] = {
                    "formula_text": formula_text,
                    "prev_text": f_prev,
                    "next_text": f_next,
                    "chunk_id": chunk_id,
                    "abs_path": str(fpath),
                }

            # Extract image refs, captions, prev/next context
            img_infos = _extract_image_info(part_text, document_folder, ocr_captions)
            image_paths_for_chunk: list[str] = []
            for info in img_infos:
                if not info["prev_text"] or not info["next_text"]:
                    continue
                image_paths_for_chunk.append(info["abs_path"])
                img_filename = Path(info["ref"]).name
                if img_filename not in image_index:
                    image_index[img_filename] = {
                        "caption": info["caption"],
                        "prev_text": info["prev_text"],
                        "next_text": info["next_text"],
                        "page": info["page"],
                        "chunk_id": chunk_id,
                        "abs_path": info["abs_path"],
                    }

            # Determine parent_section_id (H1 slug, or null)
            parent_section_id: str | None = None
            if candidate.h1:
                parent_section_id = slugify_heading(candidate.h1)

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
                "parent_section_id": parent_section_id,
                "text": part_text,
                "image_paths": image_paths_for_chunk,
                "table_paths": table_paths,
                "formula_paths": formula_paths,
            })
            chunk_paths.append(str(chunk_path))

            # Accumulate section registry
            if parent_section_id:
                if parent_section_id not in h1_section_registry:
                    h1_section_registry[parent_section_id] = {
                        "h1": candidate.h1,
                        "section_path": candidate.h1,
                        "chunk_ids": [],
                        "image_paths": [],
                        "table_paths": [],
                        "formula_paths": [],
                    }
                reg = h1_section_registry[parent_section_id]
                reg["chunk_ids"].append(chunk_id)
                reg["image_paths"].extend(image_paths_for_chunk)
                reg["table_paths"].extend(table_paths)
                reg["formula_paths"].extend(formula_paths)

    # Write images/index.json
    if image_index:
        ensure_directory(images_dir)
        write_json(images_dir / "index.json", image_index)

    # Write tables/index.json and formulas/index.json
    if table_index:
        write_json(tables_dir / "index.json", table_index)
    if formula_index:
        write_json(formulas_dir / "index.json", formula_index)

    # Write sections/*.json
    for h1_slug, sec_data in h1_section_registry.items():
        write_json(sections_dir / f"{h1_slug}.json", sec_data)

    # Update metadata
    metadata["chunk_paths"] = chunk_paths
    metadata["total_chunks"] = len(chunk_paths)
    metadata["last_chunk_processed"] = len(chunk_paths)
    metadata["table_paths"] = all_table_paths
    metadata["formula_paths"] = all_formula_paths
    metadata["tables_dir"] = str(tables_dir)
    metadata["formulas_dir"] = str(formulas_dir)
    metadata["sections_dir"] = str(sections_dir)
    metadata["extraction_strategy"] = "section_aware"
    save_metadata(document_folder, metadata)
    mark_step_success(document_folder, "markdown_chunker", {
        "chunks_dir": str(chunks_dir),
        "total_chunks": len(chunk_paths),
        "total_tables": len(all_table_paths),
        "total_formulas": len(all_formula_paths),
        "tables_dir": str(tables_dir),
        "formulas_dir": str(formulas_dir),
        "sections_dir": str(sections_dir),
    })
    return chunk_paths
