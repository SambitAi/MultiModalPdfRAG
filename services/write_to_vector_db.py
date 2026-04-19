from __future__ import annotations

from pathlib import Path

import chromadb

from core.llm import get_openai_client
from core.metadata import load_metadata, mark_step_success, save_metadata
from core.paths import build_formulas_dir, build_images_dir, build_tables_dir, ensure_directory
from core.storage import read_json, write_json


def run(
    chunk_paths: list[str],
    document_folder: str | Path,
    chroma_persist_dir: str | Path,
    collection_name: str,
    embedding_model: str,
    index_result_path: str | Path,
) -> str:
    client = get_openai_client()
    document_folder = Path(document_folder)
    ensure_directory(chroma_persist_dir)
    chroma_client = chromadb.PersistentClient(path=str(chroma_persist_dir))
    collection = chroma_client.get_or_create_collection(name=collection_name)

    processed_chunk_ids: list[str] = []
    for chunk_path in chunk_paths:
        payload = read_json(chunk_path)
        chunk_id = payload["chunk_id"]

        # Contextual embedding prefix: prepend section path so cross-section
        # chunks share domain context in vector space (Option B).
        section_path = payload.get("section_path", "")
        embed_input = f"[{section_path}]\n{payload['text']}" if section_path else payload["text"]
        response = client.embeddings.create(model=embedding_model, input=[embed_input])
        embedding = response.data[0].embedding

        collection.upsert(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[payload["text"]],  # clean text stored — no prefix for LLM
            metadatas=[
                {
                    "document_name": payload["document_name"],
                    "chunk_number": payload["chunk_number"],
                    "document_folder": str(document_folder),
                    "chunk_path": str(chunk_path),
                    "section_path": payload.get("section_path", ""),
                    "section_level": payload.get("section_level", 0),
                    "item_type": "text",
                }
            ],
        )
        processed_chunk_ids.append(chunk_id)

    # ── Media item indexing ──────────────────────────────────────────────────
    images_dir = build_images_dir(document_folder)
    images_index = read_json(images_dir / "index.json", default={})
    metadata = load_metadata(document_folder)

    indexed_media = 0

    # Index images: embed caption + surrounding context
    for filename, info in images_index.items():
        caption = info.get("caption") or ""
        prev_text = info.get("prev_text") or ""
        next_text = info.get("next_text") or ""
        parts = [p for p in [caption, prev_text, next_text] if p]
        embed_text = "\n".join(parts) if parts else filename
        img_resp = client.embeddings.create(model=embedding_model, input=[embed_text])
        collection.upsert(
            ids=[f"{info['chunk_id']}_img_{filename}"],
            embeddings=[img_resp.data[0].embedding],
            documents=[embed_text],
            metadatas=[{
                "document_folder": str(document_folder),
                "item_type": "image",
                "chunk_id": info["chunk_id"],
                "abs_path": info["abs_path"],
                "caption": caption,
                "page": info.get("page", 0),
            }],
        )
        indexed_media += 1

    # Index tables: embed header_row + prev_text + next_text from tables/index.json
    tables_dir = build_tables_dir(document_folder)
    tables_index = read_json(tables_dir / "index.json", default={})
    if tables_index:
        for _filename, info in tables_index.items():
            table_path = info.get("abs_path", "")
            if not table_path:
                continue
            parts = [p for p in [info.get("header_row"), info.get("prev_text"), info.get("next_text")] if p]
            embed_text = "\n".join(parts) if parts else _filename
            tbl_resp = client.embeddings.create(model=embedding_model, input=[embed_text])
            collection.upsert(
                ids=[f"table_{Path(table_path).stem}"],
                embeddings=[tbl_resp.data[0].embedding],
                documents=[embed_text],
                metadatas=[{
                    "document_folder": str(document_folder),
                    "item_type": "table",
                    "abs_path": table_path,
                    "chunk_id": info.get("chunk_id", ""),
                }],
            )
            indexed_media += 1
    else:
        # Fallback for documents indexed before tables/index.json existed
        for table_path in metadata.get("table_paths", []):
            try:
                csv_text = Path(table_path).read_text(encoding="utf-8")[:800]
            except OSError:
                continue
            tbl_resp = client.embeddings.create(model=embedding_model, input=[csv_text])
            collection.upsert(
                ids=[f"table_{Path(table_path).stem}"],
                embeddings=[tbl_resp.data[0].embedding],
                documents=[csv_text],
                metadatas=[{
                    "document_folder": str(document_folder),
                    "item_type": "table",
                    "abs_path": str(table_path),
                }],
            )
            indexed_media += 1

    # Index formulas: embed formula_text + prev_text + next_text from formulas/index.json
    formulas_dir = build_formulas_dir(document_folder)
    formulas_index = read_json(formulas_dir / "index.json", default={})
    if formulas_index:
        for _filename, info in formulas_index.items():
            formula_path = info.get("abs_path", "")
            if not formula_path:
                continue
            parts = [p for p in [info.get("formula_text"), info.get("prev_text"), info.get("next_text")] if p]
            embed_text = "\n".join(parts) if parts else _filename
            frm_resp = client.embeddings.create(model=embedding_model, input=[embed_text])
            collection.upsert(
                ids=[f"formula_{Path(formula_path).stem}"],
                embeddings=[frm_resp.data[0].embedding],
                documents=[embed_text],
                metadatas=[{
                    "document_folder": str(document_folder),
                    "item_type": "formula",
                    "abs_path": formula_path,
                    "chunk_id": info.get("chunk_id", ""),
                }],
            )
            indexed_media += 1
    else:
        # Fallback for documents indexed before formulas/index.json existed
        for formula_path in metadata.get("formula_paths", []):
            try:
                formula_text = Path(formula_path).read_text(encoding="utf-8")
            except OSError:
                continue
            frm_resp = client.embeddings.create(model=embedding_model, input=[formula_text])
            collection.upsert(
                ids=[f"formula_{Path(formula_path).stem}"],
                embeddings=[frm_resp.data[0].embedding],
                documents=[formula_text],
                metadatas=[{
                    "document_folder": str(document_folder),
                    "item_type": "formula",
                    "abs_path": str(formula_path),
                }],
            )
            indexed_media += 1

    result = {
        "collection_name": collection_name,
        "indexed_chunk_count": len(processed_chunk_ids),
        "indexed_chunk_ids": processed_chunk_ids,
        "indexed_media_count": indexed_media,
        "persist_directory": str(chroma_persist_dir),
    }
    write_json(index_result_path, result)

    metadata["vector_store"] = result
    metadata["ready_to_chat"] = True
    save_metadata(document_folder, metadata)
    mark_step_success(document_folder, "write_to_vector_db", result)
    return str(index_result_path)
