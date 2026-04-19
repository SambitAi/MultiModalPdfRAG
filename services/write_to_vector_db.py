from __future__ import annotations

from pathlib import Path

import chromadb

from core.llm import get_openai_client
from core.metadata import load_metadata, mark_step_success, save_metadata
from core.paths import ensure_directory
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
    ensure_directory(chroma_persist_dir)
    chroma_client = chromadb.PersistentClient(path=str(chroma_persist_dir))
    collection = chroma_client.get_or_create_collection(name=collection_name)

    processed_chunk_ids: list[str] = []
    for chunk_path in chunk_paths:
        payload = read_json(chunk_path)
        chunk_id = payload["chunk_id"]
        response = client.embeddings.create(model=embedding_model, input=[payload["text"]])
        embedding = response.data[0].embedding
        collection.upsert(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[payload["text"]],
            metadatas=[
                {
                    "document_name": payload["document_name"],
                    "chunk_number": payload["chunk_number"],
                    "document_folder": str(document_folder),
                    "chunk_path": str(chunk_path),
                    "section_path": payload.get("section_path", ""),
                    "section_level": payload.get("section_level", 0),
                }
            ],
        )
        processed_chunk_ids.append(chunk_id)

    result = {
        "collection_name": collection_name,
        "indexed_chunk_count": len(processed_chunk_ids),
        "indexed_chunk_ids": processed_chunk_ids,
        "persist_directory": str(chroma_persist_dir),
    }
    write_json(index_result_path, result)

    metadata = load_metadata(document_folder)
    metadata["vector_store"] = result
    metadata["ready_to_chat"] = True
    save_metadata(document_folder, metadata)
    mark_step_success(document_folder, "write_to_vector_db", result)
    return str(index_result_path)
