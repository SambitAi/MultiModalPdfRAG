from __future__ import annotations

from pathlib import Path

import chromadb

from core.llm import get_openai_client
from core.metadata import mark_step_success
from core.paths import ensure_directory
from core.storage import write_json


def run(
    question: str,
    document_folder: str | Path,
    chroma_persist_dir: str | Path,
    collection_name: str,
    embedding_model: str,
    retrieval_output_path: str | Path,
    top_k: int,
) -> str:
    client = get_openai_client()
    ensure_directory(Path(retrieval_output_path).parent)
    chroma_client = chromadb.PersistentClient(path=str(chroma_persist_dir))
    collection = chroma_client.get_collection(name=collection_name)
    response = client.embeddings.create(model=embedding_model, input=[question])
    query_embedding = response.data[0].embedding
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"document_folder": str(document_folder)},
    )

    retrieval_payload = {
        "question": question,
        "documents": result.get("documents", [[]])[0],
        "metadatas": result.get("metadatas", [[]])[0],
        "ids": result.get("ids", [[]])[0],
    }
    write_json(retrieval_output_path, retrieval_payload)
    mark_step_success(document_folder, "retrieve_context", {"retrieval_output_path": str(retrieval_output_path)})
    return str(retrieval_output_path)
