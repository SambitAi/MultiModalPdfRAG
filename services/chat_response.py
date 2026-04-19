from __future__ import annotations

from pathlib import Path

from core.llm import get_openai_client
from core.metadata import load_metadata, mark_step_success
from core.storage import read_json, write_json


def build_prompt(document_name: str, question: str, retrieval_payload: dict) -> str:
    context_blocks: list[str] = []
    documents = retrieval_payload.get("documents", [])
    metadatas = retrieval_payload.get("metadatas", [])

    for index, document in enumerate(documents, start=1):
        metadata = metadatas[index - 1] if index - 1 < len(metadatas) else {}
        section_path = metadata.get("section_path", "")
        if section_path:
            source_label = f"{document_name} > {section_path}"
        else:
            source_label = f"{document_name}, Chunk: {metadata.get('chunk_number', 'unknown')}"
        context_blocks.append(f"[Source {index}] {source_label}\n{document}")

    context = "\n\n".join(context_blocks)
    return (
        "You are a helpful assistant answering questions about uploaded PDF documents.\n"
        "Use only the provided context to answer. If the answer is not in the context, say you do not know.\n"
        "When possible, mention the relevant filename and section.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )


def run(
    retrieval_input_path: str | Path,
    output_answer_path: str | Path,
    document_folder: str | Path,
    chat_model: str,
) -> str:
    client = get_openai_client()
    retrieval_payload = read_json(retrieval_input_path, default={})
    metadata = load_metadata(document_folder)
    prompt = build_prompt(
        document_name=metadata["document_name"],
        question=retrieval_payload["question"],
        retrieval_payload=retrieval_payload,
    )

    response = client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "Answer the user's question using the retrieved document context only.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    answer = response.choices[0].message.content or "I could not generate an answer."
    answer_payload = {
        "question": retrieval_payload["question"],
        "answer": answer,
        "sources": retrieval_payload.get("metadatas", []),
    }
    write_json(output_answer_path, answer_payload)
    mark_step_success(document_folder, "chat_response", {"output_answer_path": str(output_answer_path)})
    return str(output_answer_path)
