from __future__ import annotations

from pathlib import Path

import streamlit as st

import main as pipeline


CONFIG_PATH = Path(__file__).parent / "config" / "app_config.yaml"


def initialize_state() -> None:
    st.session_state.setdefault("selected_document_folder", None)
    st.session_state.setdefault("messages", [])


def reset_chat() -> None:
    st.session_state["messages"] = []


PIPELINE_STEPS = [
    "upload",
    "pdf_to_markdown",
    "extract_images",
    "extract_tables",
    "extract_formulas",
    "markdown_chunker",
    "write_to_vector_db",
    "retrieve_context",
    "chat_response",
]


def _status_label(metadata: dict, step_name: str) -> str:
    step_info = metadata.get("steps", {}).get(step_name, {})
    if step_info.get("status") == "success":
        return "done"
    return "pending"


def render_pipeline_status(metadata: dict, title: str) -> None:
    with st.expander(title, expanded=True):
        st.write(f"Ready to chat: `{metadata.get('ready_to_chat', False)}`")
        st.write(f"Last successful step: `{metadata.get('last_successful_step', 'unknown')}`")
        st.write(f"Total chunks: `{metadata.get('total_chunks', 0)}`")
        st.write(f"Last chunk processed: `{metadata.get('last_chunk_processed', 0)}`")
        for step_name in PIPELINE_STEPS:
            st.write(f"- `{step_name}`: `{_status_label(metadata, step_name)}`")


def render_existing_documents() -> None:
    documents = pipeline.list_documents(CONFIG_PATH)
    if not documents:
        st.info("No persisted documents found yet.")
        return

    options = {
        f"{doc['folder_name']} | ready={doc['ready_to_chat']} | step={doc['last_successful_step']} | chunks={doc['total_chunks']}": doc
        for doc in documents
    }
    selected_label = st.selectbox("Stored documents", list(options.keys()))
    selected_document = options[selected_label]
    selected_metadata = pipeline.load_document(selected_document["document_folder"])
    render_pipeline_status(selected_metadata, "Selected document pipeline status")

    if st.button("Open selected document", use_container_width=True):
        st.session_state["selected_document_folder"] = selected_document["document_folder"]
        reset_chat()
        st.success(f"Loaded `{selected_document['document_name']}`.")


def render_upload_panel() -> None:
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], accept_multiple_files=False)
    if not uploaded_file:
        return

    user_choice = "new_version"
    same_name_document = pipeline.inspect_same_name_document(CONFIG_PATH, uploaded_file.name)
    if same_name_document and same_name_document.get("ready_to_chat"):
        user_choice = st.radio(
            "A stored file with the same name exists. Choose what to do.",
            options=["reuse", "rebuild"],
            captions=[
                "Open the already processed version and go straight to chat.",
                "Create a new version folder and process the upload again.",
            ],
            horizontal=False,
        )
    elif same_name_document and not same_name_document.get("ready_to_chat"):
        st.info(
            "A same-name document exists but is not fully processed yet. This upload will resume that document from its last successful step."
        )
        user_choice = "reuse"

    if st.button("Process uploaded PDF", use_container_width=True):
        with st.spinner("Running document pipeline..."):
            metadata = pipeline.prepare_document(
                config_path=CONFIG_PATH,
                file_name=uploaded_file.name,
                file_bytes=uploaded_file.getvalue(),
                user_choice=user_choice,
            )
        st.session_state["selected_document_folder"] = metadata["document_folder"]
        reset_chat()
        if metadata.get("ready_to_chat"):
            st.success(f"`{metadata['document_name']}` is ready to chat.")
        else:
            st.warning(
                f"`{metadata['document_name']}` resumed to step `{metadata.get('last_successful_step', 'unknown')}`."
            )


def render_chat() -> None:
    document_folder = st.session_state.get("selected_document_folder")
    if not document_folder:
        st.info("Select a stored document or upload a new PDF to begin.")
        return

    metadata = pipeline.load_document(document_folder)
    st.subheader(f"Chatting with `{metadata['document_name']}`")
    st.caption(
        f"Folder: `{Path(document_folder).name}` | last step: `{metadata.get('last_successful_step', 'unknown')}` | total chunks: `{metadata.get('total_chunks', 0)}`"
    )
    render_pipeline_status(metadata, "Current document pipeline status")

    if not metadata.get("ready_to_chat"):
        st.warning("This document is not ready to chat yet.")
        return

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for img_path in message.get("image_paths", []):
                st.image(img_path)

    question = st.chat_input("Ask a question about the selected PDF")
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating answer..."):
            answer_payload = pipeline.ask_question(CONFIG_PATH, document_folder, question)

            # Collect images: use chunk's own images; fall back to chunk N+1 if chunk has none
            image_paths: list[str] = []
            for source_meta in answer_payload.get("sources", []):
                chunk_path = source_meta.get("chunk_path", "")
                if not chunk_path:
                    continue
                chunk_data = pipeline.read_chunk(chunk_path)
                chunk_images = chunk_data.get("image_paths", [])
                if chunk_images:
                    image_paths.extend(chunk_images)
                else:
                    next_chunk = pipeline.read_next_chunk(
                        source_meta.get("document_folder", ""),
                        source_meta.get("chunk_number", 0),
                    )
                    image_paths.extend(next_chunk.get("image_paths", []))

            # Images from directly retrieved image media items
            for item in answer_payload.get("media_items", []):
                if item.get("item_type") == "image":
                    abs_path = item.get("abs_path", "")
                    if abs_path:
                        image_paths.append(abs_path)

            # Section-level images from parent expansion
            image_paths.extend(answer_payload.get("section_image_paths", []))

            # Deduplicate, preserve order, resolve relative paths, drop missing files
            def _resolve(p: str) -> str | None:
                ph = Path(p)
                if ph.is_absolute():
                    return str(ph) if ph.exists() else None
                resolved = Path(__file__).parent / p
                return str(resolved) if resolved.exists() else None

            image_paths = [r for p in dict.fromkeys(image_paths) if p for r in [_resolve(p)] if r]

            sources = "\n".join(
                f"- {item.get('section_path') or ('Chunk ' + str(item.get('chunk_number', 'unknown')))}"
                for item in answer_payload.get("sources", [])
            )
            answer_text = f"{answer_payload.get('answer', 'No answer generated.')}\n\nSources:\n{sources}"

        st.markdown(answer_text)
        for img_path in image_paths:
            st.image(img_path)

    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer_text,
        "image_paths": image_paths,
    })


def main() -> None:
    st.set_page_config(page_title="Persistent PDF RAG", page_icon="📄", layout="wide")
    initialize_state()

    st.title("Persistent PDF RAG")
    st.caption("Select a stored document or upload a new one. Every pipeline step is persisted to disk.")

    with st.sidebar:
        st.subheader("Stored Documents")
        render_existing_documents()
        st.divider()
        st.subheader("Upload New PDF")
        render_upload_panel()

    render_chat()


if __name__ == "__main__":
    main()
