# Persistent PDF RAG

A lightweight Streamlit app with a pipeline-style architecture for uploading PDFs, persisting every processing step, and chatting with previously indexed documents.

## Features

- Upload a new PDF or reopen a previously processed one
- Persist every pipeline step under a filename-based folder in `artifacts/`
- Extract text with `PyMuPDF`
- Save one file per chunk using names like `filename_chunk_000001.json`
- Store embeddings in persistent local `Chroma`
- Resume incomplete same-name documents from their last successful step
- Chat with ready documents from the UI

## Requirements

- Python 3.10+
- Either OpenAI API access or Azure OpenAI access

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and configure one provider:

```env
OPENAI_API_KEY=your_openai_api_key_here

# Or Azure OpenAI:
AZURE_OPENAI_API_KEY=your_azure_openai_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com
AZURE_OPENAI_API_VERSION=2024-10-21
```

4. Set model fields in `config/app_config.yaml`:
   - For OpenAI: use model names (example: `gpt-4.1-mini`, `text-embedding-3-small`)
   - For Azure OpenAI: use deployment names for `chat.model` and `embeddings.model`

## Run

```bash
streamlit run app.py
```

## Pipeline

1. `ui.py` lets the user open a stored document or upload a new PDF.
2. `main.py` orchestrates each service script like a pipeline.
3. `services/pdf_upload.py` saves the PDF into a deterministic folder such as `artifacts/my_file_v1/`.
4. `services/pdf_to_markdown.py` writes `markdown/document.md`.
5. `services/markdown_chunker.py` writes one chunk file per chunk in `chunks/`.
6. `services/write_to_vector_db.py` stores embeddings in persistent `Chroma`.
7. `services/retrieve_context.py` writes retrieval results for each question.
8. `services/chat_response.py` writes the final answer artifact for each question.

## Notes

- Every document folder has a `metadata.json` file with last successful step, chunk counts, vector store info, and artifact paths.
- The app does not use GUIDs for document folders or chunk IDs.
- Text extraction uses `PyMuPDF`.
- PDFs that contain only scanned images may not produce usable text unless OCR is added.
- Costs depend on your OpenAI or Azure OpenAI usage for embeddings and chat completions.
