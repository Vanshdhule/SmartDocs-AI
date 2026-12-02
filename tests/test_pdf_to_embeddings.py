"""Manual live PDF-to-embeddings test.

Run explicitly with: python tests/test_pdf_to_embeddings.py
This test requires an existing PDF and a working NVIDIA embedding key. It is
not collected by pytest to avoid accidental API usage.
"""
import json
import time
from pathlib import Path

from backend.pdf_processor import PDFProcessor
from backend.text_chunker import TextChunker
from backend.embeddings import EmbeddingGenerator

PDF_PATH = "uploads/Albert_Einstein,_John_Stachel,_Roger_Penrose_Einstein's_Miraculous.pdf"
OUTPUT_FILE = "pdf_embeddings_output.json"
CHUNK_STRATEGY = "sentences"


def run_pdf_to_embeddings_smoke_test():
    started = time.time()
    pdf_path = Path(PDF_PATH)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    with pdf_path.open("rb") as file_obj:
        pages = PDFProcessor().extract_text(file_obj)

    chunker = TextChunker()
    chunks = []
    document_id = None
    for page in pages:
        if page["text"].strip():
            chunks.extend(chunker.create_chunks(
                text=page["text"], source_file=pdf_path.name,
                page_number=page["page_number"], strategy=CHUNK_STRATEGY,
                document_id=document_id,
            ))

    if not chunks:
        raise RuntimeError("No chunks generated from PDF")

    embedded = EmbeddingGenerator().prepare_embedding_data(chunks)
    Path(OUTPUT_FILE).write_text(
        json.dumps(embedded, indent=2), encoding="utf-8",
    )
    print(f"Created {len(embedded)} embeddings in {time.time() - started:.2f}s")
    print(f"Embedding dimension: {len(embedded[0]['embedding'])}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_pdf_to_embeddings_smoke_test()
