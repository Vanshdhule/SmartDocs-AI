"""Manual local PDF extraction smoke test. Run: python tests/test_extraction.py"""
from pathlib import Path

from backend.pdf_processor import PDFProcessor

PDF_FILES = [
    Path("uploads/Albert_Einstein,_John_Stachel,_Roger_Penrose_Einstein's_Miraculous.pdf"),
]


def run_pdf_extraction_smoke_test():
    processor = PDFProcessor()
    for path in PDF_FILES:
        if not path.exists():
            print(f"SKIP: PDF not found: {path}")
            continue
        with path.open("rb") as file_obj:
            pages = processor.extract_text(file_obj)
        print(f"{path}: {len(pages)} pages")
        for page in pages:
            preview = page["text"][:300].replace("\n", " ")
            print(f"[Page {page['page_number']}] {preview}")


if __name__ == "__main__":
    run_pdf_extraction_smoke_test()
