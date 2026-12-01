
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf_documents(papers_dir: str | Path) -> list[Document]:
    """
    Load all PDFs from a directory.

    Each returned Document represents a PDF page and contains
    extracted text plus source metadata.
    """
    directory = Path(papers_dir)

    if not directory.exists():
        raise FileNotFoundError(
            f"Papers directory does not exist: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, got: {directory}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(
            f"No PDF files found in: {directory}"
        )

    documents: list[Document] = []

    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        for page in pages:
            # Preserve the loader's original metadata.
            page.metadata["source"] = str(pdf_path)
            page.metadata["source_file"] = pdf_path.name

            # PyPDFLoader normally uses zero-based page indexes.
            page_index = page.metadata.get("page")

            if page_index is not None:
                page.metadata["page_number"] = int(page_index) + 1

            documents.append(page)

    return documents
