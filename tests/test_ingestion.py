from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.services import document_loader
from app.services.text_splitter import split_documents


def test_pdf_loader_preserves_page_metadata(tmp_path, monkeypatch):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    class FakePDFLoader:
        def __init__(self, file_path):
            self.file_path = file_path

        def load(self):
            return [
                Document(
                    page_content="Research paper content.",
                    metadata={"source": self.file_path, "page": 0},
                ),
                Document(
                    page_content="More research content.",
                    metadata={"source": self.file_path, "page": 1},
                ),
            ]

    monkeypatch.setattr(
        document_loader,
        "PyPDFLoader",
        FakePDFLoader,
    )

    pages = document_loader.load_pdf_documents(tmp_path)

    assert len(pages) == 2
    assert pages[0].metadata["source_file"] == "sample.pdf"
    assert pages[0].metadata["page_number"] == 1
    assert pages[1].metadata["page_number"] == 2


def test_split_documents_preserves_metadata():
    text = " ".join(["attention"] * 250)

    documents = [
        Document(
            page_content=text,
            metadata={
                "source_file": "transformer.pdf",
                "page_number": 4,
            },
        )
    ]

    chunks = split_documents(
        documents,
        chunk_size=200,
        chunk_overlap=30,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk.page_content) <= 200
        assert chunk.metadata["source_file"] == "transformer.pdf"
        assert chunk.metadata["page_number"] == 4
        assert "start_index" in chunk.metadata


def test_invalid_chunk_configuration():
    document = Document(page_content="Example text")

    with pytest.raises(ValueError):
        split_documents(
            [document],
            chunk_size=100,
            chunk_overlap=100,
        )


def test_empty_documents_return_empty_chunks():
    assert split_documents([]) == []
