from fastapi import FastAPI, HTTPException
from app.config import CHUNK_OVERLAP, CHUNK_SIZE, PAPERS_DIR
from app.schemas import ChunkPreview, IngestionResponse
from app.services.document_loader import load_pdf_documents
from app.services.text_splitter import split_documents
from app.services.retrieval_service import index_documents
from app.schemas import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)
from app.services.retrieval_service import retrieve_documents


app = FastAPI(
    title="ResearchLens AI",
    description="An evidence-grounded research paper assistant",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "researchlens-api",
    }


@app.post(
    "/documents/ingest",
    response_model=IngestionResponse,
)
def ingest_documents():
    try:
        pages = load_pdf_documents(PAPERS_DIR)
        chunks = split_documents(
            pages,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        indexed_count = index_documents(chunks)

        previews = [
            ChunkPreview(
                source_file=chunk.metadata["source_file"],
                page_number=chunk.metadata.get("page_number"),
                start_index=chunk.metadata.get("start_index"),
                character_count=len(chunk.page_content),
                preview=chunk.page_content[:200],
            )
            for chunk in chunks[:5]
        ]

        return IngestionResponse(
            status="success",
            pdf_count=len({
                page.metadata["source_file"] for page in pages
            }),
            page_count=len(pages),
            chunk_count=len(chunks),
            chunks=previews,
            indexed_count=indexed_count,
        )

    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed.",
        ) from exc