
import hashlib
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import CHROMA_COLLECTION, CHROMA_PATH
from app.services.embedding_service import get_embedding_model


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_model(),
    )


def index_documents(chunks: list[Document]) -> int:
    """
    Embed and persist document chunks in Chroma.

    Deterministic IDs prevent the same chunk from being
    duplicated when the same ingestion is repeated.
    """
    if not chunks:
        return 0

    vector_store = get_vector_store()
    ids = []

    for chunk in chunks:
        source = chunk.metadata.get("source_file", "unknown")
        page = chunk.metadata.get("page_number", 0)
        start = chunk.metadata.get("start_index", 0)

        identity = (
            f"{source}|{page}|{start}|{chunk.page_content}"
        )
        chunk_id = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    return len(chunks)


def retrieve_documents(
    query: str,
    top_k: int = 4,
) -> list[tuple[Document, float]]:
    """
    Return relevant chunks with Chroma's distance scores.
    Lower distance generally indicates a closer match.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    vector_store = get_vector_store()

    return vector_store.similarity_search_with_score(
        query=query,
        k=top_k,
    )
