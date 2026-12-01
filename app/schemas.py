from pydantic import BaseModel, Field


class ChunkPreview(BaseModel):
    source_file: str
    page_number: int | None = None
    start_index: int | None = None
    character_count: int
    preview: str


class IngestionResponse(BaseModel):
    status: str
    pdf_count: int
    page_count: int
    chunk_count: int
    chunks: list[ChunkPreview]
    indexed_count: int


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


class RetrievedChunk(BaseModel):
    source_file: str
    page_number: int | None = None
    distance: float
    content: str


class RetrievalResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]

