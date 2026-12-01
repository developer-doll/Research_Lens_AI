import os

PAPERS_DIR = os.getenv("PAPERS_DIR", "/app/data/papers")
CHROMA_PATH = os.getenv("CHROMA_PATH", "/app/chroma_data")
CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION", "research_papers"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "4"))
