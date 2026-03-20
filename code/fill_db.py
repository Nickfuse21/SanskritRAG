import os
import re
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import chromadb
from chromadb.utils import embedding_functions
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_PATH = Path("data")
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "sanskrit"


def _safe_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", raw)


def build_db(reset: bool = True) -> None:
    emb = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/distiluse-base-multilingual-cased-v2",
        device="cpu",
    )

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    if reset:
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
            print(f"Deleted existing collection: {COLLECTION_NAME}")
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb,
    )

    loader = PyPDFDirectoryLoader(str(DATA_PATH))
    raw_documents = loader.load()
    if not raw_documents:
        raise ValueError("No PDFs found in data/. Add documents and re-run.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=180,
    )
    chunks = text_splitter.split_documents(raw_documents)

    documents = []
    metadatas = []
    ids = []

    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown.pdf")
        page = chunk.metadata.get("page", -1)
        chunk_id = f"{Path(source).stem}_p{page}_c{i}"
        ids.append(_safe_id(chunk_id))
        documents.append(chunk.page_content)
        metadatas.append(
            {
                "source": source,
                "page": page,
                "chunk_index": i,
            }
        )

    collection.upsert(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )

    print(f"Database ready. Chunks indexed: {len(ids)}")


if __name__ == "__main__":
    build_db(reset=True)
