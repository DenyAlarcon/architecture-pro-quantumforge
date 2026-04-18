import json
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "docs"
INDEX_PATH = BASE_DIR / "faiss.index"
LOG_PATH = BASE_DIR / "update.log"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_last_index_time() -> float:
    if not INDEX_PATH.exists():
        return 0.0
    return INDEX_PATH.stat().st_mtime


def find_changed_files(last_index_time: float) -> list[str]:
    changed_files = []
    for path in sorted(SOURCE_DIR.glob("*.md")):
        if path.stat().st_mtime > last_index_time:
            changed_files.append(path.name)
    return changed_files


def load_documents() -> list[Document]:
    documents = []
    for path in sorted(SOURCE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(path.relative_to(BASE_DIR))},
            )
        )
    return documents


def split_documents(documents: list[Document]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    split_docs = splitter.split_documents(documents)
    counts = {}
    chunks = []

    for doc in split_docs:
        source = doc.metadata["source"]
        chunk_index = counts.get(source, 0)
        counts[source] = chunk_index + 1
        chunks.append(
            {
                "source": source,
                "chunk_index": chunk_index,
                "start_index": doc.metadata.get("start_index", 0),
                "text": doc.page_content.strip(),
            }
        )

    return chunks


def count_new_chunks(chunks: list[dict], changed_files: set[str]) -> int:
    changed_sources = {f"docs/{name}" for name in changed_files}
    return sum(1 for chunk in chunks if chunk["source"] in changed_sources)


def save_index(vectors: np.ndarray) -> None:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(INDEX_PATH))


def append_log(entry: dict) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> None:
    started_at = now()

    try:
        documents = load_documents()
        if not documents:
            raise ValueError("В папке docs нет документов")

        last_index_time = get_last_index_time()
        changed_files = find_changed_files(last_index_time)
        chunks = split_documents(documents)
        model = SentenceTransformer(MODEL_NAME, device="cpu")
        vectors = model.encode(
            [chunk["text"] for chunk in chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors = np.asarray(vectors, dtype="float32")
        save_index(vectors)

        entry = {
            "started_at": started_at,
            "finished_at": now(),
            "files_changed": len(changed_files),
            "new_chunks": count_new_chunks(chunks, set(changed_files)),
            "index_size_bytes": INDEX_PATH.stat().st_size,
            "errors_count": 0,
            "errors": [],
        }
        append_log(entry)

        print(
            f"index updated at {entry['finished_at']}, "
            f"{entry['files_changed']} files changed, "
            f"{entry['new_chunks']} new chunks"
        )

    except Exception as error:
        entry = {
            "started_at": started_at,
            "finished_at": now(),
            "files_changed": 0,
            "new_chunks": 0,
            "index_size_bytes": INDEX_PATH.stat().st_size if INDEX_PATH.exists() else 0,
            "errors_count": 1,
            "errors": [str(error)],
        }
        append_log(entry)
        raise


if __name__ == "__main__":
    main()
