import time
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR.parent / "Task2" / "knowledge_base"
INDEX_PATH = BASE_DIR / "faiss.index"
DESCRIPTION_PATH = BASE_DIR / "description.md"
EXAMPLE_QUERY_PATH = BASE_DIR / "example_query.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 3
EXAMPLE_QUERY = "What is Free Horizon?"


def load_documents():
    documents = []
    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path.relative_to(BASE_DIR.parent)),
                },
            )
        )
    return documents


def split_documents(documents):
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


def build_embeddings(model, chunks):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(embeddings, dtype="float32")


def save_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(INDEX_PATH))
    return index


def search(index, model, chunks, query, top_k=TOP_K):
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vector = np.asarray(query_vector, dtype="float32")
    _, ids = index.search(query_vector, top_k)

    results = []
    for chunk_id in ids[0]:
        if chunk_id == -1:
            continue
        chunk = chunks[int(chunk_id)]
        results.append(
            {
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "start_index": chunk["start_index"],
                "text": chunk["text"],
            }
        )
    return results


def save_description(chunk_count, elapsed_seconds):
    lines = [
        "- Модель эмбеддингов: `sentence-transformers/all-MiniLM-L6-v2`",
        "- База знаний: `Task2/knowledge_base`",
        f"- Сколько чанков в индексе: `{chunk_count}`",
        f"- Сколько времени заняла генерация: `{elapsed_seconds:.2f} сек`",
    ]
    DESCRIPTION_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_example_query(query, results):
    lines = [f"Запрос: `{query}`", ""]
    for number, result in enumerate(results, start=1):
        lines.extend(
            [
                f"Результат {number}",
                f"- Источник: `{result['source']}`",
                f"- Номер чанка: `{result['chunk_index']}`",
                f"- Позиция в документе: `{result['start_index']}`",
                result["text"],
                "",
            ]
        )
    EXAMPLE_QUERY_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main():
    start_time = time.time()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    documents = load_documents()
    chunks = split_documents(documents)
    vectors = build_embeddings(model, chunks)
    index = save_index(vectors)
    results = search(index, model, chunks, EXAMPLE_QUERY)
    elapsed_seconds = time.time() - start_time

    save_description(
        chunk_count=len(chunks),
        elapsed_seconds=elapsed_seconds,
    )
    save_example_query(EXAMPLE_QUERY, results)

    print(f"Создано чанков: {len(chunks)}")
    print(f"Время генерации: {elapsed_seconds:.2f} сек")


if __name__ == "__main__":
    main()
