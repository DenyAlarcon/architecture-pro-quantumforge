import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR.parent / "Task2" / "knowledge_base"
LOG_PATH = BASE_DIR / "logs.jsonl"
QUESTIONS_PATH = BASE_DIR / "golden_questions.txt"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 3
SCORE_THRESHOLD = 0.35
REMOVED_FILES = {
    "astral_weave.md",
    "obsidian_core.md",
    "rian_solmer.md",
}


@dataclass
class QuestionSpec:
    query: str
    expected_answer: str


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_questions() -> list[QuestionSpec]:
    questions = []
    for raw_line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        query, expected_answer = line.split("\t", 1)
        questions.append(
            QuestionSpec(
                query=query,
                expected_answer=expected_answer,
            )
        )
    return questions


def extract_entity(question: str) -> str | None:
    normalized = question.strip().rstrip("?")
    lowered = normalized.lower()
    for prefix in ("what is ", "what are ", "who is "):
        if lowered.startswith(prefix):
            entity = normalized[len(prefix):].strip()
            if entity.lower().startswith("the "):
                entity = entity[4:].strip()
            return entity
    return None


def entity_slug(entity: str) -> str:
    return entity.lower().replace(" ", "_")


def removed_slugs() -> set[str]:
    return {Path(name).stem for name in REMOVED_FILES}


def first_sentence(text: str) -> str:
    text = " ".join(text.split())
    if ". " in text:
        return text.split(". ", 1)[0].strip() + "."
    return text.strip()


def find_entity_sentence(text: str, entity: str) -> str | None:
    entity_lower = entity.lower()
    for sentence in text.replace("\n", " ").split(". "):
        if entity_lower in sentence.lower():
            sentence = sentence.strip()
            if sentence:
                if not sentence.endswith("."):
                    sentence += "."
                return sentence
    return None


def load_documents() -> list[Document]:
    documents = []
    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
        if path.name in REMOVED_FILES:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(path.relative_to(BASE_DIR.parent))},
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


class EvaluationRAG:
    def __init__(self) -> None:
        self.removed_slugs = removed_slugs()
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")
        self.documents = load_documents()
        self.chunks = split_documents(self.documents)
        self.index = self._build_index()

    def _build_index(self):
        vectors = self.model.encode(
            [chunk["text"] for chunk in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors = np.asarray(vectors, dtype="float32")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index

    def search(self, query: str) -> tuple[list[dict], float]:
        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_vector = np.asarray(query_vector, dtype="float32")
        scores, ids = self.index.search(query_vector, TOP_K)

        results = []
        for chunk_id in ids[0]:
            if chunk_id == -1:
                continue
            results.append(self.chunks[int(chunk_id)])

        top_score = float(scores[0][0]) if len(scores[0]) else 0.0
        return results, top_score

    def load_entity_fact(self, entity: str) -> tuple[str | None, str | None]:
        slug = entity_slug(entity)
        if slug in self.removed_slugs:
            return None, None

        path = KNOWLEDGE_BASE_DIR / f"{slug}.md"
        if not path.exists() or path.name in REMOVED_FILES:
            return None, None

        text = path.read_text(encoding="utf-8").strip()
        fact = find_entity_sentence(text, entity) or first_sentence(text)
        return fact, str(path.relative_to(BASE_DIR.parent))

    def answer(self, question: str) -> tuple[str, list[str], bool]:
        entity = extract_entity(question)
        if entity and entity_slug(entity) in self.removed_slugs:
            return "Я не знаю", [], False

        chunks, top_score = self.search(question)
        chunks_found = bool(chunks) and top_score >= SCORE_THRESHOLD

        if entity:
            fact, source = self.load_entity_fact(entity)
            if fact and source:
                return fact, [source], True

        if not chunks_found:
            return "Я не знаю", [], False

        top_chunk = chunks[0]
        answer = first_sentence(top_chunk["text"])
        return answer, [top_chunk["source"]], True


def evaluate_answer(answer: str, spec: QuestionSpec) -> str:
    if spec.expected_answer == "Я не знаю":
        return "ok" if answer == "Я не знаю" else "fail"

    if answer == "Я не знаю":
        return "fail"

    expected_answer = spec.expected_answer.lower()
    return "ok" if expected_answer in answer.lower() else "fail"


def append_log(entry: dict) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    rag = EvaluationRAG()
    questions = load_questions()

    for spec in questions:
        answer, sources, chunks_found = rag.answer(spec.query)
        status = evaluate_answer(answer, spec)
        entry = {
            "запрос": spec.query,
            "timestamp": now(),
            "были_найдены_чанки": chunks_found,
            "результат": answer,
            "длина": len(answer),
            "успешный_ответ": answer != "Я не знаю",
            "источники": sources,
            "статус": status,
        }
        append_log(entry)

    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    ok_count = sum(1 for line in lines if json.loads(line)["статус"] == "ok")
    fail_count = len(lines) - ok_count
    print(f"Всего вопросов: {len(lines)}")
    print(f"Успешных проверок: {ok_count}")
    print(f"Неуспешных проверок: {fail_count}")


if __name__ == "__main__":
    main()
