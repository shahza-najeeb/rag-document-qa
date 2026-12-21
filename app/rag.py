"""The RAG pipeline: ingest -> chunk -> embed -> retrieve -> answer with citations."""

import re

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from .chunking import chunk_text
from .config import Settings, settings
from .db import Chunk, Document
from .embeddings import SentenceTransformerEmbedder, TfidfEmbedder, search


class RagService:
    def __init__(self, session_factory, cfg: Settings = settings) -> None:
        self._sessions = session_factory
        self._cfg = cfg
        self._embedder = None
        self._matrix = None
        self._chunk_ids: list[int] = []

    # ---- ingestion -----------------------------------------------------
    def ingest(self, title: str, text: str, source: str = "paste") -> dict:
        pieces = chunk_text(text, self._cfg.chunk_size_words, self._cfg.chunk_overlap_words)
        if not pieces:
            raise ValueError("Document text is empty")
        with self._sessions() as session:
            doc = Document(title=title, source=source)
            doc.chunks = [Chunk(position=i, text=p) for i, p in enumerate(pieces)]
            session.add(doc)
            session.commit()
            result = {"id": doc.id, "title": doc.title, "chunks": len(pieces)}
        self._rebuild_index()
        return result

    def list_documents(self) -> list[dict]:
        with self._sessions() as session:
            docs = session.scalars(select(Document).order_by(Document.id)).all()
            return [
                {"id": d.id, "title": d.title, "source": d.source, "chunks": len(d.chunks)}
                for d in docs
            ]

    def delete_document(self, document_id: int) -> bool:
        with self._sessions() as session:
            doc = session.get(Document, document_id)
            if doc is None:
                return False
            session.delete(doc)
            session.commit()
        self._rebuild_index()
        return True

    # ---- retrieval -----------------------------------------------------
    def _rebuild_index(self) -> None:
        """Re-embed all chunks. Fine for a demo corpus; a production system
        would embed incrementally and store vectors in a vector database."""
        with self._sessions() as session:
            chunks = session.scalars(select(Chunk).order_by(Chunk.id)).all()
            self._chunk_ids = [c.id for c in chunks]
            texts = [c.text for c in chunks]
        if not texts:
            self._embedder, self._matrix = None, None
            return
        if self._cfg.embedding_provider == "sentence-transformers":
            self._embedder = SentenceTransformerEmbedder(self._cfg.embedding_model)
        else:
            self._embedder = TfidfEmbedder()
        self._matrix = self._embedder.fit(texts)

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:
        if self._embedder is None:
            self._rebuild_index()
        if self._embedder is None:
            return []
        hits = search(
            self._embedder, self._matrix, question, top_k, self._cfg.vector_backend
        )
        results = []
        with self._sessions() as session:
            for row, score in hits:
                if score <= 0:
                    continue
                chunk = session.get(Chunk, self._chunk_ids[row])
                if chunk is None:
                    continue
                results.append(
                    {
                        "chunk_id": chunk.id,
                        "document_id": chunk.document_id,
                        "document_title": chunk.document.title,
                        "position": chunk.position,
                        "score": round(score, 4),
                        "text": chunk.text,
                    }
                )
        return results

    # ---- answering -----------------------------------------------------
    def ask(self, question: str, top_k: int = 4) -> dict:
        sources = self.retrieve(question, top_k)
        if not sources:
            return {
                "question": question,
                "answer": "I could not find anything relevant in the indexed documents.",
                "answer_type": "no_match",
                "citations": [],
            }
        citations = [
            {
                "ref": i + 1,
                "document_title": s["document_title"],
                "document_id": s["document_id"],
                "chunk_id": s["chunk_id"],
                "score": s["score"],
                "excerpt": s["text"][:300],
            }
            for i, s in enumerate(sources)
        ]
        if self._cfg.llm_enabled and self._cfg.llm_api_key:
            answer = self._llm_answer(question, sources)
            if answer:
                return {
                    "question": question,
                    "answer": answer,
                    "answer_type": "llm",
                    "citations": citations,
                }
        return {
            "question": question,
            "answer": self._extractive_answer(question, sources),
            "answer_type": "extractive",
            "citations": citations,
        }

    @staticmethod
    def _extractive_answer(question: str, sources: list[dict]) -> str:
        """Pick the sentences most overlapping the question. No LLM, no hallucination:
        every word of the answer comes from a cited source."""
        terms = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
        picked: list[str] = []
        for ref, source in enumerate(sources, start=1):
            sentences = re.split(r"(?<=[.!?])\s+", source["text"])
            best = max(
                sentences,
                key=lambda s: len(terms & set(re.findall(r"[a-z0-9]+", s.lower()))),
                default="",
            )
            overlap = len(terms & set(re.findall(r"[a-z0-9]+", best.lower())))
            if best and overlap > 0 and best not in picked:
                picked.append(f"{best.strip()} [{ref}]")
            if len(picked) == 3:
                break
        return " ".join(picked)

    def _llm_answer(self, question: str, sources: list[dict]) -> str | None:
        """Optional OpenAI-compatible generation, grounded in retrieved chunks.
        Any failure returns None so the caller falls back to extractive."""
        context = "\n\n".join(
            f"[{i + 1}] ({s['document_title']}) {s['text']}" for i, s in enumerate(sources)
        )
        try:
            response = httpx.post(
                f"{self._cfg.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self._cfg.llm_api_key}"},
                json={
                    "model": self._cfg.llm_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Answer only from the provided sources. "
                            "Cite sources like [1]. If the sources do not answer "
                            "the question, say so plainly.",
                        },
                        {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
                    ],
                    "temperature": 0,
                },
                timeout=30,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
