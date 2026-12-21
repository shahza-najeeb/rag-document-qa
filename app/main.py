"""FastAPI entrypoint. Run: uvicorn app.main:app --reload  (docs at /docs)"""

import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .config import settings
from .db import make_session_factory
from .rag import RagService

app = FastAPI(
    title="RAG Document Q&A",
    description="Ask questions over your documents. Answers cite their sources.",
    version="1.0.0",
)
rag = RagService(make_session_factory())


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=20)


class QuestionIn(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "embedding_provider": settings.embedding_provider}


@app.post("/api/documents", status_code=201)
def add_document(payload: DocumentIn):
    try:
        return rag.ingest(payload.title, payload.text, source="paste")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/documents/upload", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    name = (file.filename or "document").lower()
    raw = await file.read()
    if name.endswith((".txt", ".md")):
        text = raw.decode("utf-8", errors="ignore")
    elif name.endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
    else:
        raise HTTPException(status_code=415, detail="Only .txt, .md and .pdf files are supported")
    if len(text.strip()) < 20:
        raise HTTPException(status_code=422, detail="No readable text found in file")
    return rag.ingest(file.filename or "document", text, source="upload")


@app.get("/api/documents")
def list_documents():
    return rag.list_documents()


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: int):
    if not rag.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")


@app.post("/api/ask")
def ask(payload: QuestionIn):
    return rag.ask(payload.question, payload.top_k)


@app.get("/api/stats")
def stats():
    docs = rag.list_documents()
    return {"documents": len(docs), "chunks": sum(d["chunks"] for d in docs)}
