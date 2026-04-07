import os
import shutil
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from rag import RAGEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PDF RAG Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

try:
    rag = RAGEngine()
    logger.info("RAGEngine initialized on startup.")
except Exception as e:
    logger.error(f"Failed to initialize RAGEngine: {e}")
    rag = None


@app.get("/health")
def health():
    return {"status": "ok", "rag_ready": rag is not None}


@app.post("/upload/")
async def upload(files: list[UploadFile] = File(...)):
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized. Check API key.")

    paths = []
    for file in files:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files are supported. Got: {file.filename}")

        path = os.path.join(UPLOAD_DIR, file.filename)
        try:
            with open(path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            paths.append(path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save file '{file.filename}': {e}")

    try:
        count = rag.process_pdfs(paths)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"message": f"Successfully processed {len(paths)} PDF(s) into {count} chunks."}


@app.get("/ask/")
def ask(question: str):
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized. Check API key.")

    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = rag.ask(question.strip())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))