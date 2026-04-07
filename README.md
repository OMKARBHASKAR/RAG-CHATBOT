# 📄 PDF RAG Chatbot (Gemini Edition)

A high-performance, production-ready Retrieval-Augmented Generation (RAG) chatbot. This application allows you to upload multiple PDFs and have a context-aware conversation with your documents using **Google Gemini 2.5 Flash** and **ChromaDB**.

---

## ✨ Features

- **🚀 Google Gemini 2.5 Flash**: Lightning-fast, cost-effective reasoning.
- **🦅 PyMuPDF Extraction**: High-fidelity text extraction that handles complex layouts, columns, and slide decks flawlessly.
- **🧠 Hybrid Vector Search**: Combines local HuggingFace embeddings (`all-MiniLM-L6-v2`) with ChromaDB for instant semantic retrieval with **Zero API Cost** for embeddings.
- **📚 Deep Context Retrieval**: Fetches the top 10 most relevant document chunks to ensure the AI has enough information to answer accurately.
- **💬 Conversation Memory**: Remembers the last 5 interactions for natural, cross-question context.
- **📍 Source Citations**: Every answer includes clickable citations with the source filename and exact page number.

---

## 🛠️ Tech Stack

- **Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Backend) & [Streamlit](https://streamlit.io/) (Frontend)
- **Orchestration**: [LangChain](https://www.langchain.com/)
- **LLM**: Google Gemini 2.5 Flash
- **Embeddings**: HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Store**: [ChromaDB](https://www.trychroma.com/)
- **PDF Engine**: [PyMuPDF](https://pymupdf.readthedocs.io/)

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/OMKARBHASKAR/RAG-CHATBOT.git
cd RAG-CHATBOT
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a file named `.env` in the root directory and add your Google API Key:
```text
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## 🚀 Running the Application

You need to run both the backend and the frontend simultaneously.

**Terminal 1 (Backend):**
```bash
uvicorn main:app --port 8000
```

**Terminal 2 (Frontend):**
```bash
streamlit run front.py --server.port 8501
```

Access the app at: **[http://localhost:8501](http://localhost:8501)**

---

## 📂 Project Structure

- `main.py`: FastAPI application serving the `/process` and `/ask` endpoints.
- `rag.py`: Core RAG logic (text extraction, chunking, and retrieval).
- `front.py`: Streamlit-based UI for uploading PDFs and chatting.
- `requirements.txt`: List of Python dependencies.
- `chroma_db/`: Local directory where the vector database is stored.

---

## ⚖️ License
MIT License. Free for personal and commercial use.
