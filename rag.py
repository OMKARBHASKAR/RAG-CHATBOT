import os
import logging
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.memory import ConversationBufferWindowMemory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHROMA_DIR = "chroma_db"


class RAGEngine:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables.")

        # Google Cloud embeddings — tiny deployment size, high performance
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key
        )

        # Gemini 2.5 Flash for LLM responses
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            google_api_key=api_key
        )

        self.memory = ConversationBufferWindowMemory(
            k=5,
            return_messages=True
        )

        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings
        )

        logger.info("RAGEngine initialized successfully.")

    def process_pdfs(self, file_paths: list[str]) -> int:
        documents = []

        for path in file_paths:
            try:
                loader = PyMuPDFLoader(path)
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = os.path.basename(path)
                documents.extend(docs)
                logger.info(f"Loaded {len(docs)} pages from {path}")
            except Exception as e:
                logger.error(f"Failed to load {path}: {e}")
                raise RuntimeError(f"Failed to process PDF '{os.path.basename(path)}': {e}")

        if not documents:
            raise ValueError("No documents were loaded from the provided PDFs.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        split_docs = splitter.split_documents(documents)
        logger.info(f"Split into {len(split_docs)} chunks.")

        self.vectorstore.add_documents(split_docs)
        logger.info("Documents added to ChromaDB.")

        return len(split_docs)

    def ask(self, query: str) -> dict:
        try:
            # Increase k to 10 so the AI gets more context chunks to find the answer
            retriever = self.vectorstore.as_retriever(search_kwargs={"k": 10})
            docs = retriever.invoke(query)

            if not docs:
                return {
                    "answer": "No relevant documents found. Please upload relevant PDFs first.",
                    "sources": []
                }

            context = "\n\n".join([d.page_content for d in docs])
            logger.info(f"\n--- RETRIEVED CONTEXT START ---\n{context}\n--- RETRIEVED CONTEXT END ---\n")
            
            history = "\n".join([m.content for m in self.memory.chat_memory.messages])

            prompt = f"""You are a helpful AI assistant answering questions based strictly on the provided context.

Context documents:
{context}

Chat History:
{history}

Question:
{query}

Instructions:
1. Answer the Question based ONLY on the Context documents provided above.
2. If the Context contains information related to the question, try to form a helpful answer.
3. If the answer is truly not contained in the Context at all, say: "I don't know based on the provided documents."

Answer:"""

            response = self.llm.invoke(prompt)

            self.memory.save_context(
                {"input": query},
                {"output": response.content}
            )

            sources = list(set([
                f"{d.metadata.get('source', 'Unknown')} (p.{d.metadata.get('page', 0) + 1})"
                for d in docs
            ]))

            return {
                "answer": response.content,
                "sources": sources
            }

        except Exception as e:
            logger.error(f"Error during ask: {e}")
            raise RuntimeError(f"Failed to generate answer: {e}")