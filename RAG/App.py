import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

# ── LangSmith Tracing ─────────────────────────────────────────────────────────
# All LangChain chains, retrievers, and LLM calls are auto-traced when these
# environment variables are set. Traces appear in smith.langchain.com under
# the project name defined by LANGCHAIN_PROJECT in .env.
import os as _os
_langsmith_key = _os.getenv("LANGCHAIN_API_KEY", "")
if _langsmith_key and _langsmith_key != "your_langsmith_api_key_here":
    _os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    _os.environ.setdefault("LANGCHAIN_PROJECT",    _os.getenv("LANGCHAIN_PROJECT", "ArchyRAG"))
    _os.environ.setdefault("LANGCHAIN_ENDPOINT",   _os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"))
    print(f"[LangSmith] Tracing enabled -> project: {_os.environ['LANGCHAIN_PROJECT']}")
else:
    _os.environ["LANGCHAIN_TRACING_V2"] = "false"
    print("[LangSmith] Tracing disabled (no LANGCHAIN_API_KEY set)")


app = FastAPI(
    title="ArchyRAG API",
    description="POST /ask — accepts a question, returns an answer grounded in the PDF content.",
    version="1.0.0",
)

# ── Pydantic models ───────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        json_schema_extra={"example": "What is Retrieval-Augmented Generation?"},
    )

class AnswerResponse(BaseModel):
    answer: str
    sources: list[str] = []

# ── Groq API key ──────────────────────────────────────────────────────────────
groq_api_key = os.getenv("Groq_API_KEY") or os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError(
        "[Error] Groq API Key not found in environment variables. "
        "Please add GROQ_API_KEY to your .env file."
    )
os.environ["GROQ_API_KEY"] = groq_api_key

# ── Locate persisted vector store & docstore ──────────────────────────────────
base_dir = os.path.dirname(os.path.abspath(__file__))  # …/ArchyRAG/RAG

if os.path.exists(os.path.join(base_dir, "RAG", "faiss_db")):
    persist_directory     = os.path.join(base_dir, "RAG", "faiss_db")
    parent_store_directory = os.path.join(base_dir, "RAG", "parent_store")
elif os.path.exists(os.path.join(base_dir, "faiss_db")):
    persist_directory     = os.path.join(base_dir, "faiss_db")
    parent_store_directory = os.path.join(base_dir, "parent_store")
else:
    root_dir = os.path.dirname(base_dir)
    if os.path.exists(os.path.join(root_dir, "RAG", "RAG", "faiss_db")):
        persist_directory     = os.path.join(root_dir, "RAG", "RAG", "faiss_db")
        parent_store_directory = os.path.join(root_dir, "RAG", "RAG", "parent_store")
    else:
        raise FileNotFoundError(
            "[Error] Persistent store directories not found. "
            "Please run rebuild_db.py first."
        )

# ── Load models & retriever at startup ───────────────────────────────────────
print("[Startup] Loading embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("[Startup] Loading FAISS index...")
vectorstore = FAISS.load_local(
    persist_directory,
    embeddings,
    allow_dangerous_deserialization=True,
)

fs      = LocalFileStore(parent_store_directory)
docstore = create_kv_docstore(fs)

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=400,  chunk_overlap=100),
    parent_splitter=RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300),
    search_kwargs={"k": 8},
)

print("[Startup] Connecting to Groq LLM...")
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0.1)

prompt = ChatPromptTemplate.from_template(
    "You are a helpful assistant specialised in answering questions about "
    "Retrieval-Augmented Generation (RAG).\n"
    "Use the retrieved context below to answer the question. "
    'If the context does not contain the answer, say "I cannot find the answer in the provided documents." '
    "Do not make up information.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

generation_chain = prompt | llm | StrOutputParser()
print("[Startup] RAG API ready.")

# ── Helper ────────────────────────────────────────────────────────────────────
def format_docs(docs) -> str:
    parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown")
        page   = doc.metadata.get("page", "Unknown")
        parts.append(
            f"[Doc {i+1} | {os.path.basename(source)}, p.{page}]\n{doc.page_content}"
        )
    return "\n\n".join(parts)

# ── POST /ask ─────────────────────────────────────────────────────────────────
@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    """
    Accept a natural-language question and return an answer grounded in the
    PDF content stored in the vector database.

    **Request body**
    ```json
    { "question": "What is Retrieval-Augmented Generation?" }
    ```

    **Response**
    ```json
    { "answer": "...", "sources": ["Document.pdf (Page 1)", ...] }
    ```
    """
    try:
        # 1. Retrieve relevant parent documents
        docs = retriever.invoke(request.question)
        context = format_docs(docs)

        # 2. Generate answer
        answer = generation_chain.invoke(
            {"context": context, "question": request.question}
        )

        # 3. Deduplicate source references
        seen, sources = set(), []
        for doc in docs:
            name = os.path.basename(doc.metadata.get("source", "Unknown"))
            page = doc.metadata.get("page", "Unknown")
            display_page = page + 1 if isinstance(page, int) else page
            ref = f"{name} (Page {display_page})"
            if ref not in seen:
                sources.append(ref)
                seen.add(ref)

        return AnswerResponse(answer=answer, sources=sources)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080)
