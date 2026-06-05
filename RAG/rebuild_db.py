import os
import re
import shutil
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def clean_text(text: str) -> str:
    # 1. Remove specific running headers/footers to reduce noise
    header_pattern = r"(Retrieval-Augmented Generation for Large\s*Language Models: A Survey|arXiv:2312\.10997v5\s*\[cs\.CL\]\s*\d+\s*[A-Za-z]+\s*\d{4})"
    text = re.sub(header_pattern, "", text, flags=re.IGNORECASE)
    
    # 2. Split into paragraph segments
    paragraphs = text.split("\n\n")
    cleaned_paragraphs = []
    
    for para in paragraphs:
        # Fix hyphenated words at line breaks (e.g. "re-\ntrieval" -> "retrieval")
        para_clean = re.sub(r"(\w+)-\n\s*(\w+)", r"\1\2", para)
        
        # Replace normal line-break newlines with spaces
        para_clean = para_clean.replace("\n", " ")
        
        # Collapse multiple spaces
        para_clean = re.sub(r"\s+", " ", para_clean).strip()
        
        if para_clean:
            cleaned_paragraphs.append(para_clean)
            
    return "\n\n".join(cleaned_paragraphs)

def main():
    print("=== Rebuilding RAG Database with Improved Chunking ===")
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(base_dir, "Document.pdf")
    
    # Output stores (nested under RAG/RAG/ as required by path detector in App.py)
    persist_directory = os.path.join(base_dir, "RAG", "faiss_db")
    parent_store_directory = os.path.join(base_dir, "RAG", "parent_store")
    
    print(f"Loading PDF from: {pdf_path}")
    loader = PyMuPDFLoader(pdf_path)
    raw_docs = loader.load()
    
    # Process and clean each page
    cleaned_docs = []
    print("Cleaning document text (resolving hyphens & spacing)...")
    for doc in raw_docs:
        cleaned_content = clean_text(doc.page_content)
        cleaned_doc = Document(
            page_content=cleaned_content,
            metadata=doc.metadata
        )
        cleaned_docs.append(cleaned_doc)
        
    # Set up splitters
    # Parent chunk: 2000 chars (~330 words) with 300 overlap for coherent paragraphs
    # Child chunk: 400 chars (~65 words) with 100 overlap for accurate search retrieval
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
    
    # Initialize embeddings (HuggingFace local model)
    print("Loading HuggingFace embeddings model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Clean up old database files to prevent stale/duplicate chunks
    print("Clearing old vector database and docstore...")
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)
    if os.path.exists(parent_store_directory):
        shutil.rmtree(parent_store_directory)
        
    os.makedirs(persist_directory, exist_ok=True)
    os.makedirs(parent_store_directory, exist_ok=True)
    
    # Bootstrap empty FAISS vector store
    print("Initializing FAISS index and local file store...")
    vectorstore = FAISS.from_documents(
        [Document(page_content="init_bootstrap_val")], 
        embeddings
    )
    
    # Init parent KV docstore
    fs = LocalFileStore(parent_store_directory)
    docstore = create_kv_docstore(fs)
    
    # Build ParentDocumentRetriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )
    
    # Populate database (splits parent/child and stores them)
    print("Indexing parent and child documents to disk. This might take a few moments...")
    retriever.add_documents(cleaned_docs)
    
    # Save FAISS index
    print("Saving FAISS index...")
    vectorstore.save_local(persist_directory)
    print("RAG Database successfully rebuilt and persisted!")

if __name__ == "__main__":
    main()
