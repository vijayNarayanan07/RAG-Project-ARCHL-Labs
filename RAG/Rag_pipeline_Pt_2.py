import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def main():
    # 1. Load environment variables
    load_dotenv()
    
    # ── LangSmith Tracing ─────────────────────────────────────────────────────
    _langsmith_key = os.getenv("LANGCHAIN_API_KEY", "")
    if _langsmith_key and _langsmith_key != "your_langsmith_api_key_here":
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT",    os.getenv("LANGCHAIN_PROJECT", "ArchyRAG"))
        os.environ.setdefault("LANGCHAIN_ENDPOINT",   os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"))
        print(f"[LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        print("[LangSmith] Tracing disabled (no LANGCHAIN_API_KEY set)")

    # LangChain ChatGroq expects GROQ_API_KEY in all caps.
    # Set GROQ_API_KEY using the Groq_API_KEY value from the .env file.
    groq_api_key = os.getenv("Groq_API_KEY") or os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("[Error] Groq API Key not found in environment variables. Please check your .env file.")
    os.environ["GROQ_API_KEY"] = groq_api_key

    print("=== Initializing RAG Pipeline (Part 2) ===")

    # 2. Detect persistent directory paths (handling both root-level and folder-level execution)
    if os.path.exists("./RAG/RAG/faiss_db"):
        persist_directory = os.path.abspath("./RAG/RAG/faiss_db")
        parent_store_directory = os.path.abspath("./RAG/RAG/parent_store")
    elif os.path.exists("./RAG/faiss_db"):
        persist_directory = os.path.abspath("./RAG/faiss_db")
        parent_store_directory = os.path.abspath("./RAG/parent_store")
    else:
        raise FileNotFoundError(
            "[Error] Persistent store directories (faiss_db / parent_store) not found.\n"
            "Please run your Part 1 notebook first to create and populate the database."
        )

    # 3. Load Embeddings (using the same all-MiniLM-L6-v2 model from Part 1)
    print("[Loading] Embeddings Model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Load persistent stores and initialize Retriever
    print("[Loading] FAISS Index and Docstore from disk...")
    vectorstore = FAISS.load_local(
        persist_directory, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    
    fs = LocalFileStore(parent_store_directory)
    docstore = create_kv_docstore(fs)
    
    # Splitters are required by ParentDocumentRetriever constructor (matching sizes from Part 1)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300)

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 8}
    )
    print("[Success] Database loaded successfully.")

    # 5. Initialize Groq LLM (Llama 3.1 8B is excellent and fast)
    print("[Loading] Connecting to Groq LLM...")
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.1
    )

    # 6. Create RAG Prompt Template (including chat_history context)
    prompt_template = """You are a helpful assistant specialized in answering questions about Retrieval-Augmented Generation (RAG).
Use the following retrieved context segments and conversation history to answer the user's question.
If you do not know the answer or the context doesn't mention it, say "I cannot find the answer in the provided documents." Do not try to make up an answer.

Context:
{context}

Conversation History:
{chat_history}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(prompt_template)

    # Helper function to format retrieved documents into a single context string
    def format_docs(docs):
        formatted = []
        for i, doc in enumerate(docs):
            source_info = f"[Source: {doc.metadata.get('source', 'Unknown')} | Page: {doc.metadata.get('page', 'Unknown')}]"
            formatted.append(f"Document {i+1} {source_info}:\n{doc.page_content}")
        return "\n\n".join(formatted)

    # 7. Construct LCEL Generation Chain
    # This chain takes 'context', 'chat_history', and 'question' as inputs and generates the answer
    generation_chain = prompt | llm | StrOutputParser()
    print("[Success] RAG Chain configured successfully.")

    # 8. Interactive Query Loop (with memory)
    print("\nRAG pipeline is ready! Ask your questions below (Type 'exit' to quit):")
    print("-" * 60)
    
    # Initialize conversational memory (stores tuples of (user_query, ai_response))
    chat_history = []
    
    while True:
        try:
            query = input("\nUser Query: ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            print("[Processing] Retrieving documents and generating response...")
            
            # 1. Retrieve the relevant documents directly
            retrieved_docs = retriever.invoke(query)
            
            # 2. Format context for the LLM
            context_text = format_docs(retrieved_docs)
            
            # 3. Format chat history (limit to the last 5 turns to prevent context window bloat)
            history_text = ""
            if chat_history:
                history_text = "\n".join([f"User: {q}\nAI: {a}" for q, a in chat_history[-5:]])
            else:
                history_text = "No prior conversation history."
            
            # 4. Generate response using context, history, and query
            response = generation_chain.invoke({
                "context": context_text,
                "chat_history": history_text,
                "question": query
            })
            
            # 5. Append this turn to memory
            chat_history.append((query, response))
            
            print("-" * 60)
            print("Response:")
            print(response)
            print("-" * 60)
            
            # 6. Display source metadata
            print("Sources:")
            if retrieved_docs:
                # Use a set to avoid showing duplicate page references
                seen_sources = set()
                for doc in retrieved_docs:
                    doc_name = os.path.basename(doc.metadata.get("source", "Unknown"))
                    page_num = doc.metadata.get("page", "Unknown")
                    # Display 1-indexed page number for standard users (metadata page is 0-indexed)
                    display_page = page_num + 1 if isinstance(page_num, int) else page_num
                    ref = f"{doc_name} (Page {display_page})"
                    if ref not in seen_sources:
                        print(f"  - {ref}")
                        seen_sources.add(ref)
            else:
                print("  No documents retrieved.")
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"[Error] An error occurred: {e}")

if __name__ == "__main__":
    main()
