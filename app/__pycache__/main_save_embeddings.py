import os
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    logger.error("GEMINI_API_KEY not set in environment variables")
    raise RuntimeError("GEMINI_API_KEY not set in environment variables")

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
gemini_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", api_key=gemini_api_key)

vector_store = None  # Global in-memory store
INDEX_DIR = "faiss_index"  # Directory for local persistence

@app.on_event("startup")
def load_vector_store():
    global vector_store
    if os.path.exists(INDEX_DIR):
        vector_store = FAISS.load_local(INDEX_DIR, embedding_model)
        logger.info(f"Loaded FAISS vector store from {INDEX_DIR}")
    else:
        vector_store = None
        logger.info("No persisted FAISS index found - starting fresh")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_store
    logger.info("Received file upload request")

    if file.content_type != "application/pdf":
        logger.warning(f"Invalid file type: {file.content_type}")
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()

    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = "\n".join(page.get_text() for page in pdf)
        logger.info(f"Extracted text length: {len(text)} characters")
    except Exception as e:
        logger.error(f"Error reading PDF: {e}")
        raise HTTPException(status_code=500, detail="Failed to parse PDF file.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    chunks = splitter.split_text(text)
    logger.info(f"Split text into {len(chunks)} chunks")

    try:
        vector_store = FAISS.from_texts(chunks, embedding_model)
        vector_store.save_local(INDEX_DIR)
        logger.info(f"Created and saved FAISS vector store locally at {INDEX_DIR}")
    except Exception as e:
        logger.error(f"Error creating or saving vector store: {e}")
        raise HTTPException(status_code=500, detail="Failed to create embeddings.")

    return JSONResponse({"message": "PDF processed and stored", "num_chunks": len(chunks)})

@app.post("/query")
async def query_rag(query: str):
    global vector_store
    logger.info(f"Received query: {query}")

    if vector_store is None:
        logger.warning("Query made but no vector store available")
        return JSONResponse({"error": "No documents indexed. Please upload a PDF first."}, status_code=400)

    try:
        retriever = vector_store.as_retriever()
        qa_chain = RetrievalQA.from_llm(llm=gemini_llm, retriever=retriever)
        answer = qa_chain.run(query)
        logger.info("Generated answer successfully")
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail="Failed to process query.")

    return JSONResponse({"query": query, "answer": answer})
