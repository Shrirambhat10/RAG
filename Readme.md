# FastAPI RAG PDF Query System

This project implements a Retrieval-Augmented Generation (RAG) system using FastAPI, allowing users to upload PDF documents, extract text, embed and index content using Sentence Transformers and FAISS, and query using Google's Gemini LLM with LangChain.

---

## Features

- Upload PDF files through a FastAPI endpoint
- Extract and chunk text using PyMuPDF and LangChain’s recursive splitter
- Produce semantic embeddings with Sentence Transformers
- Store and search embeddings in FAISS vector database
- Query endpoint using LangChain RetrievalQA chain with Google Gemini
- Environment variables support for API key security
- Containerized with Docker for easy deployment

---

## Prerequisites

- Python 3.11+
- Google Gemini API key
- (Optional) Docker for containerized deployment

---

## Setup and Installation

### 1. Clone the repository


### 2. Create a `.env` file

Add your Gemini API key to `.env` for safe configuration:


### 3. Install Python dependencies

It’s recommended to use a virtual environment:


### 4. Run the FastAPI app locally


The API will be available at `http://127.0.0.1:8000`

---

## Using the API

### Upload PDF

- Endpoint: `POST /upload`
- Form data key: `file`
- Upload a PDF file to extract, chunk, embed, and index.

Example using `curl`:


### Query the system

- Endpoint: `POST /query`
- JSON body: `{ "query": "Your question here" }`

Example:


Response will include generated answers based on document context.

---

## Docker Usage

### Build Docker Image


### Run Container


---

## Customization

- Adjust `chunk_size` and `chunk_overlap` in `main.py` to fit the context window of your LLM or document size.
- Modify `model` in `ChatGoogleGenerativeAI` to switch Gemini model variants.
- Add error handling or authentication as needed for your production use.

---

## License

MIT License

---

## Contact

For questions, issues, or contributions, please create an issue or pull request in the repository.


