#  RAG: Build a RAG System from Local Data

**Folder-RAG** is a lightweight Retrieval-Augmented Generation (RAG) pipeline that automatically indexes and retrieves information from any folder of text-based files. It enables context-aware question answering and summarization using your own local data without any manual preprocessing required.

---

## Features

- **Automatic File Loading:** Scans all supported files (`.txt`, `.pdf`, `.docx`, etc.) in a folder  
- **Embeddings + Vector Search:** Converts file contents into vector embeddings and stores them using FAISS  
- **RAG Pipeline:** Retrieves the most relevant chunks and feeds them into a Large Language Model (LLM)  
- **Configurable Models:** Easily switch embedding or LLM models via environment variables  
- **Persistent Index:** Saves and loads FAISS indices for faster subsequent queries
- **Completely Local**: Can work completely offline and runs purely locally.

---

## Project Structure
- Store relevant files in `/files`
- `main.py` is the main file which should be run to use this pipeline
-   Enter a query that the AI will respond to using the data from the folder

---

## Dependencies
- `ollama`
- `dotenv`
- `faiss`
- `numpy`
- `pytesseract`
- `fitz`
- `PIL`

