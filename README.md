# Naive RAG

A local PDF question-answering system submitted for Task 2 of the Retrieval-Augmented Generation assignment. It retrieves chunks by semantic similarity and uses a local Llama model to answer questions.

## How it works

1. Select a text-based PDF using the file dialog.
2. Extract text with PyPDF and split it into 200-word chunks with 40-word overlap.
3. Encode chunks using all-MiniLM-L6-v2 (384-dimensional normalized vectors).
4. Store vectors in a FAISS IndexFlatIP index.
5. Embed each question and retrieve up to three relevant chunks.
6. Send the chunks and question to Ollama (llama3.2:3b) to generate an answer.

## Setup (Windows)

Install Python 3.12, including Tkinter, and the [Ollama application](https://ollama.com/download/windows). Open PowerShell in this repository folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
```

Start Ollama if it is not already running. The embedding model downloads on first use; an internet connection is required initially. If PowerShell blocks activation, run the commands using .\.venv\Scripts\python.exe instead of python.

## Run

```powershell
python naive_rag.py
```

Select a PDF with extractable text, wait for indexing, enter a question, and read the retrieved chunks and generated answer. Enter exit to stop.

## Files

- preprocessing.py: PDF selection, extraction, chunking and embeddings.
- naive_rag.py: FAISS retrieval and Ollama answer generation.
- requirements.txt: tested direct Python dependencies.
- .gitignore: excludes local environments, caches and private documents.

## Evaluation and limitations

Tested with Lecture Notes on Probability and Statistics by Eusebius Doedel (418 PDF pages). Five questions were evaluated against reference answers. Naive RAG achieved a manual correctness score of 7/10, mean retrieval time of 0.01300 s and mean end-to-end time of 29.26 s in one trial on CPU. These are descriptive results, not guarantees. Scanned PDFs require OCR first; empty PDFs are not handled gracefully. Answers may be inaccurate and should be checked against the source. Use only documents you have permission to access.
