# 📄 Chat with PDF (RAG Application)

Upload a PDF, ask a question, and get an answer based on the document, with source page numbers.

### 🔗 [Live Demo](https://chat-with-pdf--rag.streamlit.app/)

> The app runs on a free tier, so it may take a moment to wake up.

## ✨ Features
- Upload any text-based PDF
- Semantic search over the document using embeddings
- Answers grounded in the retrieved text
- Shows the source page numbers for each answer
- API key kept out of the code

## ⚙️ How it works

```mermaid
flowchart LR
    A[PDF] --> B[Split into chunks]
    B --> C[Create embeddings]
    C --> D[(ChromaDB)]
    Q[Question] --> E[Question embedding]
    E --> D
    D --> F[Top 4 chunks]
    F --> G[LLM on Groq]
    Q --> G
    G --> H[Answer + page numbers]
```

1. The PDF text is split into 500-character chunks with 50 characters of overlap.
2. Each chunk is converted into a 384-dimensional vector with `all-MiniLM-L6-v2`.
3. The question is embedded the same way and the 4 closest chunks are found using cosine similarity.
4. Those chunks and the question are sent to the LLM, which writes the answer.

## 🛠️ Tech stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| PDF reading | pypdf |
| Chunking | LangChain text splitters |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| LLM | `openai/gpt-oss-20b` via Groq |

## 📁 Project structure

```
├── app.py               # Streamlit web app
├── RAG_Pipeline.ipynb   # Step-by-step pipeline built while learning
├── requirements.txt     # Dependencies for the app
└── README.md
```

## 🚀 Run locally

```bash
git clone https://github.com/libta018/chat-with-pdf-rag.git
cd chat-with-pdf-rag
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Get a free key from [Groq Console](https://console.groq.com/keys) and create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your-key"
```

Then run:

```bash
streamlit run app.py
```

## 📓 About the notebook
The notebook shows each stage of the pipeline separately. To run it, you also need `jupyter`, `langchain-community` and `pymupdf`, plus your own files: `data/Python.txt` and PDFs inside `data/pdfs/`. These are not included in the repository.

## ⚠️ Limitations
- Scanned (image-only) PDFs are not supported.
- The index is kept in memory and rebuilt after a restart.
- Each question is answered on its own; there is no chat history.
- The Groq free tier has rate limits.

## 👤 Author
[libta018](https://github.com/libta018)
