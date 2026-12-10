# PDF Question Answering (RAG)

Upload a PDF and ask questions about it. Answers are generated from the retrieved text, with source page numbers.

## Tech stack
Streamlit, LangChain, Sentence Transformers (all-MiniLM-L6-v2), ChromaDB, Groq (openai/gpt-oss-20b)

## How it works
PDF -> text chunks -> embeddings -> ChromaDB -> top 4 chunks -> LLM answer

## Run locally
1. `pip install -r requirements.txt`
2. Create `.streamlit/secrets.toml` with `GROQ_API_KEY = "your-key"`
3. `streamlit run app.py`

## Limitations
- Scanned (image-only) PDFs are not supported.
- The index is kept in memory and is rebuilt after a restart.
- Uses the Groq free tier, so requests are rate limited.
