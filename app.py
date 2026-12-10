import hashlib

import chromadb
import streamlit as st
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

MODEL_NAME = "openai/gpt-oss-20b"


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_client():
    return chromadb.EphemeralClient()


@st.cache_resource(max_entries=5, show_spinner="PDF process ho rahi hai...")
def build_index(file_hash, _file):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks, metadatas = [], []

    for page_number, page in enumerate(PdfReader(_file).pages, start=1):
        for chunk in splitter.split_text(page.extract_text() or ""):
            chunks.append(chunk)
            metadatas.append({"page": page_number})

    if not chunks:
        return None

    collection = load_client().get_or_create_collection(
        name=f"pdf_{file_hash}", metadata={"hnsw:space": "cosine"}
    )
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=metadatas,
        embeddings=load_embedder().encode(chunks).tolist(),
    )
    return collection


def answer_question(query, collection):
    results = collection.query(
        query_embeddings=load_embedder().encode([query]).tolist(),
        n_results=min(4, collection.count()),
    )
    documents = results["documents"][0]
    pages = sorted({m["page"] for m in results["metadatas"][0]})
    context = "\n\n".join(documents)

    llm = ChatGroq(
        model=MODEL_NAME,
        api_key=st.secrets["GROQ_API_KEY"],
        temperature=0.1,
        max_tokens=1024,
        reasoning_effort="low",
    )
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    return llm.invoke(prompt).content, pages


st.title("PDF Question Answering (RAG)")

uploaded = st.file_uploader("PDF upload karo", type="pdf")

if uploaded:
    file_hash = hashlib.md5(uploaded.getvalue()).hexdigest()
    collection = build_index(file_hash, uploaded)

    if collection is None:
        st.error("Is PDF se text nahi nikla (shayad scanned PDF hai).")
        st.stop()

    query = st.text_input("Apna sawal likho")

    if query:
        try:
            with st.spinner("Jawab ban raha hai..."):
                answer, pages = answer_question(query, collection)
            st.write(answer)
            st.caption(f"Source pages: {', '.join(map(str, pages))}")
        except Exception as error:
            st.error(f"Groq se jawab nahi mila: {error}")
