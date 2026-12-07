import os
import streamlit as st
import torch
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OMNIROUTE_URL = os.getenv("OMNIROUTE_BASE_URL", "http://localhost:20128/v1")
OMNIROUTE_KEY = os.getenv("OMNIROUTE_API_KEY", "omniroute")
LLM_MODEL = os.getenv("LLM_MODEL", "auto")
DATA = {
    "academics": ["what is the syllabus", "when are the semester exams", "minimum attendance required",
                  "how is internal mark calculated", "arrear exam rules", "exam timetable"],
    "placement": ["which companies visit for placement", "placement eligibility", "average salary package",
                  "when does campus recruitment start", "interview training", "internship opportunities"],
    "fees": ["what is the tuition fee", "last date to pay fees", "scholarship details",
             "fee concession", "how to pay fees online", "fee refund policy"],
    "hostel": ["hostel admission process", "hostel fees per year", "hostel fee", "how much is the hostel fee",
               "hostel charges", "mess timing", "hostel rules and curfew", "room allotment"],
    "general": ["where is the college located", "who is the principal", "college contact number",
                "library timing", "sports facilities", "bus transport facility"],
}
st.set_page_config(page_title="College Helpdesk Bot", page_icon="??")
st.title("College Helpdesk Chatbot")
st.caption("RAG + LangChain + Transformer re-ranker + ML intent classifier")
@st.cache_resource
def load_all():
    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    store = QdrantVectorStore.from_existing_collection(
        embedding=emb, path="qdrant_db", collection_name="college"
    )
    tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
    reranker = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL).eval()
    texts, labels = [], []
    for label, qs in DATA.items():
        texts += qs
        labels += [label] * len(qs)
    intent = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    intent.fit(texts, labels)
    return store, tok, reranker, intent
store, tok, reranker, intent = load_all()
def rerank(question, docs, top_k=3):
    inputs = tok([question] * len(docs), [d.page_content for d in docs],
                 padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        scores = reranker(**inputs).logits.squeeze(-1)
    order = torch.argsort(scores, descending=True)[:top_k]
    return [docs[i] for i in order]
def ask_llm(question, context):
    llm = ChatOpenAI(model=LLM_MODEL, base_url=OMNIROUTE_URL, api_key=OMNIROUTE_KEY,
                     temperature=0, timeout=30, max_retries=0)
    prompt = ("You are a helpful college helpdesk assistant. Answer ONLY from the context. "
              "If the answer is not in the context, say you do not know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
    return llm.invoke(prompt).content
if "history" not in st.session_state:
    st.session_state.history = []
for role, text in st.session_state.history:
    st.chat_message(role).write(text)
q = st.chat_input("Type your question here...")
if q:
    st.chat_message("user").write(q)
    topic = intent.predict([q])[0]
    candidates = store.similarity_search(q, k=8)
    best = rerank(q, candidates) if candidates else []
    context = "\n\n".join(d.page_content for d in best)
    try:
        answer = ask_llm(q, context)
        note = "Answer written by the LLM via OmniRoute"
    except Exception:
        answer = "\n\n".join(d.page_content for d in best) if best else "No information found."
        note = "LLM not connected - showing the best matching text from the documents"
    with st.chat_message("assistant"):
        st.write(answer)
        st.caption(f"Detected topic (ML): {topic} | {note}")
        with st.expander("Sources used"):
            for d in best:
                st.text(d.page_content[:300])
    st.session_state.history += [("user", q), ("assistant", answer)]

