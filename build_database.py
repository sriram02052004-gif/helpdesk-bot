from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
pages = []
for pdf in Path("data").glob("*.pdf"):
    loaded = PyPDFLoader(str(pdf)).load()
    print(pdf.name, "->", len(loaded), "pages")
    pages += loaded
if not pages:
    raise SystemExit("data folder-la PDF illa")
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50).split_documents(pages)
emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
QdrantVectorStore.from_documents(chunks, emb, path="qdrant_db", collection_name="college")
print("Database ready. Total pages:", len(pages), "| Total chunks:", len(chunks))
