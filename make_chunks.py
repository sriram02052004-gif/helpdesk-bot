from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
pages = PyPDFLoader("data/sample.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(pages)
print("Pages:", len(pages))
print("Chunks:", len(chunks))
print("--- First chunk ---")
print(chunks[0].page_content)
