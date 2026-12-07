from langchain_community.document_loaders import PyPDFLoader

pages = PyPDFLoader("data/sample.pdf").load()
print(len(pages))
print(pages[0].page_content[:300])