# College Helpdesk Chatbot (RAG)

A chatbot that answers student questions (courses, fees, placement and more) from the college's own PDF documents. The answer is always grounded in the documents, and the sources used are shown with every answer.

## Tech used
| Part | Technology |
|---|---|
| RAG pipeline | LangChain (PDF loading, text splitting) |
| Embeddings | FastEmbed, model `BAAI/bge-small-en-v1.5` |
| Vector database | Qdrant (local mode) |
| Transformer | Hugging Face cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (re-ranker) |
| Machine learning | scikit-learn, TF-IDF + Logistic Regression (question topic classifier) |
| LLM access | OmniRoute AI gateway (OpenAI-compatible endpoint) with a Groq model, called through LangChain `ChatOpenAI` |
| Web app | Streamlit |

## How it works
```
Question -> ML topic detection -> Qdrant search (top 8 chunks)
         -> Transformer re-ranker (best 3 chunks) -> LLM via OmniRoute -> Answer + Sources
```
1. College PDFs are read and split into 400-character chunks with 50 characters of overlap.
2. Each chunk is converted into a vector (embedding) and stored in Qdrant.
3. For a question, the ML classifier predicts the topic (academics, placement, fees, hostel, general).
4. Qdrant returns the 8 most similar chunks.
5. The cross-encoder re-ranker reads the question together with each chunk and keeps the best 3.
6. The LLM writes the answer using only those chunks.
7. If the LLM is not reachable, the app falls back to showing the best matching document text.

## Project files
```
helpdesk-bot/
  data/                 college PDFs (not uploaded to git)
  app.py                main Streamlit app
  build_database.py     PDFs -> chunks -> embeddings -> Qdrant
  intent_test.py        test script for the ML topic classifier
  rerank_test.py        test script for the transformer re-ranker
  requirements.txt
  .gitignore
```

## Setup and run (Windows PowerShell)
1. Install Python 3.12 and create a virtual environment:
```
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```
2. Put the college PDFs (text based, not scanned images) in the `data` folder.
3. Build the vector database:
```
python build_database.py
```
Run this again (after deleting the `qdrant_db` folder) whenever the PDFs change.
4. Start OmniRoute (default endpoint `http://localhost:20128/v1`), connect a provider, and create an API key in its dashboard.
5. Set the environment variables (use your own key, never commit it):
```
$env:OMNIROUTE_API_KEY="your_key_here"
$env:LLM_MODEL="allam-2-7b"
```
6. Run the app:
```
streamlit run app.py
```

## Design decisions
- Chunk size 400 instead of 800: with 800 characters, the course list got mixed with unrelated text such as company names.
- Top 3 chunks are shown, because one list can be split across two or three chunks.
- A re-ranker is used because vector search is approximate; the cross-encoder scores the question and chunk together, which is more accurate.
- Chunk overlap keeps a sentence from being cut in the middle.
- OmniRoute gives one endpoint for many LLM providers, so the app does not depend on a single provider.

## Known limitations
- The topic classifier is trained on only about 40 example questions, so some questions are labelled with a nearby topic (for example, a hostel fee question can be labelled as fees). More training data will improve it.
- Scanned (image only) PDFs are not supported because the text cannot be extracted.
- The app answers only from the provided documents; if the information is not in the PDFs, it says so or shows the closest text.

## Possible improvements
- Add more training data and more topic categories (for example, courses).
- Add OCR support for scanned PDFs.
- Show the PDF name and page number next to each source.
