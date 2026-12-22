# AI Research Paper Assistant

A complete, modular RAG-powered research assistant that lets you upload academic
research papers (PDF), summarize them, extract key information, and ask questions
about their contents — with answers grounded in the retrieved document passages
and page references.

Built for the B.Tech Artificial Intelligence and Data Science portfolio.

## Project Overview

The AI Research Paper Assistant acts as a personal AI research assistant for
students, researchers, and academic professionals. Users upload one or more
research papers in PDF format, and the application:

* Extracts text and metadata from each PDF.
* Splits text into overlapping chunks and embeds them with Sentence
  Transformers.
* Stores embeddings in a FAISS vector index.
* Retrieves relevant chunks for user queries and generates grounded answers
  (RAG).
* Produces structured summaries (objective, methodology, findings, limitations,
  future directions, etc.).
* Compares multiple papers side by side.
* Extracts keywords, domains, and algorithms with visual charts.
* Exports summaries, comparisons, findings, and chats to PDF/TXT.

## Problem Statement

Reading and synthesizing academic research papers is time-consuming. Students
and researchers often need to quickly grasp a paper's objective, methodology,
results, and limitations, compare multiple papers, and locate specific findings
across long documents. This assistant automates extraction, summarization, and
question answering over a personal corpus of research papers.

## Features

| Feature | Description |
|---|---|
| Professional dashboard | Dark/light UI with metric cards, document table, and charts |
| PDF upload | Upload one or multiple PDFs; extract text, page count, and handle invalid/scanned PDFs |
| Structured summarization | Short / Detailed / Bullet-point / Beginner-friendly summaries covering objective, problem statement, methodology, algorithms, datasets, results, limitations, future work |
| RAG-powered chat | Ask questions with source passages and page references; conversation history persisted in-session |
| Research analysis | Domain, algorithm, and keyword detection per paper |
| Multi-paper comparison | Side-by-side structured comparison table across papers |
| Keyword extraction | Frequent technical terms with bar-chart visualization |
| Export | Download summaries, comparisons, findings, and chats as PDF or TXT |
| Configurable LLM | No LLM (retrieval-only), Hugging Face Inference API, or local Transformers |

## Technology Stack

* Python
* Streamlit — UI framework
* LangChain ecosystem (langchain, langchain-community)
* Sentence Transformers — embeddings (`all-MiniLM-L6-v2`)
* FAISS — vector store
* PyMuPDF (`fitz`) — PDF text extraction
* Hugging Face — LLM inference (optional, free tier)
* Plotly — data visualizations
* Pandas — data handling
* python-dotenv — environment configuration
* ReportLab — PDF export

## RAG Architecture

```
1. PDF Upload  →  PyMuPDF text extraction  →  per-page text
2. Chunking    →  overlapping chunks      →  chunk + page metadata
3. Embeddings  →  Sentence Transformers   →  vectors (384-dim)
4. Vector Store→  FAISS IndexFlatL2       →  persisted index + metadata
5. Retrieval   →  query embedding + FAISS →  top-k relevant chunks
6. Generation  →  LLM + retrieved context →  grounded answer with citations
```

Retrieved chunks are passed to the LLM with explicit instructions to answer
only from the provided sources and to state when information is insufficient.
Page references are preserved from the original PDF pages.

## System Workflow

1. User uploads one or more PDFs on the **Upload PDFs** page.
2. Each PDF is validated, text is extracted, and the document is chunked.
3. Chunks are embedded and added to the FAISS index (saved to `data/`).
4. On the **Research Chat (RAG)** page, the user asks a question.
5. The question is embedded, the top-k chunks are retrieved from FAISS, and
   the LLM generates a grounded answer with source/page citations.
6. Summaries, comparisons, and chats can be exported as PDF/TXT.

## Installation Instructions

### Prerequisites

* Python 3.9 or higher
* `pip`

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/AI-Research-Paper-Assistant.git
cd AI-Research-Paper-Assistant
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
# or: venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment (optional)

Create a `.env` file in the project root:

```bash
# Only needed if you want synthesized answers from an LLM
HUGGINGFACE_API_TOKEN=your_huggingface_token_here
```

The app works without an LLM token in retrieval-only mode: it returns the most
relevant passages with page references but does not fabricate a synthesized
answer. Never hardcode API keys — always use `.env`.

## How to Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### Using the app

1. Go to **Upload PDFs** and upload your research papers.
2. Visit **Dashboard** to see an overview.
3. Use **Summarization** for structured paper summaries.
4. Use **Research Chat (RAG)** to ask questions with page references.
5. Use **Paper Analysis** / **Keyword Extraction** for quick heuristics.
6. Use **Multi-Paper Comparison** to compare papers side by side.
7. Use **Export** to download summaries, comparisons, or chats as PDF/TXT.

## Screenshots

Add screenshots of the running app to the `screenshots/` folder:

```
screenshots/
  dashboard.png
  upload.png
  chat.png
  comparison.png
```

Then reference them here:

```markdown
![Dashboard](screenshots/dashboard.png)
![Chat](screenshots/chat.png)
```

## Project Structure

```
AI-Research-Paper-Assistant/
├── app.py                 # Streamlit application entry point
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── .gitignore             # Git ignore rules
├── modules/
│   ├── pdf_processor.py   # PDF text extraction & metadata
│   ├── text_chunker.py    # Overlapping text chunking
│   ├── embedding_engine.py# Sentence Transformers embeddings
│   ├── vector_store.py    # FAISS vector store (save/load/search)
│   ├── rag_pipeline.py    # Retrieval + grounded answer generation
│   ├── summarizer.py      # Structured paper summarization
│   ├── paper_analyzer.py  # Heuristic analysis & comparison
│   └── export_manager.py  # PDF/TXT export
├── assets/                # Static assets
├── data/                  # FAISS index & metadata (runtime)
└── screenshots/           # App screenshots
```

## Future Improvements

* Support for more document formats (DOCX, TXT, HTML).
* Persistent per-user libraries with user accounts.
* Citation export to BibTeX/APA.
* Hybrid search (BM25 + vector) for better retrieval.
* Query decomposition and multi-hop reasoning.
* Evaluation harness (RAGAS) for answer quality.
* Deployment to Streamlit Cloud / Hugging Face Spaces.

## License

MIT License. Built for educational / portfolio use.
