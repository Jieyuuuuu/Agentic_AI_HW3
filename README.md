# Assignment 3: Autonomous Financial Analyst (Completed)

This repository contains the completed version of Assignment 3. The goal was to build a robust Retrieval-Augmented Generation (RAG) agent using LangChain and LangGraph to answer complex questions about Apple and Tesla's SEC 10-K financial reports.

## 🌟 Key Improvements in this Version

Compared to the default sample code, this finished version includes several critical upgrades:
- **Better PDF Loader:** Switched from `PDFPlumberLoader` to `PyMuPDFLoader` in `build_rag.py` for faster, non-blocking execution and better preservation of table formatting.
- **Enhanced Retrieval:** Increased the retriever's `k` value to 15 in `langgraph_agent.py` to ensure the agent gets enough context.
- **Optimized Chunking:** Configured `chunk_size=2000` with `chunk_overlap=300`. This provides the necessary "Context Completeness" so that flattened table rows stay attached to their column headers (e.g., Year 2024, 2023).
- **Smart Graph Prompting:** 
  - **Router:** Hardened to enforce strict JSON output.
  - **Grader:** Constrained to strict binary output (`yes`/`no`) to prevent state machine crashes.
  - **Generator:** Added explicit rules ("CRITICAL INSTRUCTION FOR READING TABLES") instructing the model to distinguish between columns representing different years and to pay attention to units like "millions" vs "billions".

## 🛠️ Prerequisites

* Python 3.11 (Strict requirement)
* OpenRouter API Key (Using `openai/gpt-4o-mini` as the main LLM)
* Local Embedding Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

## ⚙️ Environment Setup

### 1. Virtual Environment Setup

**For Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```
*(Make sure `pymupdf` is installed since it replaced the original loader)*

### 3. Environment Variables (.env)

Rename `.env_example` to `.env` in the root directory and add your OpenRouter API Key:
```env
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

## 🚀 Execution Order

**Step 1: Build the Vector Database**
```powershell
python build_rag.py
```
*This script will load the PDFs from the `data/` folder, chunk them (size: 2000), generate embeddings using MiniLM, and store them locally in `chroma_db/`.*

**Step 2: Run the Evaluator**
```powershell
python evaluator.py
```
*This benchmarks the agent against a strict grading suite ("LLM-as-a-Judge") and outputs a final score along with evaluation logs.*

## 📂 File Descriptions

* **`data/`**: Folder containing the raw PDF financial reports.
* **`chroma_db/`**: Generated vector database storage containing embeddings.
* **`build_rag.py`**: The ingestion script that parses PDFs and constructs the RAG vector store.
* **`langgraph_agent.py`**: The core graph logic. It implements the workflow routing (`retrieve`, `grade`, `rewrite`, `generate`).
* **`evaluator.py`**: The benchmark testing script that assesses the agent's performance.
* **`report.md`**: The final assignment report detailing design choices and implementation challenges.
  
