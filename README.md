# RAG Evaluation and Accuracy Assessment

An end-to-end Retrieval-Augmented Generation (RAG) project designed to evaluate the quality of document retrieval and LLM-generated answers using **Ragas**. The project uses FAISS for vector storage, Ollama for embeddings, Groq for LLM-based generation, and FastMCP to expose RAG capabilities as MCP tools.

## Overview

Retrieval-Augmented Generation (RAG) combines information retrieval with Large Language Models (LLMs). It allows an LLM to generate answers using relevant information retrieved from external documents rather than relying exclusively on its pretrained knowledge.

However, implementing a RAG pipeline is not enough. Its retrieval quality and answer generation quality must also be evaluated.

This project implements a RAG pipeline and evaluates its performance using four Ragas metrics:

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

The objective is to identify weaknesses in the retrieval and generation stages and improve the overall reliability of the RAG system.

## Key Features

- **PDF Document Ingestion:** Load PDF documents and extract their textual content.
- **Text Chunking:** Split documents into smaller, manageable chunks using Recursive Character Text Splitter.
- **Embedding Generation:** Generate vector embeddings using Ollama.
- **Vector Storage:** Store document embeddings using FAISS.
- **Semantic Retrieval:** Retrieve relevant document chunks based on user queries.
- **LLM-Based Generation:** Generate context-aware answers using Groq.
- **RAG Evaluation:** Evaluate retrieval and generation quality using Ragas.
- **MCP Integration:** Expose ingestion, retrieval and evaluation functionalities as MCP tools using FastMCP.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | Groq |
| Embedding Model | Ollama – mxbai-embed-large |
| Vector Database | FAISS |
| Document Loader | PyPDFLoader |
| Text Splitter | RecursiveCharacterTextSplitter |
| RAG Framework | LangChain |
| Evaluation Framework | Ragas |
| MCP Framework | FastMCP |
| Data Processing | Pandas |

## System Architecture

```text
                 PDF DOCUMENT
                       |
                       v
                Document Loading
                       |
                       v
                  Text Chunking
                       |
                       v
               Embedding Generation
                       |
                       v
                 FAISS Vector Store
                       |
                       v
                  User Query
                       |
                       v
                Similarity Search
                       |
                       v
               Retrieved Contexts
                       |
                       v
                 Groq LLM
                       |
                       v
                Generated Answer
                       |
                       v
               RAG Evaluation
                       |
          +------------+------------+
          |            |            |
          v            v            v
      Faithfulness  Answer       Context
                    Relevancy    Precision
                       |
                       v
                 Context Recall
                       |
                       v
               Evaluation Results
```

## RAG Evaluation Metrics

The project uses four evaluation metrics to assess different aspects of the RAG pipeline.

### 1. Faithfulness

Measures whether the claims in the generated answer are supported by the retrieved context.

A higher score indicates that the generated answer is more grounded in the retrieved information.

### 2. Answer Relevancy

Measures whether the generated answer addresses the user's question.

A higher score indicates that the answer is more relevant to the query.

### 3. Context Precision

Evaluates whether the retrieved contexts are relevant and appropriately ranked.

A higher score indicates better retrieval precision.

### 4. Context Recall

Measures whether the retrieved contexts contain the information required to support the reference answer.

A higher score indicates that the retrieval system captures more of the information needed to answer the question.

## Initial Evaluation Results

The following are the initial results obtained from the RAG pipeline using a dataset of 20 test questions.

| Evaluation Metric | Score |
|---|---:|
| Faithfulness | 97.62% |
| Answer Relevancy | 80.17% |
| Context Precision | 93.75% |
| Context Recall | 65.15% |

### Initial Observations

- **Faithfulness (97.62%):** Generated answers are highly supported by the retrieved contexts.
- **Answer Relevancy (80.17%):** Answers are reasonably relevant, with opportunities to improve response quality.
- **Context Precision (93.75%):** The retrieval system generally retrieves relevant information.
- **Context Recall (65.15%):** Some information required for complete answers is missing from the retrieved contexts.

These results provide a baseline for further experimentation and optimization.

*Note: These are preliminary evaluation results based on 20 test questions, not a guarantee of performance on unseen documents or queries.*

## Project Structure

```text
RAG-Accuracy/
│
├── ingestion.py
├── retrieval.py
├── ragas_dataset.py
├── evaluation.py
├── server.py
├── client.py
├── app.py
│
├── documents/
│   └── research_paper.pdf
│
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
│
├── ragas_dataset.csv
├── ragas_results.csv
├── requirements.txt
├── .env
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ANIKET-GIT-19/RAG-Accuracy.git
```

```bash
cd RAG-Accuracy
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your `.env` file or expose API keys publicly.

### 5. Start Ollama

Ensure Ollama is installed and running, then pull the embedding model:

```bash
ollama pull mxbai-embed-large
```

## Running the Project

### Step 1: Document Ingestion

Run the ingestion module to load the PDF, split it into chunks, generate embeddings and store them in FAISS.

### Step 2: Retrieval and Generation

Run the retrieval module to perform similarity search and generate answers using the retrieved contexts.

### Step 3: Dataset Generation

Generate a Ragas evaluation dataset containing:

- User questions
- Reference answers
- Generated responses
- Retrieved contexts

The dataset is saved as `ragas_dataset.csv`.

### Step 4: RAG Evaluation

Run the evaluation module to calculate the four Ragas metrics and save the results as `ragas_results.csv`.

### Step 5: MCP Integration

Run the FastMCP server to expose the following tools:

- `ingest_document`
- `search_knowledge_base`
- `evaluate_rag`

## Future Improvements

- Experiment with different retrieval parameters, including the number of retrieved chunks (Top-K).
- Optimize chunk size and chunk overlap.
- Compare different embedding models.
- Improve answer generation through prompt optimization.
- Build an interactive Streamlit interface.
- Integrate an MCP client to interact with the RAG server.
- Track evaluation scores across multiple experiments.

## Learning Outcomes

Through this project, the following concepts are explored:

- Retrieval-Augmented Generation architecture.
- Document ingestion and preprocessing.
- Vector embeddings and semantic search.
- FAISS vector database.
- LLM-based answer generation.
- RAG evaluation using Ragas.
- Evaluation metrics and performance analysis.
- Model Context Protocol (MCP) and tool integration.

## Author

**Aniket Chaudhary**

- GitHub: [ANIKET-GIT-19](https://github.com/ANIKET-GIT-19)
- Project Repository: [RAG-Accuracy](https://github.com/ANIKET-GIT-19/RAG-Accuracy)

---

**If you find this project useful, consider giving the repository a star!**
