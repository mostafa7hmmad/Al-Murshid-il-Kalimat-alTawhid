# Al-Murshid ilā Kalimat al-Tawḥīd

المرشد إلى كلمة التوحيد

An Arabic-first retrieval-augmented generation (RAG) assistant grounded in *Kalimat al-Tawhid* by Shaykh ʿAbd al-Razzāq ibn ʿAbd al-Muḥsin al-Badr. Ask questions in Arabic and receive answers grounded in retrieved passages from the book.

## System Architecture

![Arabic-First RAG Chat Pipeline Architecture](assets/arabic-first-rag-architecture.jpg)

## Retrieval evaluation

Results on the `BOOK_TAWHID Gold Set` (27 retrieval queries):

| Retrieval method | Recall@5 | Recall@8 | MRR@5 | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| Dense (BGE-M3) | 0.9259 | 0.9259 | 0.8642 | 0.8672 |
| BM25 | 1.0000 | 1.0000 | 0.9815 | 0.9577 |
| Hybrid RRF | 1.0000 | 1.0000 | 0.9105 | 0.9210 |
| Hybrid + Reranker | 1.0000 | 1.0000 | 0.9630 | 0.9606 |

## How it works

1. **Query understanding** interprets the user's question and asks one focused clarification when needed.
2. **Hybrid retrieval** combines local BGE-M3 dense search with Arabic-normalized BM25 using weighted reciprocal-rank fusion.
3. **Reranking** uses a local BGE cross-encoder to prioritize the most relevant passages.
4. **Answer generation** uses GLM-5.3-Flash (`zai-org/glm-5.3-flash`) through Deploy.com's OpenAI-compatible API and returns an Arabic answer grounded in the retrieved book content.
5. **Per-user persistent history** stores each user's sessions, conversation turns, persona state, and shown video IDs in a local SQLite database (`storage/chat_history.sqlite`), keyed by a persistent `uid` / `sid` URL pair and browsable from a Gemini-style collapsible sidebar.
6. **Conversation policies** apply strict Arabic-only language checks, multi-dialect greeting handling, and contextual YouTube video cards when genuinely helpful.

The embedding and reranking models run on the host machine. Set `MODEL_DEVICE=auto` to use CUDA when PyTorch detects a compatible GPU; otherwise the application falls back to CPU. Query understanding and answer generation require an API key and an internet connection.

## Requirements

- Windows, macOS, or Linux
- Python 3.12 recommended
- A CUDA-capable NVIDIA GPU is optional; CPU inference is supported but slower
- The BGE-M3 and BGE reranker model files, stored locally (not included in this repository)
- A Deploy.com API key for GLM-5.3-Flash
- The preprocessed book dataset (available on request; see [Dataset and book](#dataset-and-book))

Install a PyTorch build that matches your operating system and CUDA setup by following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the remaining project dependencies.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/mostafa7hmmad/Al-Murshid-il-Kalimat-al-Taw-d.git
cd Al-Murshid-il-Kalimat-al-Taw-d
```

### 2. Get the preprocessed dataset

Request the preprocessed dataset from the maintainer, then place `book_structure_repaired.json` at `DataSet/book_structure_repaired.json`, or set `BOOK_JSON_PATH` in your `.env` to its location. The dataset and source book are intentionally not committed to this repository.

### 3. Prepare the local models

Download the model files and place them in these directories, or set the corresponding paths in `.env`:

| Model | Default directory |
| --- | --- |
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | `embedding-models/bge-m3` |
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `rerankers/BGE-Reranker-v2-M3` |

The models are loaded from local files at runtime; the application does not download them automatically.

### 4. Create an environment and install dependencies

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Then, on either platform:

```bash
python -m pip install --upgrade pip
```

Install the matching PyTorch build as described above, then install the project requirements:

```powershell
python -m pip install -r requirements.txt
```

### 5. Configure the Deploy.com LLM API

Copy the example environment file and set your API key. Never commit `.env` or API tokens.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Set your Deploy.com API key in `GENERATION_LLM_API_KEY` in `.env`. The default model is `zai-org/glm-5.3-flash`; the model name and primary and fallback API base URLs can also be changed there.

### 6. Build the local search indexes

Run this once after the dataset and embedding model are in place. It creates the ChromaDB, SQLite parent-document, and BM25 indexes under `storage/`.

```bash
python scripts/build_index.py
```

### 7. Start the app

```bash
python -m streamlit run ui/app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`.

### 8. Run tests (optional)

```bash
python -m pytest -q
```

## Configuration

The `.env.example` file documents the main settings. Common options include:

| Variable | Purpose |
| --- | --- |
| `GENERATION_LLM_API_KEY` | API credential used for query understanding and answer generation |
| `GENERATION_LLM_MODEL` | Model name (default: `zai-org/glm-5.3-flash`) |
| `GENERATION_LLM_BASE_URL` | Primary Deploy.com API endpoint |
| `GENERATION_LLM_FALLBACK_BASE_URL` | Optional regional Deploy.com fallback endpoint |
| `EMBEDDING_MODEL_PATH` | Local BGE-M3 model directory |
| `RERANKER_MODEL_PATH` | Local BGE reranker directory |
| `MODEL_DEVICE` | `auto`, `cuda`, or `cpu` |
| `MODEL_DTYPE` | `float16`, `float32`, or `auto` |
| `BOOK_JSON_PATH` | Preprocessed book JSON used to build the indexes |

The local SQLite chat-history database is created automatically at `storage/chat_history.sqlite` on first run to persist per-user sessions (`uid`/`sid`) across browser reloads and server restarts.

## Dataset and book

The processed dataset is available from the maintainer on request. It is excluded from this repository. The source book, *Kalimat al-Tawhid*, is available from [IslamHouse](https://d1.islamhouse.com/data/ar/ih_books/single_010/ar_Klmt_AlTu7eed.pdf). The app's indexing script expects the preprocessed JSON dataset; the PDF is the source text and is not used directly by the app.

## Repository exclusions

This repository omits the dataset, generated evaluation outputs and indexes, local model weights, local credentials, and project planning documents. Users supply the dataset, model files, and API credential locally.

## Maintainer

Developed by [Mostafa Hammad](https://www.linkedin.com/in/mostafa-hammad-154b42317/). 
