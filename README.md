# 🎓 EduMentor-OS

> A multi-agent AI system for automated grading, personalized tutoring, and learning analytics, powered by **LangGraph**, **LangChain** and **Groq**.

[![CI](https://github.com/yassinebenacha/edumentor-os/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinebenacha/edumentor-os/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## 🏗️ Architecture Overview

EduMentor-OS is orchestrated by a **LangGraph StateGraph** that routes tasks to three specialized agents:

```
                    ┌──────────────────────────────┐
                    │        FastAPI Layer          │
                    │ /api/grade  /api/tutor/chat   │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │     LangGraph Main Graph      │
                    │   (graphs/main_graph.py)      │
                    └──────┬───────────────┬────────┘
                           │               │
              ┌────────────▼───┐    ┌──────▼──────────┐
              │  GraderAgent   │    │   TutorAgent     │
              │ (PDF → Score)  │───►│ (Adaptive hints) │
              └────────────────┘    └──────┬───────────┘
                                           │
                                   ┌───────▼───────────┐
                                   │  AnalystAgent      │
                                   │ (Reports/Profiles) │
                                   └───────────────────┘
```

All agents share a **RAG vector store** (ChromaDB) backed by the `data/knowledge_base/` corpus.

---

## 📁 Project Structure

```
edumentor-os/
├── agents/              # LangGraph agent nodes
│   ├── grader_agent.py  # Automated grading with rubric evaluation
│   ├── tutor_agent.py   # Personalized tutoring & Q&A
│   └── analyst_agent.py # Learning analytics & reporting
├── tools/               # LangChain tools bound to agents
│   ├── pdf_parser.py    # Extract text from student PDF submissions
│   ├── rubric_retriever.py  # Load & search grading rubrics
│   ├── student_profile.py   # Read/write persistent student profiles
│   ├── code_executor.py     # Safe sandboxed code execution
│   └── quiz_generator.py    # Adaptive quiz generation
├── graphs/
│   └── main_graph.py    # LangGraph StateGraph orchestration
├── rag/
│   ├── vector_store.py  # ChromaDB ingestion & retrieval
│   └── embeddings.py    # Embedding model factory
├── api/
│   └── main.py          # FastAPI HTTP endpoints
├── data/
│   ├── sample_copies/   # Example student submissions
│   ├── rubrics/         # Grading rubrics (.txt, .pdf, .json)
│   ├── knowledge_base/  # Course content for RAG ingestion
│   └── ingest_data.py   # Loads data/ into ChromaDB
├── demo/                # Terminal demo (run_demo.py)
├── tests/               # pytest suite
├── config.py            # Centralized settings (Pydantic BaseSettings)
├── Dockerfile, docker-compose.yml
├── Makefile, make.ps1   # Task runner (make.ps1 for Windows PowerShell)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

You need a free [Groq API key](https://console.groq.com/keys) for anything that calls the LLM (grading, tutoring, analysis, the demo). Embeddings run locally, so no other key is required.

> **Not yet re-tested:** the commands below were written from the Makefile, Dockerfile and `docker-compose.yml` but have not been run end to end since this README was rewritten. If a step fails, please open an issue.

### Option A: Docker Compose

```bash
git clone https://github.com/yassinebenacha/edumentor-os.git
cd edumentor-os
cp .env.example .env          # then put your GROQ_API_KEY in .env
docker compose up --build
```

The API listens on `http://localhost:8000`, with interactive docs at `http://localhost:8000/docs`. Check it with:

```bash
curl http://localhost:8000/api/health
```

The first start downloads the embedding model (about 90 MB) into the `hf-cache` volume, so it takes a little longer.

### Option B: Local Python with `make`

Requires Python 3.10 or 3.11 (the versions CI tests) and GNU Make. On Windows PowerShell, replace `make <target>` with `.\make.ps1 <target>`.

```bash
git clone https://github.com/yassinebenacha/edumentor-os.git
cd edumentor-os
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
cp .env.example .env          # then put your GROQ_API_KEY in .env

make install                  # pip install -r requirements.txt
make test-unit                # unit tests; LLM calls are mocked (CI uses a dummy key)
make ingest                   # load data/ into the local ChromaDB store
make api                      # FastAPI on http://localhost:8000 with hot reload
```

Other useful targets: `make demo` runs the terminal demo (needs `GROQ_API_KEY`), `make ingest-dry` shows what would be ingested without writing, `make lint` runs ruff, and `make clean` removes caches. Run `make help` for the full list.

---

## 🔑 Configuration

Settings are read from `.env` (or the process environment) by [`config.py`](config.py). Copy `.env.example` to `.env` and fill in what you need. Never commit `.env`.

### Variables in `.env.example`

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | Yes, for LLM features | empty | Groq API key used by the grader, tutor and analyst agents. Without it the API starts and `/api/health` reports `no GROQ_API_KEY set`. |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace sentence-transformers model used for embeddings, run locally. Commented out in `.env.example`. If you change it after ingesting, run `make clean-db` and ingest again, because the stored vectors were built with the old model. |
| `EMBEDDING_DEVICE` | No | `cpu` | Device for the embedding model: `cpu` or `cuda`. Commented out in `.env.example`. |
| `TAVILY_API_KEY` | No | empty | Enables Tavily web search in the tutor agent. When empty, web search is turned off. |
| `LANGSMITH_API_KEY` | No | empty | LangSmith key for tracing. `config.py` stores it but does not switch tracing on: LangChain reads it from the process environment, so tracing only runs when this and `LANGCHAIN_TRACING_V2=true` are exported in the shell or passed to the container. |
| `LANGSMITH_PROJECT` | No | `edumentor-os` | LangSmith project name that traces are grouped under, with the same caveat as above. |

### Optional overrides read by `config.py`

These are not in `.env.example` but can be set in `.env` or the environment.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq chat model id. |
| `LLM_TEMPERATURE` | `0.2` | Defined in settings, but the agents currently set their own temperatures and do not read it. |
| `EMBEDDING_DIMENSIONS` | `384` | Informational: the size of `EMBEDDING_MODEL`'s vectors (384 for MiniLM, 1024 for bge-large). No code reads it yet. |
| `LANGCHAIN_TRACING_V2` | `false` | Stored in settings; see the LangSmith note above. |
| `DATA_DIR` | `./data` | Root data directory. |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Where ChromaDB stores its index. |
| `KNOWLEDGE_BASE_DIR` | `./data/knowledge_base` | Source documents for RAG ingestion. |
| `RUBRICS_DIR` | `./data/rubrics` | Grading rubrics. |
| `API_HOST` | `0.0.0.0` | Not used to bind: `make api` and Docker pass `--host` to uvicorn themselves. |
| `API_PORT` | `8000` | Only shown in the startup log; `make api` and Docker pass `--port` to uvicorn themselves. |
| `ADMIN_API_KEY` | `changeme` | Defined for admin endpoints but not checked by any endpoint yet. |
| `CODE_EXEC_TIMEOUT` | `10` | Maximum seconds a student's code may run in the code executor. |

Docker Compose sets `DATA_DIR`, `CHROMA_PERSIST_DIR`, `KNOWLEDGE_BASE_DIR` and `RUBRICS_DIR` to paths inside the container for you.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET`  | `/api/health` | Status of the API, vector store and LLM configuration |
| `POST` | `/api/grade` | Grade a student PDF (multipart: `file`, `student_id`, optional `rubric_text`) |
| `POST` | `/api/tutor/chat` | Send a message to the adaptive tutor (JSON: `student_id`, `message`, `conversation_history`) |
| `GET`  | `/api/student/{student_id}/profile` | Read a student's learning profile |
| `POST` | `/api/class/analyze` | Class analytics report (JSON: `student_ids`, optional `subject`) |
| `POST` | `/api/knowledge/upload` | Add a PDF or TXT document to the knowledge base or rubric store (multipart: `file`, `subject`, `doc_type`) |

The full request and response schemas are at `/docs` while the API runs.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph |
| LLM | Groq (via `langchain-groq`) |
| Embeddings | HuggingFace sentence-transformers, run locally |
| Vector Store | ChromaDB |
| API | FastAPI + Uvicorn |
| PDF Parsing | PyMuPDF |
| Web Search | Tavily (optional) |
| Config | pydantic-settings |

---

## 🤝 Contributing

Issues and pull requests are welcome. Please use the issue templates, run `make test-unit` and `make lint` before opening a pull request, and add a line to [CHANGELOG.md](CHANGELOG.md) under "Unreleased".

---

## 📄 License

Licensed under the [Apache License 2.0](LICENSE).
