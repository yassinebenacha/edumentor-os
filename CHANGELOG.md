# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Apache License 2.0 (`LICENSE`).
- `.gitignore` covering Python caches, virtual environments, `.env` files, the local ChromaDB store and model caches.
- GitHub issue templates (bug report, feature request) and a pull request template.
- This changelog.
- README tables documenting every variable in `.env.example` and the optional overrides read by `config.py`.

### Changed
- README quickstart rewritten around the `make` targets and Docker Compose, with the real API endpoints and the Groq / local embeddings stack.

### Removed
- Committed `__pycache__/` bytecode files.

## [1.0.0] - 2026-04-05

First public version. The API reports this version; no git tag has been created for it yet.

### Added
- LangGraph `StateGraph` that routes requests to three agents: grader, tutor and analyst.
- Grader agent that scores PDF exam copies against a rubric and updates the student profile.
- Tutor agent with conversation history and optional Tavily web search.
- Analyst agent for class-level analysis.
- Tools: PDF parser (PyMuPDF), sandboxed Python code executor, rubric retriever, student profile store and quiz generator.
- RAG layer on ChromaDB with local HuggingFace sentence-transformers embeddings.
- Groq as the LLM provider.
- FastAPI service with `/api/health`, `/api/grade`, `/api/tutor/chat`, `/api/student/{student_id}/profile`, `/api/class/analyze` and `/api/knowledge/upload`.
- Data ingestion script (`data/ingest_data.py`) and terminal demo (`demo/run_demo.py`).
- Dockerfile, Docker Compose file, `Makefile`, `make.ps1` for Windows, and a GitHub Actions workflow for lint, unit tests and a Docker build.

[Unreleased]: https://github.com/yassinebenacha/edumentor-os/compare/f743a71...HEAD
[1.0.0]: https://github.com/yassinebenacha/edumentor-os/tree/f743a71
