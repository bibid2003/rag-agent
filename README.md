# RAG Agent — chat with your documents

[![tests](https://github.com/bibid2003/rag-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/bibid2003/rag-agent/actions/workflows/tests.yml)

A small, dependency-light Python project: an LLM agent that answers questions about a
folder of documents using retrieval-augmented generation (RAG), with cited sources.

```
docs/*.md|txt|pdf ──► chunk (120 words, 30 overlap) ──► BM25 index (.rag_index.json)
                                                             │
 question ──► Claude agent ── search_documents(query) ◄──────┘
                  ▲     │        (may search several times)
                  └─────┘
              answer with citations, e.g. [setup.md#0]
```

## Features
- **Agentic retrieval** — Claude decides *when and what* to search using tool calling, can rephrase and search again, then answers only from what it found.
- **BM25 retriever written from scratch** (no vector DB, no embedding model to download).
- **Three backends**: `claude` (agent, needs an API key), `ollama` (free local model), `offline` (no LLM; extractive answers — good for demos and tests).
- **Evaluation script** reporting hit@k and MRR on a labelled question set.
- **Unit tests**, including the agent loop tested with a fake client (no API calls).

## Quick start
```bash
pip install -r requirements.txt
python app.py ingest docs/                       # build the index
python app.py ask "How do I recover after an emergency stop?"   # offline backend
python evaluate.py                               # retrieval metrics
python -m pytest -q                              # tests
```

### With Claude (agent mode)
```bash
export ANTHROPIC_API_KEY=...            # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
python app.py chat --backend claude
```
You'll see each tool call the agent makes (`· search_documents({"query": ...})`) before its answer.
Set `RAG_MODEL` or `--model` to pick a different model.

### With a free local model
Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, then
`python app.py chat --backend ollama`.

## Use your own documents
Put `.md`, `.txt` or `.pdf` files in any folder and run `python app.py ingest path/to/folder`.
Tune chunking with `--chunk-size` and `--overlap`.

## Project layout
| File | Purpose |
|---|---|
| `rag_agent/ingest.py` | load files, split into overlapping chunks |
| `rag_agent/retriever.py` | BM25 ranking, save/load index |
| `rag_agent/agent.py` | Claude tool-use agent loop, Ollama and offline backends |
| `app.py` | command-line interface (`ingest`, `ask`, `chat`) |
| `evaluate.py` | hit@k / MRR on `eval_questions.json` |
| `tests/test_rag.py` | pytest suite |
| `docs/` | sample manual for a fictional GX-200 gantry robot |

## Design notes
- **Why BM25 instead of embeddings?** Strong baseline for technical manuals (exact terms like
  "E07" or "Kp" matter), zero downloads, fully explainable scores. Embeddings are a natural next step.
- **Why an agent instead of a single retrieval?** Follow-up or vague questions ("what about the other fault?")
  often need a reworded search; letting the model call the tool handles this.
- **Grounding:** the system prompt requires citations and an explicit "not in the documents" answer.

## Ideas to extend
1. Hybrid search: add sentence-transformer embeddings and combine scores with BM25.
2. A Streamlit or Flask web UI.
3. Answer-level evaluation (does the answer contain the expected fact?) alongside retrieval metrics.
4. More tools for the agent, e.g. `list_documents` or `read_full_document`.
