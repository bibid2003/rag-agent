"""Three ways to answer questions over the index.

* ClaudeAgent  - a true agent: Claude decides when and what to search via tool use,
                 can search several times, then answers with citations.
* OllamaRAG    - classic retrieve-then-generate with a free local model (Ollama).
* OfflineRAG   - no LLM at all; returns the best-matching sentences. Handy for tests
                 and for trying the project without an API key.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Callable

from .retriever import BM25Index, format_hits, tokenize

SYSTEM_PROMPT = """You answer questions about the user's document collection.
Always use the search_documents tool before answering; search again with different
wording if the first results don't cover the question.
Answer only from the retrieved passages and cite each fact with its id, e.g. [setup.md#1].
If the documents don't contain the answer, say so plainly instead of guessing."""

SEARCH_TOOL = {
    "name": "search_documents",
    "description": "Keyword search over the user's documents. Returns the most relevant passages with ids to cite.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search keywords"},
            "k": {"type": "integer", "description": "Number of passages to return (1-8)", "default": 4},
        },
        "required": ["query"],
    },
}

Trace = Callable[[str], None]


class ClaudeAgent:
    """Agent loop: call the model, run any tool it asks for, feed results back, repeat."""

    def __init__(self, index: BM25Index, model: str | None = None, max_steps: int = 5, client=None):
        if client is None:
            import anthropic  # imported here so other backends work without it installed
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.client = client
        self.index = index
        self.model = model or os.getenv("RAG_MODEL", "claude-sonnet-5-5")
        self.max_steps = max_steps
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    def run_tool(self, name: str, args: dict) -> str:
        if name != "search_documents":
            return f"Unknown tool: {name}"
        k = max(1, min(int(args.get("k", 4)), 8))
        return format_hits(self.index.search(args.get("query", ""), k))

    def ask(self, question: str, trace: Trace | None = None) -> str:
        self.history.append({"role": "user", "content": question})
        for _ in range(self.max_steps):
            resp = self.client.messages.create(
                model=self.model, max_tokens=1024, system=SYSTEM_PROMPT,
                tools=[SEARCH_TOOL], messages=self.history,
            )
            self.history.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text").strip()
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    if trace:
                        trace(f"{block.name}({json.dumps(block.input)})")
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": self.run_tool(block.name, block.input)})
            self.history.append({"role": "user", "content": results})
        # Out of steps: close the turn so the conversation stays valid for the next question.
        msg = "I couldn't find a confident answer within the search limit."
        self.history.append({"role": "assistant", "content": msg})
        return msg


def build_prompt(question: str, context: str) -> str:
    return (f"Passages:\n{context}\n\nQuestion: {question}\n\n"
            "Answer using only the passages above and cite their ids like [file.md#0]. "
            "If they don't contain the answer, say so.")


class OllamaRAG:
    """Retrieve once, then generate with a local model served by Ollama (https://ollama.com)."""

    def __init__(self, index: BM25Index, model: str | None = None, k: int = 4,
                 url: str = "http://localhost:11434/api/chat"):
        self.index, self.k, self.url = index, k, url
        self.model = model or os.getenv("RAG_MODEL", "llama3.2")

    def reset(self) -> None:
        pass

    def ask(self, question: str, trace: Trace | None = None) -> str:
        hits = self.index.search(question, self.k)
        if trace:
            trace(f"retrieved {[c.id for c, _ in hits]}")
        body = json.dumps({"model": self.model, "stream": False, "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.split("\n")[0]},
            {"role": "user", "content": build_prompt(question, format_hits(hits))},
        ]}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["message"]["content"].strip()


class OfflineRAG:
    """Extractive answers: the sentences from the top passages that best match the question."""

    def __init__(self, index: BM25Index, k: int = 3, sentences: int = 2):
        self.index, self.k, self.sentences = index, k, sentences

    def reset(self) -> None:
        pass

    def ask(self, question: str, trace: Trace | None = None) -> str:
        hits = self.index.search(question, self.k)
        if trace:
            trace(f"retrieved {[c.id for c, _ in hits]}")
        if not hits:
            return "I couldn't find anything about that in the documents."
        q = set(tokenize(question))
        candidates = []
        for rank, (chunk, _) in enumerate(hits):
            for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
                overlap = len(q & set(tokenize(sent)))
                if overlap:
                    candidates.append((overlap, -rank, sent.strip(), chunk.id))
        candidates.sort(reverse=True)
        seen, unique = set(), []
        for c in candidates:  # overlapping chunks can repeat a sentence
            if c[2] not in seen:
                seen.add(c[2])
                unique.append(c)
        picked = unique[: self.sentences] or [(0, 0, hits[0][0].text[:300], hits[0][0].id)]
        return " ".join(f"{s} [{cid}]" for *_, s, cid in picked)


def make_backend(name: str, index: BM25Index, model: str | None = None):
    if name == "claude":
        return ClaudeAgent(index, model)
    if name == "ollama":
        return OllamaRAG(index, model)
    if name == "offline":
        return OfflineRAG(index)
    raise ValueError(f"Unknown backend: {name}")
