from types import SimpleNamespace as NS

import pytest

from rag_agent import BM25Index, ClaudeAgent, OfflineRAG, chunk_text, load_documents


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_documents("docs"))


def test_chunking_overlaps():
    words = " ".join(str(i) for i in range(200))
    chunks = chunk_text(words, size=120, overlap=30)
    assert len(chunks) == 2
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]


def test_short_text_is_one_chunk():
    assert chunk_text("just a few words") == ["just a few words"]


def test_search_finds_right_file(index):
    top, _ = index.search("encoder fault E07")[0]
    assert top.source == "troubleshooting.md"


def test_unknown_query_returns_nothing(index):
    assert index.search("banana smoothie recipe") == []


def test_save_and_load(index, tmp_path):
    path = tmp_path / "idx.json"
    index.save(path)
    assert BM25Index.load(path).search("TCP port")[0][0].source == "setup.md"


def test_offline_answer_has_citation(index):
    answer = OfflineRAG(index).ask("Which TCP port does the controller use?")
    assert "5020" in answer and "[setup.md#" in answer


class FakeClient:
    """Imitates the Anthropic client: first asks for a search, then answers."""

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        if len(self.calls) == 1:
            return NS(stop_reason="tool_use", content=[
                NS(type="tool_use", id="t1", name="search_documents", input={"query": "TCP port"})])
        return NS(stop_reason="end_turn", content=[NS(type="text", text="Port 5020 [setup.md#0]")])


def test_agent_loop_runs_tool_and_answers(index):
    client = FakeClient()
    agent = ClaudeAgent(index, client=client)
    assert agent.ask("Which port?") == "Port 5020 [setup.md#0]"
    tool_result = client.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "5020" in tool_result["content"]
    assert [m["role"] for m in agent.history] == ["user", "assistant", "user", "assistant"]
