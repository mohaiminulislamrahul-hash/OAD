"""Step 2.7: terminal chat (offline agent on the mock catalog, no LLM)."""

import pytest

from src.agents import create_agent
from src.agents.cli import ChatSession, main, parse_command, render
from src.agents.mocks import MockRetriever


def session():
    out = []
    chat = ChatSession(create_agent(retriever=MockRetriever(), use_llm=False), output=out.append)
    return chat, out


def test_parse_command():
    assert parse_command("/like 2") == ("like", "2")
    assert parse_command("  /PREFS ") == ("prefs", "")
    assert parse_command("ps5 game under $40") is None


def test_render_markdown():
    assert render("**Title** and *why* and _based_", color=False) == "Title and why and based"
    assert "\033[1mTitle\033[0m" in render("**Title**", color=True)
    assert render("$20 * 2 = $40", color=False) == "$20 * 2 = $40"


def test_chat_flow_with_feedback_and_prefs():
    chat, out = session()
    assert chat.handle("hi")
    assert "game" in out[-1] and "headset" in out[-1]
    chat.handle("PS5 racing game under $50")
    assert "Speed Rivals" in out[-1] and "Why:" in out[-1]
    first = chat.recommendations[0]
    chat.handle("/dislike 1")
    assert "won't suggest" in out[-1]
    assert chat.recommendations[0] == first, "numbers on screen stay valid after feedback"
    chat.handle("/prefs")
    assert "PlayStation 5" in out[-1] and "under $50" in out[-1] and "disliked: 1" in out[-1]


def test_invalid_commands_are_explained():
    chat, out = session()
    chat.handle("/like 1")
    assert "no recommendations" in out[-1]
    chat.handle("PS5 racing game")
    chat.handle("/like 9")
    assert "between 1 and" in out[-1]
    chat.handle("/foo")
    assert "Unknown command" in out[-1]
    assert chat.handle("/quit") is False


def test_new_session_forgets_everything():
    chat, out = session()
    chat.handle("PS5 racing game")
    old = chat.config["configurable"]["thread_id"]
    chat.handle("/new")
    assert chat.config["configurable"]["thread_id"] != old and chat.recommendations == []
    chat.handle("/prefs")
    assert "No preferences yet" in out[-1]


def test_agent_errors_do_not_end_the_chat():
    class Broken:
        def invoke(self, payload, config):
            raise TimeoutError("network down")

    out = []
    chat = ChatSession(Broken(), output=out.append)
    assert chat.handle("ps5 game")
    assert "something went wrong" in out[-1]


def test_cli_without_key_exits_with_hint(monkeypatch):
    from src.rag import retriever as retriever_module
    monkeypatch.setattr(retriever_module, "get_retriever", lambda k=5: MockRetriever())
    with pytest.raises(SystemExit, match="--offline"):
        main([])
