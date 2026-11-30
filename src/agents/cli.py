"""Terminal chat with the recommender agent (Phase 2 handoff).

    python -m src.agents.cli             # real index + LLM (key in .env)
    python -m src.agents.cli --offline   # real index, rule-based, no prompts used

Commands: /like N, /dislike N, /prefs, /new, /help, /quit.
The loop only talks to the compiled graph through ``invoke`` and
``get_state`` - exactly the interface the Phase 4 UI uses.
"""

from __future__ import annotations

import os

# Keep model-loading noise out of the chat (must be set before the imports below).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import logging
import re
import sys
import time
import uuid
from typing import Any, Callable

from langchain_core.messages import HumanMessage

from src.agents.nodes import describe_constraints
from src.agents.schemas import UserPreferences

HELP = """Commands:
  /like N      like recommendation N of the last answer
  /dislike N   dislike recommendation N (it will not be shown again)
  /prefs       show what the agent remembers about your preferences
  /new         start a new session (forget everything)
  /help        show this help
  /quit        exit
Anything else is sent to the agent, e.g. "a racing game for PS5 under $40"."""

COMMANDS = {"like", "dislike", "prefs", "new", "help", "quit", "exit", "q"}


def parse_command(text: str) -> tuple[str, str] | None:
    """'/like 2' -> ('like', '2'); None for normal chat messages."""
    match = re.fullmatch(r"/(\w+)\s*(.*)", text.strip())
    if not match:
        return None
    return match.group(1).lower(), match.group(2).strip()


def render(markdown: str, color: bool) -> str:
    """Minimal Markdown for terminals: **bold**, *italic* / _italic_."""
    bold, italic, reset = ("\033[1m", "\033[3m", "\033[0m") if color else ("", "", "")
    text = re.sub(r"\*\*(.+?)\*\*", rf"{bold}\1{reset}", markdown)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", rf"{italic}\1{reset}", text)
    return re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", rf"{italic}\1{reset}", text)


def describe_preferences(preferences: UserPreferences | None, liked: list, disliked: list) -> str:
    if preferences is None or preferences.is_empty():
        text = "No preferences yet."
    else:
        text = f"Preferences: {describe_constraints(preferences)}"
        if preferences.use_case:
            text += f" (use case: {preferences.use_case})"
    return f"{text}\nLiked: {len(liked)} item(s), disliked: {len(disliked)} item(s)."


class ChatSession:
    """One terminal conversation; testable without a real terminal."""

    def __init__(self, agent, output: Callable[[str], None] = print, color: bool = False):
        self.agent = agent
        self.output = output
        self.color = color
        self.new_thread()

    def new_thread(self) -> None:
        self.config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
        self.recommendations: list = []

    def handle(self, text: str) -> bool:
        """Process one input line. Returns False when the user wants to quit."""
        text = text.strip()
        if not text:
            return True
        command = parse_command(text)
        if command is None:
            self._invoke({"messages": [HumanMessage(text)]})
            return True
        name, argument = command
        if name in {"quit", "exit", "q"}:
            return False
        if name == "help" or name not in COMMANDS:
            self.output(HELP if name == "help" else f"Unknown command /{name}.\n{HELP}")
        elif name == "new":
            self.new_thread()
            self.output("Started a new session. What are you looking for?")
        elif name == "prefs":
            values = self.agent.get_state(self.config).values
            self.output(describe_preferences(values.get("preferences"), values.get("liked_ids", []),
                                             values.get("disliked_ids", [])))
        else:  # like / dislike
            if not argument.isdigit() or not 1 <= int(argument) <= len(self.recommendations):
                shown = len(self.recommendations)
                self.output(f"Use /{name} N with N between 1 and {shown}." if shown
                            else "There are no recommendations to rate yet.")
                return True
            item = self.recommendations[int(argument) - 1]
            self._invoke({"feedback": {"action": name, "item_id": item.item_id}})
        return True

    def _invoke(self, payload: dict[str, Any]) -> None:
        started = time.perf_counter()
        try:
            state = self.agent.invoke(payload, self.config)
        except Exception as error:  # noqa: BLE001 - keep the chat alive
            self.output(f"Sorry, something went wrong ({type(error).__name__}: {error}). Please try again.")
            return
        # /like N refers to the numbers on screen: those of the last answer
        # that listed products (feedback does not renumber them).
        if "messages" in payload:
            self.recommendations = list(state.get("recommendations", []))
        reply = state["messages"][-1].content
        elapsed = time.perf_counter() - started
        self.output(f"\nagent> {render(reply, self.color)}\n" + (f"\033[2m({elapsed:.1f} s)\033[0m"
                                                                if self.color else f"({elapsed:.1f} s)"))


def _quiet_logging() -> None:
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")
    for name in ("httpx", "huggingface_hub", "transformers", "sentence_transformers", "chromadb",
                 "torch", "torch.distributed.elastic.multiprocessing.redirects"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chat with the video game recommender")
    parser.add_argument("--offline", action="store_true",
                        help="no LLM: rule-based extraction and template explanations (uses no prompts)")
    args = parser.parse_args(argv)
    _quiet_logging()
    try:
        import readline  # noqa: F401 - arrow keys and input history
    except ImportError:
        pass

    from src.agents import create_agent
    from src.utils.llm import LLMNotConfiguredError

    print("Loading catalog index and models...")
    try:
        agent = create_agent(use_llm=False if args.offline else True)
    except LLMNotConfiguredError as error:
        sys.exit(f"{error}. Or set LLM_PROVIDER=\"ollama\" in .env, or run with --offline.")
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Cannot open the product index: {error}")

    color = sys.stdout.isatty()
    session = ChatSession(agent, color=color)
    from src.utils import config
    model = config.OLLAMA_MODEL if config.LLM_PROVIDER == "ollama" else config.LLM_MODEL_NAME
    mode = "offline (no LLM)" if args.offline else f"{config.LLM_PROVIDER}: {model}"
    print(f"Video game shopping assistant - {mode} mode. Type /help for commands, /quit to exit.")
    while True:
        try:
            line = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not session.handle(line):
            break
    print("Bye!")


if __name__ == "__main__":
    main()
