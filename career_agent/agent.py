"""The conversation loop: one person, one growing message history, tools run by the SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import anthropic

from .profile import ProfileStore
from .prompts import PLAN_REQUEST, SYSTEM_PROMPT, WRAP_UP, session_opening
from .tools import build_tools

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
MAX_TOKENS = 32000
# Requests in one turn (each tool round-trip is one). A normal turn uses 1-6.
MAX_ITERATIONS = 25

# If the primary model declines a request, the API retries it on a fallback
# model inside the same call instead of returning an empty turn.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

TOOL_LABELS = {
    "web_search": "searching the web",
    "web_fetch": "reading a page",
    "view_profile": "checking notes",
    "record_fact": "noting that",
    "update_fact": "updating notes",
    "track_path": "updating paths",
    "set_action": "noting a next step",
    "save_plan": "saving your plan",
    "save_session_note": "saving a note for next time",
}


@dataclass
class TurnResult:
    text: str
    stop_reason: str | None
    ok: bool = True


@dataclass
class CareerAgent:
    client: anthropic.Anthropic
    store: ProfileStore
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    web: bool = True
    on_text: Callable[[str], None] = lambda text: None
    on_status: Callable[[str], None] = lambda label: None
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.tools = build_tools(self.store, web=self.web)

    # -- public entry points ----------------------------------------------

    def open_session(self) -> TurnResult:
        return self._turn(session_opening(self.store.snapshot(), self.store.is_new))

    def say(self, text: str) -> TurnResult:
        return self._turn(text)

    def request_plan(self) -> TurnResult:
        return self._turn(PLAN_REQUEST)

    def close_session(self) -> TurnResult:
        return self._turn(WRAP_UP)

    # -- one user turn, including every tool round-trip it triggers --------

    def _turn(self, user_text: str) -> TurnResult:
        checkpoint = len(self.history)
        self.history.append({"role": "user", "content": user_text})
        text_parts: list[str] = []
        message = None

        try:
            runner = self.client.beta.messages.tool_runner(
                model=self.model,
                max_tokens=MAX_TOKENS,
                max_iterations=MAX_ITERATIONS,
                # The instructions never change, so they are cached; the top-level
                # marker also caches the conversation so far on each request.
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                cache_control={"type": "ephemeral"},
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                tools=self.tools,
                messages=list(self.history),
                stream=True,
                # Send the full history each request rather than using a server-side
                # message thread: threads expire after 5 idle minutes, which a
                # person thinking about their future will routinely exceed.
                thread=False,
            )
            for stream in runner:
                for event in stream:
                    if event.type == "content_block_delta" and event.delta.type == "text_delta":
                        text_parts.append(event.delta.text)
                        self.on_text(event.delta.text)
                    elif event.type == "content_block_start" and event.content_block.type in (
                        "tool_use",
                        "server_tool_use",
                    ):
                        name = event.content_block.name
                        self.on_status(TOOL_LABELS.get(name, name))
                message = stream.get_final_message()
                # Keep the full content (thinking and tool blocks included): the
                # API needs it back unchanged on the next request.
                self.history.append({"role": "assistant", "content": message.content})
                tool_results = runner.generate_tool_call_response()
                if tool_results is not None:
                    self.history.append(tool_results)
        except Exception:
            # Leave history as it was before this turn so the person can retry.
            del self.history[checkpoint:]
            raise

        stop_reason = message.stop_reason if message else None
        if stop_reason == "refusal":
            # Nothing useful came back; drop the turn so it doesn't poison later requests.
            del self.history[checkpoint:]
            return TurnResult("", stop_reason, ok=False)
        # If the iteration cap cut the turn short, history ends with tool results.
        # That is fine: the person's next message joins them in the same user turn.
        return TurnResult("".join(text_parts), stop_reason)
