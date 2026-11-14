"""The agent's tools: memory about the person, plan output, and web research."""

from __future__ import annotations

import json
from typing import Any, Literal

from anthropic import beta_tool

from .profile import ProfileError, ProfileStore

Category = Literal[
    "interests", "strengths", "values", "work_style", "dislikes", "education",
    "experience", "constraints", "resources", "goals", "open_questions",
]
Basis = Literal["stated", "inferred", "confirmed"]
PathStatus = Literal["exploring", "shortlisted", "chosen", "ruled_out"]
ActionStatus = Literal["todo", "doing", "done", "skipped"]

# Server-side tools: Anthropic runs these, so there is nothing to implement here.
WEB_TOOLS: list[dict[str, Any]] = [
    {"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
    {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 5},
]


def _ok(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _err(exc: Exception) -> str:
    # Returned as text so the model can read the problem and correct its call.
    return f"Error: {exc}"


def build_tools(store: ProfileStore, web: bool = True) -> list[Any]:
    """Create the tool set bound to one person's profile."""

    @beta_tool
    def view_profile() -> str:
        """Read everything currently recorded about the person.

        Returns facts by category (with ids and whether each was stated, inferred or confirmed), career paths
        under consideration, actions and their status, and recent session notes.
        Call this before drafting or revising a plan so the plan rests on the
        current record rather than on your memory of the conversation.
        """
        return _ok(store.snapshot())

    @beta_tool
    def record_fact(category: Category, text: str, basis: Basis) -> str:
        """Save one thing you learned about the person so later sessions remember it.

        Record as you go, one fact per call, in a sentence that
        will still make sense months later without the conversation around it.
        Include the evidence when there is some ("ran the school robotics club's
        build team for two years", not "good leader").

        Args:
            category: Which part of the picture this belongs to. Use open_questions
                for things neither of you knows yet and that matter to the plan.
            text: The fact, written in third person.
            basis: "stated" if they told you directly; "inferred" if it is your
                reading of what they said; "confirmed" if you put an inference to
                them and they agreed.
        """
        try:
            return _ok(store.add_fact(category, text, basis))
        except ProfileError as exc:
            return _err(exc)

    @beta_tool
    def update_fact(
        fact_id: str,
        text: str = "",
        basis: Basis | None = None,
        retire: bool = False,
        reason: str = "",
    ) -> str:
        """Correct, confirm or retire a fact that is already recorded.

        People change their minds and learn about themselves; keep the record current
        instead of adding a contradicting fact alongside the old one.

        Args:
            fact_id: Id of the existing fact, e.g. "f3".
            text: New wording, if the content changed. Leave empty to keep it.
            basis: New basis, e.g. "confirmed" once they agree with an inference.
            retire: True when the fact no longer holds. It stays in history but
                stops appearing in the profile.
            reason: Short note on what changed and why.
        """
        try:
            return _ok(store.update_fact(fact_id, text or None, basis, retire, reason or None))
        except ProfileError as exc:
            return _err(exc)

    @beta_tool
    def track_path(
        title: str,
        status: PathStatus,
        fit: str = "",
        concerns: str = "",
        path_id: str = "",
    ) -> str:
        """Add or update a career or work path under consideration.

        Record paths that were ruled out too, with the reason in `concerns`, so they are not
        proposed again later.

        Args:
            title: The path, specific enough to research ("licensed electrician via
                union apprenticeship", not "trades"). May be empty when updating.
            status: exploring (worth a look), shortlisted (a serious candidate),
                chosen (the direction the person picked), ruled_out.
            fit: Why it suits this person, tied to what is in their profile.
            concerns: Honest downsides, risks, or the reason it was ruled out.
            path_id: Id of an existing path to update, e.g. "p2". Empty for new.
        """
        try:
            return _ok(store.track_path(title, status, fit, concerns, path_id or None))
        except ProfileError as exc:
            return _err(exc)

    @beta_tool
    def set_action(
        description: str = "",
        why: str = "",
        due: str = "",
        status: ActionStatus = "todo",
        reflection: str = "",
        action_id: str = "",
    ) -> str:
        """Add or update a small step the person agreed to take before next session.

        Examples: talk to someone in the job, try a free intro course, visit a
        training provider, apply for one thing. Open actions are shown
        to you at the start of the next session so you can ask how they went.

        Args:
            description: What they will do. Required for a new action.
            why: What this step is meant to find out or move forward.
            due: When, as they put it or as an ISO date.
            status: todo, doing, done or skipped.
            reflection: What they learned or how it felt, once they report back.
                A skipped step is information too; note why if they say.
            action_id: Id of an existing action to update, e.g. "a1". Empty for new.
        """
        try:
            return _ok(store.set_action(description, why, due, status, reflection, action_id or None))
        except ProfileError as exc:
            return _err(exc)

    @beta_tool
    def save_plan(title: str, markdown: str) -> str:
        """Write the person's plan to a Markdown file they keep.

        Each call saves a new dated version; earlier versions are kept. Save only after you have
        talked the plan through with them, and tell them where the file is.

        Args:
            title: Short title for this version of the plan.
            markdown: The complete plan, written to the person in plain language.
        """
        try:
            path = store.save_plan(title, markdown)
            return _ok({"saved_to": str(path)})
        except ProfileError as exc:
            return _err(exc)

    @beta_tool
    def save_session_note(note: str) -> str:
        """Leave a short handoff note for the next session.

        Cover where the conversation got to, what the person was weighing, their mood about it, and what to
        pick up first next time. Facts belong in record_fact, not here.

        Args:
            note: Two to five sentences.
        """
        try:
            store.add_session_note(note)
            return _ok({"saved": True})
        except ProfileError as exc:
            return _err(exc)

    tools: list[Any] = [
        view_profile, record_fact, update_fact, track_path, set_action, save_plan, save_session_note,
    ]
    if web:
        tools.extend(WEB_TOOLS)
    return tools
