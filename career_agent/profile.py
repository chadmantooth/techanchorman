"""Persistent memory for one person: what the agent has learned and what was decided.

Everything lives in a single JSON file per person so it is easy to read, edit,
back up, or delete by hand. Plans are written next to it as Markdown.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

FACT_CATEGORIES = (
    "interests",        # what pulls their attention, what they do unprompted
    "strengths",        # skills and things that come easily, with evidence
    "values",           # what they want work to give them or stand for
    "work_style",       # people vs. solo, hands vs. screen, structure vs. freedom, pace
    "dislikes",         # what drains them, dealbreakers
    "education",        # schooling so far, how they learn best
    "experience",       # jobs, projects, volunteering, caring responsibilities
    "constraints",      # money, location, health, family, visa, time
    "resources",        # savings, support, network, access to training
    "goals",            # lifestyle, income, timeline, what "a good life" means to them
    "open_questions",   # things neither of you knows yet
)

# How the agent came to believe a fact. Inferences must be checked with the
# person before a plan leans on them.
FACT_BASES = ("stated", "inferred", "confirmed")

PATH_STATUSES = ("exploring", "shortlisted", "chosen", "ruled_out")
ACTION_STATUSES = ("todo", "doing", "done", "skipped")


class ProfileError(ValueError):
    """Raised for bad input from a tool call; the message is shown to the model."""


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not slug:
        raise ProfileError("Name must contain at least one letter or digit.")
    return slug


def _check(value: str, allowed: tuple[str, ...], label: str) -> str:
    if value not in allowed:
        raise ProfileError(f"{label} must be one of: {', '.join(allowed)} (got {value!r}).")
    return value


class ProfileStore:
    """Load, mutate and save one person's profile."""

    def __init__(self, data_dir: Path, name: str):
        self.slug = slugify(name)
        self.dir = Path(data_dir).expanduser() / self.slug
        self.path = self.dir / "profile.json"
        self.plans_dir = self.dir / "plans"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self.is_new = False
        else:
            self.data = {
                "version": SCHEMA_VERSION,
                "name": name.strip(),
                "created": date.today().isoformat(),
                "facts": [],
                "paths": [],
                "actions": [],
                "session_notes": [],
                "plans": [],
            }
            self.is_new = True

    # -- persistence -----------------------------------------------------

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)  # personal data: owner-only
        except OSError:
            pass
        self.data["updated"] = datetime.now().isoformat(timespec="seconds")
        # Write-then-rename so a crash mid-write can't corrupt the profile.
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _next_id(self, key: str, prefix: str) -> str:
        nums = [int(item["id"][len(prefix):]) for item in self.data[key]]
        return f"{prefix}{max(nums, default=0) + 1}"

    def _find(self, key: str, item_id: str) -> dict[str, Any]:
        for item in self.data[key]:
            if item["id"] == item_id:
                return item
        known = ", ".join(i["id"] for i in self.data[key]) or "none yet"
        raise ProfileError(f"No entry with id {item_id!r}. Known ids: {known}.")

    # -- facts -----------------------------------------------------------

    def add_fact(self, category: str, text: str, basis: str) -> dict[str, Any]:
        _check(category, FACT_CATEGORIES, "category")
        _check(basis, FACT_BASES, "basis")
        text = text.strip()
        if not text:
            raise ProfileError("text must not be empty.")
        fact = {
            "id": self._next_id("facts", "f"),
            "category": category,
            "text": text,
            "basis": basis,
            "added": date.today().isoformat(),
            "active": True,
        }
        self.data["facts"].append(fact)
        self.save()
        return fact

    def update_fact(
        self,
        fact_id: str,
        text: str | None = None,
        basis: str | None = None,
        retire: bool = False,
        reason: str | None = None,
    ) -> dict[str, Any]:
        fact = self._find("facts", fact_id)
        if text:
            fact["text"] = text.strip()
        if basis:
            fact["basis"] = _check(basis, FACT_BASES, "basis")
        if retire:
            fact["active"] = False
        if reason:
            fact["change_reason"] = reason.strip()
        fact["changed"] = date.today().isoformat()
        self.save()
        return fact

    def forget_fact(self, fact_id: str) -> None:
        """Hard-delete a fact (the person asked for it to be removed)."""
        fact = self._find("facts", fact_id)
        self.data["facts"].remove(fact)
        self.save()

    # -- career paths ----------------------------------------------------

    def track_path(
        self,
        title: str,
        status: str,
        fit: str = "",
        concerns: str = "",
        path_id: str | None = None,
    ) -> dict[str, Any]:
        _check(status, PATH_STATUSES, "status")
        if path_id:
            path = self._find("paths", path_id)
        else:
            if not title.strip():
                raise ProfileError("title is required for a new path.")
            path = {"id": self._next_id("paths", "p")}
            self.data["paths"].append(path)
        if title.strip():
            path["title"] = title.strip()
        path["status"] = status
        if fit:
            path["fit"] = fit.strip()
        if concerns:
            path["concerns"] = concerns.strip()
        path["updated"] = date.today().isoformat()
        self.save()
        return path

    # -- actions (small real-world steps, checked on next session) -------

    def set_action(
        self,
        description: str = "",
        why: str = "",
        due: str = "",
        status: str = "todo",
        reflection: str = "",
        action_id: str | None = None,
    ) -> dict[str, Any]:
        _check(status, ACTION_STATUSES, "status")
        if action_id:
            action = self._find("actions", action_id)
        else:
            if not description.strip():
                raise ProfileError("description is required for a new action.")
            action = {"id": self._next_id("actions", "a"), "created": date.today().isoformat()}
            self.data["actions"].append(action)
        if description.strip():
            action["description"] = description.strip()
        if why:
            action["why"] = why.strip()
        if due:
            action["due"] = due.strip()
        if reflection:
            action["reflection"] = reflection.strip()
        action["status"] = status
        action["updated"] = date.today().isoformat()
        self.save()
        return action

    # -- notes and plans -------------------------------------------------

    def add_session_note(self, note: str) -> None:
        if not note.strip():
            raise ProfileError("note must not be empty.")
        self.data["session_notes"].append({"date": date.today().isoformat(), "note": note.strip()})
        self.save()

    def save_plan(self, title: str, markdown: str) -> Path:
        if not markdown.strip():
            raise ProfileError("markdown must not be empty.")
        self.plans_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = self.plans_dir / f"plan-{stamp}.md"
        path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
        self.data["plans"].append(
            {"date": date.today().isoformat(), "title": title.strip() or "Plan", "file": str(path)}
        )
        self.save()
        return path

    def latest_plan(self) -> str | None:
        if not self.data["plans"]:
            return None
        path = Path(self.data["plans"][-1]["file"])
        return path.read_text(encoding="utf-8") if path.exists() else None

    # -- views -----------------------------------------------------------

    def snapshot(self, notes: int = 5) -> dict[str, Any]:
        """What the agent sees: active facts by category, paths, open actions, recent notes."""
        facts: dict[str, list[dict[str, str]]] = {}
        for fact in self.data["facts"]:
            if fact.get("active", True):
                facts.setdefault(fact["category"], []).append(
                    {"id": fact["id"], "text": fact["text"], "basis": fact["basis"]}
                )
        return {
            "name": self.data["name"],
            "first_session": self.data["created"],
            "facts": facts,
            "categories_with_nothing_yet": [c for c in FACT_CATEGORIES if c not in facts],
            "paths": self.data["paths"],
            "actions": self.data["actions"],
            "recent_session_notes": self.data["session_notes"][-notes:],
            "plans": [{"date": p["date"], "title": p["title"]} for p in self.data["plans"]],
        }

    def render(self) -> str:
        """Human-readable view for the /profile command."""
        snap = self.snapshot()
        lines = [f"Profile for {snap['name']}  ({self.path})", ""]
        if not snap["facts"]:
            lines.append("Nothing recorded yet.")
        for category, facts in snap["facts"].items():
            lines.append(category.replace("_", " ").title())
            for fact in facts:
                tag = "" if fact["basis"] != "inferred" else "  (the agent's guess, not yet confirmed)"
                lines.append(f"  [{fact['id']}] {fact['text']}{tag}")
            lines.append("")
        if snap["paths"]:
            lines.append("Paths")
            for path in snap["paths"]:
                lines.append(f"  [{path['id']}] {path.get('title', '?')} - {path['status']}")
            lines.append("")
        if snap["actions"]:
            lines.append("Actions")
            for action in snap["actions"]:
                due = f", due {action['due']}" if action.get("due") else ""
                lines.append(f"  [{action['id']}] {action.get('description', '?')} - {action['status']}{due}")
            lines.append("")
        if snap["plans"]:
            lines.append(f"Latest plan: {self.data['plans'][-1]['file']}")
        return "\n".join(lines).rstrip()
