"""Terminal chat for the career-planning agent.  Run:  python -m career_agent --name "Sam" """

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import anthropic

from .agent import DEFAULT_EFFORT, DEFAULT_MODEL, CareerAgent, TurnResult
from .profile import ProfileError, ProfileStore

HELP = """\
Commands:
  /profile        show everything the agent has recorded about you
  /plan           ask for a written plan now
  /show-plan      print your latest saved plan
  /forget <id>    permanently delete a recorded fact, e.g. /forget f3
  /help           show this list
  /quit           save a note for next time and exit  (Ctrl-D does the same)
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="career_agent", description=__doc__)
    parser.add_argument("--name", help="Who the agent is talking to (one profile per name).")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("CAREER_AGENT_HOME", "~/.career_agent"),
        help="Where profiles and plans are stored (default: ~/.career_agent).",
    )
    parser.add_argument("--model", default=os.environ.get("CAREER_AGENT_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--effort",
        default=os.environ.get("CAREER_AGENT_EFFORT", DEFAULT_EFFORT),
        choices=["low", "medium", "high", "xhigh", "max"],
        help="How hard the model thinks per turn. Lower is faster and cheaper.",
    )
    parser.add_argument("--no-web", action="store_true", help="Disable web research.")
    return parser.parse_args(argv)


class Printer:
    """Streams the agent's words as they arrive, with tool activity on its own line."""

    def __init__(self) -> None:
        self.at_line_start = True

    def text(self, chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()
        self.at_line_start = chunk.endswith("\n")

    def status(self, label: str) -> None:
        if not self.at_line_start:
            sys.stdout.write("\n")
        sys.stdout.write(f"  ({label}...)\n")
        sys.stdout.flush()
        self.at_line_start = True

    def end_turn(self) -> None:
        if not self.at_line_start:
            sys.stdout.write("\n")
        sys.stdout.write("\n")
        sys.stdout.flush()
        self.at_line_start = True


def run_turn(printer: Printer, call) -> TurnResult | None:
    """Run one agent turn and turn API failures into a message the person can act on."""
    try:
        result = call()
    except anthropic.AuthenticationError:
        print("\nThe API key was rejected. Set ANTHROPIC_API_KEY (or run `ant auth login`) and try again.")
        raise SystemExit(1)
    except anthropic.RateLimitError:
        printer.end_turn()
        print("The service is busy (rate limited). Wait a minute and send that again.")
        return None
    except anthropic.APIStatusError as exc:
        printer.end_turn()
        print(f"The request failed ({exc.status_code}): {exc.message}\nNothing was lost; try again.")
        return None
    except anthropic.APIConnectionError:
        printer.end_turn()
        print("Couldn't reach the API. Check your connection and send that again.")
        return None
    printer.end_turn()
    if not result.ok:
        print("The model declined to answer that. Try putting it another way.\n")
    elif result.stop_reason == "max_tokens":
        print("(That reply was cut off for length. Say 'continue' to get the rest.)\n")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    name = args.name or input("What's your first name? ").strip()
    try:
        store = ProfileStore(Path(args.data_dir), name)
    except ProfileError as exc:
        print(exc)
        return 2

    printer = Printer()
    agent = CareerAgent(
        client=anthropic.Anthropic(),
        store=store,
        model=args.model,
        effort=args.effort,
        web=not args.no_web,
        on_text=printer.text,
        on_status=printer.status,
    )

    print(f"\nNotes are kept in {store.dir}. Type /help for commands.\n")
    if run_turn(printer, agent.open_session) is None:
        return 1

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            line = "/quit"
        if not line:
            continue
        print()

        command, _, argument = line.partition(" ")
        if command in ("/quit", "/exit"):
            run_turn(printer, agent.close_session)
            return 0
        if command == "/help":
            print(HELP)
        elif command == "/profile":
            print(store.render() + "\n")
        elif command == "/show-plan":
            print((store.latest_plan() or "No plan saved yet. Use /plan when you're ready.") + "\n")
        elif command == "/forget":
            try:
                store.forget_fact(argument.strip())
                print(f"Deleted {argument.strip()}.\n")
            except ProfileError as exc:
                print(f"{exc}\n")
        elif command == "/plan":
            run_turn(printer, agent.request_plan)
        elif command.startswith("/"):
            print(f"Unknown command {command}. Type /help.\n")
        else:
            run_turn(printer, lambda: agent.say(line))


if __name__ == "__main__":
    raise SystemExit(main())
