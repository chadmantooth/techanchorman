"""Tests that run without an API key: the profile store, and the agent loop
against a fake HTTP transport that replays canned streaming responses."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import anthropic
import httpx2
from anthropic import DefaultHttpxClient

from career_agent.agent import CareerAgent
from career_agent.profile import ProfileError, ProfileStore


def sse(events: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def reply(blocks: list[dict], stop_reason: str) -> bytes:
    """Encode one assistant message as the event stream the API would send."""
    usage = {"input_tokens": 10, "output_tokens": 10}
    events: list[dict] = [{
        "type": "message_start",
        "message": {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage,
        },
    }]
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            {"type": "content_block_start", "index": index, "content_block": start},
            {"type": "content_block_delta", "index": index, "delta": delta},
            {"type": "content_block_stop", "index": index},
        ]
    events += [
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 10}},
        {"type": "message_stop"},
    ]
    return sse(events)


class FakeAPI:
    def __init__(self, replies: list[bytes]):
        self.replies = list(replies)
        self.requests: list[dict] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=self.replies.pop(0))

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key="test", max_retries=0,
            http_client=DefaultHttpxClient(transport=httpx2.MockTransport(self)),
        )


class ProfileStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ProfileStore(Path(self.tmp.name), "Sam Lee")

    def test_facts_persist_and_reload(self) -> None:
        self.assertTrue(self.store.is_new)
        fact = self.store.add_fact("interests", "Fixes neighbours' bikes for fun", "stated")
        self.assertEqual(fact["id"], "f1")
        reloaded = ProfileStore(Path(self.tmp.name), "sam lee")
        self.assertFalse(reloaded.is_new)
        self.assertEqual(reloaded.snapshot()["facts"]["interests"][0]["text"], fact["text"])

    def test_retired_facts_leave_the_snapshot_and_ids_are_not_reused(self) -> None:
        self.store.add_fact("goals", "Wants to be a pilot", "stated")
        self.store.update_fact("f1", retire=True, reason="Changed mind after a discovery flight")
        self.assertNotIn("goals", self.store.snapshot()["facts"])
        self.assertEqual(self.store.add_fact("goals", "Wants to work outdoors", "stated")["id"], "f2")

    def test_forget_deletes_for_good(self) -> None:
        self.store.add_fact("constraints", "Something private", "stated")
        self.store.forget_fact("f1")
        self.assertNotIn("Something private", self.store.path.read_text())

    def test_bad_input_is_rejected_with_a_useful_message(self) -> None:
        with self.assertRaisesRegex(ProfileError, "category must be one of"):
            self.store.add_fact("hobbies", "x", "stated")
        with self.assertRaisesRegex(ProfileError, "Known ids: none yet"):
            self.store.update_fact("f9", text="x")

    def test_paths_actions_and_plans(self) -> None:
        path = self.store.track_path("Electrician apprenticeship", "exploring", fit="Likes hands-on work")
        self.store.track_path("", "ruled_out", concerns="Afraid of heights", path_id=path["id"])
        self.assertEqual(self.store.data["paths"][0]["title"], "Electrician apprenticeship")
        self.assertEqual(self.store.data["paths"][0]["status"], "ruled_out")

        action = self.store.set_action("Call the union hall", why="Ask about intake dates")
        self.store.set_action(action_id=action["id"], status="done", reflection="Intake is in March")
        self.assertEqual(self.store.data["actions"][0]["description"], "Call the union hall")
        self.assertEqual(self.store.data["actions"][0]["status"], "done")

        saved = self.store.save_plan("First plan", "# Plan\nDo the thing.")
        self.assertEqual(self.store.latest_plan(), "# Plan\nDo the thing.\n")
        self.assertIn(str(saved), self.store.render())


class AgentLoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ProfileStore(Path(self.tmp.name), "Sam")

    def agent(self, api: FakeAPI, **kwargs) -> CareerAgent:
        return CareerAgent(client=api.client(), store=self.store, **kwargs)

    def test_tool_calls_run_and_history_carries_across_turns(self) -> None:
        api = FakeAPI([
            reply([{"type": "text", "text": "Hi Sam!"}], "end_turn"),
            reply([{"type": "tool_use", "id": "toolu_1", "name": "record_fact",
                    "input": {"category": "interests", "text": "Rebuilds old motorbikes", "basis": "stated"}}],
                  "tool_use"),
            reply([{"type": "text", "text": "Motorbikes, nice."}], "end_turn"),
        ])
        streamed: list[str] = []
        statuses: list[str] = []
        agent = self.agent(api, on_text=streamed.append, on_status=statuses.append)

        self.assertEqual(agent.open_session().text, "Hi Sam!")
        result = agent.say("I rebuild old motorbikes")

        self.assertEqual(result.text, "Motorbikes, nice.")
        self.assertEqual("".join(streamed), "Hi Sam!Motorbikes, nice.")
        self.assertEqual(statuses, ["noting that"])
        self.assertEqual(self.store.snapshot()["facts"]["interests"][0]["text"], "Rebuilds old motorbikes")

        # The final request replays the whole conversation in order, tool result included.
        last = api.requests[-1]
        self.assertEqual([m["role"] for m in last["messages"]], ["user", "assistant", "user", "assistant", "user"])
        self.assertIn("New person", last["messages"][0]["content"])
        tool_result = last["messages"][-1]["content"][0]
        self.assertEqual((tool_result["type"], tool_result["tool_use_id"]), ("tool_result", "toolu_1"))
        self.assertEqual([m["role"] for m in agent.history],
                         ["user", "assistant", "user", "assistant", "user", "assistant"])

        # Request shape: streaming, cached instructions, web tools alongside ours.
        self.assertTrue(last["stream"])
        self.assertEqual(last["fallbacks"], "default")
        self.assertEqual(last["system"][0]["cache_control"], {"type": "ephemeral"})
        names = {t["name"] for t in last["tools"]}
        self.assertLessEqual({"record_fact", "save_plan", "web_search", "web_fetch"}, names)

    def test_bad_tool_input_comes_back_as_an_error_the_model_can_read(self) -> None:
        api = FakeAPI([
            reply([{"type": "tool_use", "id": "toolu_1", "name": "update_fact",
                    "input": {"fact_id": "f42", "retire": True}}], "tool_use"),
            reply([{"type": "text", "text": "ok"}], "end_turn"),
        ])
        self.agent(api, web=False).say("forget that")
        tool_result = api.requests[-1]["messages"][-1]["content"][0]
        self.assertIn("No entry with id 'f42'", json.dumps(tool_result))
        self.assertNotIn("web_search", {t["name"] for t in api.requests[-1]["tools"]})

    def test_returning_person_gets_their_profile_in_the_opening(self) -> None:
        self.store.add_fact("values", "Wants work that helps people directly", "confirmed")
        self.store.set_action("Shadow a paramedic for a shift")
        self.store.add_session_note("Leaning toward emergency medicine; nervous about the science.")
        store = ProfileStore(Path(self.tmp.name), "Sam")
        api = FakeAPI([reply([{"type": "text", "text": "Welcome back"}], "end_turn")])
        CareerAgent(client=api.client(), store=store).open_session()
        opening = api.requests[0]["messages"][0]["content"]
        for expected in ("Returning person", "helps people directly", "Shadow a paramedic", "nervous about the science"):
            self.assertIn(expected, opening)

    def test_refused_turn_is_dropped_from_history(self) -> None:
        api = FakeAPI([reply([], "refusal")])
        agent = self.agent(api)
        result = agent.say("hello")
        self.assertFalse(result.ok)
        self.assertEqual(agent.history, [])

    def test_failed_request_leaves_history_untouched(self) -> None:
        def boom(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "no"}})

        client = anthropic.Anthropic(
            api_key="test", max_retries=0, http_client=DefaultHttpxClient(transport=httpx2.MockTransport(boom)),
        )
        agent = CareerAgent(client=client, store=self.store)
        with self.assertRaises(anthropic.BadRequestError):
            agent.say("hello")
        self.assertEqual(agent.history, [])


if __name__ == "__main__":
    unittest.main()
