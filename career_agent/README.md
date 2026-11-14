# Career agent

A conversational agent that gets to know a young adult over several sessions and
helps them work out a realistic plan for work: what direction to head in, how to
test it cheaply, and what to do this month, this quarter and this year.

It runs in a terminal and is built on the Claude API.

## Run it

```bash
pip install -r career_agent/requirements.txt
export ANTHROPIC_API_KEY=...          # or: ant auth login
python -m career_agent --name "Sam"
```

Run the same command again later and it picks up where it left off.

| In the chat | What it does |
| --- | --- |
| `/profile` | Show everything recorded about you |
| `/plan` | Ask for a written plan now |
| `/show-plan` | Print the latest saved plan |
| `/forget f3` | Permanently delete a recorded fact |
| `/quit` | Save a handoff note and exit |

| Option | Default | |
| --- | --- | --- |
| `--data-dir` | `~/.career_agent` | Where profiles and plans live (`CAREER_AGENT_HOME`) |
| `--model` | `claude-opus-5-5` | `CAREER_AGENT_MODEL` |
| `--effort` | `high` | `low` to `max`; lower is faster and cheaper (`CAREER_AGENT_EFFORT`) |
| `--no-web` | off | Disable web research |

## How it works

```
 person ──► terminal chat (__main__.py)
                │
                ▼
        CareerAgent (agent.py) ── one turn = model call ⇄ tool calls until it answers
                │
     ┌──────────┼─────────────────────────┐
     ▼          ▼                         ▼
 instructions   memory tools              web_search / web_fetch
 (prompts.py)   (tools.py → profile.py)   (run by Anthropic)
                │
                ▼
     ~/.career_agent/<name>/profile.json  +  plans/plan-*.md
```

**The agent decides what to do each turn.** There is no scripted questionnaire or
state machine. The instructions describe five kinds of work and the model moves
between them as the conversation calls for it:

1. **Getting to know the person** through conversation: interests, strengths,
   values, how they like to work, what drains them, education, experience,
   constraints, resources, and what a good life means to them.
2. **Exploring options**: a small spread of contrasting paths tied to what they
   said, including routes that don't need a degree.
3. **Reality-testing**: web research on pay, entry routes, training cost and
   time, local demand and how the field is changing, with sources; then cheap
   real-world tests (talk to someone in the job, shadow, intro course).
4. **Planning**: a written plan with a direction, fallbacks, 30-day / 3-month /
   1-year steps, costs, checkpoints and open questions.
5. **Checking in**: later sessions start from what they agreed to do last time,
   and the plan is revised as they learn.

**Learning is explicit and inspectable.** The model has no memory between
sessions, so everything it knows is what it wrote to the profile:

| Tool | Records |
| --- | --- |
| `record_fact` / `update_fact` | One fact per call, in a category, marked `stated`, `inferred` or `confirmed` |
| `track_path` | Paths being explored, shortlisted, chosen or ruled out, with fit and concerns |
| `set_action` | Small agreed steps, their status, and what the person learned |
| `save_session_note` | A short handoff for the next session |
| `save_plan` | A dated Markdown plan; earlier versions are kept |
| `view_profile` | Reads all of the above back |

The `inferred` marker matters: the agent's guesses about someone are kept apart
from what they actually said, shown as guesses in `/profile`, and are meant to be
checked with the person before a plan relies on them.

At the start of a session the app hands the agent the current profile, so a
returning person is greeted with their open actions rather than a blank slate.

## Design choices worth knowing

- **The person owns the decision.** The instructions tell the agent to inform,
  question and be honest about odds and costs, not to steer toward prestige or
  hand down verdicts.
- **Data stays local and readable.** One JSON file per person, owner-only
  directory, deletable by hand or with `/forget`. Conversation text is sent to
  the Anthropic API to get replies; transcripts are not saved to disk.
- **Out of scope by design.** Distress or safety concerns are handled as a
  person would and pointed to real help; legal, immigration, medical and
  detailed financial questions go to professionals.
- **A declined request doesn't dead-end.** Requests opt in to the API's
  server-side fallback, so a turn the primary model declines is retried on
  another model.

## Tests

```bash
python -m unittest career_agent.tests.test_agent
```

These need no API key: they cover the profile store and drive the full agent
loop (streaming, tool calls, history, error handling) against a fake HTTP
transport.

## Where to take it next

- A web or mobile front end: `CareerAgent` has no terminal dependencies; pass
  `on_text` / `on_status` callbacks and call `open_session`, `say`,
  `request_plan`, `close_session`.
- Structured occupational data (for example O*NET or national statistics APIs)
  as a dedicated tool, for faster and more consistent numbers than web search.
- An evaluation set of simulated young adults to measure whether the agent asks
  before it advises, keeps inferences honest, and writes plans that are specific.
