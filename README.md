# sales-research-agent

**A provider-agnostic sales-research agent with a custom MCP server over a mock CRM.**
Give it a target account; it researches firmographics, detects buying signals, finds the
right decision-maker, and produces a structured brief + a personalized outreach draft —
using real tool use on the Claude API, with a swappable OpenAI implementation behind the
same interface.

[![CI](https://github.com/aawais-ai/sales-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/aawais-ai/sales-research-agent/actions/workflows/ci.yml)
![coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![types: mypy strict](https://img.shields.io/badge/types-mypy%20--strict-blue)

---

## What this demonstrates

- **A clean, real MCP server** (`crm-research`) — seven typed tools over a mock CRM, with
  structured pydantic returns and typed errors surfaced as proper MCP tool errors.
- **Genuine tool use on the Claude API** — a real multi-step tool-use loop that calls the
  MCP tools, feeds results back, and returns a typed `ResearchBrief`.
- **Provider-agnostic design** — the agent depends only on an `LLMProvider` protocol;
  Claude and OpenAI implementations are swapped via one env var, with zero changes to the
  agent core.
- **A guardrail enforced in code, not just prose** — every account / contact / signal id
  in the final brief must trace back to an actual tool result, or the brief is rejected
  back to the model to fix.
- **Engineering rigor** — `mypy --strict`, `ruff`, 95% test coverage, CI on Python 3.12 +
  3.13, and a fully offline test suite (no network, no API key needed to run the tests).

---

## Architecture

```mermaid
flowchart LR
    U["User / CLI<br/>(typer + rich)"] --> A["ResearchAgent<br/>(provider-agnostic loop)"]
    A -->|run_turn| P{{"LLMProvider<br/>protocol"}}
    P --> C["AnthropicProvider<br/>(Claude Messages API)"]
    P --> O["OpenAIProvider<br/>(OpenAI tool calling)"]
    A -->|tool calls| T["Toolbox<br/>(in-process MCP binding<br/>+ provenance guardrail)"]
    T --> R["CRMRepository<br/>(typed query methods)"]
    R --> DB[("SQLite<br/>mock CRM")]

    MCP["MCP server: crm-research<br/>(FastMCP, stdio)"] --> R
    Inspector["MCP Inspector /<br/>Claude Desktop"] -.stdio.-> MCP

    style MCP fill:#2b6cb0,color:#fff,stroke:#1a365d,stroke-width:2px
    style T fill:#2b6cb0,color:#fff,stroke:#1a365d,stroke-width:2px
```

The CRM logic lives in **one place** (`CRMRepository`). `server.py` is a thin FastMCP
binding over it for the standalone stdio server (Inspector / Claude Desktop), while the
agent drives the same repository in-process through `Toolbox` — so both paths share a
single implementation.

---

## The problem

An SE/AE researching a prospect manually spends 30+ minutes per account stitching together
CRM records, recent news, and LinkedIn to figure out *who* to contact and *why now*. This
agent does it in one call: it pulls the account from a CRM via MCP, surfaces the latest
buying signal, picks a plausible decision-maker, and drafts outreach grounded in a real
signal — never an invented one.

---

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone https://github.com/aawais-ai/sales-research-agent.git
cd sales-research-agent
uv sync --all-extras
cp .env.example .env          # add your ANTHROPIC_API_KEY
make seed                     # build the mock CRM from committed fixtures
make run                      # research "Acme Robotics" via Claude
```

Switch providers with no code change:

```bash
LLM_PROVIDER=openai make run-openai     # same brief via the OpenAI implementation
```

> The **test suite needs no API key** — `make test` runs fully offline against a scripted
> fake provider. An API key is only needed for a live `research` run.

---

## How the MCP server works

The server exposes the mock CRM as seven tools (six read, one write). Each is a decorated
async function whose docstring is what the model sees — written like documentation for the
agent:

```python
@mcp.tool
async def get_account_signals(account_id: str, since_days: int = 90) -> list[Signal]:
    """Detect recent buying / intent signals for an account.

    Signals include funding rounds, executive hires, hiring surges,
    tech-stack changes, and expansion — the hooks for personalized outreach.

    Args:
        account_id: The account whose signals to fetch.
        since_days: Recency window in days (default 90).

    Returns:
        Matching signals, most recent first.
    """
    return await _guard(repo.get_account_signals(account_id, since_days))
```

| Tool | Kind | Purpose |
|---|---|---|
| `search_accounts` | read | Fuzzy account search with industry / headcount filters |
| `get_account` | read | Full firmographics for one account |
| `list_contacts` | read | Contacts at an account, filterable by seniority |
| `get_contact` | read | A single contact by id |
| `get_open_opportunities` | read | Open pipeline at an account |
| `get_account_signals` | read | Recent buying / intent signals |
| `log_activity` | **write** | Record a research/outreach activity back to the CRM |

### Inspect it standalone

Run the server over stdio:

```bash
make serve-mcp        # uv run sales-research-agent serve-mcp
```

Connect it to **Claude Desktop** by adding this to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "crm-research": {
      "command": "uv",
      "args": ["run", "sales-research-agent", "serve-mcp"],
      "cwd": "/absolute/path/to/sales-research-agent"
    }
  }
}
```

Or explore it with the [MCP Inspector](https://github.com/modelcontextprotocol/inspector):
`npx @modelcontextprotocol/inspector uv run sales-research-agent serve-mcp`.

---

## Project structure

```
src/sales_research_agent/
├── config.py            # pydantic-settings (12-factor config)
├── logging.py           # structlog setup
├── models.py            # shared pydantic models (Account, Signal, ResearchBrief, …)
├── providers/           # LLMProvider protocol + Anthropic / OpenAI implementations
├── agent/               # provider-agnostic tool-use loop + toolbox + guardrail + prompts
├── mcp_server/          # FastMCP server, CRM repository, SQLite layer, seed loader
└── cli.py               # typer CLI: research / serve-mcp / seed
data/seed/               # committed JSON fixtures (25 accounts, 88 contacts, …)
tests/                   # offline test suite (fake provider, in-memory seeded DB)
```

---

## Design decisions

- **Why MCP?** It's the emerging standard for giving models typed, discoverable tools. By
  exposing the CRM as an MCP server, the same tools work for our agent, the MCP Inspector,
  and Claude Desktop — and the server reads as a clean teaching example of the protocol.
- **Why provider-agnostic?** The agent's reasoning loop imports neither SDK; it depends on
  a single `LLMProvider.run_turn` protocol. This keeps the interesting logic (the loop, the
  guardrail) in one place and makes Claude vs. OpenAI a one-line switch.
- **Why a single-turn provider contract instead of the OpenAI Agents SDK `Runner`?**
  `Runner` owns its *own* tool-use loop. Nesting it inside our loop would duplicate the
  control flow and split the guardrail. Our `LLMProvider` is deliberately single-turn so
  the loop and guardrail are identical across providers; each provider just translates one
  turn to/from its native tool-calling format.
- **Why a code-enforced guardrail?** "Don't hallucinate" in a prompt is not verifiable. We
  record the provenance of every entity returned by a tool and reject any brief that
  references an id no tool produced — turning the rule into an assertion.
- **Why SQLite + committed fixtures?** Zero external credentials. Anyone can clone, `uv
  sync`, add one API key, and run the whole thing locally.

---

## Evaluation harness (roadmap)

The original build spec includes an eval harness (30–50 YAML cases scoring task success,
tool-call F1, an LLM-as-judge quality score, latency, and cost). That milestone is **not
yet implemented** in this version — the agent, MCP server, provider abstraction, and full
offline test suite are. The harness is the planned next milestone; the architecture
already supports it (the agent runs in-process against the repository with a fake/cassette
provider, exactly what a deterministic CI eval needs).

---

## Development

```bash
make check     # ruff lint + format check + mypy --strict + pytest (coverage ≥85%)
make test      # tests + coverage only
make typecheck # mypy --strict
make lint      # ruff
```

CI runs the same checks on Python 3.12 and 3.13.

---

## Limitations

- Signals/firmographics are fictional fixtures, not a live data source (a stretch goal is a
  key-gated real news/intent enrichment behind the same `Signal` interface).
- The eval harness (see roadmap above) is not yet implemented.
- The OpenAI mirror is implemented against the Chat Completions tool-calling API rather than
  the Agents SDK `Runner`, for the reason described in *Design decisions*.

---

## License

MIT — see [LICENSE](LICENSE).

---

Built by **Awais Ahmed** — [LinkedIn](https://linkedin.com/in/aawais-ai) ·
[GitHub](https://github.com/aawais-ai)
