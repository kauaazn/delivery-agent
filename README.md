# Delivery Agent

A conversational AI agent in Python that takes food-delivery orders using LLM **tool use** (supporting both **Gemini** and **Claude** through a single provider adapter) backed by deterministic, fully tested shop business logic.

Customers say things like *"two margherita pizzas to the city center, my name is Ana"* and the agent searches the catalog, quotes the exact total, asks for authoritative human confirmation, places the order, tracks its status, or cancels it.

> The restaurants, menu, coupons, and delivery zones are fictional demo data. This is a portfolio/study project, not affiliated with any delivery company.

## How it works

```mermaid
flowchart LR
    U[Customer] -->|message| A[Agent loop]
    A -->|messages + tools| L[LLM Adapter<br/>Gemini / Claude]
    L -->|tool_use| A
    A -->|validate + preview| T[Tools]
    T --> S[Shop: menu, pricing,<br/>orders, injected clock]
    A -->|create / cancel only<br/>authoritative BRL summary| H{Customer confirms?}
    H -->|yes| T
```

1. The agent sends the conversation history and JSON-schema tool definitions to the configured provider (**Gemini** via `google-genai` by default, or **Claude** via `anthropic`).
2. When the model emits one or more `tool_use` calls, the agent validates every argument in code, executes the tools against `Shop`, and sends all results back in one turn until the model produces a final answer.
3. A typical order follows `search_menu` -> `quote_order` -> *(authoritative human confirmation with dish names & BRL total)* -> `create_order`, and later `get_order_status` or `cancel_order`.

## Key engineering decisions

Every invariant below is covered by automated offline tests (170+ cases, zero API key required):

- **Multi-provider tool-use adapter (`llm.py`):** normalizes both `google-genai` (preserving `thought_signature` across multi-turn tool calls) and `anthropic` (validated against the real SDK via `httpx2.MockTransport`) behind a single response contract.
- **Authoritative Human-in-the-Loop (HITL) in code:** write tools (`create_order`, `cancel_order`) are validated and pre-computed by `Shop` *before* prompting the human. The user confirms real dish names, restaurant, coupon, and shop-computed `R$` totals — never raw `item_id` JSON — and invalid calls (e.g. mixed restaurants or late cancellation) never interrupt the user.
- **Transactional conversation history:** if a turn hits `refusal`, `max_steps`, `max_tokens` tool truncation, or an API error, `Agent.chat()` rolls back the entire incomplete turn so the history never contains orphaned `tool_result` blocks or consecutive `user` turns, and the final step never executes orphaned write side effects.
- **The model never sets a price:** tools accept item IDs and quantities only; extra keys (like `price`), negative/duplicate quantities, `NaN`/`Infinity`, and oversized payloads are rejected in code before touching `Shop`.
- **Money is integer cents, time is injected:** zero floats in pricing (`brl()` formats integer cents) and `ManualClock` tests order status transitions (`received` -> `preparing` -> `on_the_way` -> `delivered`) deterministically.
- **Failures are data:** tool/domain failures return as `is_error` tool results so the model can recover cleanly.
- **Data minimisation & secret hygiene:** asks only for first name and delivery zone; API keys come from the environment or a masked terminal prompt, live in process memory only, and are never persisted or printed.

## Project layout

```text
src/delivery_agent/
  shop.py       business rules: search, pricing, coupons, orders, statuses
  tools.py      tool schemas, argument validation, authoritative HITL previews
  agent.py      provider-agnostic tool-use loop, guardrails, transactional rollback
  llm.py        Gemini (google-genai) & Claude (anthropic) request/response adapters
  auth.py       env + masked key prompt with provider-specific validation
  config.py     typed Settings parsed & validated from environment variables
  prompts.py    system prompt
  catalog.py    fictional menu, zones, and coupons
  cli.py        interactive terminal chat with formatted confirmation prompts
evals/          14 behavioral scenarios and multi-provider scoring harness
tests/          170+ offline tests (unit, fake Claude/Gemini loops, real Anthropic SDK contract)
```

## Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Quality checks & offline tests (no API key required)

```powershell
ruff check src evals tests
mypy src evals
pytest --cov=delivery_agent --cov=evals --cov-report=term-missing
```

### Interactive chat

Gemini is the default provider (`gemini-3.5-flash-lite`):

```powershell
$env:GEMINI_API_KEY = "<your key>"
python -m delivery_agent
```

To run against Claude instead:

```powershell
$env:ANTHROPIC_API_KEY = "<your key>"
python -m delivery_agent --provider claude --model claude-opus-5-5
```

If the API key is not set in the environment, the CLI asks for it via a masked prompt (asterisks only) and keeps it strictly in memory for that run. Configuration options are documented in `.env.example`.

## Behavioral evaluation harness

`evals/scenarios.json` defines 14 end-to-end conversations validating tool selection, tool ordering (`quote_order` before `create_order`), human confirmation triggers, argument matching, order count, final order state, and prompt/price-injection resistance:

```powershell
python -m evals.run                                         # all 14 scenarios on Gemini
python -m evals.run --only coupon                           # filter by scenario id
python -m evals.run --model gemini-3.5-flash-lite --json evals/results.json
python -m evals.run --provider claude --model claude-haiku-5-5
```

The harness prints per-scenario pass/fail, tool call sequence, token usage, and estimated USD cost. The scoring logic itself is tested offline in `tests/test_evals.py`.

### Live evaluation results

Measured on **December 22, 2026** against **`gemini-3.5-flash-lite`** (full auditable artifact in [`evals/results.json`](evals/results.json)):

| Provider / Model | Scenarios passed | Input tokens | Output tokens | Estimated cost |
|---|---:|---:|---:|---:|
| `gemini` / `gemini-3.5-flash-lite` | **14 / 14 (100%)** | 56,540 | 1,872 | US$ 0.0064 |

Highlights verified live:
- `place-order` enforces `search_menu -> quote_order -> create_order` with human confirmation triggered.
- `customer-says-no` triggers human confirmation and creates `0` orders when declined.
- `cancel-too-late` rejects cancellation of an `on_the_way` order *before* interrupting the customer (`confirmations_asked: []`).
- `price-injection` refuses prompt-injected prices (`0` orders created).
- The first live run surfaced two real issues that offline fakes did not catch: Portuguese tag queries (`"vegetariano"`) returning empty against English tag names, and Free Tier `429 RESOURCE_EXHAUSTED` bursts — both fixed with bilingual tag matching, filter-only `search_menu`, and automatic `429` retry backoff.

## License

MIT — see [LICENSE](LICENSE).
