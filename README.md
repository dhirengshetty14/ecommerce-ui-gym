# ecommerce-ui-gym

🛒 A **production-grade UI-based RL gym** for e-commerce user journeys.
Agents operate a real HTML dispatch console (search → product →
cart → checkout → confirmation), and a multi-level verifier suite grades
every episode.

Built as the e-commerce companion to
[`rideshare-ui-gym`](https://github.com/dhirengshetty14/rideshare-ui-gym).
Same proven architecture (FastAPI + vanilla-JS UI + DOM-action LLM
agents), adapted to the harder, multi-page e-commerce shape.

## What's interesting about this gym

- **Multi-level verifiers** (TauBench / STARK shape): per-task suites
  composed of state assertions, trajectory-pattern assertions, and
  arbitrary programmable predicates — aggregated into a single weighted
  score with 12-category failure-mode taxonomy.
- **Realistic adversarial state**: distractor products with similar
  names, expired and category-restricted coupons, miscategorized items,
  out-of-stock ringers — the agent has to actually reason.
- **5 tasks across 3 difficulty tiers**: from "buy this specific item"
  to "buy 1 monitor + 1 keyboard, both electronics, subtotal under $400,
  ship to Work address (not Home)".
- **Pytest test suite**: 51 tests covering state invariants, verifier
  correctness on oracle solves and known failure modes, and FastAPI
  endpoint contracts.
- **Multi-backend LLM agent**: same `dom_agent.py` works against
  Anthropic Claude (native `tool_use`) or any LiteLLM endpoint
  (Together AI, OpenRouter, vLLM, OpenAI).
- **OpenAPI auto-docs**: visit `/docs` while the server is running to
  see all endpoints with schemas.

## Quick start

```bash
git clone https://github.com/dhirengshetty14/ecommerce-ui-gym.git
cd ecommerce-ui-gym

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the test suite (51 tests, ~1 second)
pytest -v

# Start the gym
uvicorn server.main:app --reload --port 8000
```

Then open <http://localhost:8000>.

### Click around as a human

1. Pick a task from the top-right dropdown, hit **Reset**
2. Read the brief in the amber banner
3. Search / filter / pick a product, add to cart
4. Cart icon → checkout → address → payment → review → place order
5. **Submit task** → see the verifier's score and per-assertion bullets

### Run the hand-coded oracle (sanity check — should always score 1.00)

```bash
python -m eval.run --agent oracle --tasks all --seeds 0
```

### Run the LLM agent

The DOM agent works against any LiteLLM-compatible endpoint, so swap
backends with one CLI flag:

#### Option A — Anthropic Claude (simplest if you have an API key)
```bash
export ANTHROPIC_API_KEY=...
python -m eval.run --agent dom --backend anthropic --tasks all --seeds 0
```

#### Option B — Qwen via Together AI ($1 free credit)
```bash
export TOGETHER_API_KEY=...   # https://api.together.ai
python -m eval.run --agent dom --backend litellm \
    --model together_ai/Qwen/Qwen2.5-7B-Instruct-Turbo \
    --tasks all --seeds 0
```

#### Option C — Self-hosted Qwen via vLLM
```bash
# Terminal 1: serve Qwen2.5 with native tool-call parsing
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001 \
    --enable-auto-tool-choice --tool-call-parser hermes

# Terminal 2: point LiteLLM at the local server
export OPENAI_API_BASE=http://localhost:8001/v1
export OPENAI_API_KEY=local-doesnt-matter
python -m eval.run --agent dom --backend litellm \
    --model openai/Qwen/Qwen2.5-7B-Instruct --tasks all --seeds 0
```

## What's in here

| Path | What it is |
|---|---|
| `server/state.py` | Data model + 13 state mutations + invariants |
| `server/tasks.py` | 5 task factories with adversarial initial states |
| `server/verifiers.py` | Multi-level VerifierSuite + per-task suites |
| `server/main.py` | FastAPI app — 8 REST endpoints |
| `ui/index.html` | 6-view shop console (home/search/product/cart/checkout/confirmation) |
| `ui/app.js` | View switching, render, action handlers |
| `agents/base.py` | `GymClient` HTTP wrapper + `Trajectory` dataclass |
| `agents/oracle_agent.py` | Hand-coded reference solver per task |
| `agents/dom_agent.py` | Multi-backend LLM agent (Anthropic / LiteLLM) |
| `eval/run.py` | CLI runner: `python -m eval.run --agent dom ...` |
| `tests/` | pytest suite (51 tests) |
| `DESIGN.md` | Architecture write-up with sequence diagrams |
| `WALKTHROUGH.md` | Deep technical explainer |
| `TASKS.md` | Per-task briefs + verifier criteria |
| `FAILURE_MODES.md` | The 12 failure categories explained |

## See also

- [`DESIGN.md`](./DESIGN.md) — full architecture write-up with mermaid diagrams
- [`WALKTHROUGH.md`](./WALKTHROUGH.md) — deep technical explainer
- [`TASKS.md`](./TASKS.md) — per-task briefs and verifier criteria
- [`FAILURE_MODES.md`](./FAILURE_MODES.md) — the failure-mode taxonomy
- [`rideshare-ui-gym`](https://github.com/dhirengshetty14/rideshare-ui-gym) — companion gym for rideshare dispatch (same architecture)
