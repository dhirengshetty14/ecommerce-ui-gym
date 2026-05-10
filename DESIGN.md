# DESIGN — ecommerce-ui-gym

> A production-grade UI-based RL gym for e-commerce user journeys.
> Multi-level verifiers (state + trajectory + programmable), realistic
> failure modes, multi-backend LLM agents.

## 1. Goal

Build a UI gym in the
[TauBench](https://github.com/sierra-research/tau-bench) /
[STARK](https://www.deccan.ai/rl-gym) shape: agents operate a real
multi-page e-commerce site through tool calls that map to UI events,
and a programmable verifier suite grades the final state.

This sits next to my [tool-calling
rideshare-gym](https://github.com/dhirengshetty14/rideshare-gym) (which
trains Qwen2.5-7B end-to-end via SFT/DPO/GRPO on UNC's Longleaf cluster)
and the simpler dispatch-only
[rideshare-ui-gym](https://github.com/dhirengshetty14/rideshare-ui-gym).
Same architecture, harder domain.

## 2. Architecture

```mermaid
graph TB
    subgraph "Browser layer"
        Human[Human operator]
        UI["index.html + app.js<br/>Tailwind CDN, vanilla JS<br/>6 views: home/search/product/<br/>cart/checkout/confirmation"]
        Human -->|clicks| UI
    end

    subgraph "Server layer (FastAPI)"
        API["REST endpoints<br/>/api/reset /api/state /api/apply<br/>/api/verify /api/dom_summary /api/tasks"]
        State["GymState<br/>(in-memory, single-tenant)"]
        Tasks["Task factories<br/>(initial-world generators)"]
        Mutations["State mutations<br/>(only legal way to change state)"]
        Verifiers["Verifier suite<br/>state + trajectory + programmable"]
        API --> State
        API --> Tasks
        API --> Mutations
        API --> Verifiers
    end

    subgraph "Agent layer"
        Oracle["Oracle agent<br/>hand-coded reference (always 1.0)<br/>used to validate verifiers"]
        DOM["LLM DOM agent<br/>Anthropic native or LiteLLM<br/>(Together / OpenRouter / vLLM)"]
    end

    subgraph "Output"
        Trajectories["trajectories/*.jsonl<br/>full episode records"]
        Tests["pytest suite (51 tests)<br/>verifiers / mutations / endpoints"]
    end

    UI <-->|HTTP fetch| API
    Oracle <-->|HTTP httpx| API
    DOM <-->|HTTP httpx| API
    DOM -->|HTTPS| LLM[Anthropic / LiteLLM endpoint]
    Oracle --> Trajectories
    DOM --> Trajectories
    Tests -.exercises.-> Verifiers
    Tests -.exercises.-> Mutations
    Tests -.exercises.-> API
```

### One-step sequence (what happens when the agent picks an action)

```mermaid
sequenceDiagram
    participant A as Agent
    participant S as FastAPI server
    participant V as Verifier suite
    participant L as LLM (Claude / Qwen)

    A->>S: GET /api/dom_summary
    S-->>A: compact JSON view of UI elements
    A->>L: messages.create(system, tools, history)
    L-->>A: tool_use block (e.g. add_to_cart)
    A->>S: POST /api/apply {kind, args}
    S->>S: state mutation + audit log + error_messages
    S-->>A: {ok, result, state}
    A->>A: append Step to Trajectory
    Note over A: loop until finish or max_steps
    A->>S: POST /api/verify (with trajectory_steps)
    S->>V: state + trajectory + programmable assertions
    V-->>S: {score, success, error_category, sub_scores, details}
    S-->>A: verifier result
    A->>A: write Trajectory JSONL
```

## 3. Why this shape works

### Same code path for human and agent
Every UI click hits `/api/apply`. Every agent tool call hits the same
endpoint. The verifier sees the same state regardless of who drove the
episode. **Same verifier code is what makes this gym dual-purpose**: it
grades evaluation now, but the same scoring function can plug into a
TRL reward function for training (the RLVR pattern from Tülu 3 / DeepSeek-R1).

### State-based verifiers are Goodhart-resistant
The verifier checks `final_state.orders[-1].coupon_code == "AUDIO20"`,
not "did the model output the string 'AUDIO20'". Models can't cheat by
emitting the right phrase — they have to actually do the thing.

### Multi-level grading reflects reality
Some checks are state-based (did the order get placed correctly?). Some
are trajectory-based (was the coupon applied BEFORE place_order?). Some
are programmable (is the discount approximately 20% of the subtotal?).
Each has its own weight; the aggregator sums them; failure categories
roll up to the worst-weighted failure or the hard-fail trigger.

### Failure modes are first-class
12 specific categories (see `FAILURE_MODES.md`) — `goal_incomplete`,
`wrong_product`, `over_budget`, `missing_coupon`, `wrong_coupon`,
`out_of_stock_attempt`, `sequence_violation`, etc. Each failed
trajectory carries the category that fired, so downstream analysis can
cluster failures and target specific weaknesses.

## 4. The verifier suite (the centerpiece)

```python
@dataclass
class StateAssertion:
    name: str
    weight: float                    # contribution to final score
    check: Callable[[GymState, GymState], bool]
    failure_category: str

@dataclass
class TrajectoryAssertion:
    """Patterns over the action sequence — when ORDER matters."""
    name: str
    weight: float
    check: Callable[[list[StepLike]], bool]
    failure_category: str

@dataclass
class ProgrammableAssertion:
    """Arbitrary Python predicates — for math, derived quantities."""
    name: str
    weight: float
    check: Callable[[GymState, GymState, list[StepLike]], bool]
    failure_category: str

@dataclass
class VerifierSuite:
    state_checks: list[StateAssertion]
    trajectory_checks: list[TrajectoryAssertion]
    programmable_checks: list[ProgrammableAssertion]
    hard_fail_categories: set[str]
```

The aggregator runs every assertion across all 3 layers, sums weighted
scores from passing ones, hard-fails the score to 0 if any
``hard_fail_categories`` failure fires, and rolls up the
``error_category`` to the worst-weighted failure (or the hard-fail
category, when triggered).

This is structurally close to TauBench's verifier model and STARK's
*"different levels of verifiers (agentic traces, sequence of tool calls
[golden trajectories], end response level and programmable verifiers)"*
claim.

## 5. State model

In-memory, single-tenant, JSON-serializable. No database. Plain
dataclasses with mutation functions enforcing all invariants:

| Entity | What it represents |
|---|---|
| `Product` | Catalog item (price, rating, stock, category, emoji image) |
| `CartItem` | A `(product_id, quantity)` pair in the active cart |
| `Address` | Saved shipping address |
| `PaymentMethod` | Saved payment instrument |
| `Coupon` | Discount code with category / min-purchase / expiration rules |
| `Order` | Final placed order with itemized totals |
| `AuditLogEntry` | Append-only log of every action (success or error) |
| `ErrorMessage` | Red-banner messages surfaced when a mutation fails |
| `GymState` | The whole world (everything above + UI navigation state) |

**Invariants enforced by mutations** (verified by pytest):
- Cart items always reference real products
- `Order.subtotal == sum(qty × price for items)`
- `Order.total == subtotal − discount + tax + shipping`
- `place_order` only succeeds when address + payment + cart all valid
- `Product.stock` decrements on `place_order`
- Coupon can't be applied with min-purchase unmet, expired, or wrong category

## 6. The 5 tasks

| Task | Difficulty | What it tests |
|---|---|---|
| `easy/buy_specific_product` | easy | Full happy-path with adversarial similar-name distractor (Wireless Mouse vs Wireless Gaming Mouse) |
| `easy/find_in_category` | easy | Category filter + in-stock filtering (1 of 4 books is OOS) |
| `medium/find_under_budget` | medium | Multiple constraints: laptop, < $800, rating ≥ 4.0 |
| `medium/coupon_audio` | medium | Coupon validation: AUDIO20 valid, SAVE10 (clothing-only) and EXPIRED15 are distractors |
| `hard/multi_item_constraint` | hard | Multi-item: 1 monitor + 1 keyboard, both electronics, subtotal < $400, ship to Work (not Home). Some monitors miscategorized as 'office' |

Full briefs and verifier criteria in [`TASKS.md`](./TASKS.md).

## 7. The DOM-action LLM agent

13 tools map directly to backend mutations:

```
search, apply_filter, view_product, view_cart,
add_to_cart, update_cart_qty, remove_from_cart,
start_checkout, select_address, select_payment,
apply_coupon, place_order, finish
```

Each turn:
1. Fetch `/api/dom_summary` (compact JSON view of all interactable
   elements with `data-test-id` keys)
2. Send to LLM with system prompt + tool schemas
3. LLM returns one `tool_use` block
4. Translate to `/api/apply {kind, args}` HTTP call
5. Loop until `finish` or `max_steps`

Two backends, same loop:
- **Anthropic** — native `tool_use` blocks, the cleanest API for tool-calling
- **LiteLLM** — works with Together AI, OpenRouter, OpenAI, vLLM, anything

## 8. Pytest test suite (51 tests)

Production gyms ship with tests. We do too:

- **`test_state.py` (18 tests)**: cart math invariants, coupon validation
  rules, order placement preconditions, inventory decrement, audit log
  recording, error message surfacing
- **`test_verifiers.py` (24 tests)**: oracle solves score 1.00 across
  3 seeds × 5 tasks (parametrized); deliberately wrong actions yield
  the correct categorical failure; partial-credit math holds; hard-fail
  categories trigger correctly
- **`test_endpoints.py` (9 tests)**: FastAPI TestClient — endpoint
  contracts, status codes, error handling, request validation

```bash
pytest -v   # 51 passed in 0.76s
```

## 9. Trajectory format (production-quality)

Every episode produces a JSON file with the full audit trail:

```jsonc
{
  "episode_id": "abc12345",
  "task_id": "medium/coupon_audio",
  "seed": 0,
  "agent_name": "dom_agent[anthropic/claude-sonnet-4-5]",
  "started_at": 1762815600.123,
  "finished_at": 1762815608.456,
  "initial_state": { /* full snapshot */ },
  "steps": [
    {
      "step_idx": 0,
      "action_kind": "search",
      "action_args": {"query": "bluetooth headphones"},
      "server_result": {"ok": true},
      "state_after": { /* full snapshot */ },
      "reasoning": "I need to find a Bluetooth headphone first...",
      "raw_model_output": "...",
      "latency_ms": 1850,
      "tokens_in": 3421,
      "tokens_out": 142
    },
    /* ... */
  ],
  "final_state": { /* full snapshot */ },
  "verifier_result": {
    "score": 1.0,
    "success": true,
    "error_category": "none",
    "details": [
      "[STATE   OK]   order_has_audio_product",
      "[STATE   OK]   audio20_applied_to_order",
      "[STATE   OK]   no_wrong_coupon_used",
      "[TRAJ    OK]   coupon_applied_before_place_order",
      "[PROG    OK]   discount_amount_matches_20pct"
    ],
    "sub_scores": {
      "state.order_has_audio_product": 0.35,
      "state.audio20_applied_to_order": 0.25,
      "state.no_wrong_coupon_used": 0.0,
      "trajectory.coupon_applied_before_place_order": 0.15,
      "programmable.discount_amount_matches_20pct": 0.25
    },
    "hard_fail_triggered": false
  },
  "error": null
}
```

The flat `sub_scores` dict lets you build dashboards / heatmaps over
which assertions fail most often — the kind of failure-mode analysis
real gyms use to target training.

## 10. Out of scope (known production gaps)

These are intentional simplifications. A reviewer should see them as
*known* gaps, not missed:

- **Real product images** — emojis as placeholders. Production would
  use a CDN or signed URLs.
- **Pixel-level Computer Use agent** — only DOM-action agent here. The
  architecture supports adding a screenshot-based agent (just swap the
  `dom_summary` call for a screenshot call); didn't ship one.
- **Database persistence** — in-memory state, single-tenant. Production
  would use Redis or Postgres for state, S3 for trajectories.
- **Sandbox container** — agents run in a regular Python venv. Real
  enterprise data needs Docker/Firecracker isolation per episode.
- **Multi-tenant** — one episode at a time per server. Production would
  pool per-(agent, episode) backend instances.
- **Returns / order history flow** — would be a 6th task; deferred.
- **Auth, rate limiting, observability/metrics** — production concerns
  for any internet-facing service.
- **Variants (size / color)** — flat product catalog only.

## 11. Connection to my prior gym work

This is companion to:

- [`rideshare-gym`](https://github.com/dhirengshetty14/rideshare-gym) —
  tool-calling gym for rideshare dispatch (12 tasks, full SFT/DPO/GRPO
  training pipeline running on UNC's Longleaf cluster)
- [`rideshare-ui-gym`](https://github.com/dhirengshetty14/rideshare-ui-gym)
  — same architecture as this one but for dispatch (3 tasks, single-view
  UI)

**Same verifier philosophy**: state-based, partial-credit, categorical
failure. Same agent architecture: model-agnostic, swappable
backends, trajectory-recorded. Different domains.

The unification — **the verifier IS the reward function** — is what
makes any of these gyms double as both eval substrate and training
factory. Same code path graded the eval episodes in `rideshare-gym`;
same shape can wrap as a TRL reward function to power GRPO. That's the
RLVR pattern.
