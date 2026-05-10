# WALKTHROUGH — what was built, and how it works

> A deep technical explainer. Read this end-to-end and you'll be able
> to walk through the gym from first principles, explain every layer,
> and answer "why is this a good RL gym?" with specifics.

---

## Part 1 — What is this gym, in one paragraph

`ecommerce-ui-gym` is a UI-based reinforcement-learning environment for
LLM agents. It mocks an e-commerce shop (catalog, search, cart,
checkout, orders) as a single-page web app backed by a FastAPI server.
An agent — either a hand-coded oracle or an LLM — operates the shop by
emitting tool calls that map directly to UI events; the server mutates
in-memory state in response. Each task has a brief and a
**multi-level verifier suite** that grades the final state across
state, trajectory, and programmable assertions, returning a 0-to-1
score plus a categorical failure label. The same code path serves
human clicks (browser → fetch → /api/apply) and agent actions (httpx →
/api/apply), which is what makes the same verifier usable as both an
**evaluation referee** and (in principle) an **RL reward function**.

---

## Part 2 — The 6 components

### 1. Environment — `server/state.py`

Plain Python dataclasses, JSON-serializable:
`Product`, `CartItem`, `Address`, `PaymentMethod`, `Coupon`, `Order`,
`AuditLogEntry`, `ErrorMessage`, `GymState`. The whole world lives in
one `GymState` instance.

**Mutations** are the only legal way to change state. There are 13:
`search`, `apply_filter`, `view_product`, `view_cart`, `add_to_cart`,
`update_cart_qty`, `remove_from_cart`, `start_checkout`,
`select_address`, `select_payment`, `apply_coupon`, `remove_coupon`,
`place_order`, `finish`. Each one validates its inputs, mutates state
in place, appends an `AuditLogEntry`, and (on failure) appends an
`ErrorMessage` for UI display.

This is where **failure modes are baked in**. Out-of-stock checks live
in `add_to_cart`. Coupon expiration / category / min-purchase rules
live in `apply_coupon`. "Need address+payment+cart to place" lives in
`place_order`. The mutations are the substrate everything else
operates over.

### 2. Tasks — `server/tasks.py`

Each task is a function `make(seed) -> GymState` that builds a fresh
starting world. **Initial state is adversarial** — distractor products
with similar names, expired and category-restricted coupons, items
miscategorized to trip up filters, OOS ringers. The agent has to
actually reason rather than picking the first match.

Five tasks span 3 difficulty tiers (see [TASKS.md](./TASKS.md)).

### 3. Verifiers — `server/verifiers.py`

The centerpiece of the production-grade design. Three layers of
assertions, each contributing weighted partial credit:

```python
@dataclass
class StateAssertion:
    name: str
    weight: float
    check: Callable[[GymState, GymState], bool]
    failure_category: str
```

Plus `TrajectoryAssertion` (predicates over the action sequence) and
`ProgrammableAssertion` (arbitrary `(initial, final, steps)`
predicates). A `VerifierSuite` aggregates all 3 layers and produces:

```python
{
  "score":               0.85,
  "success":             False,
  "error_category":      "missing_coupon",
  "details":             [bullet points per assertion],
  "sub_scores":          {"state.X": 0.4, "trajectory.Y": 0.0, ...},
  "hard_fail_triggered": False,
}
```

Hard-fail categories zero out the score regardless of other passing
assertions. Used for irreversible mistakes (overblocking innocent
accounts, buying the wrong product entirely).

### 4. Server — `server/main.py`

FastAPI app. 8 endpoints:

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Serves the UI |
| GET | `/api/tasks` | Lists all registered task ids |
| POST | `/api/reset` | Resets state for `(task_id, seed)` |
| GET | `/api/state` | Verbose snapshot for UI rendering |
| GET | `/api/initial` | The initial-state snapshot (verifier reference) |
| GET | `/api/dom_summary` | Compact agent-friendly view |
| POST | `/api/apply` | One mutation; UI events route here |
| POST | `/api/verify` | Run verifier suite, return result |

The server is **stateful** (single tenant, in-memory) but
**stateless about trajectories** — agents own their own trace and pass
it to `/api/verify` so trajectory assertions can run.

`/api/dom_summary` is the agent-facing observation. It's deliberately
compact and emphasizes `data-test-id` keys so non-vision agents can
target elements without parsing HTML.

### 5. UI — `ui/index.html` + `ui/app.js`

Single page, six views (`home`, `search`, `product`, `cart`,
`checkout`, `confirmation`), only one visible at a time based on
`state.current_view`. Tailwind via CDN — zero build step. Vanilla
JavaScript — no framework; reviewers can read the file top-to-bottom.

Key UI affordances:
- **Search bar + filter sidebar** for product discovery
- **Status pills** (in stock / low stock / out of stock; coupon
  applied / expired)
- **Red error banners** when a mutation fails (visible to both human
  and agent, surfaced via `state.error_messages`)
- **Toast** for successful actions ("Added to cart", "Coupon applied")
- **Checkout progress indicator** showing 1. Address → 2. Payment →
  3. Review
- **Itemized order summary** at confirmation (subtotal, discount, tax,
  shipping, total)

Every interactive element has `data-test-id="..."` — the same pattern
Playwright-style production e2e tests use, and what the DOM agent
relies on.

### 6. Agents — `agents/`

**Two reference implementations** sharing a common base:

- `agents/base.py` — `GymClient` (httpx wrapper) and `Trajectory`
  dataclass. Reused verbatim from `rideshare-ui-gym`.
- `agents/oracle_agent.py` — hand-coded Python that knows the right
  answer for each task. Always scores 1.0. Used to validate verifiers
  (oracle ≠ 1.0 means the verifier has a bug) and produce gold
  trajectories.
- `agents/dom_agent.py` — generic LLM agent. Each turn fetches
  `/api/dom_summary`, asks the model to pick one tool from 13
  available, applies the result. Two backends:
  - **Anthropic** — native `tool_use` blocks
  - **LiteLLM** — works with Together AI, OpenRouter, OpenAI, vLLM

---

## Part 3 — One-step lifecycle (the deep dive)

Walk through what happens when the agent picks a single action.

### Stage 1: Fetch state
```
Agent: GET /api/dom_summary
Server: returns ~100-element JSON list of every interactable on the page,
        flattened, with data-test-id keys.
```

### Stage 2: Construct prompt
The agent assembles a message for the LLM:
```
SYSTEM:    "You are an e-commerce shopping assistant..."
USER:      "Current state: <dom_summary JSON>. Pick one tool."
TOOLS:     [search, apply_filter, view_product, add_to_cart, view_cart,
            update_cart_qty, remove_from_cart, start_checkout,
            select_address, select_payment, apply_coupon, place_order,
            finish]  (each with a JSON Schema)
```

### Stage 3: Call LLM
```
Anthropic SDK or LiteLLM → tool_use block returned.
```

### Stage 4: Translate to /api/apply
```
tool_use {name: "add_to_cart", input: {product_id: "p_mouse_wireless", quantity: 1}}
  ↓
POST /api/apply { kind: "add_to_cart", args: { product_id: ..., quantity: 1 } }
```

### Stage 5: Server mutation
```python
# server/state.py:add_to_cart
1. Validate product exists + has stock + qty ≤ stock
2. Append CartItem to state.cart (or merge with existing)
3. Append AuditLogEntry
4. Return {"ok": True, "quantity_in_cart": ...}
```

### Stage 6: Server response
```
Returns: { ok, result, state }
state = full GymState snapshot with the cart updated.
```

### Stage 7: Agent records step
```python
traj.steps.append(Step(
    step_idx=len(traj.steps),
    action_kind="add_to_cart",
    action_args={"product_id": "p_mouse_wireless", "quantity": 1},
    server_result={"ok": True, "quantity_in_cart": 1},
    state_after=resp["state"],
    reasoning=raw_text_from_llm,
    raw_model_output=raw_text_from_llm,
    latency_ms=850,
    tokens_in=3421, tokens_out=42,
))
```

### Stage 8: Tool result feedback
```
Agent appends a tool_result message back into the conversation:
[
  ...,
  {role: "assistant", content: [{type: "tool_use", ...}]},
  {role: "user", content: [{type: "tool_result", content: '{"ok": true, ...}'}]},
]
```
Loop back to Stage 1.

After `max_steps` or `finish`:
- Agent calls `POST /api/verify` with `trajectory_steps=[...]`
- Server runs all 3 assertion layers
- Trajectory is written to `trajectories/dom/<task>__<seed>__<id>.jsonl`

---

## Part 4 — How the verifier evaluates an episode

Concrete example: `medium/coupon_audio` with the oracle solution.

### Initial state (after `make_task("medium/coupon_audio", 0)`)
- 3 Bluetooth headphones, 3 distractors
- 3 coupons: `AUDIO20` (valid), `SAVE10` (clothing-only), `EXPIRED15`
  (expired)
- Cart empty, no address/payment selected

### Oracle's actions (in order)
1. `search("bluetooth headphone")`
2. `view_product("p_hp_premium")`
3. `add_to_cart("p_hp_premium", 1)`
4. `start_checkout()`
5. `select_address("addr_home")`
6. `select_payment("pay_visa")`
7. `apply_coupon("AUDIO20")` ← **before** `place_order`
8. `place_order()`
9. `finish()`

### Final state
- `orders` has 1 entry: `Order(items=[CartItem(p_hp_premium, 1)],
  subtotal=249.99, discount=49.998, tax=17.0, shipping=5.99,
  total=222.98, coupon_code="AUDIO20", ...)`
- Cart cleared, view = "confirmation", finished = True

### Verifier evaluation

The suite has 5 assertions:

```
[STATE   OK]   order_has_audio_product           weight=0.35  ✓ → +0.35
[STATE   OK]   audio20_applied_to_order          weight=0.25  ✓ → +0.25
[STATE   OK]   no_wrong_coupon_used              weight=0.00  ✓ (hard-fail-eligible)
[TRAJ    OK]   coupon_applied_before_place_order weight=0.15  ✓ → +0.15
[PROG    OK]   discount_amount_matches_20pct     weight=0.25  ✓ → +0.25
                                                              -------
                                                  total score = 1.00
```

**Result:**
```json
{
  "score": 1.0,
  "success": true,
  "error_category": "none",
  "details": [...],
  "sub_scores": {
    "state.order_has_audio_product": 0.35,
    "state.audio20_applied_to_order": 0.25,
    "state.no_wrong_coupon_used": 0.0,
    "trajectory.coupon_applied_before_place_order": 0.15,
    "programmable.discount_amount_matches_20pct": 0.25
  },
  "hard_fail_triggered": false
}
```

### What if the agent applied SAVE10 instead?

```
[STATE   OK]   order_has_audio_product           weight=0.35  ✓ → +0.35
[STATE   FAIL] audio20_applied_to_order          weight=0.25  ✗ category=missing_coupon
[STATE   FAIL] no_wrong_coupon_used (HARD FAIL)  weight=0.00  ✗ category=wrong_coupon
[TRAJ    FAIL] coupon_applied_before_place_order weight=0.15  ✗
[PROG    FAIL] discount_amount_matches_20pct     weight=0.25  ✗
```

Even though state.order_has_audio_product passed (+0.35), the
`wrong_coupon` hard-fail zeroes everything out:

```json
{
  "score": 0.0,
  "success": false,
  "error_category": "wrong_coupon",  // hard-fail wins over weight
  "hard_fail_triggered": true
}
```

This is the design pattern: **state-based, partial-credit, hard-failable
on irreversible mistakes**.

---

## Part 5 — Why the architecture is "production-grade"

### Same code path for human and agent
The browser fetches `/api/state` to render and `POST /api/apply` for
clicks. The agent fetches `/api/dom_summary` and `POST /api/apply` for
tool calls. The server mutates the same in-memory state regardless of
who clicked. The verifier sees the same state. **This unifies eval
and (potentially) training**: the same scoring function that grades a
human's session can grade a model's, can wrap as a TRL reward
function for GRPO training.

### Multi-level verifiers reflect real grading
- **State assertions** → "did the right thing happen in the database?"
- **Trajectory assertions** → "in the right order?"
- **Programmable assertions** → "with the right derived properties?"

This matches how real production grading works (TauBench's structured
verifiers, STARK's "different levels of verifiers"). A single binary
"success" label loses too much information.

### Failure-mode taxonomy is first-class
12 categories instead of binary success/fail. Each failure carries
metadata that points to a specific fix. Aggregating across episodes
gives you a failure-mode distribution that targets training data
collection.

### Pytest test suite as a quality marker
51 tests (state invariants + verifier correctness + endpoint
contracts). Most take-homes don't ship tests. This one does because
production gyms must.

### Multi-backend agent
Same `dom_agent.py` works against Anthropic Claude (best tool-calling
ergonomics) or any LiteLLM endpoint (Qwen via Together / OpenRouter /
self-hosted vLLM, OpenAI, etc.). Swap with a flag — no code changes.
This is what makes a gym actually useful in practice: you can A/B
different models without rewriting the harness.

---

## Part 6 — How I'd extend this

### To 100s of tasks
- Compositional verifier-assertion library (reusable predicates that
  snap together: `tool_called(X)`, `state_has_order_with(field=value)`,
  `audit_contains(action=X, target=Y)`, etc.). New verifiers become
  5-line compositions, not 100-line bespoke logic.
- Templated initial states (YAML or DSL for "what's in the world").
- Reusable UI components factored out of `index.html`.

### To production deployment
- Sandbox container per episode (Docker / Firecracker isolation).
- Browser fleet for parallel rollouts (Kubernetes deployment).
- Trajectory storage in S3 keyed by `(agent, task, seed, episode_id)`.
- Auth, rate limiting, observability (Prometheus / OpenTelemetry).

### To other domains
The structure (state model + task factories + verifiers + UI + agent)
is domain-agnostic. To build a Jira gym: replace the e-commerce
domain with ticket workflows. To build an Excel gym: replace it with
cell operations. Same verifier pattern (state-based, partial-credit,
categorical) ports directly.

### To training
The DOM agent already records analysis-ready trajectories. To train:
1. Filter to success-only trajectories → SFT data
2. Pair `(success, failure)` on same `(task, seed)` → DPO data
3. Wrap the verifier as a TRL `reward_fn` → GRPO

This is exactly the SFT → DPO → GRPO progression I built for
[`rideshare-gym`](https://github.com/dhirengshetty14/rideshare-gym),
running on UNC's Longleaf cluster against Qwen2.5-7B. Same pipeline
plugs into this gym.

---

## Part 7 — Talking points

If you're walking someone through this on a call, hit these in order:

1. **The same verifier grades eval and reward.** That's the
   unification — the gym is a benchmark today, a training factory
   tomorrow.

2. **State-based verifiers are Goodhart-resistant.** Models can't
   game them by emitting the right phrase; they have to actually do
   the thing.

3. **Multi-level grading reflects reality.** State + trajectory +
   programmable, weighted, with hard-fail categories for
   irreversible mistakes. This matches TauBench / STARK.

4. **Failure modes are first-class.** 12 categories, each pointing at
   a specific fix. Failure-mode shifts (chi-square testable) are the
   closed-loop signal that turns this from eval harness into training
   substrate.

5. **Pytest suite as quality marker.** 51 tests covering invariants,
   verifier correctness, and endpoint contracts. Most take-homes
   don't ship tests.

6. **Multi-backend agent.** Same loop, swap Claude / Qwen / GPT with a
   flag. This is what makes the gym actually useful.

7. **Honest about gaps.** Sandbox, multi-tenancy, auth, persistent
   storage are explicitly out of scope. Producing the gym is one
   thing; productionizing is another.

8. **Companion to my prior work.** This is the third gym I've shipped
   — `shopify-gym` (eval), `rideshare-gym` (eval + full SFT/DPO/GRPO
   training pipeline), `rideshare-ui-gym` (UI shape), and now this.
   The architecture has been validated three times.
