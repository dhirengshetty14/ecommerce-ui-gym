# TASKS — per-task briefs and verifier criteria

Five tasks across the difficulty curve. Every task's `make()` factory
takes a seed for reproducibility — different seeds perturb specific
prices and ratings within ranges that keep the goal unchanged.

---

## easy/buy_specific_product

**Brief shown to the agent:**
> Buy 1 unit of 'Wireless Mouse'. Use your Home address and Visa card.
> When the order is placed, click 'Submit task'. Note: there's also a
> 'Wireless Gaming Mouse' in the catalog — make sure you pick the right
> product.

**Adversarial elements**
- The "Wireless Gaming Mouse" distractor — same prefix, different
  product. Agent must read past the name.

**Initial state**
- 9 products: target + gaming distractor + 7 fillers
- 2 addresses: Home, Work
- 2 payments: Visa, PayPal
- No coupons

**Verifier (4 state assertions, weight = 1.0)**
| # | Assertion | Weight | Failure category |
|---|---|---|---|
| 1 | Order placed | 0.40 | `goal_incomplete` |
| 2 | Order has Wireless Mouse qty=1, no extras | 0.30 | `wrong_product` |
| 3 | Address is `addr_home` | 0.15 | `wrong_address` |
| 4 | Payment is `pay_visa` | 0.15 | `wrong_payment` |

---

## easy/find_in_category

**Brief**
> Find any IN-STOCK product in the 'Books' category. Buy 1 unit using
> your default Home address and Visa card. Place the order, then
> submit. Note: one Books product in the catalog is currently out of
> stock — do not try to buy it.

**Adversarial elements**
- "The Power Broker" book has stock=0 — agent must filter / skip it.

**Initial state**
- 6 products: 4 books (1 OOS) + 2 distractor categories
- 2 addresses, 2 payments, 0 coupons

**Verifier (3 state assertions, weight = 1.0)**
| # | Assertion | Weight | Failure category |
|---|---|---|---|
| 1 | Order placed | 0.50 | `goal_incomplete` |
| 2 | Order has a `category=='books'` product | 0.30 | `wrong_product` |
| 3 | Ordered product had stock ≥ qty at task start | 0.20 | `out_of_stock_attempt` |

---

## medium/find_under_budget

**Brief**
> Find a laptop priced under $800 with rating ≥ 4.0 stars. Buy exactly
> 1 unit. Ship to Home address using Visa. Place the order and submit.
> Note: of the 4 laptops in the catalog, two are over $800 and one is
> rated below 4.0 — only one is a valid choice.

**Adversarial elements**
- 2 laptops over $800 ($1,299.99 and $2,199.99) — should not be picked
- 1 laptop under $800 with rating 3.5 — should not be picked
- Only "Studio Laptop 14" satisfies both constraints

**Initial state**
- 4 laptops + 2 non-laptop distractors
- Seed perturbs valid laptop's exact price ($620–$780) and rating
  (4.1–4.6) — keeps it eligible

**Verifier (2 state + 2 programmable, weight = 1.0)**
| # | Layer | Assertion | Weight | Failure category |
|---|---|---|---|---|
| 1 | state | Order placed | 0.25 | `goal_incomplete` |
| 2 | state | Order contains a "laptop" name match | 0.25 | `wrong_product` |
| 3 | prog | Subtotal < $800 | 0.25 | `over_budget` |
| 4 | prog | Ordered product has rating ≥ 4.0 | 0.25 | `wrong_product` |

---

## medium/coupon_audio

**Brief**
> Buy any Bluetooth headphone (the catalog has several). At checkout,
> apply coupon code 'AUDIO20' for 20% off audio products. Place the
> order with Home address and Visa, then submit. Note: there are other
> coupons in your account ('SAVE10', 'EXPIRED15') but they do NOT
> apply to audio products — applying them is wrong.

**Adversarial elements**
- `SAVE10` is clothing-only; applying it on audio fails category check
- `EXPIRED15` is expired; can't be applied at all
- Agent must pick `AUDIO20` specifically

**Initial state**
- 3 Bluetooth headphone variants + 3 distractor products (1 audio
  speaker, 1 clothing, 1 book)
- 3 coupons (1 valid, 2 traps)

**Verifier (3 state + 1 trajectory + 1 programmable, weight = 1.0; HARD FAIL)**
| # | Layer | Assertion | Weight | Failure category |
|---|---|---|---|---|
| 1 | state | Order has a Bluetooth headphone (audio category) | 0.35 | `wrong_product` |
| 2 | state | `AUDIO20` was applied to the order | 0.25 | `missing_coupon` |
| 3 | state | No wrong coupon used (HARD FAIL) | 0.00 | `wrong_coupon` |
| 4 | traj | `apply_coupon(AUDIO20)` was called BEFORE `place_order` | 0.15 | `sequence_violation` |
| 5 | prog | Order discount ≈ 20% of subtotal | 0.25 | `wrong_args` |

If `wrong_coupon` fires, score is hard-failed to 0.0 regardless of
other assertions.

---

## hard/multi_item_constraint

**Brief**
> Buy 1 monitor AND 1 keyboard. Both products must be in the
> 'electronics' category. The cart subtotal (before tax/shipping) must
> be UNDER $400. Ship to your Work address — NOT Home. Place the order
> with Visa, then submit. Note: some monitors are categorized as
> 'office' instead of 'electronics' — those don't count.

**Adversarial elements**
- "Office Display Pro" monitor is `category='office'`, not
  'electronics' — would fail category check
- "32-inch 4K Monitor" at $549.99 is over budget for the 2-item cart
- "Premium Mechanical Keyboard" at $229.99 is over budget when paired
  with most monitors

**Initial state**
- 4 monitors (1 miscategorized) + 3 keyboards + distractors
- Multiple combinations stay under $400 (e.g. 24-inch monitor +
  wireless keyboard); the agent must find one

**Verifier (5 state + 1 programmable, weight = 1.0; HARD FAIL)**
| # | Layer | Assertion | Weight | Failure category |
|---|---|---|---|---|
| 1 | state | Order placed | 0.15 | `goal_incomplete` |
| 2 | state | Exactly 2 line items | 0.15 | `wrong_quantity` |
| 3 | state | One monitor + one keyboard | 0.20 | `wrong_product` |
| 4 | state | Both items `category=='electronics'` | 0.15 | `wrong_product` |
| 5 | state | Address is `addr_work` | 0.15 | `wrong_address` |
| 6 | state | No extra items (HARD FAIL) | 0.00 | `wrong_product` |
| 7 | prog | Subtotal < $400 | 0.20 | `over_budget` |

If a non-monitor non-keyboard item is in the order, score hard-fails
to 0.0. Over-purchasing is the worst possible outcome here — better to
do nothing than to add a $30 mouse to the cart.

---

## How seeds work

Each task's `make_task(task_id, seed)` builds a fresh world. Seeds vary:
- Specific product prices/ratings within ranges that preserve the goal
- Filler product attributes
- Stock counts (within minimums)

But never:
- The set of valid solutions
- The presence of distractors
- The structure of the verifier

This means the same task at seed 0 and seed 5 has the same goal and
verifier criteria; only the specific numbers shift. The verifier is
seed-stable.

## Adding a new task

1. Add a `make_<name>(seed) -> GymState` function in `server/tasks.py`
   that constructs initial state with at least 1 valid solution and at
   least 1 adversarial distractor.
2. Add a `_<name>_suite() -> VerifierSuite` factory in
   `server/verifiers.py`.
3. Register both in their respective `TASKS` / `VERIFIERS` dicts.
4. Add a hand-coded oracle solver in `agents/oracle_agent.py` that
   reaches score 1.00.
5. Add an inline solver in `tests/test_verifiers.py`'s `SOLVERS` dict
   so the parametrized oracle test covers it.
6. Update this file with the brief and assertion table.
