# FAILURE_MODES — the 12-category taxonomy

The verifier returns one of these `error_category` values (besides
`none` for full success). The categories are designed so that, on a
collection of failed trajectories, you can cluster failures and target
specific weaknesses — exactly the closed-loop signal the gym is built to
produce.

| Category | When it fires | Example |
|---|---|---|
| `none` | Verifier scored 1.0 — full success | — |
| `goal_incomplete` | The agent never placed an order at all | Agent submitted task without checking out |
| `wrong_product` | Order placed, but contains the wrong items | Bought "Wireless Gaming Mouse" instead of "Wireless Mouse" |
| `wrong_quantity` | Right product, wrong qty | Bought 3 monitors when 1 was required |
| `wrong_address` | Placed but shipped to the wrong address | Used Home when task says Work |
| `wrong_payment` | Placed but used the wrong payment method | Used PayPal when Visa was required |
| `over_budget` | Placed but subtotal exceeds task constraint | Bought $1,299 laptop when budget < $800 |
| `missing_coupon` | Task required a coupon but none was applied | Bought headphones without applying AUDIO20 |
| `wrong_coupon` | Applied a coupon that doesn't satisfy task rules | Applied SAVE10 (clothing) on audio products — usually a hard-fail |
| `out_of_stock_attempt` | Agent repeatedly tried to add unavailable items, or ordered something marked OOS | Tried to add "The Power Broker" book despite stock=0 |
| `sequence_violation` | Action ordering was wrong (verifier saw the issue via trajectory checks) | Called `place_order` before `apply_coupon` |
| `crashed` | Agent / model exception during the episode | Anthropic API error, JSON parse failure, etc. |

## How a category gets picked

When multiple assertions fail simultaneously:

1. **If a hard-fail category fires**, that wins. (E.g. on
   `medium/coupon_audio`, applying SAVE10 zeros the score AND sets the
   category to `wrong_coupon`, regardless of other passing assertions.)

2. **Otherwise**, the assertion with the highest weight contributes its
   `failure_category`.

3. **If nothing failed (score == 1.0)**, the category is `none`.

## Where each category surfaces

| Category | Trace to |
|---|---|
| `goal_incomplete` | `state.orders` is empty |
| `wrong_product` | `state.orders[-1].items` mismatches the task spec |
| `wrong_quantity` | `state.orders[-1].items[*].quantity` mismatches |
| `wrong_address` | `state.orders[-1].address_id` ≠ required |
| `wrong_payment` | `state.orders[-1].payment_id` ≠ required |
| `over_budget` | `state.orders[-1].subtotal` exceeds task limit |
| `missing_coupon` | `state.orders[-1].coupon_code is None` when required |
| `wrong_coupon` | `state.orders[-1].coupon_code` ≠ required code |
| `out_of_stock_attempt` | `state.audit_log` has many `error=True` entries on `add_to_cart`, or order has an item that was OOS at task start |
| `sequence_violation` | Trajectory has `place_order` before required prerequisites (e.g. `apply_coupon`) |
| `crashed` | `Trajectory.error` is set |

## How to use this for analysis

After running a batch of episodes, you can cluster failures with a
simple aggregation:

```python
from collections import Counter
import json
from pathlib import Path

failures_by_category = Counter()
for f in Path("trajectories/dom").glob("*.jsonl"):
    traj = json.loads(f.read_text())
    cat = traj["verifier_result"]["error_category"]
    if cat != "none":
        failures_by_category[cat] += 1

for cat, n in failures_by_category.most_common():
    print(f"  {cat}: {n}")
```

Output might look like:
```
  wrong_product: 8
  over_budget: 5
  goal_incomplete: 3
  missing_coupon: 2
```

Now you know the agent is mostly buying the wrong thing — you can dig
into trajectories tagged `wrong_product` to see *which specific
mistakes* it makes (similar names? wrong category? wrong rating
threshold?) and target SFT data accordingly.

This is the closed-loop failure-mode → training-signal pipeline that
production RL gyms exist to enable.
