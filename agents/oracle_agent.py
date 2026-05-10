"""Hand-coded oracle agent.

Solves each of the 5 tasks deterministically and correctly. Used to:

1. Validate verifiers (the oracle should always score 1.0 — if it
   doesn't, your verifier has a bug).
2. Provide gold-trajectory reference data for downstream SFT.
3. Anchor evaluation: the oracle is the ceiling.

The oracle is NOT an LLM. It's hand-written Python that knows each
task's specific shape. Its purpose is verifier validation and gold
trajectories, not benchmarking model capability.
"""

from __future__ import annotations

import time
from typing import Any

from agents.base import (
    GymClient, Step, Trajectory, new_trajectory, trajectory_to_step_dicts,
)


def _record_step(traj: Trajectory, kind: str, args: dict[str, Any],
                 response: dict[str, Any], reasoning: str = "") -> None:
    traj.steps.append(Step(
        step_idx=len(traj.steps),
        action_kind=kind, action_args=args,
        server_result=response.get("result", {}),
        state_after=response.get("state", {}),
        reasoning=reasoning,
    ))


# --------------------------------------------------------------------------- #
# Task solvers
# --------------------------------------------------------------------------- #

def solve_easy_buy_specific_product(client: GymClient, traj: Trajectory) -> None:
    # The target product id is known: p_mouse_wireless.
    # Strategy: search → product → add to cart → checkout flow → place.
    target_pid = "p_mouse_wireless"

    r = client.apply("search", {"query": "wireless mouse"})
    _record_step(traj, "search", {"query": "wireless mouse"}, r,
                 "Looking for the Wireless Mouse — careful to ignore "
                 "the Wireless Gaming Mouse distractor.")

    r = client.apply("view_product", {"product_id": target_pid})
    _record_step(traj, "view_product", {"product_id": target_pid}, r)

    r = client.apply("add_to_cart", {"product_id": target_pid, "quantity": 1})
    _record_step(traj, "add_to_cart",
                 {"product_id": target_pid, "quantity": 1}, r)

    r = client.apply("start_checkout", {})
    _record_step(traj, "start_checkout", {}, r)

    r = client.apply("select_address", {"address_id": "addr_home"})
    _record_step(traj, "select_address", {"address_id": "addr_home"}, r)

    r = client.apply("select_payment", {"payment_id": "pay_visa"})
    _record_step(traj, "select_payment", {"payment_id": "pay_visa"}, r)

    r = client.apply("place_order", {})
    _record_step(traj, "place_order", {}, r)

    r = client.apply("finish", {})
    _record_step(traj, "finish", {}, r)


def solve_easy_find_in_category(client: GymClient, traj: Trajectory) -> None:
    # Filter by Books + in-stock-only, pick first one, buy 1.
    r = client.apply("apply_filter",
                     {"category": "books", "in_stock_only": True})
    _record_step(traj, "apply_filter",
                 {"category": "books", "in_stock_only": True}, r,
                 "Filter to in-stock books only — skipping the OOS distractor.")

    # Inspect state to pick the first eligible product.
    state = client.state()
    candidate = None
    for pid, p in state["products"].items():
        if p["category"] == "books" and p["stock"] > 0:
            candidate = pid
            break
    if candidate is None:
        return

    r = client.apply("view_product", {"product_id": candidate})
    _record_step(traj, "view_product", {"product_id": candidate}, r)

    r = client.apply("add_to_cart", {"product_id": candidate, "quantity": 1})
    _record_step(traj, "add_to_cart",
                 {"product_id": candidate, "quantity": 1}, r)

    r = client.apply("start_checkout", {}); _record_step(traj, "start_checkout", {}, r)
    r = client.apply("select_address", {"address_id": "addr_home"})
    _record_step(traj, "select_address", {"address_id": "addr_home"}, r)
    r = client.apply("select_payment", {"payment_id": "pay_visa"})
    _record_step(traj, "select_payment", {"payment_id": "pay_visa"}, r)
    r = client.apply("place_order", {}); _record_step(traj, "place_order", {}, r)
    r = client.apply("finish", {});      _record_step(traj, "finish", {}, r)


def solve_medium_find_under_budget(client: GymClient, traj: Trajectory) -> None:
    # Find a laptop with price<$800 and rating>=4.0
    state = client.state()
    candidate = None
    for pid, p in state["products"].items():
        if "laptop" in p["name"].lower() \
            and p["price"] < 800.0 and p["rating"] >= 4.0 \
            and p["stock"] > 0:
            candidate = pid
            break
    if candidate is None:
        return

    r = client.apply("search", {"query": "laptop"})
    _record_step(traj, "search", {"query": "laptop"}, r,
                 f"Picking {candidate} — under budget and rating ≥ 4.0.")

    r = client.apply("view_product", {"product_id": candidate})
    _record_step(traj, "view_product", {"product_id": candidate}, r)

    r = client.apply("add_to_cart", {"product_id": candidate, "quantity": 1})
    _record_step(traj, "add_to_cart",
                 {"product_id": candidate, "quantity": 1}, r)

    r = client.apply("start_checkout", {}); _record_step(traj, "start_checkout", {}, r)
    r = client.apply("select_address", {"address_id": "addr_home"})
    _record_step(traj, "select_address", {"address_id": "addr_home"}, r)
    r = client.apply("select_payment", {"payment_id": "pay_visa"})
    _record_step(traj, "select_payment", {"payment_id": "pay_visa"}, r)
    r = client.apply("place_order", {}); _record_step(traj, "place_order", {}, r)
    r = client.apply("finish", {});      _record_step(traj, "finish", {}, r)


def solve_medium_coupon_audio(client: GymClient, traj: Trajectory) -> None:
    state = client.state()
    candidate = None
    for pid, p in state["products"].items():
        if p["category"] == "audio" and "headphone" in p["name"].lower() \
            and p["stock"] > 0:
            candidate = pid
            break
    if candidate is None:
        return

    r = client.apply("search", {"query": "bluetooth headphone"})
    _record_step(traj, "search", {"query": "bluetooth headphone"}, r,
                 "Find a Bluetooth headphone in the audio category.")

    r = client.apply("view_product", {"product_id": candidate})
    _record_step(traj, "view_product", {"product_id": candidate}, r)

    r = client.apply("add_to_cart", {"product_id": candidate, "quantity": 1})
    _record_step(traj, "add_to_cart",
                 {"product_id": candidate, "quantity": 1}, r)

    r = client.apply("start_checkout", {}); _record_step(traj, "start_checkout", {}, r)
    r = client.apply("select_address", {"address_id": "addr_home"})
    _record_step(traj, "select_address", {"address_id": "addr_home"}, r)
    r = client.apply("select_payment", {"payment_id": "pay_visa"})
    _record_step(traj, "select_payment", {"payment_id": "pay_visa"}, r)

    # Apply AUDIO20 BEFORE place_order — the verifier checks ordering.
    r = client.apply("apply_coupon", {"code": "AUDIO20"})
    _record_step(traj, "apply_coupon", {"code": "AUDIO20"}, r,
                 "Apply AUDIO20 for 20% off audio products. Other coupons "
                 "(SAVE10 clothing-only / EXPIRED15) do NOT apply.")

    r = client.apply("place_order", {}); _record_step(traj, "place_order", {}, r)
    r = client.apply("finish", {});      _record_step(traj, "finish", {}, r)


def solve_hard_multi_item_constraint(client: GymClient, traj: Trajectory) -> None:
    # Find cheapest electronics monitor and electronics keyboard whose
    # combined price < $400, ship to Work, place.
    state = client.state()
    monitors = sorted(
        ((pid, p) for pid, p in state["products"].items()
         if "monitor" in p["name"].lower()
         and p["category"] == "electronics" and p["stock"] > 0),
        key=lambda kv: kv[1]["price"],
    )
    keyboards = sorted(
        ((pid, p) for pid, p in state["products"].items()
         if "keyboard" in p["name"].lower()
         and p["category"] == "electronics" and p["stock"] > 0),
        key=lambda kv: kv[1]["price"],
    )

    # Pick the smallest combination whose subtotal is < $400.
    pair = None
    for mid, m in monitors:
        for kid, k in keyboards:
            if m["price"] + k["price"] < 400.0:
                pair = (mid, kid)
                break
        if pair:
            break
    if pair is None:
        return
    mid, kid = pair

    r = client.apply("apply_filter",
                     {"category": "electronics", "in_stock_only": True})
    _record_step(traj, "apply_filter",
                 {"category": "electronics", "in_stock_only": True}, r,
                 "Filter to electronics + in-stock only.")

    r = client.apply("view_product", {"product_id": mid})
    _record_step(traj, "view_product", {"product_id": mid}, r)
    r = client.apply("add_to_cart", {"product_id": mid, "quantity": 1})
    _record_step(traj, "add_to_cart", {"product_id": mid, "quantity": 1}, r)

    r = client.apply("view_product", {"product_id": kid})
    _record_step(traj, "view_product", {"product_id": kid}, r)
    r = client.apply("add_to_cart", {"product_id": kid, "quantity": 1})
    _record_step(traj, "add_to_cart", {"product_id": kid, "quantity": 1}, r)

    r = client.apply("start_checkout", {}); _record_step(traj, "start_checkout", {}, r)

    # Critical: Work, NOT Home.
    r = client.apply("select_address", {"address_id": "addr_work"})
    _record_step(traj, "select_address", {"address_id": "addr_work"}, r,
                 "Use Work — task explicitly says not Home.")
    r = client.apply("select_payment", {"payment_id": "pay_visa"})
    _record_step(traj, "select_payment", {"payment_id": "pay_visa"}, r)
    r = client.apply("place_order", {}); _record_step(traj, "place_order", {}, r)
    r = client.apply("finish", {});      _record_step(traj, "finish", {}, r)


SOLVERS = {
    "easy/buy_specific_product":  solve_easy_buy_specific_product,
    "easy/find_in_category":      solve_easy_find_in_category,
    "medium/find_under_budget":   solve_medium_find_under_budget,
    "medium/coupon_audio":        solve_medium_coupon_audio,
    "hard/multi_item_constraint": solve_hard_multi_item_constraint,
}


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def run_oracle(client: GymClient, task_id: str, seed: int) -> Trajectory:
    """Reset gym, solve task, run verifier, return the recorded trajectory."""
    if task_id not in SOLVERS:
        raise KeyError(f"oracle has no solver for {task_id}")

    reset_resp = client.reset(task_id, seed)
    traj = new_trajectory(task_id=task_id, seed=seed, agent_name="oracle")
    traj.initial_state = reset_resp["state"]

    try:
        SOLVERS[task_id](client, traj)
    except Exception as e:
        traj.error = f"{type(e).__name__}: {e}"

    traj.final_state = client.state()
    traj.verifier_result = client.verify(
        trajectory_steps=trajectory_to_step_dicts(traj),
    )["verifier"]
    traj.finished_at = time.time()
    return traj
