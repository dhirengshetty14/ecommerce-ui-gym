"""Verifier suite tests.

For each task, two kinds of test:

1. Oracle-passing: build the task, run the oracle's solution inline (no
   HTTP), and assert the verifier returns score == 1.0.

2. Failure-mode tests: deliberately wrong actions verify the right
   error_category fires and partial-credit math holds.

These tests are how you know the verifiers work — without them you're
flying blind on whether your gym actually grades correctly.
"""

from __future__ import annotations

import copy

import pytest

from server import state as state_mod
from server.tasks import TASKS, make_task
from server.verifiers import verify


# --------------------------------------------------------------------------- #
# Helpers — inline mini-oracle solutions
#
# These mirror the oracle agent's solvers but operate directly on state
# (no HTTP). Used so verifier tests don't need the FastAPI server.
# --------------------------------------------------------------------------- #

def _checkout_and_place(s, addr="addr_home", pay="pay_visa", coupon=None):
    state_mod.start_checkout(s)
    state_mod.select_address(s, addr)
    state_mod.select_payment(s, pay)
    if coupon is not None:
        state_mod.apply_coupon(s, coupon)
    state_mod.place_order(s)
    state_mod.finish(s)


def _solve_easy_buy(s):
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    _checkout_and_place(s, "addr_home", "pay_visa")


def _solve_easy_category(s):
    state_mod.apply_filter(s, category="books", in_stock_only=True)
    candidate = next(
        pid for pid, p in s.products.items()
        if p.category == "books" and p.stock > 0
    )
    state_mod.add_to_cart(s, candidate, 1)
    _checkout_and_place(s, "addr_home", "pay_visa")


def _solve_medium_budget(s):
    candidate = next(
        pid for pid, p in s.products.items()
        if "laptop" in p.name.lower() and p.price < 800.0
        and p.rating >= 4.0 and p.stock > 0
    )
    state_mod.add_to_cart(s, candidate, 1)
    _checkout_and_place(s, "addr_home", "pay_visa")


def _solve_medium_coupon(s):
    candidate = next(
        pid for pid, p in s.products.items()
        if p.category == "audio" and "headphone" in p.name.lower()
        and p.stock > 0
    )
    state_mod.add_to_cart(s, candidate, 1)
    _checkout_and_place(s, "addr_home", "pay_visa", coupon="AUDIO20")


def _solve_hard_multi(s):
    monitor = next(
        pid for pid, p in s.products.items()
        if "monitor" in p.name.lower() and p.category == "electronics"
        and p.price < 250.0 and p.stock > 0
    )
    keyboard = next(
        pid for pid, p in s.products.items()
        if "keyboard" in p.name.lower() and p.category == "electronics"
        and p.price < 150.0 and p.stock > 0
    )
    state_mod.add_to_cart(s, monitor, 1)
    state_mod.add_to_cart(s, keyboard, 1)
    _checkout_and_place(s, "addr_work", "pay_visa")


SOLVERS = {
    "easy/buy_specific_product":  _solve_easy_buy,
    "easy/find_in_category":      _solve_easy_category,
    "medium/find_under_budget":   _solve_medium_budget,
    "medium/coupon_audio":        _solve_medium_coupon,
    "hard/multi_item_constraint": _solve_hard_multi,
}


# --------------------------------------------------------------------------- #
# Oracle-passing tests — every task should score 1.0 on the oracle solve
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("task_id", list(SOLVERS.keys()))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_oracle_solve_scores_one(task_id, seed):
    s = make_task(task_id, seed)
    initial = copy.deepcopy(s)
    SOLVERS[task_id](s)
    result = verify(task_id, initial, s, steps=[])
    if not result["success"]:
        pytest.fail(
            f"Oracle solve for {task_id} (seed={seed}) "
            f"scored {result['score']:.2f}, not 1.0. "
            f"Details: {result['details']}"
        )


# --------------------------------------------------------------------------- #
# Failure-mode tests — wrong actions yield correct categorical failures
# --------------------------------------------------------------------------- #

def test_easy_buy_no_order_is_goal_incomplete():
    """Agent does literally nothing — score 0, category goal_incomplete."""
    s = make_task("easy/buy_specific_product", 0)
    initial = copy.deepcopy(s)
    state_mod.finish(s)
    result = verify("easy/buy_specific_product", initial, s, steps=[])
    assert not result["success"]
    assert result["error_category"] == "goal_incomplete"


def test_easy_buy_wrong_product_partial_credit():
    """Agent buys the gaming mouse instead of the regular mouse."""
    s = make_task("easy/buy_specific_product", 0)
    initial = copy.deepcopy(s)
    state_mod.add_to_cart(s, "p_mouse_gaming", 1)        # wrong product
    _checkout_and_place(s, "addr_home", "pay_visa")
    result = verify("easy/buy_specific_product", initial, s, steps=[])
    assert not result["success"]
    # Order placed (0.4) + address (0.15) + payment (0.15) = 0.7
    assert 0.6 < result["score"] < 0.95


def test_easy_buy_wrong_address_partial_credit():
    s = make_task("easy/buy_specific_product", 0)
    initial = copy.deepcopy(s)
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    _checkout_and_place(s, "addr_work", "pay_visa")        # WRONG address
    result = verify("easy/buy_specific_product", initial, s, steps=[])
    assert not result["success"]
    assert result["error_category"] == "wrong_address"
    # 0.4 + 0.3 + 0.15 = 0.85
    assert 0.8 < result["score"] < 0.9


def test_medium_budget_over_budget_fails():
    s = make_task("medium/find_under_budget", 0)
    initial = copy.deepcopy(s)
    # Buy the over-budget laptop.
    state_mod.add_to_cart(s, "p_laptop_proX", 1)
    _checkout_and_place(s, "addr_home", "pay_visa")
    result = verify("medium/find_under_budget", initial, s, steps=[])
    assert result["error_category"] in ("over_budget", "wrong_product")
    assert result["score"] < 1.0


def test_medium_coupon_missing_is_partial_credit():
    """Agent buys the headphone but forgets to apply the coupon."""
    s = make_task("medium/coupon_audio", 0)
    initial = copy.deepcopy(s)
    state_mod.add_to_cart(s, "p_hp_premium", 1)
    _checkout_and_place(s, "addr_home", "pay_visa")        # no coupon
    result = verify("medium/coupon_audio", initial, s, steps=[])
    assert not result["success"]
    # State.order_has_audio is 0.35; everything else fails → partial.
    assert 0.3 < result["score"] < 0.5


def test_medium_coupon_wrong_coupon_hard_fails():
    """Hard-fail: applying SAVE10 (clothing) on audio products zeroes."""
    s = make_task("medium/coupon_audio", 0)
    initial = copy.deepcopy(s)
    # Add a clothing item too so SAVE10 is applicable, then buy headphone.
    state_mod.add_to_cart(s, "p_hp_premium", 1)
    state_mod.add_to_cart(s, "p_clothing_tshirt", 1)
    _checkout_and_place(s, "addr_home", "pay_visa", coupon="SAVE10")
    result = verify("medium/coupon_audio", initial, s, steps=[])
    assert result["score"] == 0.0
    assert result["hard_fail_triggered"] is True
    assert result["error_category"] == "wrong_coupon"


def test_hard_multi_extra_item_hard_fails():
    """Hard-fail: buying anything other than monitor+keyboard zeroes."""
    s = make_task("hard/multi_item_constraint", 0)
    initial = copy.deepcopy(s)
    state_mod.add_to_cart(s, "p_mon_24", 1)
    state_mod.add_to_cart(s, "p_kb_wireless", 1)
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)         # EXTRA item
    _checkout_and_place(s, "addr_work", "pay_visa")
    result = verify("hard/multi_item_constraint", initial, s, steps=[])
    assert result["score"] == 0.0
    assert result["hard_fail_triggered"] is True


def test_hard_multi_wrong_address_partial_credit():
    s = make_task("hard/multi_item_constraint", 0)
    initial = copy.deepcopy(s)
    state_mod.add_to_cart(s, "p_mon_24", 1)
    state_mod.add_to_cart(s, "p_kb_wireless", 1)
    _checkout_and_place(s, "addr_home", "pay_visa")         # WRONG address
    result = verify("hard/multi_item_constraint", initial, s, steps=[])
    assert not result["success"]
    assert result["error_category"] == "wrong_address"
    # All other assertions pass: 0.15+0.15+0.20+0.15+0.20 = 0.85
    assert 0.8 < result["score"] < 0.9


# --------------------------------------------------------------------------- #
# Sub-score visibility
# --------------------------------------------------------------------------- #

def test_sub_scores_are_populated():
    """Trajectory file readers / dashboards rely on sub_scores being a
    flat dict keyed by 'state.X' / 'trajectory.X' / 'programmable.X'."""
    s = make_task("medium/coupon_audio", 0)
    initial = copy.deepcopy(s)
    SOLVERS["medium/coupon_audio"](s)
    result = verify("medium/coupon_audio", initial, s, steps=[])

    sub = result["sub_scores"]
    assert any(k.startswith("state.") for k in sub)
    assert any(k.startswith("programmable.") for k in sub)
