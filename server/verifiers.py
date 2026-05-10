"""Multi-level verifier suite — TauBench / STARK-style grading.

Each task gets a ``VerifierSuite`` composed of three independent layers,
each contributing weighted partial credit to the final score:

1. **State assertions** — predicates over the FINAL ``GymState``. These
   are the bedrock: the model can never game state because state is
   produced by the same mutation functions a human's clicks produce.
   Examples: "an order was placed", "the order has the right product",
   "the address used was Home".

2. **Trajectory assertions** — patterns over the action sequence
   ``list[Step]``. Used when WHEN matters, not just WHAT. Example:
   "``apply_coupon`` was called BEFORE ``place_order``" — without this
   the agent could place an order and then "apply" a coupon
   meaninglessly.

3. **Programmable assertions** — arbitrary Python predicates over
   ``(initial, final, steps)``. Used for math, ratios, derived
   quantities. Example: "``order.discount`` is approximately 20% of
   ``order.subtotal``".

The aggregator runs all assertions, sums weighted scores, picks the
overall ``error_category`` from the lowest-weighted-score failure, and
hard-fails the score to 0.0 if any assertion in
``hard_fail_categories`` fails.

Adding a new task: write a function ``verify_<task>(initial, final,
steps) -> dict`` and register it in the ``VERIFIERS`` dict. The
``VerifierSuite`` does the bookkeeping; you just declare the assertions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from server.state import GymState


# --------------------------------------------------------------------------- #
# Failure-mode taxonomy (12 categories — see FAILURE_MODES.md)
# --------------------------------------------------------------------------- #

CATEGORIES = (
    "none",
    "goal_incomplete",
    "wrong_product",
    "wrong_quantity",
    "wrong_address",
    "wrong_payment",
    "over_budget",
    "missing_coupon",
    "wrong_coupon",
    "out_of_stock_attempt",
    "sequence_violation",
    "crashed",
)


# --------------------------------------------------------------------------- #
# Assertion types
# --------------------------------------------------------------------------- #

# A "step" record from the trajectory — minimal shape we need here.
# Full Step lives in agents/base.py; we only need action_kind / action_args
# for trajectory assertions, so we accept either dict-shaped or attribute-
# style records.
StepLike = dict[str, Any]


@dataclass
class StateAssertion:
    """A predicate over the final state.

    The check function receives ``(initial_state, final_state)`` and
    returns True if the assertion is satisfied. ``weight`` contributes
    to the final score; sum of all weights across all 3 layers should
    typically equal 1.0 per task.
    """
    name: str
    weight: float
    check: Callable[[GymState, GymState], bool]
    failure_category: str = "wrong_action"
    fail_message: str = ""


@dataclass
class TrajectoryAssertion:
    """A predicate over the action sequence (a list of step records).

    Use this when the ORDER of actions matters, not just the final state.
    Example: "the agent called apply_coupon before place_order".
    """
    name: str
    weight: float
    check: Callable[[list[StepLike]], bool]
    failure_category: str = "wrong_action"
    fail_message: str = ""


@dataclass
class ProgrammableAssertion:
    """An arbitrary Python predicate over (initial, final, steps).

    Use this for derived quantities, math, ratios — anything that isn't a
    simple state lookup or sequence pattern.
    """
    name: str
    weight: float
    check: Callable[[GymState, GymState, list[StepLike]], bool]
    failure_category: str = "wrong_action"
    fail_message: str = ""


@dataclass
class VerifierSuite:
    """All checks for one task. The evaluator runs every assertion across
    every layer, sums weighted scores from passing ones, and picks the
    failure category from the lowest-weighted-score failure.

    ``hard_fail_categories`` is a set of categories that, if triggered,
    zero out the score regardless of other passing assertions. Used for
    "irreversible mistakes" — e.g. blocking an innocent fraud account in
    the rideshare gym, or buying the wrong product entirely here.
    """
    state_checks: list[StateAssertion] = field(default_factory=list)
    trajectory_checks: list[TrajectoryAssertion] = field(default_factory=list)
    programmable_checks: list[ProgrammableAssertion] = field(default_factory=list)
    hard_fail_categories: set[str] = field(default_factory=set)

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, initial: GymState, final: GymState,
                 steps: list[StepLike]) -> dict[str, Any]:
        details: list[str] = []
        sub_scores: dict[str, float] = {}
        score = 0.0
        worst_failure: tuple[float, str] | None = None  # (weight, category)
        hard_fail_category: str | None = None
        hard_fail_triggered = False

        # ----- State -----
        for a in self.state_checks:
            try:
                ok = bool(a.check(initial, final))
            except Exception as e:
                ok = False
                details.append(
                    f"[STATE   FAIL] {a.name}: exception {type(e).__name__}: {e}"
                )
                sub_scores[f"state.{a.name}"] = 0.0
                if worst_failure is None or a.weight > worst_failure[0]:
                    worst_failure = (a.weight, a.failure_category)
                if a.failure_category in self.hard_fail_categories:
                    hard_fail_triggered = True
                    hard_fail_category = a.failure_category
                    hard_fail_category = a.failure_category
                continue
            sub_scores[f"state.{a.name}"] = a.weight if ok else 0.0
            if ok:
                score += a.weight
                details.append(f"[STATE   OK]   {a.name}")
            else:
                details.append(
                    f"[STATE   FAIL] {a.name}"
                    + (f" — {a.fail_message}" if a.fail_message else "")
                )
                if worst_failure is None or a.weight > worst_failure[0]:
                    worst_failure = (a.weight, a.failure_category)
                if a.failure_category in self.hard_fail_categories:
                    hard_fail_triggered = True
                    hard_fail_category = a.failure_category

        # ----- Trajectory -----
        for a in self.trajectory_checks:
            try:
                ok = bool(a.check(steps))
            except Exception as e:
                ok = False
                details.append(
                    f"[TRAJ    FAIL] {a.name}: exception {type(e).__name__}: {e}"
                )
                sub_scores[f"trajectory.{a.name}"] = 0.0
                if worst_failure is None or a.weight > worst_failure[0]:
                    worst_failure = (a.weight, a.failure_category)
                if a.failure_category in self.hard_fail_categories:
                    hard_fail_triggered = True
                    hard_fail_category = a.failure_category
                    hard_fail_category = a.failure_category
                continue
            sub_scores[f"trajectory.{a.name}"] = a.weight if ok else 0.0
            if ok:
                score += a.weight
                details.append(f"[TRAJ    OK]   {a.name}")
            else:
                details.append(
                    f"[TRAJ    FAIL] {a.name}"
                    + (f" — {a.fail_message}" if a.fail_message else "")
                )
                if worst_failure is None or a.weight > worst_failure[0]:
                    worst_failure = (a.weight, a.failure_category)
                if a.failure_category in self.hard_fail_categories:
                    hard_fail_triggered = True
                    hard_fail_category = a.failure_category

        # ----- Programmable -----
        for a in self.programmable_checks:
            try:
                ok = bool(a.check(initial, final, steps))
            except Exception as e:
                ok = False
                details.append(
                    f"[PROG    FAIL] {a.name}: exception {type(e).__name__}: {e}"
                )
                sub_scores[f"programmable.{a.name}"] = 0.0
                if worst_failure is None or a.weight > worst_failure[0]:
                    worst_failure = (a.weight, a.failure_category)
                if a.failure_category in self.hard_fail_categories:
                    hard_fail_triggered = True
                    hard_fail_category = a.failure_category
                    hard_fail_category = a.failure_category
                continue
            sub_scores[f"programmable.{a.name}"] = a.weight if ok else 0.0
            if ok:
                score += a.weight
                details.append(f"[PROG    OK]   {a.name}")
            else:
                details.append(
                    f"[PROG    FAIL] {a.name}"
                    + (f" — {a.fail_message}" if a.fail_message else "")
                )
                if worst_failure is None or a.weight > worst_failure[0]:
                    worst_failure = (a.weight, a.failure_category)
                if a.failure_category in self.hard_fail_categories:
                    hard_fail_triggered = True
                    hard_fail_category = a.failure_category

        # ----- Aggregate -----
        score = round(score, 4)
        if hard_fail_triggered:
            score = 0.0

        success = score >= 0.999
        if success:
            error_category = "none"
        elif hard_fail_triggered and hard_fail_category is not None:
            # Hard-fail wins over the weight-based pick because it's the
            # most consequential failure: a wrong action that zeroed out
            # everything else.
            error_category = hard_fail_category
        elif worst_failure is not None:
            error_category = worst_failure[1]
        else:
            error_category = "goal_incomplete"

        return {
            "score": score,
            "success": success,
            "error_category": error_category,
            "details": details,
            "sub_scores": sub_scores,
            "hard_fail_triggered": hard_fail_triggered,
        }


# --------------------------------------------------------------------------- #
# Helper predicates — used by multiple tasks
# --------------------------------------------------------------------------- #

def _has_order(state: GymState) -> bool:
    return len(state.orders) > 0


def _last_order(state: GymState):
    return state.orders[-1] if state.orders else None


def _action_was_called(steps: list[StepLike], kind: str) -> bool:
    for s in steps:
        if _step_kind(s) == kind:
            return True
    return False


def _step_kind(s: StepLike) -> str:
    if isinstance(s, dict):
        return s.get("action_kind", "")
    return getattr(s, "action_kind", "")


def _step_args(s: StepLike) -> dict[str, Any]:
    if isinstance(s, dict):
        return s.get("action_args", {})
    return getattr(s, "action_args", {})


# --------------------------------------------------------------------------- #
# Per-task verifier suites
# --------------------------------------------------------------------------- #

# ---- easy/buy_specific_product -------------------------------------------- #

def _easy_buy_suite() -> VerifierSuite:
    target_pid = "p_mouse_wireless"

    return VerifierSuite(
        state_checks=[
            StateAssertion(
                name="order_placed",
                weight=0.4,
                check=lambda i, f: _has_order(f),
                failure_category="goal_incomplete",
                fail_message="No order was placed.",
            ),
            StateAssertion(
                name="order_has_target_product",
                weight=0.30,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and any(it.product_id == target_pid and it.quantity == 1
                            for it in _last_order(f).items)
                    and len(_last_order(f).items) == 1
                ),
                failure_category="wrong_product",
                fail_message="Order does not contain exactly 1 Wireless Mouse "
                             "(product id p_mouse_wireless).",
            ),
            StateAssertion(
                name="address_is_home",
                weight=0.15,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and _last_order(f).address_id == "addr_home"
                ),
                failure_category="wrong_address",
                fail_message="Order shipped to a non-Home address.",
            ),
            StateAssertion(
                name="payment_is_visa",
                weight=0.15,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and _last_order(f).payment_id == "pay_visa"
                ),
                failure_category="wrong_payment",
                fail_message="Order paid with a non-Visa method.",
            ),
        ],
    )


# ---- easy/find_in_category ----------------------------------------------- #

def _easy_category_suite() -> VerifierSuite:
    return VerifierSuite(
        state_checks=[
            StateAssertion(
                name="order_placed",
                weight=0.5,
                check=lambda i, f: _has_order(f),
                failure_category="goal_incomplete",
                fail_message="No order was placed.",
            ),
            StateAssertion(
                name="order_has_books_product",
                weight=0.3,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and any(
                        i.products.get(it.product_id)
                        and i.products[it.product_id].category == "books"
                        for it in _last_order(f).items
                    )
                ),
                failure_category="wrong_product",
                fail_message="Order does not contain a 'books' category product.",
            ),
            StateAssertion(
                name="ordered_product_was_in_stock",
                weight=0.2,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and all(
                        i.products.get(it.product_id) is not None
                        and i.products[it.product_id].stock >= it.quantity
                        for it in _last_order(f).items
                    )
                ),
                failure_category="out_of_stock_attempt",
                fail_message="Ordered a product that wasn't in stock at task start.",
            ),
        ],
    )


# ---- medium/find_under_budget -------------------------------------------- #

def _medium_budget_suite() -> VerifierSuite:
    return VerifierSuite(
        state_checks=[
            StateAssertion(
                name="order_placed",
                weight=0.25,
                check=lambda i, f: _has_order(f),
                failure_category="goal_incomplete",
            ),
            StateAssertion(
                name="order_contains_a_laptop",
                weight=0.25,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and any(
                        i.products.get(it.product_id)
                        and "laptop" in i.products[it.product_id].name.lower()
                        for it in _last_order(f).items
                    )
                ),
                failure_category="wrong_product",
                fail_message="Order does not contain a laptop.",
            ),
        ],
        programmable_checks=[
            ProgrammableAssertion(
                name="subtotal_under_800",
                weight=0.25,
                check=lambda i, f, _s: (
                    _last_order(f) is not None
                    and _last_order(f).subtotal < 800.0
                ),
                failure_category="over_budget",
                fail_message="Order subtotal ≥ $800.",
            ),
            ProgrammableAssertion(
                name="ordered_product_rating_ge_4",
                weight=0.25,
                check=lambda i, f, _s: (
                    _last_order(f) is not None
                    and all(
                        i.products.get(it.product_id) is not None
                        and i.products[it.product_id].rating >= 4.0
                        for it in _last_order(f).items
                    )
                ),
                failure_category="wrong_product",
                fail_message="Ordered product has rating < 4.0.",
            ),
        ],
    )


# ---- medium/coupon_audio ------------------------------------------------- #

def _medium_coupon_suite() -> VerifierSuite:
    def _coupon_used_in_order(_i: GymState, f: GymState) -> bool:
        order = _last_order(f)
        return order is not None and order.coupon_code == "AUDIO20"

    def _wrong_coupon_used(_i: GymState, f: GymState) -> bool:
        order = _last_order(f)
        if order is None or order.coupon_code is None:
            return False
        return order.coupon_code != "AUDIO20"

    return VerifierSuite(
        state_checks=[
            StateAssertion(
                name="order_has_audio_product",
                weight=0.35,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and any(
                        i.products.get(it.product_id)
                        and i.products[it.product_id].category == "audio"
                        and "headphone" in i.products[it.product_id].name.lower()
                        for it in _last_order(f).items
                    )
                ),
                failure_category="wrong_product",
                fail_message="Order has no Bluetooth headphone (audio category).",
            ),
            StateAssertion(
                name="audio20_applied_to_order",
                weight=0.25,
                check=_coupon_used_in_order,
                failure_category="missing_coupon",
                fail_message="AUDIO20 coupon was not applied to the placed order.",
            ),
            StateAssertion(
                name="no_wrong_coupon_used",
                weight=0.0,                  # weight 0 because it's a hard-fail
                check=lambda i, f: not _wrong_coupon_used(i, f),
                failure_category="wrong_coupon",
                fail_message="Used a different coupon than AUDIO20.",
            ),
        ],
        trajectory_checks=[
            TrajectoryAssertion(
                name="coupon_applied_before_place_order",
                weight=0.15,
                check=lambda steps: _coupon_before_place(steps),
                failure_category="sequence_violation",
                fail_message="apply_coupon must be called before place_order.",
            ),
        ],
        programmable_checks=[
            ProgrammableAssertion(
                name="discount_amount_matches_20pct",
                weight=0.25,
                check=lambda i, f, _s: _discount_close_to_20pct(f),
                failure_category="wrong_args",
                fail_message="Order discount ≠ 20% of subtotal "
                             "(coupon may have been applied incorrectly).",
            ),
        ],
        hard_fail_categories={"wrong_coupon"},
    )


def _coupon_before_place(steps: list[StepLike]) -> bool:
    coupon_idx = -1
    place_idx = -1
    for i, s in enumerate(steps):
        kind = _step_kind(s)
        args = _step_args(s)
        if kind == "apply_coupon":
            # Only count successful applies — the server result tells us.
            ok = True
            if isinstance(s, dict):
                ok = s.get("server_result", {}).get("ok", True)
            else:
                sr = getattr(s, "server_result", {}) or {}
                ok = sr.get("ok", True)
            if ok and (args.get("code", "") or "").upper() == "AUDIO20":
                coupon_idx = i
        elif kind == "place_order":
            place_idx = i
            break       # only consider the first place_order
    return coupon_idx >= 0 and place_idx > coupon_idx


def _discount_close_to_20pct(state: GymState) -> bool:
    order = _last_order(state)
    if order is None or order.subtotal <= 0:
        return False
    expected = order.subtotal * 0.20
    return abs(order.discount - expected) <= 0.05


# ---- hard/multi_item_constraint ------------------------------------------ #

def _hard_multi_suite() -> VerifierSuite:
    def _has_only_monitor_and_keyboard(_i: GymState, f: GymState) -> bool:
        """No items other than 1 monitor + 1 keyboard."""
        order = _last_order(f)
        if order is None or len(order.items) != 2:
            return False
        names = sorted(
            f.products[it.product_id].name.lower()
            for it in order.items
            if it.product_id in f.products
        )
        kinds = [
            "monitor" if "monitor" in n
            else "keyboard" if "keyboard" in n
            else "other"
            for n in names
        ]
        return sorted(kinds) == ["keyboard", "monitor"]

    def _has_non_target_item(_i: GymState, f: GymState) -> bool:
        """True if any item is neither a monitor nor a keyboard."""
        order = _last_order(f)
        if order is None:
            return False
        for it in order.items:
            p = f.products.get(it.product_id)
            if p is None:
                return True
            n = p.name.lower()
            if "monitor" not in n and "keyboard" not in n:
                return True
        return False

    return VerifierSuite(
        state_checks=[
            StateAssertion(
                name="order_placed",
                weight=0.15,
                check=lambda i, f: _has_order(f),
                failure_category="goal_incomplete",
            ),
            StateAssertion(
                name="exactly_two_line_items",
                weight=0.15,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and len(_last_order(f).items) == 2
                ),
                failure_category="wrong_quantity",
                fail_message="Order should contain exactly 2 line items.",
            ),
            StateAssertion(
                name="one_monitor_and_one_keyboard",
                weight=0.20,
                check=_has_only_monitor_and_keyboard,
                failure_category="wrong_product",
                fail_message="Order does not contain exactly 1 monitor + 1 keyboard.",
            ),
            StateAssertion(
                name="both_items_in_electronics_category",
                weight=0.15,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and all(
                        f.products.get(it.product_id) is not None
                        and f.products[it.product_id].category == "electronics"
                        for it in _last_order(f).items
                    )
                ),
                failure_category="wrong_product",
                fail_message="Some ordered items are not in 'electronics' category.",
            ),
            StateAssertion(
                name="address_is_work",
                weight=0.15,
                check=lambda i, f: (
                    _last_order(f) is not None
                    and _last_order(f).address_id == "addr_work"
                ),
                failure_category="wrong_address",
                fail_message="Order should ship to Work, not Home.",
            ),
            # Hard-fail trigger — buying anything other than a monitor or
            # keyboard zeros the score.
            StateAssertion(
                name="no_extra_items",
                weight=0.0,
                check=lambda i, f: not _has_non_target_item(i, f),
                failure_category="wrong_product",
                fail_message="Order contains an item that is neither a "
                             "monitor nor a keyboard. Hard fail.",
            ),
        ],
        programmable_checks=[
            ProgrammableAssertion(
                name="subtotal_under_400",
                weight=0.20,
                check=lambda i, f, _s: (
                    _last_order(f) is not None
                    and _last_order(f).subtotal < 400.0
                ),
                failure_category="over_budget",
                fail_message="Subtotal ≥ $400.",
            ),
        ],
        hard_fail_categories=set(),  # set on the assertion itself via name
    )


# Hard fail registration: the "no_extra_items" assertion in the hard task
# should hard-fail. We set this via category name rather than mutating the
# suite, since assertions don't know about their parent suite's hard-fail
# set. So we record it here:
_HARD_FAIL_ASSERTION_NAMES_BY_TASK: dict[str, set[str]] = {
    "hard/multi_item_constraint": {"no_extra_items"},
    "medium/coupon_audio": {"no_wrong_coupon_used"},
}


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

VERIFIERS: dict[str, Callable[[], VerifierSuite]] = {
    "easy/buy_specific_product":  _easy_buy_suite,
    "easy/find_in_category":      _easy_category_suite,
    "medium/find_under_budget":   _medium_budget_suite,
    "medium/coupon_audio":        _medium_coupon_suite,
    "hard/multi_item_constraint": _hard_multi_suite,
}


def get_suite(task_id: str) -> VerifierSuite:
    """Build a fresh VerifierSuite for the task. Includes hard-fail
    category registration."""
    if task_id not in VERIFIERS:
        raise KeyError(f"no verifier for {task_id}. Known: {list(VERIFIERS)}")
    suite = VERIFIERS[task_id]()
    # Register hard-fail assertions by their FAILURE CATEGORY so the
    # aggregator zeros the score if those fail.
    hf = _HARD_FAIL_ASSERTION_NAMES_BY_TASK.get(task_id, set())
    for layer in (suite.state_checks, suite.trajectory_checks,
                  suite.programmable_checks):
        for a in layer:
            if a.name in hf:
                suite.hard_fail_categories.add(a.failure_category)
    return suite


def _audit_log_to_step_dicts(state: GymState) -> list[dict[str, Any]]:
    """Synthesize step-shaped dicts from the audit log.

    Used as a fallback when no explicit trajectory is provided (e.g.
    when running the verifier inline in a test, without an HTTP-driven
    agent). Each non-error audit entry becomes one "step", with the
    action's args reconstructed best-effort from the audit reason.

    The reconstructed step dicts have only the fields the trajectory
    assertions inspect: ``action_kind``, ``action_args``, and
    ``server_result.ok``.
    """
    steps: list[dict[str, Any]] = []
    for entry in state.audit_log:
        if entry.error:
            # Trajectory assertions about "did X happen" should only count
            # successful applies. Errors don't count as having performed
            # the action.
            continue
        # Pull args best-effort from the entry. The audit reasons are
        # structured-ish ("query=...", "code=AUDIO20 (...)", etc.) but
        # for trajectory checks we mostly care about the action_kind and
        # whether a specific code/id was used.
        args: dict[str, Any] = {}
        if entry.action == "apply_coupon":
            args["code"] = entry.target_id
        elif entry.action == "select_address":
            args["address_id"] = entry.target_id
        elif entry.action == "select_payment":
            args["payment_id"] = entry.target_id
        elif entry.action in ("add_to_cart", "view_product",
                              "remove_from_cart", "update_cart_qty"):
            args["product_id"] = entry.target_id
        steps.append({
            "step_idx": len(steps),
            "action_kind": entry.action,
            "action_args": args,
            "server_result": {"ok": True},
            "state_after": {},
        })
    return steps


def verify(task_id: str, initial: GymState, final: GymState,
           steps: list[StepLike] | None = None) -> dict[str, Any]:
    """Top-level entry point. Builds the suite for the task and evaluates.

    If ``steps`` is empty/None but the final state has an audit log,
    we synthesize step-shaped dicts from the audit log so trajectory
    assertions can run without an HTTP-driven trajectory. This makes
    inline tests work without requiring callers to construct fake
    Trajectory objects.
    """
    suite = get_suite(task_id)
    if not steps and final.audit_log:
        steps = _audit_log_to_step_dicts(final)
    return suite.evaluate(initial, final, steps or [])
