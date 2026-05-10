"""FastAPI app — the gym's serving layer.

Endpoints
---------
    GET  /                             serves the single-page UI
    POST /api/reset                    reset state for (task_id, seed)
    GET  /api/state                    current state snapshot (verbose, for UI)
    GET  /api/initial                  the initial-state snapshot
    GET  /api/dom_summary              compact agent-friendly view
    GET  /api/tasks                    list registered task ids
    POST /api/apply                    apply one mutation
    POST /api/verify                   run the verifier suite, return result

Two observation paths are kept separate on purpose:
- ``/api/state`` is verbose JSON tailored for UI re-render
- ``/api/dom_summary`` is compact and emphasizes ``data-test-id`` targets
  agents can refer to without parsing HTML

The agent-facing endpoint also accepts an optional ``trajectory_steps``
in the verify body so multi-level verifiers can run trajectory checks
without persisting steps server-side. This matches how production gyms
keep the server stateless w.r.t. trajectories — agents own their own
trace; the server owns world state.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server import state as state_mod
from server.state import GymState
from server.tasks import TASKS, make_task
from server.verifiers import verify


# --------------------------------------------------------------------------- #
# In-memory single-tenant session
# --------------------------------------------------------------------------- #

class Session:
    """Holds the current world plus a snapshot of its initial state so the
    verifier can compare. Reset between episodes."""
    initial: GymState | None = None
    current: GymState | None = None


SESSION = Session()


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #

class ResetRequest(BaseModel):
    task_id: str
    seed: int = 0


class ApplyRequest(BaseModel):
    """One UI-level action. The ``kind`` field dispatches to the right
    state-mutator. Each kind has its own typed args, validated below."""
    kind: Literal[
        "search", "apply_filter", "view_product", "view_cart",
        "add_to_cart", "update_cart_qty", "remove_from_cart",
        "start_checkout", "select_address", "select_payment",
        "apply_coupon", "remove_coupon", "place_order", "finish",
    ]
    args: dict[str, Any] = Field(default_factory=dict)


class VerifyRequest(BaseModel):
    """Optionally accepts the agent's trajectory so trajectory-level
    verifier assertions can run. If empty, only state + programmable
    assertions evaluate."""
    trajectory_steps: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_DIR = REPO_ROOT / "ui"

app = FastAPI(
    title="ShopGym — e-commerce UI RL gym",
    version="0.1.0",
    description=(
        "A UI-based RL gym for e-commerce user journeys: find a product, "
        "add to cart, apply coupon, checkout, place order. Multi-level "
        "verifiers (state + trajectory + programmable) grade each "
        "episode."
    ),
)
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")


def _require_session() -> GymState:
    if SESSION.current is None:
        raise HTTPException(
            status_code=409,
            detail="No active episode. POST /api/reset first.",
        )
    return SESSION.current


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

@app.get("/")
def index() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


# --------------------------------------------------------------------------- #
# Episode lifecycle
# --------------------------------------------------------------------------- #

@app.get("/api/tasks")
def list_tasks() -> dict[str, Any]:
    return {"tasks": list(TASKS.keys())}


@app.post("/api/reset")
def reset(req: ResetRequest) -> dict[str, Any]:
    if req.task_id not in TASKS:
        raise HTTPException(404, f"unknown task '{req.task_id}'")
    fresh = make_task(req.task_id, req.seed)
    SESSION.initial = copy.deepcopy(fresh)
    SESSION.current = fresh
    return {
        "ok": True, "task_id": req.task_id, "seed": req.seed,
        "state": fresh.to_json(),
    }


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return _require_session().to_json()


@app.get("/api/initial")
def get_initial() -> dict[str, Any]:
    if SESSION.initial is None:
        raise HTTPException(409, "no episode")
    return SESSION.initial.to_json()


# --------------------------------------------------------------------------- #
# Mutations — the only legal way to change state
# --------------------------------------------------------------------------- #

def _coerce_int(v: Any, name: str) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be an integer (got {v!r})")


def _coerce_float(v: Any, name: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be a number (got {v!r})")


@app.post("/api/apply")
def apply(req: ApplyRequest) -> dict[str, Any]:
    s = _require_session()
    if s.finished:
        raise HTTPException(409, "episode already finished")

    args = req.args
    s.step += 1                # one event = one logical step

    if req.kind == "search":
        result = state_mod.search(s, query=str(args.get("query", "")))
    elif req.kind == "apply_filter":
        result = state_mod.apply_filter(
            s,
            category=args.get("category"),
            max_price=(_coerce_float(args["max_price"], "max_price")
                       if "max_price" in args and args["max_price"] is not None
                       else None),
            min_rating=(_coerce_float(args["min_rating"], "min_rating")
                        if "min_rating" in args and args["min_rating"] is not None
                        else None),
            in_stock_only=(bool(args["in_stock_only"])
                           if "in_stock_only" in args
                           and args["in_stock_only"] is not None else None),
        )
    elif req.kind == "view_product":
        result = state_mod.view_product(s, product_id=str(args.get("product_id", "")))
    elif req.kind == "view_cart":
        result = state_mod.view_cart(s)
    elif req.kind == "add_to_cart":
        result = state_mod.add_to_cart(
            s, product_id=str(args.get("product_id", "")),
            quantity=_coerce_int(args.get("quantity", 1), "quantity"),
        )
    elif req.kind == "update_cart_qty":
        result = state_mod.update_cart_qty(
            s, product_id=str(args.get("product_id", "")),
            quantity=_coerce_int(args.get("quantity", 1), "quantity"),
        )
    elif req.kind == "remove_from_cart":
        result = state_mod.remove_from_cart(
            s, product_id=str(args.get("product_id", "")),
        )
    elif req.kind == "start_checkout":
        result = state_mod.start_checkout(s)
    elif req.kind == "select_address":
        result = state_mod.select_address(
            s, address_id=str(args.get("address_id", "")),
        )
    elif req.kind == "select_payment":
        result = state_mod.select_payment(
            s, payment_id=str(args.get("payment_id", "")),
        )
    elif req.kind == "apply_coupon":
        result = state_mod.apply_coupon(s, code=str(args.get("code", "")))
    elif req.kind == "remove_coupon":
        result = state_mod.remove_coupon(s)
    elif req.kind == "place_order":
        result = state_mod.place_order(s)
    elif req.kind == "finish":
        result = state_mod.finish(s)
    else:
        raise HTTPException(400, f"unknown action kind {req.kind}")

    return {
        "ok": result.get("ok", True),
        "result": result,
        "state": s.to_json(),
    }


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #

@app.post("/api/verify")
def run_verifier(req: VerifyRequest | None = None) -> dict[str, Any]:
    if SESSION.initial is None or SESSION.current is None:
        raise HTTPException(409, "no episode")
    steps = (req.trajectory_steps if req is not None else []) or []
    result = verify(
        SESSION.current.task_id,
        SESSION.initial, SESSION.current, steps,
    )
    return {"verifier": result, "task_id": SESSION.current.task_id}


# --------------------------------------------------------------------------- #
# Agent-friendly compact view
# --------------------------------------------------------------------------- #

@app.get("/api/dom_summary")
def dom_summary() -> dict[str, Any]:
    """Compact, structured snapshot the agent can consume directly. Each
    interactable element is listed with its data-test-id and current
    value so the agent can reason about what to do without parsing HTML."""
    s = _require_session()
    elements: list[dict[str, Any]] = []

    # Task banner.
    elements.append({
        "id": "task-banner", "kind": "label",
        "text": f"[{s.task_difficulty.upper()}] {s.task_id}",
        "brief": s.task_brief, "step": s.step, "finished": s.finished,
    })

    # Current view name (where the UI is right now).
    elements.append({
        "id": "current-view", "kind": "label",
        "view": s.current_view, "checkout_step": s.checkout_step,
    })

    # Most recent error message — the agent should react to these.
    if s.error_messages:
        recent = s.error_messages[-3:]                    # last 3
        elements.append({
            "id": "errors", "kind": "errors",
            "messages": [
                {"step": e.step, "kind": e.kind, "body": e.body}
                for e in recent
            ],
        })

    # Catalog (always visible to agent — search/filter happens in the
    # client view-building, but the agent can reason globally).
    for p in sorted(s.products.values(), key=lambda p: p.id):
        elements.append({
            "id": f"card-product-{p.id}", "kind": "product_card",
            "product_id": p.id, "name": p.name, "category": p.category,
            "price": p.price, "rating": p.rating, "stock": p.stock,
            "image_emoji": p.image_emoji, "brand": p.brand,
            "actions": [
                {"id": f"btn-add-to-cart-{p.id}",
                 "kind": "button", "label": "Add to cart",
                 "enabled": p.stock > 0},
            ],
        })

    # Cart.
    cart_total = sum(
        s.products[i.product_id].price * i.quantity
        for i in s.cart if i.product_id in s.products
    )
    cart_count = sum(i.quantity for i in s.cart)
    elements.append({
        "id": "cart-summary", "kind": "cart_summary",
        "item_count": cart_count, "subtotal": round(cart_total, 2),
    })
    for item in s.cart:
        p = s.products.get(item.product_id)
        if p is None:
            continue
        elements.append({
            "id": f"cart-row-{item.product_id}", "kind": "cart_row",
            "product_id": item.product_id, "name": p.name,
            "quantity": item.quantity, "price": p.price,
            "actions": [
                {"id": f"btn-cart-qty-up-{item.product_id}",
                 "kind": "button", "label": "+", "enabled": True},
                {"id": f"btn-cart-qty-down-{item.product_id}",
                 "kind": "button", "label": "-", "enabled": True},
                {"id": f"btn-cart-remove-{item.product_id}",
                 "kind": "button", "label": "Remove", "enabled": True},
            ],
        })

    # Addresses (saved).
    for addr in sorted(s.addresses.values(), key=lambda a: a.id):
        elements.append({
            "id": f"addr-row-{addr.id}", "kind": "address_row",
            "address_id": addr.id, "label": addr.label,
            "line1": addr.line1, "city": addr.city,
            "state": addr.state, "zip": addr.zip,
            "selected": addr.id == s.selected_address_id,
            "actions": [
                {"id": f"btn-select-address-{addr.id}",
                 "kind": "button", "label": "Use this address",
                 "enabled": True},
            ],
        })

    # Payment methods (saved).
    for pay in sorted(s.payment_methods.values(), key=lambda p: p.id):
        elements.append({
            "id": f"payment-row-{pay.id}", "kind": "payment_row",
            "payment_id": pay.id, "label": pay.label, "kind_": pay.kind,
            "selected": pay.id == s.selected_payment_id,
            "actions": [
                {"id": f"btn-select-payment-{pay.id}",
                 "kind": "button", "label": "Use this payment",
                 "enabled": True},
            ],
        })

    # Coupons (visible only on review/checkout; we expose them always so
    # the agent knows what's available).
    for code, c in sorted(s.coupons.items()):
        elements.append({
            "id": f"coupon-row-{code}", "kind": "coupon_row",
            "code": code, "discount_pct": c.discount_pct,
            "applies_to_category": c.applies_to_category,
            "min_purchase": c.min_purchase, "expired": c.expired,
            "applied": s.applied_coupon == code,
        })

    # Recent orders (for confirmation view).
    for order in s.orders:
        elements.append({
            "id": f"order-{order.id}", "kind": "order",
            "order_id": order.id,
            "items": [{"product_id": i.product_id,
                       "quantity": i.quantity} for i in order.items],
            "subtotal": order.subtotal, "discount": order.discount,
            "tax": order.tax, "shipping": order.shipping,
            "total": order.total,
            "address_id": order.address_id,
            "payment_id": order.payment_id,
            "coupon_code": order.coupon_code,
        })

    # Submit button is always present.
    elements.append({
        "id": "btn-submit-task", "kind": "button", "label": "Submit task",
        "enabled": not s.finished,
    })

    return {
        "task_id": s.task_id, "step": s.step, "finished": s.finished,
        "task_brief": s.task_brief, "task_difficulty": s.task_difficulty,
        "current_view": s.current_view, "checkout_step": s.checkout_step,
        "elements": elements,
    }
