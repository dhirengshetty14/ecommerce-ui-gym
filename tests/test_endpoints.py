"""FastAPI endpoint contract tests using TestClient (no real network).

Hits the routes the agents and UI rely on; checks shapes, status codes,
and that mutations propagate state correctly.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from server.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_list_tasks(client):
    r = client.get("/api/tasks")
    assert r.status_code == 200
    body = r.json()
    assert "tasks" in body and isinstance(body["tasks"], list)
    assert len(body["tasks"]) >= 5


def test_apply_before_reset_409(client):
    # Reset state explicitly: the previous test may have created state.
    # Easiest: reset to an unknown task to provoke the no-session path.
    # Actually the session is module-global; we'll just test that
    # /api/state without reset returns 409.
    from server.main import SESSION
    SESSION.initial = None
    SESSION.current = None
    r = client.get("/api/state")
    assert r.status_code == 409


def test_reset_returns_initial_state(client):
    r = client.post("/api/reset",
                    json={"task_id": "easy/buy_specific_product", "seed": 0})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["task_id"] == "easy/buy_specific_product"
    assert "state" in body
    state = body["state"]
    assert "products" in state
    assert "addresses" in state
    assert "cart" in state and state["cart"] == []
    # Has the target product
    assert "p_mouse_wireless" in state["products"]


def test_reset_unknown_task_404(client):
    r = client.post("/api/reset",
                    json={"task_id": "nonexistent/foo", "seed": 0})
    assert r.status_code == 404


def test_apply_dispatches_to_mutations(client):
    client.post("/api/reset",
                json={"task_id": "easy/buy_specific_product", "seed": 0})
    r = client.post("/api/apply",
                    json={"kind": "add_to_cart",
                          "args": {"product_id": "p_mouse_wireless",
                                   "quantity": 1}})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    state = body["state"]
    assert len(state["cart"]) == 1
    assert state["cart"][0]["product_id"] == "p_mouse_wireless"


def test_apply_unknown_kind_400(client):
    client.post("/api/reset",
                json={"task_id": "easy/buy_specific_product", "seed": 0})
    r = client.post("/api/apply",
                    json={"kind": "totally_made_up_action",
                          "args": {}})
    # Pydantic validates the Literal — 422 is also acceptable.
    assert r.status_code in (400, 422)


def test_dom_summary_shape(client):
    client.post("/api/reset",
                json={"task_id": "easy/buy_specific_product", "seed": 0})
    r = client.get("/api/dom_summary")
    assert r.status_code == 200
    body = r.json()
    assert "elements" in body
    kinds = {e["kind"] for e in body["elements"]}
    # Should include product cards, cart summary, addresses, payments.
    assert "product_card" in kinds
    assert "cart_summary" in kinds
    assert "address_row" in kinds
    assert "payment_row" in kinds


def test_verify_returns_score_after_oracle_solve(client):
    client.post("/api/reset",
                json={"task_id": "easy/buy_specific_product", "seed": 0})
    # Inline mini-solve via /api/apply
    apply = lambda k, a={}: client.post(
        "/api/apply", json={"kind": k, "args": a},
    )
    apply("add_to_cart",
          {"product_id": "p_mouse_wireless", "quantity": 1})
    apply("start_checkout")
    apply("select_address", {"address_id": "addr_home"})
    apply("select_payment", {"payment_id": "pay_visa"})
    apply("place_order")
    apply("finish")

    r = client.post("/api/verify", json={"trajectory_steps": []})
    assert r.status_code == 200
    body = r.json()
    assert body["verifier"]["score"] == 1.0
    assert body["verifier"]["success"] is True


def test_verify_partial_credit_for_wrong_address(client):
    client.post("/api/reset",
                json={"task_id": "easy/buy_specific_product", "seed": 0})
    apply = lambda k, a={}: client.post(
        "/api/apply", json={"kind": k, "args": a},
    )
    apply("add_to_cart",
          {"product_id": "p_mouse_wireless", "quantity": 1})
    apply("start_checkout")
    apply("select_address", {"address_id": "addr_work"})    # WRONG
    apply("select_payment", {"payment_id": "pay_visa"})
    apply("place_order")
    apply("finish")

    r = client.post("/api/verify", json={"trajectory_steps": []})
    body = r.json()
    assert 0 < body["verifier"]["score"] < 1.0
    assert body["verifier"]["error_category"] == "wrong_address"
