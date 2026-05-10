"""State invariants and mutation correctness.

These tests guarantee the state model is well-behaved BEFORE the agent
or verifier ever touches it. Any production gym needs this layer —
it's the foundation everything else builds on.
"""

from __future__ import annotations

import pytest

from server import state as state_mod


# --------------------------------------------------------------------------- #
# Cart math invariants
# --------------------------------------------------------------------------- #

def test_add_to_cart_increments_quantity(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    r1 = state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    assert r1["ok"]
    assert len(s.cart) == 1 and s.cart[0].quantity == 1
    r2 = state_mod.add_to_cart(s, "p_mouse_wireless", 2)
    assert r2["ok"]
    assert len(s.cart) == 1 and s.cart[0].quantity == 3


def test_add_to_cart_blocks_out_of_stock(fresh_state):
    s = fresh_state("easy/find_in_category")
    # p_book_oos has stock=0
    r = state_mod.add_to_cart(s, "p_book_oos", 1)
    assert not r["ok"]
    assert "stock" in r["error"].lower()
    assert any(e.kind == "out_of_stock" for e in s.error_messages)


def test_add_to_cart_blocks_qty_over_stock(fresh_state):
    s = fresh_state("medium/find_under_budget")
    # workstation has stock=3
    r = state_mod.add_to_cart(s, "p_laptop_workstation", 99)
    assert not r["ok"]
    assert any(e.kind == "insufficient_stock" for e in s.error_messages)


def test_remove_from_cart(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    state_mod.add_to_cart(s, "p_mouse_wireless", 2)
    state_mod.remove_from_cart(s, "p_mouse_wireless")
    assert s.cart == []


# --------------------------------------------------------------------------- #
# Coupon validation
# --------------------------------------------------------------------------- #

def test_apply_coupon_invalid_code(fresh_state):
    s = fresh_state("medium/coupon_audio")
    r = state_mod.apply_coupon(s, "DOESNOTEXIST")
    assert not r["ok"]
    assert any(e.kind == "invalid_coupon" for e in s.error_messages)


def test_apply_coupon_expired(fresh_state):
    s = fresh_state("medium/coupon_audio")
    state_mod.add_to_cart(s, "p_hp_premium", 1)
    r = state_mod.apply_coupon(s, "EXPIRED15")
    assert not r["ok"]
    assert any(e.kind == "expired_coupon" for e in s.error_messages)


def test_apply_coupon_wrong_category(fresh_state):
    s = fresh_state("medium/coupon_audio")
    state_mod.add_to_cart(s, "p_hp_premium", 1)
    # SAVE10 only applies to clothing — won't match audio
    r = state_mod.apply_coupon(s, "SAVE10")
    assert not r["ok"]
    assert any(e.kind == "category_mismatch" for e in s.error_messages)


def test_apply_coupon_valid(fresh_state):
    s = fresh_state("medium/coupon_audio")
    state_mod.add_to_cart(s, "p_hp_premium", 1)
    r = state_mod.apply_coupon(s, "AUDIO20")
    assert r["ok"]
    assert s.applied_coupon == "AUDIO20"


# --------------------------------------------------------------------------- #
# Order placement
# --------------------------------------------------------------------------- #

def _go_through_checkout(s, addr_id="addr_home", pay_id="pay_visa"):
    state_mod.start_checkout(s)
    state_mod.select_address(s, addr_id)
    state_mod.select_payment(s, pay_id)


def test_place_order_blocked_without_address(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    state_mod.start_checkout(s)
    # Skip address: try to place
    state_mod.select_payment(s, "pay_visa")     # this jumps to review
    s.selected_address_id = None                # simulate skipping
    r = state_mod.place_order(s)
    assert not r["ok"]


def test_place_order_blocked_without_payment(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    state_mod.start_checkout(s)
    state_mod.select_address(s, "addr_home")
    s.selected_payment_id = None
    r = state_mod.place_order(s)
    assert not r["ok"]


def test_place_order_blocked_with_empty_cart(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    r = state_mod.start_checkout(s)
    assert not r["ok"]


def test_place_order_computes_totals_correctly(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    # Add 2× $29.99 = $59.98 subtotal.
    state_mod.add_to_cart(s, "p_mouse_wireless", 2)
    _go_through_checkout(s)
    r = state_mod.place_order(s)
    assert r["ok"]
    order = s.orders[-1]
    assert abs(order.subtotal - 59.98) < 0.01
    assert order.discount == 0.0
    expected_tax = round(order.subtotal * state_mod.TAX_RATE, 2)
    assert abs(order.tax - expected_tax) < 0.01
    assert order.shipping == state_mod.SHIPPING_FLAT
    expected_total = round(
        order.subtotal - order.discount + order.tax + order.shipping, 2,
    )
    assert abs(order.total - expected_total) < 0.01


def test_place_order_with_coupon_applies_discount(fresh_state):
    s = fresh_state("medium/coupon_audio")
    state_mod.add_to_cart(s, "p_hp_premium", 1)        # $249.99
    _go_through_checkout(s)
    state_mod.apply_coupon(s, "AUDIO20")
    r = state_mod.place_order(s)
    assert r["ok"]
    order = s.orders[-1]
    expected_discount = round(order.subtotal * 0.20, 2)
    assert abs(order.discount - expected_discount) < 0.01


def test_place_order_decrements_inventory(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    initial_stock = s.products["p_mouse_wireless"].stock
    state_mod.add_to_cart(s, "p_mouse_wireless", 3)
    _go_through_checkout(s)
    state_mod.place_order(s)
    assert s.products["p_mouse_wireless"].stock == initial_stock - 3


def test_place_order_clears_cart(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    _go_through_checkout(s)
    state_mod.place_order(s)
    assert s.cart == []


def test_place_order_switches_to_confirmation(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    _go_through_checkout(s)
    state_mod.place_order(s)
    assert s.current_view == "confirmation"


# --------------------------------------------------------------------------- #
# Audit log invariants
# --------------------------------------------------------------------------- #

def test_audit_log_records_every_action(fresh_state):
    s = fresh_state("easy/buy_specific_product")
    state_mod.search(s, "mouse")
    state_mod.add_to_cart(s, "p_mouse_wireless", 1)
    state_mod.view_cart(s)
    actions = [e.action for e in s.audit_log]
    assert "search" in actions
    assert "add_to_cart" in actions
    assert "view_cart" in actions


def test_audit_log_marks_errors(fresh_state):
    s = fresh_state("easy/find_in_category")
    state_mod.add_to_cart(s, "p_book_oos", 1)        # OOS
    err_entries = [e for e in s.audit_log if e.error]
    assert len(err_entries) >= 1
