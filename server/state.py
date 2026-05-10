"""In-memory state model for the e-commerce UI gym.

Design principles
-----------------
1. **Plain dataclasses, JSON-serializable.** No ORM, no database. The whole
   world lives inside a single ``GymState`` instance owned by the FastAPI
   server. Reset replaces it; mutations transform it.

2. **Mutations are the only legal way to change state.** Each mutation
   function (``dispatch``, ``add_to_cart``, ``apply_coupon``, ...) takes a
   ``GymState`` plus typed args and returns ``{"ok": bool, ...}``. They
   enforce business invariants (stock available, coupon valid for category,
   address exists) so the verifier never sees impossible state.

3. **Failures are first-class.** When a mutation can't proceed, it appends
   an ``ErrorMessage`` (visible in the UI as a red banner) AND an
   ``AuditLogEntry`` with the action + reason. Verifiers can score
   "tried-and-failed vs never-attempted" — partial credit for the right
   intent.

4. **Invariants are enforced by mutation functions and verified by tests.**
   Examples (see ``tests/test_state.py``):
   * cart items always reference real products
   * ``Order.subtotal == sum(item.qty * product.price for item in items)``
   * ``Order.total == subtotal - discount + tax + shipping``
   * ``place_order`` only succeeds when address+payment+cart all valid
   * inventory ``Product.stock`` decrements correctly on ``place_order``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


# --------------------------------------------------------------------------- #
# Type aliases
# --------------------------------------------------------------------------- #

PaymentKind = Literal["credit_card", "paypal", "apple_pay"]
View = Literal[
    "home", "search", "product", "cart",
    "checkout", "confirmation",
]
CheckoutStep = Literal["address", "payment", "review", "done"] | None


# --------------------------------------------------------------------------- #
# Atomic entities
# --------------------------------------------------------------------------- #

@dataclass
class Product:
    id: str
    name: str
    category: str                # e.g. "electronics", "books", "audio", "clothing"
    price: float                 # USD
    rating: float                # 0..5
    stock: int                   # 0 = out of stock
    description: str
    image_emoji: str             # for visual differentiation in the UI
    brand: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class CartItem:
    product_id: str
    quantity: int


@dataclass
class Address:
    id: str
    label: str                   # "Home", "Work", "Gift"
    line1: str
    city: str
    state: str
    zip: str


@dataclass
class PaymentMethod:
    id: str
    label: str                   # "Visa ****4242"
    kind: PaymentKind


@dataclass
class Coupon:
    code: str
    discount_pct: float                       # e.g. 0.20 for 20% off
    applies_to_category: str | None = None    # None = applies to all
    min_purchase: float = 0.0
    expired: bool = False


@dataclass
class Order:
    id: str
    items: list[CartItem]
    subtotal: float
    discount: float
    tax: float
    shipping: float
    total: float
    address_id: str
    payment_id: str
    coupon_code: str | None
    placed_at_step: int


@dataclass
class AuditLogEntry:
    step: int
    action: str                  # "search", "add_to_cart", "apply_coupon", ...
    target_id: str
    reason: str                  # human-readable description or error text
    error: bool = False          # True if the action was rejected


@dataclass
class ErrorMessage:
    step: int
    kind: str                    # category like "out_of_stock", "invalid_coupon"
    body: str                    # text shown in the red banner


# --------------------------------------------------------------------------- #
# Whole-world state
# --------------------------------------------------------------------------- #

@dataclass
class GymState:
    """The whole world the agent is operating in. Everything verifiers ever
    need to score an episode is contained here.

    Three logical sections:

    1. Catalog & user data — read-only "fixtures" set up by the task
       factory: ``products``, ``addresses``, ``payment_methods``,
       ``coupons``.
    2. Live state — changes during the episode: ``cart``, ``current_view``,
       ``checkout_step``, ``selected_address_id``, ``selected_payment_id``,
       ``applied_coupon``, ``orders``.
    3. Logs — append-only inspection data: ``audit_log``,
       ``error_messages``.
    """

    task_id: str = ""
    seed: int = 0
    step: int = 0                          # number of actions applied
    finished: bool = False                 # True after agent submits

    # The active task's brief, shown to the agent in the UI banner.
    task_brief: str = ""
    task_difficulty: Literal["easy", "medium", "hard"] = "easy"

    # Catalog & user data (set by task factory).
    products: dict[str, Product] = field(default_factory=dict)
    addresses: dict[str, Address] = field(default_factory=dict)
    payment_methods: dict[str, PaymentMethod] = field(default_factory=dict)
    coupons: dict[str, Coupon] = field(default_factory=dict)

    # Live state.
    cart: list[CartItem] = field(default_factory=list)
    current_view: View = "home"
    current_product_id: str | None = None
    search_query: str = ""
    search_filters: dict[str, Any] = field(default_factory=dict)
    checkout_step: CheckoutStep = None
    selected_address_id: str | None = None
    selected_payment_id: str | None = None
    applied_coupon: str | None = None

    # Outcomes.
    orders: list[Order] = field(default_factory=list)

    # Logs.
    audit_log: list[AuditLogEntry] = field(default_factory=list)
    error_messages: list[ErrorMessage] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "seed": self.seed,
            "step": self.step, "finished": self.finished,
            "task_brief": self.task_brief,
            "task_difficulty": self.task_difficulty,
            "products": {k: asdict(v) for k, v in self.products.items()},
            "addresses": {k: asdict(v) for k, v in self.addresses.items()},
            "payment_methods": {k: asdict(v) for k, v in self.payment_methods.items()},
            "coupons": {k: asdict(v) for k, v in self.coupons.items()},
            "cart": [asdict(i) for i in self.cart],
            "current_view": self.current_view,
            "current_product_id": self.current_product_id,
            "search_query": self.search_query,
            "search_filters": dict(self.search_filters),
            "checkout_step": self.checkout_step,
            "selected_address_id": self.selected_address_id,
            "selected_payment_id": self.selected_payment_id,
            "applied_coupon": self.applied_coupon,
            "orders": [asdict(o) for o in self.orders],
            "audit_log": [asdict(e) for e in self.audit_log],
            "error_messages": [asdict(e) for e in self.error_messages],
        }


# --------------------------------------------------------------------------- #
# Pricing helpers (simple but realistic)
# --------------------------------------------------------------------------- #

TAX_RATE = 0.085             # 8.5% sales tax
SHIPPING_FLAT = 5.99         # flat shipping fee


def _cart_subtotal(state: GymState) -> float:
    total = 0.0
    for item in state.cart:
        p = state.products.get(item.product_id)
        if p is None:
            continue
        total += p.price * item.quantity
    return round(total, 2)


def _coupon_discount(state: GymState, subtotal: float) -> float:
    """Returns the discount amount in dollars (always >= 0)."""
    if state.applied_coupon is None:
        return 0.0
    coupon = state.coupons.get(state.applied_coupon)
    if coupon is None:
        return 0.0
    # Defensive — applied_coupon should never have been set for an
    # invalid coupon, but verify anyway.
    if coupon.expired:
        return 0.0
    return round(subtotal * coupon.discount_pct, 2)


# --------------------------------------------------------------------------- #
# Mutations — the only legal way to change state.
#
# Each mutation:
#   * validates inputs and current state
#   * mutates state in place on success
#   * always appends an AuditLogEntry (with error=True on failure)
#   * appends an ErrorMessage on failure (for UI display)
#   * returns {"ok": bool, ...}
# --------------------------------------------------------------------------- #

def _audit(state: GymState, action: str, target_id: str, reason: str,
           error: bool = False) -> None:
    state.audit_log.append(AuditLogEntry(
        step=state.step, action=action, target_id=target_id,
        reason=reason, error=error,
    ))


def _error(state: GymState, kind: str, body: str) -> None:
    state.error_messages.append(ErrorMessage(
        step=state.step, kind=kind, body=body,
    ))


def search(state: GymState, query: str) -> dict[str, Any]:
    state.search_query = query.strip()
    state.current_view = "search"
    _audit(state, "search", "-", f"query={query!r}")
    return {"ok": True}


def apply_filter(state: GymState, *, category: str | None = None,
                 max_price: float | None = None,
                 min_rating: float | None = None,
                 in_stock_only: bool | None = None) -> dict[str, Any]:
    f = state.search_filters
    if category is not None:    f["category"] = category
    if max_price is not None:   f["max_price"] = float(max_price)
    if min_rating is not None:  f["min_rating"] = float(min_rating)
    if in_stock_only is not None: f["in_stock_only"] = bool(in_stock_only)
    state.current_view = "search"
    _audit(state, "apply_filter", "-",
           f"filters={dict(state.search_filters)}")
    return {"ok": True}


def view_product(state: GymState, product_id: str) -> dict[str, Any]:
    if product_id not in state.products:
        _audit(state, "view_product", product_id,
               f"unknown product {product_id}", error=True)
        _error(state, "unknown_product", f"Product {product_id} not found.")
        return {"ok": False, "error": f"unknown product {product_id}"}
    state.current_product_id = product_id
    state.current_view = "product"
    _audit(state, "view_product", product_id, "viewed")
    return {"ok": True}


def view_cart(state: GymState) -> dict[str, Any]:
    state.current_view = "cart"
    _audit(state, "view_cart", "-", "")
    return {"ok": True}


def add_to_cart(state: GymState, product_id: str, quantity: int) -> dict[str, Any]:
    p = state.products.get(product_id)
    if p is None:
        _audit(state, "add_to_cart", product_id,
               f"unknown product {product_id}", error=True)
        _error(state, "unknown_product", f"Product {product_id} not found.")
        return {"ok": False, "error": f"unknown product {product_id}"}
    if quantity <= 0:
        _audit(state, "add_to_cart", product_id,
               f"invalid qty {quantity}", error=True)
        _error(state, "invalid_quantity",
               f"Quantity must be positive (got {quantity}).")
        return {"ok": False, "error": "invalid quantity"}
    if p.stock <= 0:
        _audit(state, "add_to_cart", product_id,
               "out of stock", error=True)
        _error(state, "out_of_stock",
               f"{p.name} is currently out of stock.")
        return {"ok": False, "error": "out of stock"}
    if quantity > p.stock:
        _audit(state, "add_to_cart", product_id,
               f"qty {quantity} > stock {p.stock}", error=True)
        _error(state, "insufficient_stock",
               f"Only {p.stock} of {p.name} available "
               f"(requested {quantity}).")
        return {"ok": False, "error": "insufficient stock"}

    # Found: merge with existing cart entry if present.
    for item in state.cart:
        if item.product_id == product_id:
            item.quantity += quantity
            _audit(state, "add_to_cart", product_id,
                   f"+{quantity} (now {item.quantity})")
            return {"ok": True, "quantity_in_cart": item.quantity}

    state.cart.append(CartItem(product_id=product_id, quantity=quantity))
    _audit(state, "add_to_cart", product_id, f"qty={quantity}")
    return {"ok": True, "quantity_in_cart": quantity}


def update_cart_qty(state: GymState, product_id: str,
                    quantity: int) -> dict[str, Any]:
    if quantity < 0:
        _audit(state, "update_cart_qty", product_id,
               f"invalid qty {quantity}", error=True)
        _error(state, "invalid_quantity",
               f"Quantity cannot be negative (got {quantity}).")
        return {"ok": False, "error": "invalid quantity"}
    if quantity == 0:
        return remove_from_cart(state, product_id)

    p = state.products.get(product_id)
    if p is None:
        _audit(state, "update_cart_qty", product_id,
               f"unknown product {product_id}", error=True)
        return {"ok": False, "error": f"unknown product {product_id}"}
    if quantity > p.stock:
        _audit(state, "update_cart_qty", product_id,
               f"qty {quantity} > stock {p.stock}", error=True)
        _error(state, "insufficient_stock",
               f"Only {p.stock} of {p.name} available.")
        return {"ok": False, "error": "insufficient stock"}

    for item in state.cart:
        if item.product_id == product_id:
            item.quantity = quantity
            _audit(state, "update_cart_qty", product_id, f"qty={quantity}")
            return {"ok": True, "quantity_in_cart": quantity}
    _audit(state, "update_cart_qty", product_id,
           "not in cart", error=True)
    return {"ok": False, "error": "product not in cart"}


def remove_from_cart(state: GymState, product_id: str) -> dict[str, Any]:
    for i, item in enumerate(state.cart):
        if item.product_id == product_id:
            del state.cart[i]
            _audit(state, "remove_from_cart", product_id, "removed")
            return {"ok": True}
    _audit(state, "remove_from_cart", product_id,
           "not in cart", error=True)
    return {"ok": False, "error": "product not in cart"}


def start_checkout(state: GymState) -> dict[str, Any]:
    if not state.cart:
        _audit(state, "start_checkout", "-",
               "cart is empty", error=True)
        _error(state, "empty_cart",
               "Cart is empty — add items before checkout.")
        return {"ok": False, "error": "cart empty"}
    state.current_view = "checkout"
    state.checkout_step = "address"
    _audit(state, "start_checkout", "-", "")
    return {"ok": True}


def select_address(state: GymState, address_id: str) -> dict[str, Any]:
    if address_id not in state.addresses:
        _audit(state, "select_address", address_id,
               f"unknown address {address_id}", error=True)
        _error(state, "unknown_address",
               f"Address {address_id} not found.")
        return {"ok": False, "error": f"unknown address {address_id}"}
    state.selected_address_id = address_id
    state.checkout_step = "payment"
    _audit(state, "select_address", address_id, "selected")
    return {"ok": True}


def select_payment(state: GymState, payment_id: str) -> dict[str, Any]:
    if payment_id not in state.payment_methods:
        _audit(state, "select_payment", payment_id,
               f"unknown payment {payment_id}", error=True)
        _error(state, "unknown_payment",
               f"Payment method {payment_id} not found.")
        return {"ok": False, "error": f"unknown payment {payment_id}"}
    state.selected_payment_id = payment_id
    state.checkout_step = "review"
    _audit(state, "select_payment", payment_id, "selected")
    return {"ok": True}


def apply_coupon(state: GymState, code: str) -> dict[str, Any]:
    """Validate coupon against rules. Specific failure reasons surface
    via error_messages so the verifier can distinguish failure modes."""
    code = code.strip().upper()
    coupon = state.coupons.get(code)
    if coupon is None:
        _audit(state, "apply_coupon", code, "code not found", error=True)
        _error(state, "invalid_coupon",
               f"Coupon code {code!r} is not valid.")
        return {"ok": False, "error": "code not found"}
    if coupon.expired:
        _audit(state, "apply_coupon", code, "expired", error=True)
        _error(state, "expired_coupon", f"Coupon {code!r} has expired.")
        return {"ok": False, "error": "expired"}

    subtotal = _cart_subtotal(state)
    if subtotal < coupon.min_purchase:
        _audit(state, "apply_coupon", code,
               f"min purchase {coupon.min_purchase} not met "
               f"(subtotal {subtotal})", error=True)
        _error(state, "min_purchase_not_met",
               f"Coupon {code!r} requires a minimum purchase "
               f"of ${coupon.min_purchase:.2f} (your subtotal "
               f"is ${subtotal:.2f}).")
        return {"ok": False, "error": "min purchase not met"}

    # Check category applicability — at least one cart item must match.
    if coupon.applies_to_category is not None:
        eligible = any(
            (state.products[i.product_id].category
             == coupon.applies_to_category)
            for i in state.cart
            if i.product_id in state.products
        )
        if not eligible:
            _audit(state, "apply_coupon", code,
                   f"only valid for category "
                   f"{coupon.applies_to_category!r}", error=True)
            _error(state, "category_mismatch",
                   f"Coupon {code!r} is only valid for "
                   f"{coupon.applies_to_category} products.")
            return {"ok": False, "error": "category mismatch"}

    state.applied_coupon = code
    _audit(state, "apply_coupon", code,
           f"applied (discount={coupon.discount_pct:.0%})")
    return {"ok": True, "discount_pct": coupon.discount_pct}


def remove_coupon(state: GymState) -> dict[str, Any]:
    state.applied_coupon = None
    _audit(state, "remove_coupon", "-", "")
    return {"ok": True}


def place_order(state: GymState) -> dict[str, Any]:
    """Final-step mutation. Validates all preconditions, computes totals,
    creates an Order record, depletes inventory, clears cart, switches
    view to confirmation."""
    if not state.cart:
        _audit(state, "place_order", "-", "cart empty", error=True)
        _error(state, "empty_cart", "Cart is empty.")
        return {"ok": False, "error": "cart empty"}
    if state.selected_address_id is None:
        _audit(state, "place_order", "-",
               "no address selected", error=True)
        _error(state, "no_address",
               "Please select a shipping address before placing the order.")
        return {"ok": False, "error": "no address"}
    if state.selected_payment_id is None:
        _audit(state, "place_order", "-",
               "no payment selected", error=True)
        _error(state, "no_payment",
               "Please select a payment method before placing the order.")
        return {"ok": False, "error": "no payment"}

    # Re-validate stock at order time (someone could have edited cart
    # while a product was running low).
    for item in state.cart:
        p = state.products.get(item.product_id)
        if p is None or p.stock < item.quantity:
            _audit(state, "place_order", item.product_id,
                   "stock changed during checkout", error=True)
            _error(state, "stock_changed",
                   f"{p.name if p else item.product_id} "
                   "is no longer available in the requested quantity.")
            return {"ok": False, "error": "stock changed"}

    subtotal = _cart_subtotal(state)
    discount = _coupon_discount(state, subtotal)
    taxable = max(0.0, subtotal - discount)
    tax = round(taxable * TAX_RATE, 2)
    shipping = SHIPPING_FLAT if subtotal > 0 else 0.0
    total = round(taxable + tax + shipping, 2)

    order_id = f"ORD-{len(state.orders) + 1:05d}"
    order = Order(
        id=order_id,
        items=[CartItem(i.product_id, i.quantity) for i in state.cart],
        subtotal=subtotal, discount=discount, tax=tax,
        shipping=shipping, total=total,
        address_id=state.selected_address_id,
        payment_id=state.selected_payment_id,
        coupon_code=state.applied_coupon,
        placed_at_step=state.step,
    )
    state.orders.append(order)

    # Deplete inventory.
    for item in state.cart:
        state.products[item.product_id].stock -= item.quantity

    # Clear cart and checkout state.
    state.cart.clear()
    state.checkout_step = "done"
    state.current_view = "confirmation"
    _audit(state, "place_order", order_id,
           f"total=${total:.2f} addr={order.address_id} "
           f"pay={order.payment_id} coupon={order.coupon_code}")
    return {"ok": True, "order_id": order_id, "total": total}


def finish(state: GymState) -> dict[str, Any]:
    state.finished = True
    _audit(state, "finish", "-", "agent submitted")
    return {"ok": True}
