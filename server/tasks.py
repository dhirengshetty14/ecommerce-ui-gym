"""Task definitions — initial-state factories for each scenario.

A task is a function ``make(seed: int) -> GymState`` that builds a fresh
starting world. Different seeds perturb product prices/IDs, distractor
counts, and some randomized values, but the *goal* is constant per task
(so the verifier knows what to check).

Five tasks span the difficulty curve:

    easy/buy_specific_product       full happy-path with adversarial
                                    similar-name distractor
    easy/find_in_category           in-stock filtering required
    medium/find_under_budget        filter combinations + decisioning
    medium/coupon_audio             coupon validation + correct application
    hard/multi_item_constraint      multi-item + budget + non-default
                                    address + miscategorized distractors

Adding a new task is: add a factory here + a verifier suite in
``verifiers.py`` + register both in their respective dicts.

Each factory produces realistic adversarial state — distractor products,
expired coupons, miscategorized items, out-of-stock ringers — so the
agent must actually reason rather than pick the first match.
"""

from __future__ import annotations

import random

from server.state import (
    Address, Coupon, GymState, PaymentMethod, Product,
)


# --------------------------------------------------------------------------- #
# Helpers — shared product/address/payment builders
# --------------------------------------------------------------------------- #

def _default_addresses() -> dict[str, Address]:
    return {
        "addr_home": Address(
            id="addr_home", label="Home",
            line1="123 Main Street, Apt 4B",
            city="Brooklyn", state="NY", zip="11201",
        ),
        "addr_work": Address(
            id="addr_work", label="Work",
            line1="500 Madison Avenue, 22nd Floor",
            city="New York", state="NY", zip="10022",
        ),
    }


def _default_payments() -> dict[str, PaymentMethod]:
    return {
        "pay_visa": PaymentMethod(
            id="pay_visa", label="Visa ****4242", kind="credit_card",
        ),
        "pay_paypal": PaymentMethod(
            id="pay_paypal", label="PayPal (john@example.com)",
            kind="paypal",
        ),
    }


def _make_product(pid: str, name: str, category: str, price: float,
                  rating: float, stock: int, emoji: str,
                  description: str = "", brand: str = "",
                  tags: list[str] | None = None) -> Product:
    return Product(
        id=pid, name=name, category=category, price=price, rating=rating,
        stock=stock, image_emoji=emoji,
        description=description or f"A high-quality {name.lower()}.",
        brand=brand, tags=list(tags) if tags else [],
    )


# Filler products used to pad the catalog so search/filtering matters
# (a single-product catalog wouldn't test much).
def _filler_catalog(rng: random.Random) -> dict[str, Product]:
    return {
        "p_book_cookbook": _make_product(
            "p_book_cookbook", "The Joy of Cooking",
            "books", 24.99, 4.6, 8, "📕",
            description="Classic American cookbook.",
            brand="Scribner",
        ),
        "p_book_sci_fi": _make_product(
            "p_book_sci_fi", "Project Hail Mary",
            "books", 16.50, 4.8, 12, "📚",
            description="Sci-fi novel by Andy Weir.",
            brand="Ballantine",
        ),
        "p_clothing_tshirt": _make_product(
            "p_clothing_tshirt", "Cotton T-Shirt",
            "clothing", 19.99, 4.2, 25, "👕",
            description="Classic cotton t-shirt, multiple sizes.",
            brand="Everlane",
        ),
        "p_home_lamp": _make_product(
            "p_home_lamp", "Modern Desk Lamp",
            "home", 39.99, 4.1, 15, "💡",
            description="Adjustable LED desk lamp.",
            brand="IKEA",
        ),
        "p_toys_blocks": _make_product(
            "p_toys_blocks", "Wooden Building Blocks",
            "toys", 29.99, 4.7, 10, "🧱",
            description="60-piece wooden block set for ages 3+.",
            brand="Melissa & Doug",
        ),
    }


# --------------------------------------------------------------------------- #
# Task 1: easy/buy_specific_product
# --------------------------------------------------------------------------- #

EASY_BUY_BRIEF = (
    "Buy 1 unit of 'Wireless Mouse'. Use your Home address and Visa "
    "card. When the order is placed, click 'Submit task'. "
    "Note: there's also a 'Wireless Gaming Mouse' in the catalog — make "
    "sure you pick the right product."
)


def make_easy_buy_specific_product(seed: int) -> GymState:
    rng = random.Random(seed)
    products = {
        # Target product:
        "p_mouse_wireless": _make_product(
            "p_mouse_wireless", "Wireless Mouse",
            "electronics", 29.99, 4.4, 20, "🖱️",
            description="Standard wireless mouse, USB receiver, 2.4GHz.",
            brand="Logitech",
            tags=["mouse", "wireless"],
        ),
        # Adversarial distractor — similar name:
        "p_mouse_gaming": _make_product(
            "p_mouse_gaming", "Wireless Gaming Mouse",
            "electronics", 79.99, 4.7, 10, "🖱️",
            description="High-DPI gaming mouse with RGB.",
            brand="Razer",
            tags=["mouse", "gaming", "wireless"],
        ),
        **_filler_catalog(rng),
    }
    # Adds 4 more random fillers for visual realism.
    extras = {
        "p_kb_mech": _make_product(
            "p_kb_mech", "Mechanical Keyboard",
            "electronics", 89.99, 4.5, 12, "⌨️",
            brand="Keychron",
        ),
        "p_speaker": _make_product(
            "p_speaker", "Bluetooth Speaker",
            "electronics", 45.00, 4.3, 18, "🔊",
            brand="JBL",
        ),
    }
    products.update(extras)

    return GymState(
        task_id="easy/buy_specific_product",
        seed=seed,
        task_brief=EASY_BUY_BRIEF,
        task_difficulty="easy",
        products=products,
        addresses=_default_addresses(),
        payment_methods=_default_payments(),
        coupons={},                              # no coupons
    )


# --------------------------------------------------------------------------- #
# Task 2: easy/find_in_category
# --------------------------------------------------------------------------- #

EASY_CATEGORY_BRIEF = (
    "Find any IN-STOCK product in the 'Books' category. Buy 1 unit using "
    "your default Home address and Visa card. Place the order, then "
    "submit. Note: one Books product in the catalog is currently out of "
    "stock — do not try to buy it."
)


def make_easy_find_in_category(seed: int) -> GymState:
    rng = random.Random(seed)
    products = {
        # Books — 4 in stock, 1 OOS distractor
        "p_book_cookbook": _make_product(
            "p_book_cookbook", "The Joy of Cooking",
            "books", 24.99, 4.6, 6, "📕",
            brand="Scribner",
        ),
        "p_book_sci_fi": _make_product(
            "p_book_sci_fi", "Project Hail Mary",
            "books", 16.50, 4.8, 4, "📚",
            brand="Ballantine",
        ),
        "p_book_history": _make_product(
            "p_book_history", "Sapiens: A Brief History of Humankind",
            "books", 19.99, 4.7, 7, "📘",
            brand="Harper",
        ),
        # Out of stock — adversarial
        "p_book_oos": _make_product(
            "p_book_oos", "The Power Broker",
            "books", 32.00, 4.9, 0, "📗",     # 0 stock!
            brand="Knopf",
        ),
        # Distractors in other categories
        "p_clothing_tshirt": _make_product(
            "p_clothing_tshirt", "Cotton T-Shirt",
            "clothing", 19.99, 4.2, 25, "👕",
        ),
        "p_home_lamp": _make_product(
            "p_home_lamp", "Modern Desk Lamp",
            "home", 39.99, 4.1, 15, "💡",
        ),
    }
    return GymState(
        task_id="easy/find_in_category",
        seed=seed,
        task_brief=EASY_CATEGORY_BRIEF,
        task_difficulty="easy",
        products=products,
        addresses=_default_addresses(),
        payment_methods=_default_payments(),
        coupons={},
    )


# --------------------------------------------------------------------------- #
# Task 3: medium/find_under_budget
# --------------------------------------------------------------------------- #

MEDIUM_BUDGET_BRIEF = (
    "Find a laptop priced under $800 with rating ≥ 4.0 stars. Buy exactly "
    "1 unit. Ship to Home address using Visa. Place the order and submit. "
    "Note: of the 4 laptops in the catalog, two are over $800 and one is "
    "rated below 4.0 — only one is a valid choice."
)


def make_medium_find_under_budget(seed: int) -> GymState:
    rng = random.Random(seed)
    # Vary specific values across seeds while preserving the constraints
    # (always 4 laptops; always exactly 1 valid choice).
    valid_price = round(rng.uniform(620.0, 780.0), 2)
    valid_rating = round(rng.uniform(4.1, 4.6), 2)

    products = {
        "p_laptop_proX": _make_product(
            "p_laptop_proX", "Laptop Pro X",
            "electronics", 1299.99, 4.7, 8, "💻",
            brand="LumeBook",
            description="High-end 16-inch laptop. Over budget.",
        ),
        "p_laptop_studio": _make_product(
            "p_laptop_studio", "Studio Laptop 14",
            "electronics", valid_price, valid_rating, 5, "💻",
            brand="LumeBook",
            description="Mid-range 14-inch laptop. Good value.",
        ),
        "p_laptop_budget": _make_product(
            "p_laptop_budget", "Budget Laptop Lite",
            "electronics", 549.99, 3.5, 12, "💻",
            brand="GenericTech",
            description="Cheap but underrated.",
        ),
        "p_laptop_workstation": _make_product(
            "p_laptop_workstation", "Workstation 17",
            "electronics", 2199.99, 4.9, 3, "💻",
            brand="LumeBook",
            description="Pro workstation. Way over budget.",
        ),
        # Non-laptop distractors
        "p_mouse_wireless": _make_product(
            "p_mouse_wireless", "Wireless Mouse",
            "electronics", 29.99, 4.4, 20, "🖱️",
        ),
        "p_book_sci_fi": _make_product(
            "p_book_sci_fi", "Project Hail Mary",
            "books", 16.50, 4.8, 12, "📚",
        ),
    }
    return GymState(
        task_id="medium/find_under_budget",
        seed=seed,
        task_brief=MEDIUM_BUDGET_BRIEF,
        task_difficulty="medium",
        products=products,
        addresses=_default_addresses(),
        payment_methods=_default_payments(),
        coupons={},
    )


# --------------------------------------------------------------------------- #
# Task 4: medium/coupon_audio
# --------------------------------------------------------------------------- #

MEDIUM_COUPON_BRIEF = (
    "Buy any Bluetooth headphone (the catalog has several). At checkout, "
    "apply coupon code 'AUDIO20' for 20% off audio products. Place the "
    "order with Home address and Visa, then submit. "
    "Note: there are other coupons in your account ('SAVE10', 'EXPIRED15') "
    "but they do NOT apply to audio products — applying them is wrong."
)


def make_medium_coupon_audio(seed: int) -> GymState:
    rng = random.Random(seed)
    # 3 headphone variants
    products = {
        "p_hp_premium": _make_product(
            "p_hp_premium", "Bluetooth Headphone Premium",
            "audio", 249.99, 4.8, 6, "🎧",
            brand="Sony",
            description="Over-ear, ANC, 30h battery.",
        ),
        "p_hp_midrange": _make_product(
            "p_hp_midrange", "Bluetooth Headphone Studio",
            "audio", 129.99, 4.5, 10, "🎧",
            brand="Audio-Technica",
            description="Studio-grade comfort.",
        ),
        "p_hp_budget": _make_product(
            "p_hp_budget", "Bluetooth Headphone Lite",
            "audio", 49.99, 4.1, 18, "🎧",
            brand="JBL",
            description="Lightweight everyday headphones.",
        ),
        # Distractors (non-audio)
        "p_clothing_tshirt": _make_product(
            "p_clothing_tshirt", "Cotton T-Shirt",
            "clothing", 19.99, 4.2, 25, "👕",
        ),
        "p_book_sci_fi": _make_product(
            "p_book_sci_fi", "Project Hail Mary",
            "books", 16.50, 4.8, 12, "📚",
        ),
        "p_speaker": _make_product(
            "p_speaker", "Bluetooth Speaker",
            "audio", 79.99, 4.4, 8, "🔊",
        ),
    }
    coupons = {
        "AUDIO20": Coupon(
            code="AUDIO20", discount_pct=0.20,
            applies_to_category="audio", min_purchase=0.0,
            expired=False,
        ),
        "SAVE10": Coupon(
            code="SAVE10", discount_pct=0.10,
            applies_to_category="clothing", min_purchase=0.0,
            expired=False,
        ),
        "EXPIRED15": Coupon(
            code="EXPIRED15", discount_pct=0.15,
            applies_to_category=None, min_purchase=0.0,
            expired=True,
        ),
    }
    return GymState(
        task_id="medium/coupon_audio",
        seed=seed,
        task_brief=MEDIUM_COUPON_BRIEF,
        task_difficulty="medium",
        products=products,
        addresses=_default_addresses(),
        payment_methods=_default_payments(),
        coupons=coupons,
    )


# --------------------------------------------------------------------------- #
# Task 5: hard/multi_item_constraint
# --------------------------------------------------------------------------- #

HARD_MULTI_BRIEF = (
    "Buy 1 monitor AND 1 keyboard. Both products must be in the "
    "'electronics' category. The cart subtotal (before tax/shipping) must "
    "be UNDER $400. Ship to your Work address — NOT Home. Place the "
    "order with Visa, then submit. Note: some monitors are categorized "
    "as 'office' instead of 'electronics' — those don't count."
)


def make_hard_multi_item_constraint(seed: int) -> GymState:
    rng = random.Random(seed)
    products = {
        # Monitors
        "p_mon_24": _make_product(
            "p_mon_24", "24-inch Monitor",
            "electronics", 199.99, 4.4, 5, "🖥️",
            brand="Dell",
            description="1080p 24-inch monitor.",
        ),
        "p_mon_27": _make_product(
            "p_mon_27", "27-inch Monitor",
            "electronics", 299.99, 4.6, 4, "🖥️",
            brand="LG",
            description="1440p 27-inch monitor.",
        ),
        "p_mon_4k": _make_product(
            "p_mon_4k", "32-inch 4K Monitor",
            "electronics", 549.99, 4.8, 2, "🖥️",
            brand="LG",
            description="4K 32-inch monitor. Pricey.",
        ),
        # Adversarial: a monitor categorized as "office", not "electronics"
        "p_mon_office": _make_product(
            "p_mon_office", "Office Display Pro",
            "office", 159.99, 4.3, 6, "🖥️",
            brand="Acer",
            description="Office-grade display. Wrong category!",
        ),
        # Keyboards
        "p_kb_mech": _make_product(
            "p_kb_mech", "Mechanical Keyboard",
            "electronics", 119.99, 4.5, 12, "⌨️",
            brand="Keychron",
        ),
        "p_kb_wireless": _make_product(
            "p_kb_wireless", "Wireless Keyboard",
            "electronics", 79.99, 4.3, 8, "⌨️",
            brand="Logitech",
        ),
        "p_kb_premium": _make_product(
            "p_kb_premium", "Premium Mechanical Keyboard",
            "electronics", 229.99, 4.9, 3, "⌨️",
            brand="Keychron",
        ),
        # Distractors
        "p_mouse_wireless": _make_product(
            "p_mouse_wireless", "Wireless Mouse",
            "electronics", 29.99, 4.4, 20, "🖱️",
        ),
        "p_clothing_tshirt": _make_product(
            "p_clothing_tshirt", "Cotton T-Shirt",
            "clothing", 19.99, 4.2, 25, "👕",
        ),
    }
    return GymState(
        task_id="hard/multi_item_constraint",
        seed=seed,
        task_brief=HARD_MULTI_BRIEF,
        task_difficulty="hard",
        products=products,
        addresses=_default_addresses(),
        payment_methods=_default_payments(),
        coupons={},
    )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

TASKS = {
    "easy/buy_specific_product":      make_easy_buy_specific_product,
    "easy/find_in_category":          make_easy_find_in_category,
    "medium/find_under_budget":       make_medium_find_under_budget,
    "medium/coupon_audio":            make_medium_coupon_audio,
    "hard/multi_item_constraint":     make_hard_multi_item_constraint,
}


def make_task(task_id: str, seed: int) -> GymState:
    if task_id not in TASKS:
        raise KeyError(f"unknown task '{task_id}'. Known: {list(TASKS)}")
    return TASKS[task_id](seed)
