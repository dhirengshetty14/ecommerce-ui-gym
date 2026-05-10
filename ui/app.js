// ============================================================================
// ShopGym — frontend logic.
//
// Architecture: vanilla JS, no framework. Multi-view single-page app — only
// one <section data-view=...> visible at a time, driven by state.current_view.
// Every interactable has a data-test-id so agents can target reliably.
//
// Data flow:
//   1. User picks task + seed -> POST /api/reset
//   2. UI re-renders from /api/state
//   3. User clicks an action -> POST /api/apply
//   4. Backend mutates state; new state returned
//   5. UI re-renders, optionally shows a toast or red error banner
//   6. User clicks Submit task -> POST /api/apply {kind: "finish"}
//                                 then POST /api/verify
// ============================================================================

const API = {
  tasks:    () => fetch("/api/tasks").then(r => r.json()),
  reset:    (task_id, seed) => fetch("/api/reset", {
              method: "POST", headers: {"Content-Type": "application/json"},
              body: JSON.stringify({ task_id, seed }),
            }).then(r => r.json()),
  state:    () => fetch("/api/state").then(r => r.json()),
  apply:    (kind, args) => fetch("/api/apply", {
              method: "POST", headers: {"Content-Type": "application/json"},
              body: JSON.stringify({ kind, args }),
            }).then(r => r.json()),
  verify:   () => fetch("/api/verify", {
              method: "POST", headers: {"Content-Type": "application/json"},
              body: JSON.stringify({}),
            }).then(r => r.json()),
};


// --------------------------------------------------------------------------- //
// Render — drive the whole UI from state
// --------------------------------------------------------------------------- //

function render(state) {
  window.__lastState = state;

  // Banner
  document.getElementById("task-id").textContent = state.task_id;
  document.getElementById("task-difficulty").textContent = state.task_difficulty;
  document.getElementById("task-brief").textContent = state.task_brief;
  document.getElementById("step-counter").textContent = state.step;

  // Cart badge
  const cartCount = (state.cart || [])
    .reduce((acc, item) => acc + (item.quantity || 0), 0);
  document.getElementById("cart-badge").textContent = cartCount;

  // View switching — show only the right section
  const views = ["home", "search", "product", "cart", "checkout", "confirmation"];
  for (const v of views) {
    const el = document.getElementById("view-" + v);
    if (!el) continue;
    el.classList.toggle("hidden", v !== state.current_view);
  }

  // Render the active view
  switch (state.current_view) {
    case "home": renderHome(state); break;
    case "search": renderSearch(state); break;
    case "product": renderProductDetail(state); break;
    case "cart": renderCart(state); break;
    case "checkout": renderCheckout(state); break;
    case "confirmation": renderConfirmation(state); break;
  }

  // Error banner
  renderErrors(state);

  // Submit button
  const submitBtn = document.getElementById("submit-btn");
  submitBtn.disabled = state.finished;
  if (state.finished) submitBtn.textContent = "✅ Submitted";
}


// --------------------------------------------------------------------------- //
// View renderers
// --------------------------------------------------------------------------- //

function renderHome(state) {
  // Show first 4 products as "featured"
  const grid = document.getElementById("home-products-grid");
  const featured = Object.values(state.products).slice(0, 4);
  grid.innerHTML = featured.map(productCardHtml).join("");
}


function renderSearch(state) {
  const grid = document.getElementById("search-products-grid");
  const products = Object.values(state.products);

  // Apply text + filter combination client-side.
  const q = (state.search_query || "").toLowerCase();
  const f = state.search_filters || {};

  const filtered = products.filter(p => {
    if (q && !p.name.toLowerCase().includes(q)
         && !p.brand.toLowerCase().includes(q)
         && !p.description.toLowerCase().includes(q)
         && !p.tags.some(t => t.toLowerCase().includes(q))) return false;
    if (f.category && p.category !== f.category) return false;
    if (f.max_price !== undefined && f.max_price !== null
        && p.price > f.max_price) return false;
    if (f.min_rating !== undefined && f.min_rating !== null
        && p.rating < f.min_rating) return false;
    if (f.in_stock_only && p.stock <= 0) return false;
    return true;
  });

  document.getElementById("search-result-count").textContent =
    `(${filtered.length})`;
  grid.innerHTML = filtered.length > 0
    ? filtered.map(productCardHtml).join("")
    : `<div class="col-span-3 text-slate-500 italic">No products match.</div>`;
}


function productCardHtml(p) {
  const stockPill = p.stock <= 0
    ? `<span class="status-pill status-out-of-stock">Out of stock</span>`
    : p.stock < 5
      ? `<span class="status-pill status-low-stock">Low: ${p.stock} left</span>`
      : `<span class="status-pill status-in-stock">In stock</span>`;
  return `
    <div class="product-card bg-white rounded-lg shadow p-3"
         data-test-id="card-product-${p.id}"
         onclick="viewProduct('${p.id}')">
      <div class="text-5xl text-center">${p.image_emoji}</div>
      <div class="mt-2 text-sm font-semibold truncate"
           title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</div>
      <div class="text-xs text-slate-500">${escapeHtml(p.brand || p.category)}</div>
      <div class="mt-1 flex items-center justify-between">
        <span class="font-bold">$${p.price.toFixed(2)}</span>
        <span class="text-amber-500 text-xs">★ ${p.rating}</span>
      </div>
      <div class="mt-1">${stockPill}</div>
    </div>
  `;
}


function renderProductDetail(state) {
  const p = state.products[state.current_product_id];
  if (!p) return;
  document.getElementById("pd-image").textContent = p.image_emoji;
  document.getElementById("pd-brand").textContent = p.brand || p.category;
  document.getElementById("pd-name").textContent = p.name;
  document.getElementById("pd-price").textContent = `$${p.price.toFixed(2)}`;
  document.getElementById("pd-rating").textContent =
    "★".repeat(Math.round(p.rating)) + ` ${p.rating}`;
  document.getElementById("pd-description").textContent = p.description;

  const pill = document.getElementById("pd-stock-pill");
  pill.className = "status-pill " + (
    p.stock <= 0 ? "status-out-of-stock"
    : p.stock < 5 ? "status-low-stock" : "status-in-stock"
  );
  pill.textContent = p.stock <= 0 ? "Out of stock"
                   : p.stock < 5 ? `Low: ${p.stock} left` : "In stock";

  const btn = document.getElementById("pd-add-to-cart");
  btn.disabled = p.stock <= 0;
  btn.dataset.testId = `btn-add-to-cart-${p.id}`;
  btn.onclick = () => addToCart(p.id);
}


function renderCart(state) {
  const list = document.getElementById("cart-items");
  if (!state.cart || state.cart.length === 0) {
    list.innerHTML = `<div class="text-slate-400 italic py-4">Cart is empty.</div>`;
    document.getElementById("cart-subtotal").textContent = "$0.00";
    document.getElementById("cart-checkout").disabled = true;
    return;
  }
  let subtotal = 0;
  list.innerHTML = state.cart.map(item => {
    const p = state.products[item.product_id];
    if (!p) return "";
    const lineTotal = p.price * item.quantity;
    subtotal += lineTotal;
    return `
      <div class="flex items-center gap-3 py-2 border-b last:border-b-0"
           data-test-id="cart-row-${item.product_id}">
        <span class="text-3xl">${p.image_emoji}</span>
        <div class="flex-1">
          <div class="font-medium">${escapeHtml(p.name)}</div>
          <div class="text-xs text-slate-500">$${p.price.toFixed(2)} each</div>
        </div>
        <div class="flex items-center gap-1">
          <button data-test-id="btn-cart-qty-down-${item.product_id}"
                  onclick="updateQty('${item.product_id}', ${item.quantity - 1})"
                  class="bg-slate-200 px-2 rounded">-</button>
          <span class="w-8 text-center font-mono">${item.quantity}</span>
          <button data-test-id="btn-cart-qty-up-${item.product_id}"
                  onclick="updateQty('${item.product_id}', ${item.quantity + 1})"
                  class="bg-slate-200 px-2 rounded">+</button>
        </div>
        <div class="w-20 text-right font-bold">$${lineTotal.toFixed(2)}</div>
        <button data-test-id="btn-cart-remove-${item.product_id}"
                onclick="removeFromCart('${item.product_id}')"
                class="text-red-600 hover:text-red-500 text-sm">✕</button>
      </div>
    `;
  }).join("");
  document.getElementById("cart-subtotal").textContent = `$${subtotal.toFixed(2)}`;
  document.getElementById("cart-checkout").disabled = false;
}


function renderCheckout(state) {
  // Sub-step pills
  const stepClasses = {
    "address":  "checkout-step-active",
    "payment":  "checkout-step-active",
    "review":   "checkout-step-active",
  };
  const order = ["address", "payment", "review"];
  const cur = state.checkout_step || "address";
  const curIdx = order.indexOf(cur);
  for (let i = 0; i < order.length; i++) {
    const pill = document.getElementById(`step-${order[i]}-pill`);
    pill.className = "px-3 py-1 rounded font-medium ";
    if (i < curIdx) pill.className += "checkout-step-complete";
    else if (i === curIdx) pill.className += "checkout-step-active";
    else pill.className += "checkout-step-pending";
  }

  // Show only the active sub-panel
  for (const step of order) {
    const el = document.getElementById(`checkout-${step}`);
    el.classList.toggle("hidden", step !== cur);
  }

  if (cur === "address") renderAddressStep(state);
  if (cur === "payment") renderPaymentStep(state);
  if (cur === "review")  renderReviewStep(state);
}


function renderAddressStep(state) {
  const list = document.getElementById("address-list");
  list.innerHTML = Object.values(state.addresses).map(a => `
    <div class="border rounded p-3 ${a.id === state.selected_address_id ? 'border-blue-500 bg-blue-50' : ''}"
         data-test-id="addr-row-${a.id}">
      <div class="flex justify-between items-center">
        <div>
          <div class="font-bold">${escapeHtml(a.label)}</div>
          <div class="text-sm text-slate-700">${escapeHtml(a.line1)}</div>
          <div class="text-sm text-slate-500">${escapeHtml(a.city)}, ${escapeHtml(a.state)} ${escapeHtml(a.zip)}</div>
        </div>
        <button data-test-id="btn-select-address-${a.id}"
                onclick="selectAddress('${a.id}')"
                class="bg-blue-600 hover:bg-blue-500 text-white px-3 py-1 rounded text-sm">
          Use this
        </button>
      </div>
    </div>
  `).join("");
}


function renderPaymentStep(state) {
  const list = document.getElementById("payment-list");
  list.innerHTML = Object.values(state.payment_methods).map(p => `
    <div class="border rounded p-3 ${p.id === state.selected_payment_id ? 'border-blue-500 bg-blue-50' : ''}"
         data-test-id="payment-row-${p.id}">
      <div class="flex justify-between items-center">
        <div class="font-medium">${escapeHtml(p.label)}
          <span class="text-xs text-slate-500 uppercase ml-2">${escapeHtml(p.kind)}</span>
        </div>
        <button data-test-id="btn-select-payment-${p.id}"
                onclick="selectPayment('${p.id}')"
                class="bg-blue-600 hover:bg-blue-500 text-white px-3 py-1 rounded text-sm">
          Use this
        </button>
      </div>
    </div>
  `).join("");
}


function renderReviewStep(state) {
  const summary = document.getElementById("review-summary");
  const addr = state.addresses[state.selected_address_id];
  const pay = state.payment_methods[state.selected_payment_id];
  summary.innerHTML = `
    <div><b>Shipping to:</b> ${addr ? `${escapeHtml(addr.label)} — ${escapeHtml(addr.line1)}, ${escapeHtml(addr.city)}, ${escapeHtml(addr.state)} ${escapeHtml(addr.zip)}` : '(none)'}</div>
    <div><b>Paying with:</b> ${pay ? escapeHtml(pay.label) : '(none)'}</div>
    <div class="mt-2"><b>Items:</b></div>
    <ul class="ml-4 list-disc">
      ${(state.cart || []).map(item => {
        const p = state.products[item.product_id];
        return p ? `<li>${escapeHtml(p.name)} × ${item.quantity} — $${(p.price * item.quantity).toFixed(2)}</li>` : '';
      }).join("")}
    </ul>
  `;

  // Coupon status
  const cs = document.getElementById("coupon-status");
  if (state.applied_coupon) {
    const c = state.coupons[state.applied_coupon];
    cs.innerHTML = `<span class="status-pill status-applied">Applied: ${state.applied_coupon}</span> <span class="text-sm text-emerald-700">${c ? (c.discount_pct * 100).toFixed(0) + '% off' : ''}</span>`;
  } else {
    cs.textContent = "";
  }

  // Totals
  let subtotal = 0;
  for (const item of state.cart || []) {
    const p = state.products[item.product_id];
    if (p) subtotal += p.price * item.quantity;
  }
  let discount = 0;
  if (state.applied_coupon) {
    const c = state.coupons[state.applied_coupon];
    if (c && !c.expired) discount = subtotal * c.discount_pct;
  }
  const taxable = Math.max(0, subtotal - discount);
  const tax = taxable * 0.085;
  const shipping = subtotal > 0 ? 5.99 : 0;
  const total = taxable + tax + shipping;

  document.getElementById("totals-breakdown").innerHTML = `
    <div class="flex justify-between"><span>Subtotal</span><span>$${subtotal.toFixed(2)}</span></div>
    ${discount > 0 ? `<div class="flex justify-between text-emerald-700"><span>Discount</span><span>-$${discount.toFixed(2)}</span></div>` : ''}
    <div class="flex justify-between"><span>Tax (8.5%)</span><span>$${tax.toFixed(2)}</span></div>
    <div class="flex justify-between"><span>Shipping</span><span>$${shipping.toFixed(2)}</span></div>
    <div class="flex justify-between font-bold border-t mt-1 pt-1"><span>Total</span><span>$${total.toFixed(2)}</span></div>
  `;
}


function renderConfirmation(state) {
  const order = state.orders && state.orders.length
    ? state.orders[state.orders.length - 1] : null;
  const body = document.getElementById("confirmation-body");
  if (!order) { body.innerHTML = "<i>No order yet.</i>"; return; }
  const addr = state.addresses[order.address_id];
  const pay = state.payment_methods[order.payment_id];
  body.innerHTML = `
    <div class="text-sm text-slate-500">Order ID</div>
    <div class="font-mono text-lg" data-test-id="lbl-order-id">${escapeHtml(order.id)}</div>
    <div class="mt-3"><b>Items:</b></div>
    <ul class="ml-4 list-disc text-sm">
      ${order.items.map(item => {
        const p = state.products[item.product_id];
        return p ? `<li>${escapeHtml(p.name)} × ${item.quantity} — $${(p.price * item.quantity).toFixed(2)}</li>` : '';
      }).join("")}
    </ul>
    <div class="mt-3 grid grid-cols-2 gap-2 text-sm">
      <div><b>Shipping to:</b> ${addr ? escapeHtml(addr.label) : '?'}</div>
      <div><b>Payment:</b> ${pay ? escapeHtml(pay.label) : '?'}</div>
      ${order.coupon_code ? `<div><b>Coupon:</b> ${escapeHtml(order.coupon_code)} (-$${order.discount.toFixed(2)})</div>` : ''}
    </div>
    <div class="mt-3 text-sm border-t pt-3">
      <div class="flex justify-between"><span>Subtotal</span><span>$${order.subtotal.toFixed(2)}</span></div>
      ${order.discount > 0 ? `<div class="flex justify-between text-emerald-700"><span>Discount</span><span>-$${order.discount.toFixed(2)}</span></div>` : ''}
      <div class="flex justify-between"><span>Tax</span><span>$${order.tax.toFixed(2)}</span></div>
      <div class="flex justify-between"><span>Shipping</span><span>$${order.shipping.toFixed(2)}</span></div>
      <div class="flex justify-between font-bold border-t mt-1 pt-1"><span>Total</span><span>$${order.total.toFixed(2)}</span></div>
    </div>
  `;
}


function renderErrors(state) {
  const wrap = document.getElementById("error-banner-wrap");
  // Show only errors from the most recent step.
  const errs = (state.error_messages || []).filter(e => e.step === state.step);
  if (errs.length === 0) {
    wrap.classList.add("hidden");
    wrap.innerHTML = "";
    return;
  }
  wrap.classList.remove("hidden");
  wrap.innerHTML = errs.map(e => `
    <div class="error-banner" data-test-id="error-banner-${e.step}-${e.kind}">
      <b>${escapeHtml(e.kind)}:</b> ${escapeHtml(e.body)}
    </div>
  `).join("");
}


// --------------------------------------------------------------------------- //
// Action handlers — all funnel through API.apply
// --------------------------------------------------------------------------- //

async function doSearch() {
  const q = document.getElementById("search-input").value;
  const r = await API.apply("search", { query: q });
  render(r.state);
}

async function applyFilters() {
  const args = {};
  const cat = document.getElementById("filter-category").value;
  const mp = document.getElementById("filter-max-price").value;
  const mr = document.getElementById("filter-min-rating").value;
  const stk = document.getElementById("filter-in-stock").checked;
  if (cat) args.category = cat;
  if (mp) args.max_price = parseFloat(mp);
  if (mr) args.min_rating = parseFloat(mr);
  if (stk) args.in_stock_only = true;
  const r = await API.apply("apply_filter", args);
  render(r.state);
}

async function viewProduct(pid) {
  const r = await API.apply("view_product", { product_id: pid });
  render(r.state);
}

async function addToCart(pid) {
  const qty = parseInt(document.getElementById("pd-qty").value || "1", 10);
  const r = await API.apply("add_to_cart", { product_id: pid, quantity: qty });
  render(r.state);
  if (r.ok) toast(`Added ${qty}× to cart.`);
}

async function updateQty(pid, qty) {
  const r = await API.apply("update_cart_qty", { product_id: pid, quantity: qty });
  render(r.state);
}

async function removeFromCart(pid) {
  const r = await API.apply("remove_from_cart", { product_id: pid });
  render(r.state);
}

async function goCart() {
  const r = await API.apply("view_cart", {});
  render(r.state);
}

async function goHome() {
  // No mutation — just reset view client-side then refresh state.
  await API.apply("search", { query: "" });
  const s = window.__lastState; if (s) { s.current_view = "home"; render(s); }
}

async function startCheckout() {
  const r = await API.apply("start_checkout", {});
  render(r.state);
}

async function selectAddress(aid) {
  const r = await API.apply("select_address", { address_id: aid });
  render(r.state);
}

async function selectPayment(pid) {
  const r = await API.apply("select_payment", { payment_id: pid });
  render(r.state);
}

async function applyCoupon() {
  const code = document.getElementById("coupon-input").value;
  const r = await API.apply("apply_coupon", { code });
  render(r.state);
  if (r.ok) toast(`Coupon ${code} applied.`);
}

async function removeCoupon() {
  const r = await API.apply("remove_coupon", {});
  render(r.state);
}

async function placeOrder() {
  const r = await API.apply("place_order", {});
  render(r.state);
  if (r.ok) toast(`Order placed! ${r.result.order_id}`);
}

async function submitTask() {
  const r1 = await API.apply("finish", {});
  render(r1.state);
  const v = await API.verify();
  const result = v.verifier;
  const el = document.getElementById("verifier-result");
  const color = result.success ? "text-emerald-700" : "text-red-700";
  const headline = result.success
    ? `✅ SUCCESS — score ${result.score.toFixed(2)}`
    : `❌ ${result.error_category.toUpperCase()} — score ${result.score.toFixed(2)}`;
  el.innerHTML = `
    <div class="${color} font-bold text-lg">${headline}</div>
    <ul class="mt-1 ml-4 list-disc text-slate-700 text-xs font-mono">
      ${(result.details || []).map(d => `<li>${escapeHtml(d)}</li>`).join("")}
    </ul>
  `;
}


// --------------------------------------------------------------------------- //
// Reset
// --------------------------------------------------------------------------- //

document.getElementById("reset-btn").onclick = async () => {
  const taskId = document.getElementById("task-picker").value;
  const seed = parseInt(document.getElementById("seed-input").value || "0", 10);
  const r = await API.reset(taskId, seed);
  render(r.state);
  document.getElementById("verifier-result").innerHTML = "";
};

// Search input enter key
document.getElementById("search-input").addEventListener("keypress", e => {
  if (e.key === "Enter") doSearch();
});


// --------------------------------------------------------------------------- //
// Toast
// --------------------------------------------------------------------------- //

let _toastTimer = null;
function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  el.classList.add("toast-fade-in");
  if (_toastTimer) clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => {
    el.classList.add("hidden");
    el.classList.remove("toast-fade-in");
  }, 1800);
}


// --------------------------------------------------------------------------- //
// Util
// --------------------------------------------------------------------------- //

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, c => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]
  ));
}


// --------------------------------------------------------------------------- //
// Bootstrap
// --------------------------------------------------------------------------- //

(async function init() {
  const tasksResp = await API.tasks();
  const sel = document.getElementById("task-picker");
  sel.innerHTML = tasksResp.tasks
    .map(t => `<option value="${t}">${t}</option>`).join("");
  await document.getElementById("reset-btn").click();
})();
