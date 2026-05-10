"""DOM-action LLM agent.

Each turn the agent fetches a compact JSON view of the UI ("DOM
summary") and asks the model to pick ONE tool call. The 13 tools map
directly to backend mutations (search, add_to_cart, apply_coupon,
etc.) — same primitives the human's clicks produce.

Two backends, same loop:
- ``anthropic`` — Anthropic SDK with native ``tool_use`` blocks
- ``litellm``   — works with Together / OpenRouter / OpenAI / vLLM

Pick with ``--backend anthropic|litellm`` on the runner.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from agents.base import (
    GymClient, Step, Trajectory, new_trajectory, trajectory_to_step_dicts,
)


# --------------------------------------------------------------------------- #
# Tool schemas — what actions the LLM can take
# --------------------------------------------------------------------------- #

UI_TOOLS_OPENAI: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the catalog by free-text query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }}},
    {"type": "function", "function": {
        "name": "apply_filter",
        "description": "Apply filters to narrow the search results.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "max_price": {"type": "number"},
                "min_rating": {"type": "number"},
                "in_stock_only": {"type": "boolean"},
            }}}},
    {"type": "function", "function": {
        "name": "view_product",
        "description": "Open a product's detail page.",
        "parameters": {
            "type": "object",
            "properties": {"product_id": {"type": "string"}},
            "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "add_to_cart",
        "description": "Add a product to the shopping cart. "
                       "Fails if out-of-stock or quantity exceeds stock.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string"},
                "quantity": {"type": "integer", "minimum": 1},
            },
            "required": ["product_id", "quantity"]}}},
    {"type": "function", "function": {
        "name": "view_cart",
        "description": "Switch to the cart view.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "update_cart_qty",
        "description": "Update an item's quantity in the cart. "
                       "Setting quantity=0 removes the item.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string"},
                "quantity": {"type": "integer", "minimum": 0},
            },
            "required": ["product_id", "quantity"]}}},
    {"type": "function", "function": {
        "name": "remove_from_cart",
        "description": "Remove a product from the cart entirely.",
        "parameters": {
            "type": "object",
            "properties": {"product_id": {"type": "string"}},
            "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "start_checkout",
        "description": "Begin the checkout flow. Requires non-empty cart.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "select_address",
        "description": "Pick a saved shipping address by id.",
        "parameters": {
            "type": "object",
            "properties": {"address_id": {"type": "string"}},
            "required": ["address_id"]}}},
    {"type": "function", "function": {
        "name": "select_payment",
        "description": "Pick a saved payment method by id.",
        "parameters": {
            "type": "object",
            "properties": {"payment_id": {"type": "string"}},
            "required": ["payment_id"]}}},
    {"type": "function", "function": {
        "name": "apply_coupon",
        "description": "Apply a coupon code at checkout. Validates "
                       "expiration, category, and minimum purchase.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "place_order",
        "description": "Final-step: places the order. Requires cart, "
                       "address, and payment all selected.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "Submit the task as complete. The verifier runs next.",
        "parameters": {"type": "object", "properties": {}}}},
]

UI_TOOLS_ANTHROPIC: list[dict[str, Any]] = [
    {"name": t["function"]["name"],
     "description": t["function"]["description"],
     "input_schema": t["function"]["parameters"]}
    for t in UI_TOOLS_OPENAI
]


SYSTEM_PROMPT = """You are an experienced e-commerce shopping assistant operating a console.

Each turn you see a compact JSON snapshot of the dashboard plus the
task brief. Your job: read the brief carefully, look at the state, and
call ONE tool that makes progress toward the task. The system will run
your tool call and show you the new state.

Rules:
- Read the task brief carefully. Different tasks have different
  constraints (specific products, budgets, addresses, coupons).
- Inspect product details (price, rating, stock, category) before
  buying. Out-of-stock products cannot be added — skip them.
- For coupons: check the coupon's category restriction and expiration
  before applying. Wrong coupons are penalized.
- Address and payment must be SELECTED before place_order.
- For tasks with a budget, watch the SUBTOTAL (pre-tax). The task
  budget refers to subtotal, not total.
- One tool call per turn. After each call you see the new state.
- When you've completed the task, call finish (NOT before placing the
  order).
- Don't loop — if you've done what the brief asks, finish.
"""


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

class DOMAgent:
    """LLM agent that picks one tool per turn from a compact DOM view."""

    def __init__(
        self,
        backend: str = "anthropic",
        model: str | None = None,
        max_steps: int = 20,
        verbose: bool = True,
    ):
        self.backend = backend
        self.model = model or self._default_model(backend)
        self.max_steps = max_steps
        self.verbose = verbose
        self._messages: list[dict[str, Any]] = []
        self._client = self._build_client()

    @staticmethod
    def _default_model(backend: str) -> str:
        if backend == "anthropic":
            return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
        return os.getenv("LITELLM_MODEL", "openai/gpt-4o-mini")

    def _build_client(self):
        if self.backend == "anthropic":
            from anthropic import Anthropic
            return Anthropic()           # picks up ANTHROPIC_API_KEY
        import litellm                    # noqa: F401
        return None

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def run(self, gym: GymClient, task_id: str, seed: int) -> Trajectory:
        reset_resp = gym.reset(task_id, seed)
        traj = new_trajectory(
            task_id=task_id, seed=seed,
            agent_name=f"dom_agent[{self.backend}/{self.model}]",
        )
        traj.initial_state = reset_resp["state"]

        self._messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        try:
            for _ in range(self.max_steps):
                if gym.state().get("finished"):
                    break

                dom = gym.dom_summary()
                user_turn = self._format_observation(dom)
                self._messages.append({"role": "user", "content": user_turn})

                started = time.time()
                tool_call, raw, reasoning, tin, tout = self._ask_model()
                latency_ms = (time.time() - started) * 1000.0

                if tool_call is None:
                    # Treat as finish.
                    if self.verbose:
                        print(f"[dom_agent] no tool call; raw={raw[:200]!r}")
                    resp = gym.finish()
                    traj.steps.append(Step(
                        step_idx=len(traj.steps), action_kind="finish",
                        action_args={},
                        server_result=resp.get("result", {}),
                        state_after=resp.get("state", {}),
                        reasoning=reasoning, raw_model_output=raw,
                        latency_ms=latency_ms,
                        tokens_in=tin, tokens_out=tout,
                    ))
                    break

                kind = tool_call["name"]
                args = tool_call.get("arguments", {}) or {}
                if self.verbose:
                    print(f"[dom_agent] step {len(traj.steps)}: "
                          f"{kind}({json.dumps(args)})")

                resp = gym.apply(kind, args)
                traj.steps.append(Step(
                    step_idx=len(traj.steps), action_kind=kind,
                    action_args=args,
                    server_result=resp.get("result", {}),
                    state_after=resp.get("state", {}),
                    reasoning=reasoning, raw_model_output=raw,
                    latency_ms=latency_ms,
                    tokens_in=tin, tokens_out=tout,
                ))

                tool_result_msg = json.dumps({
                    "ok": resp.get("ok", True),
                    "result": resp.get("result", {}),
                })
                self._append_tool_result(tool_call, tool_result_msg)

                if kind == "finish":
                    break
        except Exception as e:
            traj.error = f"{type(e).__name__}: {e}"

        traj.final_state = gym.state()
        traj.verifier_result = gym.verify(
            trajectory_steps=trajectory_to_step_dicts(traj),
        )["verifier"]
        traj.finished_at = time.time()
        return traj

    # ------------------------------------------------------------------ #
    # Backend-specific bits
    # ------------------------------------------------------------------ #
    def _format_observation(self, dom: dict[str, Any]) -> str:
        return (
            "Current dashboard state:\n```json\n"
            f"{json.dumps(dom, indent=2, default=str)[:9000]}\n```\n"
            "Pick one tool call to make progress."
        )

    def _ask_model(self) -> tuple[dict[str, Any] | None, str, str, int | None, int | None]:
        if self.backend == "anthropic":
            return self._ask_anthropic()
        return self._ask_litellm()

    def _ask_anthropic(self):
        sys_msg = self._messages[0]["content"]
        msgs = [m for m in self._messages[1:]]
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=sys_msg,
            tools=UI_TOOLS_ANTHROPIC,
            messages=msgs,
        )
        text_parts, tool_call, tool_use_id = [], None, None
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use" and tool_call is None:
                tool_call = {"name": block.name,
                             "arguments": dict(block.input or {})}
                tool_use_id = block.id

        self._messages.append({
            "role": "assistant",
            "content": [
                *([{"type": "text", "text": "\n".join(text_parts)}]
                  if text_parts else []),
                *([{"type": "tool_use", "id": tool_use_id,
                    "name": tool_call["name"], "input": tool_call["arguments"]}]
                  if tool_call else []),
            ],
            "_tool_use_id": tool_use_id,
        })
        raw = "\n".join(text_parts)
        tin = getattr(resp.usage, "input_tokens", None)
        tout = getattr(resp.usage, "output_tokens", None)
        return tool_call, raw, raw, tin, tout

    def _ask_litellm(self):
        import litellm
        resp = litellm.completion(
            model=self.model,
            messages=self._messages,
            tools=UI_TOOLS_OPENAI,
            tool_choice="auto",
        )
        choice = resp.choices[0].message
        raw = (choice.content or "")
        tool_call = None
        if getattr(choice, "tool_calls", None):
            tc = choice.tool_calls[0]
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_call = {"name": tc.function.name, "arguments": args}
            self._messages.append({
                "role": "assistant", "content": raw,
                "tool_calls": [{
                    "id": tc.id, "type": "function",
                    "function": {"name": tc.function.name,
                                 "arguments": tc.function.arguments},
                }],
            })
        else:
            self._messages.append({"role": "assistant", "content": raw})

        tin = getattr(resp, "usage", None)
        tin_v = getattr(tin, "prompt_tokens", None) if tin else None
        tout_v = getattr(tin, "completion_tokens", None) if tin else None
        return tool_call, raw, raw, tin_v, tout_v

    def _append_tool_result(self, tool_call: dict[str, Any],
                            result: str) -> None:
        if self.backend == "anthropic":
            tool_use_id = self._messages[-1].get("_tool_use_id")
            self._messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": result,
                }],
            })
        else:
            self._messages.append({
                "role": "tool", "tool_call_id": "x",
                "name": tool_call["name"], "content": result,
            })
