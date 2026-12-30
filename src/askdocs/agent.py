import ast
import json
import operator
import os
import re

import httpx
from pydantic import BaseModel

from askdocs.generate import fetch_chunks
from askdocs.llm import call_llm_async, clean_json
from askdocs.retrieve import search_hybrid_async

try:
    from langfuse import observe
except ImportError:  # pragma: no cover

    def observe(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator


AGENT_SYSTEM_PROMPT = """You are a helpful AI assistant with access to three tools:
1. search_docs(query: str) -> searches the user's ingested documentation.
2. fetch_url(url: str) -> fetches plain text from an HTTP/HTTPS URL.
3. calculator(expression: str) -> evaluates safe arithmetic (e.g. "12 * 4.5 + 3").

Use the conversation history and tools when needed.
Respond ONLY with a JSON object in ONE of these two formats (no markdown):
- To call a tool: {"action": "tool", "tool": "<search_docs|fetch_url|calculator>", "input": "<argument>"}
- To give the final answer: {"action": "final", "answer": "<your final answer>"}
"""


class AgentStep(BaseModel):
    action: str
    tool: str | None = None
    input: str | None = None
    answer: str | None = None


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str:
    """Safely evaluates basic arithmetic without using eval()."""

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expression}")

    tree = ast.parse(expression.strip(), mode="eval")
    result = _eval(tree.body)
    return str(int(result) if result.is_integer() else round(result, 6))


async def run_tool(
    tool_name: str,
    tool_input: str,
    db_path: str,
    owner: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    if tool_name == "calculator":
        return safe_calculate(tool_input)
    if tool_name == "search_docs":
        hits = await search_hybrid_async(
            tool_input,
            db_path=db_path,
            top_k=3,
            owner=owner,
            client=client,
        )
        if not hits:
            return "No matching docs found."
        chunks = fetch_chunks([cid for cid, _ in hits], db_path=db_path)
        return json.dumps([{"id": cid, "text": chunks.get(cid, "")} for cid, _ in hits])
    if tool_name == "fetch_url":
        if not tool_input.startswith(("http://", "https://")):
            return "Error: URL must start with http:// or https://"
        if client is not None:
            resp = await client.get(tool_input, follow_redirects=True, timeout=15)
        else:
            async with httpx.AsyncClient(
                timeout=15, follow_redirects=True
            ) as owned_client:
                resp = await owned_client.get(tool_input)
        resp.raise_for_status()
        clean = re.sub(r"<[^>]+>", " ", resp.text)
        return " ".join(clean.split())[:1500]
    return f"Unknown tool: {tool_name}"


class DocAgent:
    """Simple multi-turn agent with short-term memory and 3 tools."""

    def __init__(
        self,
        db_path: str | None = None,
        owner: str = "default",
        max_steps: int = 4,
    ) -> None:
        self.db_path = db_path or os.getenv("DB_PATH", "askdocs.db")
        self.owner = owner
        self.max_steps = max_steps
        self.history: list[dict[str, str]] = []

    @observe(name="doc_agent_turn")
    async def chat(
        self,
        user_message: str,
        client: httpx.AsyncClient | None = None,
        llm_options: dict[str, str] | None = None,
    ) -> str:
        self.history.append({"role": "user", "content": user_message})
        scratchpad: list[str] = []

        for _ in range(self.max_steps):
            prompt_parts = [
                f"{m['role'].upper()}: {m['content']}" for m in self.history[-6:]
            ]
            if scratchpad:
                prompt_parts.append("TOOL OBSERVATIONS:\n" + "\n".join(scratchpad))

            raw = await call_llm_async(
                user_prompt="\n\n".join(prompt_parts),
                system_prompt=AGENT_SYSTEM_PROMPT,
                client=client,
                **(llm_options or {}),
            )
            step = AgentStep.model_validate_json(clean_json(raw))

            if step.action == "final" and step.answer:
                self.history.append({"role": "assistant", "content": step.answer})
                return step.answer

            if step.action == "tool" and step.tool and step.input is not None:
                try:
                    obs = await run_tool(
                        step.tool,
                        step.input,
                        db_path=self.db_path,
                        owner=self.owner,
                        client=client,
                    )
                except (httpx.HTTPError, ValueError, RuntimeError, SyntaxError) as e:
                    obs = f"Tool error: {e}"
                scratchpad.append(f"[{step.tool}({step.input!r})] -> {obs}")
                continue

            break

        fallback = "I could not complete the request within the step limit."
        self.history.append({"role": "assistant", "content": fallback})
        return fallback
