import asyncio
import json

from askdocs import agent, retrieve
from askdocs.agent import DocAgent, safe_calculate
from askdocs.embed import fake_embed_async
from askdocs.ingest import ingest_folder_async


def test_safe_calculate():
    assert safe_calculate("12 * 4 + 2") == "50"
    assert safe_calculate("(10 + 5) / 2") == "7.5"


def test_agent_uses_calculator_and_remembers_history(tmp_path, monkeypatch):
    db_file = tmp_path / "agent.db"
    calls = []

    async def fake_llm(user_prompt: str, system_prompt: str, **kwargs) -> str:
        calls.append(user_prompt)
        if len(calls) == 1:
            return json.dumps(
                {"action": "tool", "tool": "calculator", "input": "25 * 4"}
            )
        if len(calls) == 2:
            assert "100" in user_prompt
            return json.dumps(
                {"action": "final", "answer": "25 multiplied by 4 is 100."}
            )
        assert "25 multiplied by 4 is 100." in user_prompt
        return json.dumps({"action": "final", "answer": "The previous result was 100."})

    monkeypatch.setattr(agent, "call_llm_async", fake_llm)

    bot = DocAgent(db_path=str(db_file), owner="alice")
    ans1 = asyncio.run(bot.chat("What is 25 * 4?"))
    assert ans1 == "25 multiplied by 4 is 100."

    ans2 = asyncio.run(bot.chat("What was my previous result?"))
    assert ans2 == "The previous result was 100."


def test_agent_search_docs_tool(tmp_path, monkeypatch):
    (tmp_path / "ssl.md").write_text(
        "Disable SSL verification with verify=False.", encoding="utf-8"
    )
    db_file = tmp_path / "agent.db"
    asyncio.run(
        ingest_folder_async(
            folder=tmp_path,
            db_path=db_file,
            embed_fn=fake_embed_async,
            owner="alice",
        )
    )

    async def fake_search_hybrid(query: str, **kwargs) -> list[tuple[str, float]]:
        return await retrieve.search_hybrid_async(
            query, embed_fn=fake_embed_async, **kwargs
        )

    monkeypatch.setattr(agent, "search_hybrid_async", fake_search_hybrid)

    step = 0

    async def fake_llm(user_prompt: str, system_prompt: str, **kwargs) -> str:
        nonlocal step
        step += 1
        if step == 1:
            return json.dumps(
                {"action": "tool", "tool": "search_docs", "input": "SSL verification"}
            )
        assert "alice:ssl.md#0" in user_prompt
        return json.dumps({"action": "final", "answer": "Use verify=False."})

    monkeypatch.setattr(agent, "call_llm_async", fake_llm)

    bot = DocAgent(db_path=str(db_file), owner="alice")
    ans = asyncio.run(bot.chat("How do I disable SSL?"))
    assert ans == "Use verify=False."
