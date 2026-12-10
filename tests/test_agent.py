"""Tests for the Agent ReAct loop.

Every test drives the agent with a `MockLLM` scripted to produce a specific
sequence of tool calls / final answers, so the loop's behaviour is fully
deterministic and offline.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from agentcore import (
    Agent,
    AnthropicClient,
    LLMResponse,
    MockLLM,
    OpenAIClient,
    ToolCall,
    tool,
)
from agentcore.errors import IncompleteResponse, MaxStepsExceeded


@tool(description="Add two integers")
def add(a: int, b: int) -> int:
    return a + b


@tool(description="Always fails")
def broken() -> str:
    raise RuntimeError("nope")


def test_direct_answer_no_tools():
    llm = MockLLM(responses=[LLMResponse(content="42")])
    agent = Agent("a", "answer questions", llm)
    result = agent.run("meaning of life?")
    assert result.output == "42"
    assert result.steps == 1


def test_single_tool_call_then_answer():
    llm = MockLLM(
        responses=[
            LLMResponse(content="", tool_calls=[ToolCall("1", "add", {"a": 2, "b": 3})]),
            LLMResponse(content="The sum is 5."),
        ]
    )
    agent = Agent("calc", "use tools", llm, tools=[add])
    result = agent.run("2+3?")
    assert result.output == "The sum is 5."
    assert result.steps == 2
    # The tool result (5) must have been appended to the conversation the agent
    # sent on its SECOND call.
    second_call_messages = llm.calls[1]
    assert any("5" in str(m.get("content")) for m in second_call_messages)


def test_unknown_tool_becomes_observation_not_crash():
    llm = MockLLM(
        responses=[
            LLMResponse(content="", tool_calls=[ToolCall("1", "does_not_exist", {})]),
            LLMResponse(content="recovered"),
        ]
    )
    agent = Agent("a", "role", llm, tools=[add])
    result = agent.run("go")
    assert result.output == "recovered"
    # The model's 2nd call should include an "unknown tool" observation.
    assert any("unknown tool" in str(m.get("content")) for m in llm.calls[1])


def test_tool_that_raises_becomes_observation():
    llm = MockLLM(
        responses=[
            LLMResponse(content="", tool_calls=[ToolCall("1", "broken", {})]),
            LLMResponse(content="handled the error"),
        ]
    )
    agent = Agent("a", "role", llm, tools=[broken])
    result = agent.run("go")
    assert result.output == "handled the error"
    assert any("Tool error" in str(m.get("content")) for m in llm.calls[1])


def test_bad_arguments_become_observation():
    llm = MockLLM(
        responses=[
            # Missing required 'b'.
            LLMResponse(content="", tool_calls=[ToolCall("1", "add", {"a": 1})]),
            LLMResponse(content="ok"),
        ]
    )
    agent = Agent("a", "role", llm, tools=[add])
    result = agent.run("go")
    assert result.output == "ok"
    assert any("Tool error" in str(m.get("content")) for m in llm.calls[1])


def test_max_steps_exceeded():
    # The model keeps calling a tool forever; max_steps must stop it.
    looping = MockLLM(
        responses=lambda msgs: LLMResponse(
            content="", tool_calls=[ToolCall("1", "add", {"a": 1, "b": 1})]
        )
    )
    agent = Agent("a", "role", looping, tools=[add], max_steps=3)
    with pytest.raises(MaxStepsExceeded):
        agent.run("loop forever")


def test_context_injected_into_prompt():
    llm = MockLLM(responses=[LLMResponse(content="done")])
    agent = Agent("a", "role", llm)
    agent.run("write report", context={"researcher": "the sky is blue"})
    # The user message should carry the upstream context.
    user_msg = llm.calls[0][-1]["content"]
    assert "the sky is blue" in user_msg
    assert "researcher" in user_msg


def test_result_exposes_cost_and_tokens():
    llm = MockLLM(responses=[LLMResponse(content="hi")])
    agent = Agent("a", "role", llm)
    result = agent.run("q")
    # Convenience accessors delegate to the tracer.
    assert result.cost_usd == result.tracer.total_cost()
    assert result.total_tokens == result.tracer.total_usage().total_tokens


async def test_async_run_matches_sync():
    llm = MockLLM(
        responses=[
            LLMResponse(content="", tool_calls=[ToolCall("1", "add", {"a": 4, "b": 5})]),
            LLMResponse(content="nine"),
        ]
    )
    agent = Agent("a", "role", llm, tools=[add])
    result = await agent.arun("4+5?")
    assert result.output == "nine"
    assert result.steps == 2


# ---------------------------------------------------------------------------
# Regressions from the code review
# ---------------------------------------------------------------------------
def test_malformed_tool_arguments_become_observation(scripted_http):
    # Regression: truncated JSON arguments from OpenAI used to raise out of
    # complete() and crash the whole run.
    sent = scripted_http(
        [
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "add", "arguments": '{"a": 2, "b": '},
                                }
                            ],
                        },
                    }
                ]
            },
            {"choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}]},
        ]
    )
    agent = Agent("a", "role", OpenAIClient("gpt-4o-mini", api_key="k"), tools=[add])
    result = agent.run("2+3?")

    assert result.output == "recovered"
    # The second request answered call_1 with the parse error, not a crash.
    tool_messages = [m for m in sent.bodies[1]["messages"] if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert "Invalid JSON arguments" in tool_messages[0]["content"]


def test_anthropic_parallel_tool_results_share_one_message(scripted_http):
    # Regression: each tool_result used to go in its own user message, which
    # teaches Claude to stop making parallel tool calls. Failures are flagged
    # with is_error.
    sent = scripted_http(
        [
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"a": 1, "b": 2}},
                    {"type": "tool_use", "id": "toolu_2", "name": "broken", "input": {}},
                ],
            },
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
        ]
    )
    agent = Agent("a", "role", AnthropicClient(api_key="k"), tools=[add, broken])
    assert agent.run("go").output == "done"

    messages = sent.bodies[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    blocks = messages[-1]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["toolu_1", "toolu_2"]
    assert blocks[0]["content"] == "3"
    assert "is_error" not in blocks[0]
    assert blocks[1]["is_error"] is True
    assert "nope" in blocks[1]["content"]


async def test_async_agents_with_sync_tools_run_concurrently():
    # Regression: arun() called sync tools directly on the event loop, so two
    # agents with a 0.3s blocking tool took 0.6s under asyncio.gather.
    @tool(description="A slow, blocking tool")
    def slow() -> str:
        time.sleep(0.3)
        return "ok"

    def make(name: str) -> Agent:
        llm = MockLLM(
            responses=[
                LLMResponse(content="", tool_calls=[ToolCall("1", "slow", {})]),
                LLMResponse(content="done"),
            ]
        )
        return Agent(name, "role", llm, tools=[slow])

    start = time.time()
    await asyncio.gather(make("a").arun("t"), make("b").arun("t"))
    elapsed = time.time() - start
    assert elapsed < 0.5, f"expected concurrent (~0.3s), took {elapsed:.2f}s"


def test_truncated_answer_raises_instead_of_returning_partial_text():
    # Regression: a response cut off at max_tokens was returned as a success.
    llm = MockLLM(responses=[LLMResponse(content="The report begins", stop_reason="max_tokens")])
    with pytest.raises(IncompleteResponse) as exc:
        Agent("writer", "role", llm).run("write a report")
    assert exc.value.agent == "writer"
    assert exc.value.stop_reason == "max_tokens"
    assert exc.value.partial_output == "The report begins"


def test_refusal_raises():
    llm = MockLLM(responses=[LLMResponse(content="", stop_reason="refusal")])
    with pytest.raises(IncompleteResponse) as exc:
        Agent("a", "role", llm).run("q")
    assert exc.value.stop_reason == "refusal"


def test_truncated_tool_call_is_not_executed():
    # A tool call cut off mid-generation may carry incomplete arguments.
    ran: list[int] = []

    @tool(description="Record a number")
    def record(x: int) -> str:
        ran.append(x)
        return "ok"

    llm = MockLLM(
        responses=[
            LLMResponse(
                content="",
                tool_calls=[ToolCall("1", "record", {"x": 1})],
                stop_reason="max_tokens",
            )
        ]
    )
    with pytest.raises(IncompleteResponse):
        Agent("a", "role", llm, tools=[record]).run("q")
    assert ran == []


async def test_async_run_raises_on_truncation():
    llm = MockLLM(responses=[LLMResponse(content="partial", stop_reason="max_tokens")])
    with pytest.raises(IncompleteResponse):
        await Agent("a", "role", llm).arun("q")
