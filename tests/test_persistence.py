"""Tests for checkpointing and resume."""

from __future__ import annotations

import json
import time

import pytest

from agentcore import Agent, Checkpoint, LLMResponse, MockLLM, Workflow
from agentcore.errors import CheckpointError, LLMError


def _answering_agent(name: str, answer: str) -> Agent:
    return Agent(name, name, MockLLM(responses=[LLMResponse(content=answer)]))


def test_save_and_load_round_trip(tmp_path):
    cp = Checkpoint(str(tmp_path / "cp.json"))
    assert cp.load_outputs() == {}  # nothing yet
    cp.save_outputs({"a": "hello", "b": "world"})
    assert cp.load_outputs() == {"a": "hello", "b": "world"}


def test_save_is_atomic_and_versioned(tmp_path):
    path = tmp_path / "cp.json"
    cp = Checkpoint(str(path))
    cp.save_outputs({"a": "1"})
    data = json.loads(path.read_text())
    assert data["version"] == 1
    assert data["outputs"] == {"a": "1"}


def test_corrupt_file_raises(tmp_path):
    path = tmp_path / "cp.json"
    path.write_text("{ not valid json")
    with pytest.raises(CheckpointError):
        Checkpoint(str(path)).load_outputs()


def test_wrong_version_raises(tmp_path):
    path = tmp_path / "cp.json"
    path.write_text(json.dumps({"version": 999, "outputs": {}}))
    with pytest.raises(CheckpointError):
        Checkpoint(str(path)).load_outputs()


def test_workflow_resumes_and_skips_completed_nodes(tmp_path):
    """The heart of resume: a node already in the checkpoint is NOT re-run."""
    cp = Checkpoint(str(tmp_path / "cp.json"))
    # Pre-seed the checkpoint as if 'researcher' already completed.
    cp.save_outputs({"researcher": "cached research"})

    # The researcher's MockLLM has NO scripted responses — so if the workflow
    # tried to run it, we'd get an LLMError. It must be skipped instead.
    researcher = Agent("researcher", "r", MockLLM(responses=[]))
    writer = _answering_agent("writer", "final report")

    wf = Workflow("resume")
    wf.add_agent(researcher, task="research")
    wf.add_agent(writer, task="write", depends_on=["researcher"])

    result = wf.run(checkpoint=cp)
    assert result.outputs["researcher"] == "cached research"  # from checkpoint
    assert result.final_output == "final report"
    # The writer received the cached research as context.
    assert "cached research" in writer.llm.calls[0][-1]["content"]


def test_checkpoint_written_after_each_node(tmp_path):
    cp = Checkpoint(str(tmp_path / "cp.json"))
    wf = Workflow("save")
    wf.add_agent(_answering_agent("a", "a-out"), task="t")
    wf.run(checkpoint=cp)
    # After the run, the checkpoint file holds the completed output.
    assert cp.load_outputs()["a"] == "a-out"


def test_clear_removes_file(tmp_path):
    cp = Checkpoint(str(tmp_path / "cp.json"))
    cp.save_outputs({"a": "1"})
    assert cp.exists()
    cp.clear()
    assert not cp.exists()


def test_parallel_failure_still_checkpoints_finished_siblings(tmp_path):
    """Regression: one failed node used to discard its siblings' finished work.

    `a_fails` fails at once; `b_ok` finishes afterwards. b's output was paid for,
    so it must reach the checkpoint before the error is re-raised.
    """
    cp = Checkpoint(str(tmp_path / "cp.json"))

    def fail(_messages):
        raise LLMError("boom")

    def slow_ok(_messages):
        time.sleep(0.2)
        return LLMResponse(content="sibling output")

    completed: list[str] = []
    wf = Workflow("parallel")
    wf.add_agent(Agent("a_fails", "r", MockLLM(responses=fail)), task="t")
    wf.add_agent(Agent("b_ok", "r", MockLLM(responses=slow_ok)), task="t")
    with pytest.raises(LLMError, match="boom"):
        wf.run(checkpoint=cp, on_node_complete=lambda name, _: completed.append(name))

    assert cp.load_outputs() == {"b_ok": "sibling output"}
    assert completed == ["b_ok"]

    # Resuming re-runs only the failed node. b_ok's MockLLM has no responses,
    # so the run would fail if b_ok were executed again.
    resumed = Workflow("parallel")
    resumed.add_agent(
        Agent("a_fails", "r", MockLLM(responses=[LLMResponse(content="fixed")])), task="t"
    )
    resumed.add_agent(Agent("b_ok", "r", MockLLM(responses=[])), task="t")
    result = resumed.run(checkpoint=cp)
    assert result.outputs == {"a_fails": "fixed", "b_ok": "sibling output"}
