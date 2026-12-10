"""Shared test fixtures."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest


@dataclass
class ScriptedHTTP:
    """What a `scripted_http` fake recorded: request bodies and client settings."""

    bodies: list[dict[str, Any]] = field(default_factory=list)
    client_kwargs: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def scripted_http(monkeypatch):
    """Replace `httpx.Client` with a fake that returns canned JSON responses.

    Usage: ``sent = scripted_http([response_json_1, response_json_2])``. Each
    POST returns the next response; ``sent.bodies`` holds a deep copy of every
    request body (the agent keeps mutating its message list after the call, so
    a plain reference would show the final state, not what was sent).
    """

    def install(responses: list[dict[str, Any]]) -> ScriptedHTTP:
        sent = ScriptedHTTP()
        queue = list(responses)

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any):
                sent.client_kwargs.append(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *exc: Any) -> bool:
                return False

            def post(self, url: str, headers: dict[str, str], json: dict[str, Any]):
                sent.bodies.append(copy.deepcopy(json))
                return httpx.Response(200, json=queue.pop(0), request=httpx.Request("POST", url))

        monkeypatch.setattr(httpx, "Client", _FakeClient)
        return sent

    return install
