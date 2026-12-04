"""Point every test at a small fixed opencode model catalog instead of the machine's own."""

from __future__ import annotations

import json

import pytest

_EFFORT_ALL = [{"type": "effort", "values": ["low", "medium", "high", "xhigh", "max"]}]
_BUDGET = [{"type": "toggle"}, {"type": "budget_tokens", "min": 1024}]

# Reasoning options as opencode's catalog lists them for a handful of models per provider.
FIXTURE_CATALOG = {
    "anthropic": {
        "models": {
            "claude-haiku-4-5": {"reasoning_options": _BUDGET},
            "claude-haiku-4-5-20251001": {"reasoning_options": _BUDGET},
            "claude-sonnet-4-6": {
                "reasoning_options": [
                    {"type": "toggle"},
                    {"type": "effort", "values": ["low", "medium", "high", "max"]},
                    {"type": "budget_tokens", "min": 1024},
                ]
            },
            "claude-opus-4-5": {
                "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high"]}]
            },
            "claude-sonnet-5-5": {"reasoning_options": _EFFORT_ALL},
            "claude-haiku-5-5": {"reasoning_options": [{"type": "toggle"}, *_EFFORT_ALL]},
            "claude-opus-5-5": {"reasoning_options": _EFFORT_ALL},
        }
    },
    "openai": {
        "models": {
            "gpt-4.1": {"reasoning": False},
            "gpt-5-nano": {
                "reasoning_options": [
                    {"type": "effort", "values": ["minimal", "low", "medium", "high"]}
                ]
            },
            "gpt-5.5": {
                "reasoning_options": [
                    {"type": "effort", "values": ["none", "low", "medium", "high", "xhigh"]}
                ]
            },
            "gpt-5.4-mini": {
                "reasoning_options": [
                    {"type": "effort", "values": ["none", "low", "medium", "high", "xhigh"]}
                ]
            },
        }
    },
    "google": {
        "models": {
            "gemini-3.1-pro-preview": {
                "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high"]}]
            },
            "gemini-2.5-pro": {
                "reasoning_options": [{"type": "budget_tokens", "min": 128, "max": 32768}]
            },
        }
    },
    "xai": {
        "models": {
            "grok-4.7": {
                "reasoning_options": [
                    {"type": "effort", "values": ["low", "medium", "high", "xhigh"]}
                ]
            },
        }
    },
}


@pytest.fixture(scope="session")
def fixture_catalog_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("opencode-catalog") / "models.json"
    path.write_text(json.dumps(FIXTURE_CATALOG))
    return path


@pytest.fixture(autouse=True)
def _fixture_catalog(monkeypatch, fixture_catalog_path):
    monkeypatch.setenv("OPENCODE_MODELS_PATH", str(fixture_catalog_path))
