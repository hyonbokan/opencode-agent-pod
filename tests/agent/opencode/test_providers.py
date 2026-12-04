"""Unit tests for opencode provider/model mapping and daemon environment construction.
No opencode invocation, no network — pure mapping."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from agent.models import ReasoningEffort
from agent.opencode.catalog import (
    AnthropicModels,
    GeminiModels,
    GrokModels,
    ModelCatalogError,
    OpenAIModels,
    catalog_effort_levels,
    models_catalog_path,
)
from agent.opencode.providers import (
    DUMMY_PROXY_KEY,
    CustomModel,
    CustomProvider,
    build_daemon_env,
    build_provider_config,
    format_schema,
    load_custom_providers,
    provider_of,
    to_opencode_model,
    to_opencode_variant,
)


@pytest.mark.parametrize(
    "given,expected",
    [
        # Bare id -> provider resolved from the registry, mapped to opencode's segment. Gemini
        # and Grok exercise the segment remap (enum says gemini/grok, opencode wants google/xai).
        (AnthropicModels.CLAUDE_SONNET_5_5, f"anthropic/{AnthropicModels.CLAUDE_SONNET_5_5}"),
        (GeminiModels.GEMINI_4_HYDROGEN, f"google/{GeminiModels.GEMINI_4_HYDROGEN}"),
        (GrokModels.GROK_4_7, f"xai/{GrokModels.GROK_4_7}"),
        (OpenAIModels.GPT_6_2_SOL, "openai/gpt-6.2-sol"),
        # OpenAI dated snapshots are stripped to the base id opencode's registry knows.
        ("gpt-5.4-mini-2026-03-17", "openai/gpt-5.4-mini"),
        # Anthropic's compact -YYYYMMDD date is a different shape: left intact (registered as-is).
        ("claude-haiku-4-5-20251001", "anthropic/claude-haiku-4-5-20251001"),
        # Already-qualified ids pass through untouched (the escape hatch for unlisted models).
        ("anthropic/claude-haiku-4-5", "anthropic/claude-haiku-4-5"),
        ("openrouter/some-new-model", "openrouter/some-new-model"),
    ],
)
def test_to_opencode_model(given, expected):
    assert to_opencode_model(given) == expected


def test_to_opencode_model_rejects_unknown_bare_id():
    """A bare id no provider owns must fail fast, not silently route to a default provider."""
    with pytest.raises(ValueError):
        to_opencode_model("totally-made-up-model")
    with pytest.raises(ValueError):
        to_opencode_model("openchat-7b")  # starts with "o", but no digit follows


@pytest.mark.parametrize(
    "given,expected",
    [
        ("claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ("claude-haiku-5-5", "anthropic/claude-haiku-5-5"),
        ("claude-opus-5-5", "anthropic/claude-opus-5-5"),
        # Unlisted ids resolve by family prefix.
        ("claude-sonnet-9", "anthropic/claude-sonnet-9"),
        ("gpt-7-2027-01-01", "openai/gpt-7"),
        ("o5-mini", "openai/o5-mini"),
        ("gemini-9-pro", "google/gemini-9-pro"),
        ("grok-9", "xai/grok-9"),
    ],
)
def test_to_opencode_model_resolves_by_prefix(given, expected):
    assert to_opencode_model(given) == expected


def test_provider_of():
    assert provider_of("anthropic/claude-sonnet-4-6") == "anthropic"
    assert provider_of("openai/gpt-5") == "openai"


def test_build_daemon_env_aliases_every_provider_key():
    # A daemon serves any provider, so the Gemini alias is applied regardless of which model runs.
    env = build_daemon_env({"GEMINI_API_KEY": "gk", "OPENAI_API_KEY": "ok"})
    assert env["GOOGLE_GENERATIVE_AI_API_KEY"] == "gk"
    assert env["OPENAI_API_KEY"] == "ok"


def test_build_daemon_env_prefers_direct_key_and_invents_nothing():
    env = build_daemon_env({"GOOGLE_GENERATIVE_AI_API_KEY": "direct", "GEMINI_API_KEY": "source"})
    assert env["GOOGLE_GENERATIVE_AI_API_KEY"] == "direct"  # direct key wins, not overwritten
    # No source anywhere -> the aliased var is not conjured into existence.
    assert "GOOGLE_GENERATIVE_AI_API_KEY" not in build_daemon_env({"OPENAI_API_KEY": "ok"})


@pytest.mark.parametrize(
    "effort,model,expected",
    [
        # Anthropic gets every level its catalog entry lists, by name.
        (ReasoningEffort.LOW, "anthropic/claude-sonnet-5-5", "low"),
        (ReasoningEffort.MEDIUM, "anthropic/claude-sonnet-5-5", "medium"),
        (ReasoningEffort.HIGH, "anthropic/claude-sonnet-5-5", "high"),
        (ReasoningEffort.XHIGH, "anthropic/claude-sonnet-5-5", "xhigh"),
        (ReasoningEffort.MAX, "anthropic/claude-sonnet-5-5", "max"),
        # A level the model lacks drops to the strongest one below it.
        (ReasoningEffort.XHIGH, "anthropic/claude-sonnet-4-6", "high"),
        (ReasoningEffort.MAX, "anthropic/claude-opus-4-5", "high"),
        # A thinking-budget model has only high and max; nothing lower exists, so the default runs.
        (ReasoningEffort.LOW, "anthropic/claude-haiku-4-5", None),
        (ReasoningEffort.MEDIUM, "anthropic/claude-haiku-4-5", None),
        (ReasoningEffort.HIGH, "anthropic/claude-haiku-4-5", "high"),
        (ReasoningEffort.MAX, "anthropic/claude-haiku-4-5", "max"),
        # OpenAI likewise: xhigh only where the catalog lists it.
        (ReasoningEffort.LOW, "openai/gpt-5-nano", "low"),
        (ReasoningEffort.MAX, "openai/gpt-5-nano", "high"),
        (ReasoningEffort.XHIGH, "openai/gpt-5.5", "xhigh"),
        (ReasoningEffort.MAX, "openai/gpt-5.5", "xhigh"),
        (ReasoningEffort.MAX, "openai/gpt-5.4-mini", "xhigh"),
        # "none" switches reasoning off, so it is never picked for a requested level.
        (ReasoningEffort.LOW, "openai/gpt-5.5", "low"),
        # A model with no reasoning levels runs at its default.
        (ReasoningEffort.MEDIUM, "openai/gpt-4.1", None),
        # Other catalog providers stop at high, even where the catalog lists more.
        (ReasoningEffort.MEDIUM, "google/gemini-3.1-pro-preview", "medium"),
        (ReasoningEffort.MAX, "google/gemini-3.1-pro-preview", "high"),
        (ReasoningEffort.MAX, "google/gemini-2.5-pro", "high"),
        (ReasoningEffort.XHIGH, "xai/grok-4.7", "high"),
        (ReasoningEffort.LOW, "xai/grok-4.7", "low"),
        # No effort requested -> no variant, on any provider.
        (None, "openai/gpt-5-nano", None),
        (None, "anthropic/claude-haiku-4-5", None),
        # A custom (non-catalog) provider that declares no reasoning levels gets no variant: a
        # strict OpenAI-compatible endpoint may reject an unexpected param.
        (ReasoningEffort.MEDIUM, "vllm/local-model", None),
        (ReasoningEffort.MAX, "vllm/local-model", None),
    ],
)
def test_to_opencode_variant(effort, model, expected):
    assert to_opencode_variant(effort, model) == expected


def test_variant_for_a_model_the_catalog_lacks_raises():
    with pytest.raises(ModelCatalogError, match="does not list anthropic/claude-made-up"):
        to_opencode_variant(ReasoningEffort.HIGH, "anthropic/claude-made-up")


def test_variant_without_a_catalog_file_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENCODE_MODELS_PATH", str(tmp_path / "absent.json"))
    with pytest.raises(ModelCatalogError, match="missing"):
        to_opencode_variant(ReasoningEffort.HIGH, "anthropic/claude-sonnet-5-5")


def test_variant_with_an_unreadable_catalog_raises(monkeypatch, tmp_path):
    broken = tmp_path / "models.json"
    broken.write_text("{not json")
    monkeypatch.setenv("OPENCODE_MODELS_PATH", str(broken))
    with pytest.raises(ModelCatalogError, match="unreadable"):
        to_opencode_variant(ReasoningEffort.HIGH, "anthropic/claude-sonnet-5-5")


def test_catalog_path_follows_opencode_cache_dir(tmp_path):
    assert models_catalog_path({"OPENCODE_MODELS_PATH": "/x/m.json"}) == Path("/x/m.json")
    assert models_catalog_path({"XDG_CACHE_HOME": str(tmp_path)}) == (
        tmp_path / "opencode" / "models.json"
    )


def test_catalog_is_reread_when_the_file_changes(monkeypatch, tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"anthropic": {"models": {"m": {"reasoning_options": []}}}}))
    monkeypatch.setenv("OPENCODE_MODELS_PATH", str(path))
    assert catalog_effort_levels("anthropic", "m") == ()
    effort = {"type": "effort", "values": ["low", "high"]}
    path.write_text(json.dumps({"anthropic": {"models": {"m": {"reasoning_options": [effort]}}}}))
    os.utime(path, (1, 1))  # a distinct mtime, however fast the rewrite was
    assert catalog_effort_levels("anthropic", "m") == ("low", "high")


def test_load_custom_providers_parses_env_json_and_defaults_empty():
    assert load_custom_providers({}) == []
    assert load_custom_providers({"AGENT_CUSTOM_PROVIDERS": "  "}) == []
    providers = load_custom_providers(
        {
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [{"name": "vllm", "base_url": "http://h:8000/v1", "models": ["local-model"]}]
            )
        }
    )
    assert len(providers) == 1
    assert providers[0].name == "vllm"
    assert providers[0].npm == "@ai-sdk/openai-compatible"  # default


def test_build_provider_config_shapes_opencode_config_and_resolves_key_from_env():
    providers = [
        CustomProvider.model_validate(
            {
                "name": "vllm",
                "base_url": "http://h:8000/v1",
                "models": ["local-model", "gemma"],
                "api_key_env": "VLLM_KEY",
            }
        )
    ]
    config = build_provider_config(providers, {"VLLM_KEY": "secret"})
    assert config is not None
    entry = config["provider"]["vllm"]
    assert entry["npm"] == "@ai-sdk/openai-compatible"
    assert entry["options"] == {"baseURL": "http://h:8000/v1", "apiKey": "secret"}
    assert set(entry["models"]) == {"local-model", "gemma"}


def test_build_provider_config_omits_apikey_when_none_and_returns_none_when_empty():
    assert build_provider_config([], {}) is None
    # No env var value and no literal -> no apiKey emitted (a keyless local endpoint is valid).
    config = build_provider_config(
        [
            CustomProvider(
                name="vllm",
                base_url="http://h/v1",
                models=[CustomModel(id="m")],
                api_key_env="MISSING",
            )
        ],
        {},
    )
    assert config is not None
    assert "apiKey" not in config["provider"]["vllm"]["options"]


def test_build_daemon_env_injects_custom_provider_config():
    env = build_daemon_env(
        {
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [{"name": "vllm", "base_url": "http://h:8000/v1", "models": ["local-model"]}]
            )
        }
    )
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert config["provider"]["vllm"]["options"]["baseURL"] == "http://h:8000/v1"
    assert "local-model" in config["provider"]["vllm"]["models"]


def test_build_daemon_env_leaves_config_content_alone_when_no_custom_providers_or_when_explicit():
    # No custom providers declared -> the daemon config content is not conjured into existence.
    assert "OPENCODE_CONFIG_CONTENT" not in build_daemon_env({"OPENAI_API_KEY": "ok"})
    # An explicit config content is authoritative and never overwritten by the compiled one.
    env = build_daemon_env(
        {
            "OPENCODE_CONFIG_CONTENT": '{"explicit": true}',
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [{"name": "vllm", "base_url": "http://h/v1", "models": ["m"]}]
            ),
        }
    )
    assert env["OPENCODE_CONFIG_CONTENT"] == '{"explicit": true}'


def test_build_daemon_env_strips_real_keys_and_routes_through_the_proxy():
    # With a proxy URL set, no real key survives in the daemon env, and every keyed provider is
    # pointed at the proxy with the dummy key instead.
    env = build_daemon_env(
        {
            "AGENT_KEY_PROXY_URL": "http://127.0.0.1:9",
            "ANTHROPIC_API_KEY": "secret-anthropic",
            "GEMINI_API_KEY": "secret-gemini",
        }
    )
    assert "ANTHROPIC_API_KEY" not in env
    assert "GEMINI_API_KEY" not in env
    assert "GOOGLE_GENERATIVE_AI_API_KEY" not in env
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]
    assert config["anthropic"]["options"]["baseURL"] == "http://127.0.0.1:9/anthropic"
    assert config["google"]["options"]["baseURL"] == "http://127.0.0.1:9/google"
    assert config["anthropic"]["options"]["apiKey"] == DUMMY_PROXY_KEY
    assert "secret-anthropic" not in json.dumps(config)  # the real key is nowhere in the config
    assert "openai" not in config  # no OpenAI key present, so it is not routed


def test_build_daemon_env_routes_custom_providers_through_the_proxy_too():
    env = build_daemon_env(
        {
            "AGENT_KEY_PROXY_URL": "http://127.0.0.1:9",
            "VLLM_KEY": "secret-vllm",
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [
                    {
                        "name": "vllm",
                        "base_url": "http://h:8000/v1",
                        "models": ["local-model"],
                        "api_key_env": "VLLM_KEY",
                    }
                ]
            ),
        }
    )
    entry = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["vllm"]
    assert entry["options"]["baseURL"] == "http://127.0.0.1:9/vllm"  # proxy, not the real base_url
    assert entry["options"]["apiKey"] == DUMMY_PROXY_KEY
    assert "secret-vllm" not in json.dumps(entry)


@pytest.mark.parametrize("effort", [ReasoningEffort.HIGH, ReasoningEffort.MAX])
def test_variant_anthropic_structured_output_drops_thinking(effort):
    # Structured output forces a tool call, which Anthropic forbids with thinking on — no variant.
    model = "anthropic/claude-sonnet-4-6"
    assert to_opencode_variant(effort, model, structured_output=True) is None
    assert to_opencode_variant(effort, model) is not None


def _objects(schema: dict) -> list[dict]:
    """Every closed object in a JSON schema, root and nested."""
    found: list[dict] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    return found


class _Item(BaseModel):
    name: str


class _Group(BaseModel):
    name: str
    items: list[_Item]


class _Detail(BaseModel):
    groups: list[_Group]


def test_every_nested_object_is_closed_for_strict_decoding():
    # Strict decoding is only in force if every object refuses extra keys; pydantic emits none, and
    # a schema the provider judges non-conformant is enforced best-effort, which reads as the model
    # intermittently skipping the tool call.
    objects = _objects(format_schema(_Detail, "openai"))
    assert len(objects) == 3  # root + $defs entry per nested model
    assert all(o["additionalProperties"] is False for o in objects)


def test_gemini_schema_is_inlined_and_left_open():
    # opencode's Gemini converter drops a $ref inside array items and has no additionalProperties.
    schema = format_schema(_Detail, "google")
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(schema)
    item = schema["properties"]["groups"]["items"]["properties"]["items"]["items"]
    assert item["properties"]["name"]["type"] == "string"
    assert all("additionalProperties" not in o for o in _objects(schema))


def test_an_open_map_field_is_not_closed():
    class WithMap(BaseModel):
        labels: dict[str, str]

    schema = format_schema(WithMap, "openai")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["labels"]["additionalProperties"] == {"type": "string"}


def test_format_schema_leaves_a_pass_through_schema_untouched():
    # A request's schema is handed back by reference on every call, so closing it in place would
    # leak into the caller's own object.
    from pod.schema import response_model_from_schema

    raw = {"type": "object", "properties": {"a": {"type": "string"}}}
    format_schema(response_model_from_schema(raw), "openai")
    assert "additionalProperties" not in raw


@pytest.mark.parametrize("proxied", [True, False])
def test_build_daemon_env_drops_the_services_own_settings(proxied):
    # The bearer token would otherwise be one `printenv` away for any shell command the agent runs.
    base = {"AGENT_POD_TOKEN": "pod-secret", "AGENT_POD_PORT": "8080", "AGENT_MCP_SERVERS": "[]"}
    if proxied:
        base["AGENT_KEY_PROXY_URL"] = "http://127.0.0.1:9"
    env = build_daemon_env(base)
    assert not any(k.startswith("AGENT_POD_") for k in env)
    assert env["AGENT_MCP_SERVERS"] == "[]"  # engine settings are not the service's


def test_build_daemon_env_strips_custom_provider_keys_through_the_proxy():
    # The proxy holds a custom provider's key; neither its key variable nor the declaration (which
    # may carry a literal key) may reach the daemon.
    declared = json.dumps(
        [
            {"name": "vllm", "base_url": "http://h/v1", "models": ["m"], "api_key_env": "VLLM_KEY"},
            {"name": "other", "base_url": "http://o/v1", "models": ["n"], "api_key": "literal"},
        ]
    )
    env = build_daemon_env(
        {
            "AGENT_KEY_PROXY_URL": "http://127.0.0.1:9",
            "AGENT_CUSTOM_PROVIDERS": declared,
            "VLLM_KEY": "secret-vllm",
        }
    )
    assert "VLLM_KEY" not in env
    assert "AGENT_CUSTOM_PROVIDERS" not in env
    assert "secret-vllm" not in json.dumps(env)
    assert "literal" not in json.dumps(env)
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]
    assert config["vllm"]["options"]["baseURL"] == "http://127.0.0.1:9/vllm"


def test_custom_models_carry_declared_cost_and_limit():
    providers = load_custom_providers(
        {
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [
                    {
                        "name": "vllm",
                        "base_url": "http://h:8000/v1",
                        "models": [
                            "free-model",
                            {
                                "id": "priced-model",
                                "cost": {"input": 0.5, "output": 1.5, "cache_read": 0.05},
                                "limit": {"context": 128000, "output": 16000},
                            },
                        ],
                    }
                ]
            )
        }
    )
    config = build_provider_config(providers, {})
    assert config is not None
    models = config["provider"]["vllm"]["models"]
    assert models["free-model"] == {"name": "free-model"}
    assert models["priced-model"] == {
        "name": "priced-model",
        "cost": {"input": 0.5, "output": 1.5, "cache_read": 0.05},
        "limit": {"context": 128000, "output": 16000},
    }


def test_custom_model_rejects_an_unknown_price_field():
    """A misspelt price must fail loudly, not leave the model silently billed at $0."""
    with pytest.raises(ValueError):
        CustomProvider.model_validate(
            {
                "name": "vllm",
                "base_url": "http://h:8000/v1",
                "models": [{"id": "m", "cost": {"input": 1, "output": 1, "cached": 1}}],
            }
        )


def test_proxied_custom_models_keep_their_cost():
    env = build_daemon_env(
        {
            "AGENT_KEY_PROXY_URL": "http://127.0.0.1:9",
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [
                    {
                        "name": "vllm",
                        "base_url": "http://h:8000/v1",
                        "models": [{"id": "m", "cost": {"input": 1, "output": 2}}],
                    }
                ]
            ),
        }
    )
    entry = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["vllm"]
    assert entry["models"]["m"]["cost"] == {"input": 1.0, "output": 2.0}


def test_custom_model_declares_reasoning_variants():
    providers = load_custom_providers(
        {
            "AGENT_CUSTOM_PROVIDERS": json.dumps(
                [
                    {
                        "name": "litellm",
                        "base_url": "http://h:4000/v1",
                        "models": [{"id": "m", "reasoning_efforts": ["low", "high"]}],
                    }
                ]
            )
        }
    )
    config = build_provider_config(providers, {})
    assert config is not None
    assert config["provider"]["litellm"]["models"]["m"] == {
        "name": "m",
        "reasoning": True,
        "variants": {"low": {"reasoningEffort": "low"}, "high": {"reasoningEffort": "high"}},
    }


def test_custom_model_rejects_an_unknown_reasoning_level():
    with pytest.raises(ValueError):
        CustomProvider.model_validate(
            {
                "name": "litellm",
                "base_url": "http://h:4000/v1",
                "models": [{"id": "m", "reasoning_efforts": ["extreme"]}],
            }
        )


@pytest.mark.parametrize(
    "effort,model,expected",
    [
        # Clamped to the strongest declared level at or below the request.
        (ReasoningEffort.LOW, "litellm/reasoner", "low"),
        (ReasoningEffort.MEDIUM, "litellm/reasoner", "low"),
        (ReasoningEffort.HIGH, "litellm/reasoner", "high"),
        (ReasoningEffort.MAX, "litellm/reasoner", "high"),
        # A model declaring no levels, or one not declared at all, runs at its default.
        (ReasoningEffort.HIGH, "litellm/plain", None),
        (ReasoningEffort.HIGH, "litellm/undeclared", None),
        (ReasoningEffort.HIGH, "other/reasoner", None),
    ],
)
def test_custom_model_variant_follows_declared_levels(monkeypatch, effort, model, expected):
    monkeypatch.setenv(
        "AGENT_CUSTOM_PROVIDERS",
        json.dumps(
            [
                {
                    "name": "litellm",
                    "base_url": "http://h:4000/v1",
                    "models": [{"id": "reasoner", "reasoning_efforts": ["low", "high"]}, "plain"],
                }
            ]
        ),
    )
    assert to_opencode_variant(effort, model) == expected
    assert to_opencode_variant(effort, model, structured_output=True) == expected
