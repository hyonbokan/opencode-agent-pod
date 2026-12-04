"""Translate our model identifiers and provider keys into what opencode expects.

opencode addresses models as ``provider/model`` and reads each provider's key from its own
environment variable. This module resolves a model id to its opencode form and copies the
matching key into the variable opencode looks for. New providers are added as a row here.
"""

from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from agent.logger import logger
from agent.models import ReasoningEffort
from agent.opencode.catalog import Provider, catalog_effort_levels, get_provider_for_model


@dataclass(frozen=True)
class CatalogProvider:
    """One provider in opencode's built-in catalog: which bare model ids it owns, where its key is
    held, and how its traffic reaches the real API."""

    family: Provider
    # Env vars that may carry the real key, most specific first; opencode reads only the first.
    key_vars: tuple[str, ...]
    # The real API base, version segment included: the SDK appends only the endpoint to it.
    upstream: str
    # How the key travels: "anthropic" (x-api-key), "google" (x-goog-api-key), or "bearer".
    auth: str

    def key(self, env: Mapping[str, str]) -> str | None:
        """The real key held for this provider, or None."""
        return next((env[var] for var in self.key_vars if env.get(var)), None)


# opencode's built-in (models.dev catalog) providers by provider segment. A model on any other
# segment is a custom OpenAI-compatible provider declared in config.
CATALOG_PROVIDERS: dict[str, CatalogProvider] = {
    "anthropic": CatalogProvider(
        Provider.ANTHROPIC, ("ANTHROPIC_API_KEY",), "https://api.anthropic.com/v1", "anthropic"
    ),
    "openai": CatalogProvider(
        Provider.OPENAI, ("OPENAI_API_KEY",), "https://api.openai.com/v1", "bearer"
    ),
    "google": CatalogProvider(
        Provider.GEMINI,
        ("GOOGLE_GENERATIVE_AI_API_KEY", "GEMINI_API_KEY"),
        "https://generativelanguage.googleapis.com/v1beta",
        "google",
    ),
    "xai": CatalogProvider(Provider.GROK, ("XAI_API_KEY",), "https://api.x.ai/v1", "bearer"),
}

# Env var carrying a JSON array of custom OpenAI-compatible providers (local vLLM etc.), e.g.
#   AGENT_CUSTOM_PROVIDERS='[{"name":"vllm","base_url":"http://host:8000/v1","models":["local-model"]}]'
_CUSTOM_PROVIDERS_ENV = "AGENT_CUSTOM_PROVIDERS"

# When this env var holds a running proxy's base URL, the daemon environment carries no real provider
# key: every provider is pointed at ``<proxy>/<provider>`` with a dummy key instead, so a shell
# command the daemon spawns cannot read one.
KEY_PROXY_ENV = "AGENT_KEY_PROXY_URL"

# The placeholder key the daemon and the commands it spawns see instead of a real one. It is
# worthless, but opencode still wants *a* key set so a provider isn't skipped as unconfigured.
DUMMY_PROXY_KEY = "opencode-agent-pod-proxied-key"

# Every env var that carries a real provider key — stripped from the daemon env in proxied mode.
_PROVIDER_KEY_VARS: tuple[str, ...] = tuple(
    dict.fromkeys(var for p in CATALOG_PROVIDERS.values() for var in p.key_vars)
)

# The HTTP service's own settings, its bearer token among them. The daemon needs none of them, and
# every shell command it spawns would inherit them.
_SERVICE_SETTINGS_PREFIX = "AGENT_POD_"


class ModelCost(BaseModel):
    """A model's price in USD per million tokens, which opencode bills each step at."""

    model_config = ConfigDict(extra="forbid")

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


class ModelLimit(BaseModel):
    """A model's context window and largest output, in tokens."""

    model_config = ConfigDict(extra="forbid")

    context: int
    output: int


class CustomModel(BaseModel):
    """One model a custom provider serves; without a cost opencode bills it at $0."""

    model_config = ConfigDict(extra="forbid")

    id: str
    cost: ModelCost | None = None
    limit: ModelLimit | None = None
    # Levels the endpoint accepts as ``reasoning_effort``; with none a run uses the model default.
    reasoning_efforts: list[ReasoningEffort] = []


class CustomProvider(BaseModel):
    """A custom OpenAI-compatible provider the pod can address — a model served at an arbitrary
    ``/v1`` base URL (a local vLLM endpoint), outside opencode's models.dev catalog.

    Its models are addressed as ``name/model``. The key is taken from ``api_key_env`` (an env var
    name, preferred so secrets stay in the environment) or the literal ``api_key``, if either is set.
    """

    name: str
    base_url: str
    models: list[CustomModel]
    api_key: str | None = None
    api_key_env: str | None = None
    npm: str = "@ai-sdk/openai-compatible"

    @field_validator("models", mode="before")
    @classmethod
    def _bare_ids_as_models(cls, models: Any) -> Any:
        if not isinstance(models, list):
            return models
        return [{"id": m} if isinstance(m, str) else m for m in models]

    def key(self, env: Mapping[str, str]) -> str | None:
        """The key from ``api_key_env`` when that is set, else the literal ``api_key``."""
        return (env.get(self.api_key_env) if self.api_key_env else None) or self.api_key


def load_custom_providers(env: Mapping[str, str]) -> list[CustomProvider]:
    """Custom providers declared in the environment (AGENT_CUSTOM_PROVIDERS), empty if unset."""
    raw = env.get(_CUSTOM_PROVIDERS_ENV, "").strip()
    if not raw:
        return []
    return [CustomProvider.model_validate(entry) for entry in json.loads(raw)]


def build_provider_config(
    providers: list[CustomProvider], env: Mapping[str, str]
) -> dict[str, Any] | None:
    """The opencode ``{"provider": {...}}`` config that registers each custom provider, or None if
    there are none. Each provider's key is resolved from its env var (falling back to the literal)."""
    if not providers:
        return None
    return {
        "provider": {p.name: _custom_provider_entry(p, p.base_url, p.key(env)) for p in providers}
    }


def _custom_provider_entry(
    provider: CustomProvider, base_url: str, api_key: str | None
) -> dict[str, Any]:
    """opencode's config entry registering one custom provider at a base URL."""
    options: dict[str, Any] = {"baseURL": base_url}
    if api_key:
        options["apiKey"] = api_key
    return {
        "npm": provider.npm,
        "name": provider.name,
        "options": options,
        "models": {model.id: _custom_model_entry(model) for model in provider.models},
    }


def _custom_model_entry(model: CustomModel) -> dict[str, Any]:
    """opencode's config entry for one custom model, with its price and limits when declared."""
    entry: dict[str, Any] = {"name": model.id}
    if model.cost is not None:
        entry["cost"] = model.cost.model_dump(exclude_none=True)
    if model.limit is not None:
        entry["limit"] = model.limit.model_dump()
    if model.reasoning_efforts:
        entry["reasoning"] = True
        entry["variants"] = {
            level.value: {"reasoningEffort": level.value} for level in model.reasoning_efforts
        }
    return entry


# Reasoning levels weakest first, as opencode's catalog names them. "none" switches reasoning off,
# which no effort asks for, so it is never chosen.
_EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_HIGH_RANK = _EFFORT_ORDER.index("high")
_FULL_EFFORT_PROVIDERS = frozenset({"anthropic", "openai"})


_OPENAI_SNAPSHOT_DATE = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def _strip_openai_snapshot(provider: str, model_id: str) -> str:
    """Drop the trailing ``-YYYY-MM-DD`` snapshot date from an OpenAI model id.

    opencode's OpenAI model list is keyed by the undated id, so the snapshot suffix is stripped;
    other providers are returned unchanged.
    """
    return _OPENAI_SNAPSHOT_DATE.sub("", model_id) if provider == "openai" else model_id


def to_opencode_variant(
    effort: ReasoningEffort | None, opencode_model: str, structured_output: bool = False
) -> str | None:
    """Return the opencode variant for a reasoning effort on a model, or None for the model default.

    opencode names a catalog model's variants after the reasoning levels its catalog lists and
    ignores a name the model lacks, so the effort is clamped to the strongest listed level at or
    below it; a model listing none that low runs at its default. Anthropic and OpenAI get every
    level, other catalog providers at most ``high``. A custom provider's model is clamped to the
    levels it declares in AGENT_CUSTOM_PROVIDERS and gets no variant if it declares none.
    Structured-output runs on Anthropic get no variant.
    """
    if effort is None:
        return None
    provider = provider_of(opencode_model)
    if provider not in CATALOG_PROVIDERS:
        # Only declared levels: a strict OpenAI-compatible endpoint may reject an unexpected one.
        levels = _declared_effort_levels(provider, model_id_of(opencode_model))
        return _strongest_level_at_or_below(effort.value, levels, opencode_model)
    if provider == "anthropic" and structured_output:
        # Structured output forces a tool call, which Anthropic rejects with thinking on.
        return None
    requested = effort.value
    if provider not in _FULL_EFFORT_PROVIDERS and _EFFORT_ORDER.index(requested) > _HIGH_RANK:
        # opencode fails a Google request asking for xhigh, so the rest stop at high.
        requested = "high"
    levels = catalog_effort_levels(provider, model_id_of(opencode_model))
    return _strongest_level_at_or_below(requested, levels, opencode_model)


def _declared_effort_levels(provider: str, model_id: str) -> tuple[str, ...]:
    """The reasoning levels a custom provider's model declares, empty if it declares none."""
    for custom in load_custom_providers(os.environ):
        if custom.name != provider:
            continue
        for model in custom.models:
            if model.id == model_id:
                return tuple(level.value for level in model.reasoning_efforts)
    return ()


def _strongest_level_at_or_below(
    requested: str, levels: tuple[str, ...], opencode_model: str
) -> str | None:
    """The strongest of a model's reasoning levels not above the requested one, or None."""
    usable = [
        level
        for level in levels
        if level in _EFFORT_ORDER[1:]
        and _EFFORT_ORDER.index(level) <= _EFFORT_ORDER.index(requested)
    ]
    if not usable:
        logger.info(
            "%s lists no reasoning level at or below %s (has %s); running at the model default",
            opencode_model,
            requested,
            ", ".join(levels) or "none",
        )
        return None
    return max(usable, key=_EFFORT_ORDER.index)


def to_opencode_model(model: str) -> str:
    """Return the ``provider/model`` id opencode should run for one of our model identifiers.

    An already-qualified id keeps its provider; a bare id is resolved to its provider, and one that
    no provider recognizes raises rather than defaulting to a provider that may not own it. Either
    way an OpenAI snapshot date is stripped so the id matches opencode's model list.
    """
    if "/" in model:
        provider_seg, model_id = provider_of(model), model_id_of(model)
        return f"{provider_seg}/{_strip_openai_snapshot(provider_seg, model_id)}"
    family = get_provider_for_model(model)
    name = next((seg for seg, p in CATALOG_PROVIDERS.items() if p.family is family), None)
    if name is None:
        raise ValueError(
            f"Cannot resolve a provider for model {model!r}; pass it as 'provider/model'."
        )
    return f"{name}/{_strip_openai_snapshot(name, model)}"


def provider_of(opencode_model: str) -> str:
    """The provider segment of an opencode ``provider/model`` id."""
    return opencode_model.split("/", 1)[0]


def model_id_of(opencode_model: str) -> str:
    """The model segment of an opencode ``provider/model`` id."""
    return opencode_model.split("/", 1)[-1]


def _inline_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Return the schema with every ``$ref``/``$defs`` inlined and ``$defs`` dropped.

    opencode's Gemini responseSchema conversion drops a ``$ref`` sitting inside array items, so a
    nested object array comes back filled with scalar placeholders; a fully inlined schema round-
    trips. Raises ValueError on a recursive schema, which has no finite inlining.
    """
    defs = schema.get("$defs", {})

    def resolve(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                name = ref.rsplit("/", 1)[-1]
                if name in seen:
                    raise ValueError(f"recursive $ref {name!r} cannot be inlined")
                if name not in defs:
                    raise ValueError(f"unresolved $ref {ref!r}")
                resolved = resolve(defs[name], (*seen, name))
                # Field-level siblings (e.g. description) override the shared definition's.
                siblings = {k: resolve(v, seen) for k, v in node.items() if k != "$ref"}
                return {**resolved, **siblings} if siblings else resolved
            return {k: resolve(v, seen) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(v, seen) for v in node]
        return node

    return resolve({k: v for k, v in schema.items() if k != "$defs"}, ())


_SCHEMA_MAPS = ("properties", "$defs", "definitions", "patternProperties")


def _close_objects(node: Any) -> None:
    """Set ``additionalProperties: false`` on every closed object in a JSON schema, in place.

    Strict decoding requires it on every object. An object that already declares
    ``additionalProperties`` is an open map and is left as it is.
    """
    if isinstance(node, list):
        for item in node:
            _close_objects(item)
        return
    if not isinstance(node, dict):
        return
    if isinstance(node.get("properties"), dict) and "additionalProperties" not in node:
        node["additionalProperties"] = False
    for key, value in list(node.items()):
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            for sub in value.values():
                _close_objects(sub)
        else:
            _close_objects(value)


def format_schema(response_model: type[BaseModel], provider: str) -> dict[str, Any]:
    """The json_schema opencode should enforce for a response model on a given provider.

    Gemini gets a $ref-inlined schema to work around the responseSchema converter; a schema that
    can't be inlined (recursive) falls back to the raw one so the run still proceeds. Gemini is also
    the one provider left open: its converter takes an OpenAPI subset that has no
    ``additionalProperties``."""
    # A copy, since a pass-through response model hands back the caller's own dict.
    schema = copy.deepcopy(response_model.model_json_schema())
    if provider == "google":
        try:
            schema = _inline_defs(schema)
        except ValueError as e:
            logger.warning("cannot inline schema for Gemini (%s); sending raw", e)
        return schema
    _close_objects(schema)
    return schema


def _proxied_provider_config(env: Mapping[str, str], proxy_url: str) -> dict[str, Any] | None:
    """Build opencode provider config that points every keyed provider at the proxy with a dummy key.

    A catalog provider is included only when a real key for it is present; a custom provider is always
    included. Each entry overrides only the provider's base URL and key, so the daemon never holds a
    real one. Returns None when there is nothing to route.
    """
    base = proxy_url.rstrip("/")
    provider_map: dict[str, Any] = {}
    for seg, provider in CATALOG_PROVIDERS.items():
        if provider.key(env) is not None:
            provider_map[seg] = {"options": {"baseURL": f"{base}/{seg}", "apiKey": DUMMY_PROXY_KEY}}
    for p in load_custom_providers(env):
        provider_map[p.name] = _custom_provider_entry(p, f"{base}/{p.name}", DUMMY_PROXY_KEY)
    return {"provider": provider_map} if provider_map else None


def _build_proxied_daemon_env(env: dict[str, str], proxy_url: str) -> dict[str, str]:
    """Build the daemon environment with every real provider key removed and each provider routed
    through the proxy.

    A shell command the daemon spawns inherits this environment, so with the keys gone it cannot read
    one. That covers each custom provider's key variable and the custom-provider declaration itself,
    which may carry a literal key. An explicit OPENCODE_CONFIG_CONTENT is left untouched.
    """
    out = dict(env)
    custom_key_vars = [p.api_key_env for p in load_custom_providers(env) if p.api_key_env]
    for var in (*_PROVIDER_KEY_VARS, *custom_key_vars, _CUSTOM_PROVIDERS_ENV):
        out.pop(var, None)
    if not out.get("OPENCODE_CONFIG_CONTENT"):
        config = _proxied_provider_config(env, proxy_url)
        if config is not None:
            out["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
    return out


def build_daemon_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build the environment for an ``opencode serve`` daemon.

    When ``AGENT_KEY_PROXY_URL`` is set, every real provider key is stripped and each provider is
    pointed at that proxy with a dummy key, so no key reaches the daemon or the commands it spawns.
    Otherwise a single daemon serves any provider directly: each aliased key is copied across when the
    variable opencode reads is unset but the source key is held (GEMINI_API_KEY →
    GOOGLE_GENERATIVE_AI_API_KEY), a key absent everywhere is left absent rather than blanked, and any
    custom OpenAI-compatible providers declared in AGENT_CUSTOM_PROVIDERS are compiled into
    OPENCODE_CONFIG_CONTENT. An explicit OPENCODE_CONFIG_CONTENT is left untouched. In both modes
    the HTTP service's ``AGENT_POD_*`` settings, its bearer token among them, are left out.
    """
    source = base_env if base_env is not None else os.environ
    env = {k: v for k, v in source.items() if not k.startswith(_SERVICE_SETTINGS_PREFIX)}
    proxy_url = env.get(KEY_PROXY_ENV)
    if proxy_url:
        return _build_proxied_daemon_env(env, proxy_url)
    # opencode reads only a provider's first key var, so a key held under another name moves there.
    for provider in CATALOG_PROVIDERS.values():
        key = provider.key(env)
        if key is not None:
            env[provider.key_vars[0]] = key
    provider_config = build_provider_config(load_custom_providers(env), env)
    if provider_config is not None and not env.get("OPENCODE_CONFIG_CONTENT"):
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(provider_config)
    return env
