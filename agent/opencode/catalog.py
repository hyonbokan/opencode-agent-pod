"""Known model ids per provider, for resolving a bare model id to its provider, and the reasoning
levels opencode's model catalog lists for a model."""

import json
import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Any


class Provider(StrEnum):
    """Model providers a bare model id can resolve to."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    GROK = "grok"


# https://platform.openai.com/docs/models
class OpenAIModels:
    """OpenAI model name constants."""

    O3_MINI = "o3-mini"
    O3 = "o3-2025-04-16"
    O3_PRO = "o3-pro-2025-06-10"
    O4_MINI = "o4-mini-2025-04-16"
    GPT_4_1 = "gpt-4.1-2025-04-14"
    GPT_4_1_MINI = "gpt-4.1-mini-2025-04-14"
    GPT_4_1_NANO = "gpt-4.1-nano-2025-04-14"
    GPT_5 = "gpt-5-2025-08-07"
    GPT_5_MINI = "gpt-5-mini-2025-08-07"
    GPT_5_NANO = "gpt-5-nano-2025-08-07"
    GPT_5_1 = "gpt-5.1-2025-11-13"
    GPT_5_2 = "gpt-5.2-2025-12-11"
    GPT_5_4 = "gpt-5.4-2026-03-05"
    GPT_5_4_MINI = "gpt-5.4-mini-2026-03-17"
    GPT_5_4_NANO = "gpt-5.4-nano-2026-03-17"
    GPT_5_5 = "gpt-5.5-2026-04-23"


# https://docs.anthropic.com/en/docs/about-claude/models/overview
class AnthropicModels:
    """Anthropic model name constants."""

    CLAUDE_SONNET_4 = "claude-sonnet-4-20250514"
    CLAUDE_SONNET_4_5 = "claude-sonnet-4-5"
    CLAUDE_OPUS_4 = "claude-opus-4-20250514"
    CLAUDE_OPUS_4_1 = "claude-opus-4-1-20250805"
    CLAUDE_HAIKU_4_5 = "claude-haiku-4-5-20251001"
    CLAUDE_OPUS_4_5 = "claude-opus-4-5-20251101"
    CLAUDE_SONNET_4_6 = "claude-sonnet-4-6"
    CLAUDE_OPUS_4_6 = "claude-opus-4-6"
    CLAUDE_OPUS_4_7 = "claude-opus-4-7"
    CLAUDE_OPUS_4_8 = "claude-opus-4-8"
    CLAUDE_SONNET_5 = "claude-sonnet-5"
    CLAUDE_HAIKU_5_5 = "claude-haiku-5-5"
    CLAUDE_SONNET_5_5 = "claude-sonnet-5-5"
    CLAUDE_OPUS_5_5 = "claude-opus-5-5"


# https://ai.google.dev/gemini-api/docs/models
class GeminiModels:
    """Google Gemini model name constants."""

    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    GEMINI_3_FLASH = "gemini-3-flash-preview"  # Preview
    GEMINI_3_1_FLASH_LITE = "gemini-3.1-flash-lite"
    GEMINI_3_1_PRO = "gemini-3.1-pro-preview"  # Preview
    GEMINI_3_5_FLASH = "gemini-3.5-flash"


# https://docs.x.ai/docs/models
class GrokModels:
    """xAI Grok model name constants."""

    GROK_4 = "grok-4-0709"
    GROK_4_1_FAST_REASONING = "grok-4-1-fast-reasoning"
    GROK_4_1_FAST_NON_REASONING = "grok-4-1-fast-non-reasoning"


def _get_model_constants(cls: type) -> list[str]:
    """Get all model constants from a model class."""
    return [
        getattr(cls, attr)
        for attr in dir(cls)
        if not attr.startswith("_") and isinstance(getattr(cls, attr), str)
    ]


# Supported models by provider
SUPPORTED_MODELS: dict[Provider, list[str]] = {
    Provider.OPENAI: _get_model_constants(OpenAIModels),
    Provider.ANTHROPIC: _get_model_constants(AnthropicModels),
    Provider.GEMINI: _get_model_constants(GeminiModels),
    Provider.GROK: _get_model_constants(GrokModels),
}


# Bare-id prefixes of each provider's model families, for ids not listed above.
_PROVIDER_PREFIXES: tuple[tuple[re.Pattern[str], Provider], ...] = (
    (re.compile(r"^claude-"), Provider.ANTHROPIC),
    (re.compile(r"^(gpt-|o\d)"), Provider.OPENAI),
    (re.compile(r"^gemini-"), Provider.GEMINI),
    (re.compile(r"^grok-"), Provider.GROK),
)


def get_provider_for_model(model: str) -> Provider | None:
    """The provider owning a bare model id, by the known list then by family prefix; None if neither."""
    for provider, models in SUPPORTED_MODELS.items():
        if model in models:
            return provider
    return next((provider for prefix, provider in _PROVIDER_PREFIXES if prefix.match(model)), None)


class ModelCatalogError(ValueError):
    """opencode's model catalog cannot be read or does not list a model."""


def catalog_effort_levels(provider: str, model_id: str) -> tuple[str, ...]:
    """The reasoning levels opencode offers a catalog model as variants, as its catalog lists them."""
    path = models_catalog_path(os.environ)
    model = _catalog_model(path, provider, model_id)
    options = model.get("reasoning_options")
    options = options if isinstance(options, list) else []
    for option in options:
        if isinstance(option, dict) and option.get("type") == "effort":
            values = option.get("values")
            return (
                tuple(v for v in values if isinstance(v, str)) if isinstance(values, list) else ()
            )
    # A thinking-budget model gets two variants from opencode, a half and a full budget.
    if any(isinstance(o, dict) and o.get("type") == "budget_tokens" for o in options):
        return ("high", "max")
    return ()


def models_catalog_path(env: Any) -> Path:
    """Where opencode reads its model catalog: OPENCODE_MODELS_PATH, else its cache dir."""
    if env.get("OPENCODE_MODELS_PATH"):
        return Path(env["OPENCODE_MODELS_PATH"])
    cache_home = env.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(cache_home) / "opencode" / "models.json"


def _catalog_model(path: Path, provider: str, model_id: str) -> dict[str, Any]:
    catalog = _load_catalog(path)
    entry = catalog.get(provider) if isinstance(catalog, dict) else None
    models = entry.get("models") if isinstance(entry, dict) else None
    model = models.get(model_id) if isinstance(models, dict) else None
    if not isinstance(model, dict):
        raise ModelCatalogError(
            f"opencode's model catalog at {path} does not list {provider}/{model_id}"
        )
    return model


_catalog_cache: dict[Path, tuple[float, Any]] = {}


def _load_catalog(path: Path) -> Any:
    """The parsed catalog file, re-read only when its modification time changes."""
    try:
        mtime = path.stat().st_mtime
    except OSError as e:
        raise ModelCatalogError(
            f"opencode's model catalog is missing at {path}: run opencode once to fetch it, or "
            "point OPENCODE_MODELS_PATH at a copy of https://models.opencode.ai/api.json"
        ) from e
    cached = _catalog_cache.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        catalog = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ModelCatalogError(f"opencode's model catalog at {path} is unreadable: {e}") from e
    _catalog_cache[path] = (mtime, catalog)
    return catalog
