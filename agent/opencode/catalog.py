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

    GPT_6_2_ASTRA = "gpt-6.2-astra"
    GPT_6_2_SOL = "gpt-6.2-sol"
    GPT_6_1_TERRA = "gpt-6.1-terra"
    GPT_6_LUNA = "gpt-6-luna"


# https://docs.anthropic.com/en/docs/about-claude/models/overview
class AnthropicModels:
    """Anthropic model name constants."""

    CLAUDE_OPUS_5_5 = "claude-opus-5-5"
    CLAUDE_SONNET_5_5 = "claude-sonnet-5-5"
    CLAUDE_HAIKU_5_5 = "claude-haiku-5-5"


# https://ai.google.dev/gemini-api/docs/models
class GeminiModels:
    """Google Gemini model name constants."""

    GEMINI_4_CARBON = "gemini-4-carbon"
    GEMINI_4_NEON = "gemini-4-neon"
    GEMINI_4_HYDROGEN = "gemini-4-hydrogen"
    GEMINI_3_8_FLASH = "gemini-3.8-flash"


# https://docs.x.ai/docs/models
class GrokModels:
    """xAI Grok model name constants."""

    GROK_4_7 = "grok-4.7"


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
