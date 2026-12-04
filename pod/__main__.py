"""Serve the pod: ``python -m pod`` (host/port from ``AGENT_POD_HOST``/``AGENT_POD_PORT``)."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_dotenv(env_path: Path = _ENV_PATH) -> None:
    """Fill unset environment variables from a local ``.env``; a missing file is a no-op."""
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    _load_dotenv()
    # Imported only after .env is loaded: the engine reads some settings at import time.
    from pod.app import create_app
    from pod.settings import load_settings

    settings = load_settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
