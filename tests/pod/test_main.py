"""``python -m pod``: the ``.env`` parser and loading it before the engine reads its settings."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from pod.__main__ import _load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dotenv_fills_unset_vars_and_skips_comments_blanks_and_junk(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        textwrap.dedent(
            """\
            # a comment
            POD_TEST_PLAIN=plain

            POD_TEST_DOUBLE="double quoted"
            POD_TEST_SINGLE='single quoted'
              POD_TEST_SPACED = spaced
            POD_TEST_EMPTY=
            POD_TEST_EQUALS=a=b
            not a key value line
            """
        )
    )
    names = ["PLAIN", "DOUBLE", "SINGLE", "SPACED", "EMPTY", "EQUALS"]
    for name in names:
        monkeypatch.delenv(f"POD_TEST_{name}", raising=False)

    _load_dotenv(env_file)

    assert os.environ["POD_TEST_PLAIN"] == "plain"
    assert os.environ["POD_TEST_DOUBLE"] == "double quoted"
    assert os.environ["POD_TEST_SINGLE"] == "single quoted"
    assert os.environ["POD_TEST_SPACED"] == "spaced"
    assert os.environ["POD_TEST_EMPTY"] == ""
    assert os.environ["POD_TEST_EQUALS"] == "a=b"
    for name in names:
        monkeypatch.delenv(f"POD_TEST_{name}", raising=False)


def test_dotenv_never_overrides_the_real_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("POD_TEST_SET=from-dotenv\n")
    monkeypatch.setenv("POD_TEST_SET", "from-env")

    _load_dotenv(env_file)

    assert os.environ["POD_TEST_SET"] == "from-env"


def test_missing_dotenv_is_a_no_op(tmp_path):
    _load_dotenv(tmp_path / "absent.env")


@pytest.mark.parametrize(
    ("variable", "value", "read_back"),
    [
        ("AGENT_GLOBAL_CONCURRENCY", "3", "agent.runner._GLOBAL_CONCURRENCY == 3"),
        (
            "AGENT_SERVE_STARTUP_TIMEOUT",
            "5",
            "agent.opencode.server._SERVE_STARTUP_TIMEOUT == 5.0",
        ),
        ("ENVIRONMENT", "production", "agent.logger.logger.level == logging.INFO"),
    ],
)
def test_engine_settings_from_dotenv_reach_the_engine(variable, value, read_back):
    # A fresh interpreter, since this process has already imported the engine modules.
    script = textwrap.dedent(
        f"""\
        import logging, os
        import uvicorn
        import pod.__main__ as entry

        entry._load_dotenv = lambda: os.environ.setdefault({variable!r}, {value!r})
        uvicorn.run = lambda *args, **kwargs: None
        entry.main()

        import agent.logger, agent.opencode.server, agent.runner
        assert {read_back}, {read_back!r}
        """
    )
    env = {k: v for k, v in os.environ.items() if k != variable}
    env["AGENT_POD_KEY_PROXY"] = "0"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
