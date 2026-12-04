"""Tests for marking opencode config dirs so a daemon skips its plugin install."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent.opencode.plugin_install import (
    PLUGIN_PACKAGE,
    VERIFIED_OPENCODE_VERSION,
    daemon_config_dirs,
    mark_plugin_installed,
)

_REPO = Path(__file__).resolve().parents[3]


def _opencode_counts_as_installed(config_dir: Path) -> bool:
    """The install check opencode 1.19.6 runs per config dir: node_modules exists and the lockfile
    root lists every declared package plus the plugin."""
    if not (config_dir / "node_modules").is_dir():
        return False
    sections = ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies")

    def names(obj: dict) -> set[str]:
        return {name for section in sections for name in obj.get(section, {})}

    package_path, lock_path = config_dir / "package.json", config_dir / "package-lock.json"
    package = json.loads(package_path.read_text()) if package_path.exists() else {}
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    return names(package) | {PLUGIN_PACKAGE} <= names(lock.get("packages", {}).get("", {}))


def test_fresh_home_gets_its_global_config_dir_marked(tmp_path):
    mark_plugin_installed({"HOME": str(tmp_path)})
    config_dir = tmp_path / ".config" / "opencode"
    assert _opencode_counts_as_installed(config_dir)


def test_existing_config_and_fields_are_kept(tmp_path):
    config_dir = tmp_path / ".config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text("{}")
    (config_dir / "package.json").write_text(json.dumps({"name": "cfg", "private": True}))
    mark_plugin_installed({"HOME": str(tmp_path)})
    package = json.loads((config_dir / "package.json").read_text())
    assert package["name"] == "cfg" and package["private"] is True
    assert (config_dir / "opencode.jsonc").read_text() == "{}"
    assert _opencode_counts_as_installed(config_dir)


def test_dir_with_packages_of_its_own_is_left_alone(tmp_path, caplog):
    config_dir = tmp_path / ".config" / "opencode"
    config_dir.mkdir(parents=True)
    package = {"dependencies": {"left-pad": "1.0.0"}}
    (config_dir / "package.json").write_text(json.dumps(package))
    mark_plugin_installed({"HOME": str(tmp_path)})
    assert json.loads((config_dir / "package.json").read_text()) == package
    assert not (config_dir / "package-lock.json").exists()
    assert "left-pad" in caplog.text


def test_real_install_is_left_untouched(tmp_path):
    config_dir = tmp_path / ".config" / "opencode"
    (config_dir / "node_modules" / "@opencode-ai" / "plugin").mkdir(parents=True)
    lock = {"lockfileVersion": 3, "packages": {"": {"dependencies": {PLUGIN_PACKAGE: "1.19.6"}}}}
    (config_dir / "package-lock.json").write_text(json.dumps(lock))
    mark_plugin_installed({"HOME": str(tmp_path)})
    assert json.loads((config_dir / "package-lock.json").read_text()) == lock
    assert not (config_dir / "package.json").exists()


def test_unreadable_package_file_is_left_alone(tmp_path, caplog):
    config_dir = tmp_path / ".config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "package.json").write_text("{broken")
    mark_plugin_installed({"HOME": str(tmp_path)})
    assert (config_dir / "package.json").read_text() == "{broken"
    assert "unreadable package.json" in caplog.text


def test_config_dirs_follow_xdg_home_dot_dir_and_explicit_dir(tmp_path):
    env = {"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "xdg")}
    assert daemon_config_dirs(env) == [str(tmp_path / "xdg" / "opencode")]
    (tmp_path / ".opencode").mkdir()
    env["OPENCODE_CONFIG_DIR"] = str(tmp_path / "extra")
    assert daemon_config_dirs(env) == [
        str(tmp_path / "xdg" / "opencode"),
        str(tmp_path / ".opencode"),
        str(tmp_path / "extra"),
    ]


def test_home_dot_dir_is_never_created(tmp_path):
    mark_plugin_installed({"HOME": str(tmp_path)})
    assert not (tmp_path / ".opencode").exists()


@pytest.mark.parametrize(
    "path,pattern",
    [
        ("Dockerfile", r"ARG OPENCODE_VERSION=(\S+)"),
        ("README.md", r"badge/opencode-([\d.]+)-"),
        ("DEPLOY.md", r"`OPENCODE_VERSION`,\s*default ([\d.]+)\)"),
    ],
)
def test_pinned_opencode_version_is_the_verified_one(path, pattern):
    """The marker mimics one opencode version's install check; a bump must re-verify it."""
    match = re.search(pattern, (_REPO / path).read_text())
    assert match is not None, f"no opencode version found in {path}"
    assert match.group(1) == VERIFIED_OPENCODE_VERSION
