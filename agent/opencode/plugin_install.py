"""Keep opencode from npm-installing its plugin package when a daemon starts.

At launch opencode installs ``@opencode-ai/plugin`` into every config dir it reads unless the dir
already has a ``node_modules`` and a lockfile listing every declared package. No run here loads a
plugin, and behind a default-deny egress proxy the install only hangs, so each config dir that
holds no packages of its own is marked as installed instead.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from agent.logger import logger

PLUGIN_PACKAGE = "@opencode-ai/plugin"
# The marker matches this opencode version's install check; re-check it on a real daemon to bump.
VERIFIED_OPENCODE_VERSION = "1.19.6"
_DEPENDENCY_SECTIONS = (
    "dependencies",
    "devDependencies",
    "peerDependencies",
    "optionalDependencies",
)


def mark_plugin_installed(env: Mapping[str, str]) -> None:
    """Mark every config dir a daemon launched with this env would install the plugin into."""
    for config_dir in daemon_config_dirs(env):
        try:
            _mark_dir(config_dir)
        except (OSError, _UnreadablePackageFile) as e:
            _leave_alone(config_dir, str(e))


def daemon_config_dirs(env: Mapping[str, str]) -> list[str]:
    """The config dirs opencode installs its plugin into, project dirs aside."""
    home = env.get("HOME") or os.path.expanduser("~")
    config_home = env.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    dirs = [os.path.join(config_home, "opencode")]
    # opencode reads ~/.opencode only when it exists, so it is never created here.
    home_dot = os.path.join(home, ".opencode")
    if os.path.isdir(home_dot):
        dirs.append(home_dot)
    if env.get("OPENCODE_CONFIG_DIR"):
        dirs.append(env["OPENCODE_CONFIG_DIR"])
    return dirs


def _mark_dir(config_dir: str) -> None:
    node_modules = os.path.join(config_dir, "node_modules")
    lockfile = os.path.join(config_dir, "package-lock.json")
    package_json = os.path.join(config_dir, "package.json")
    package = _read_object(package_json)
    lock = _read_object(lockfile)
    declared = _package_names(package or {})
    lock_packages = _section(lock or {}, "packages")
    locked = _package_names(_section(lock_packages, ""))
    if os.path.isdir(node_modules) and declared | {PLUGIN_PACKAGE} <= locked:
        return  # opencode already counts this dir as installed
    others = (declared | locked) - {PLUGIN_PACKAGE}
    if others:
        _leave_alone(config_dir, "packages of its own: " + ", ".join(sorted(others)))
        return
    dependencies = {PLUGIN_PACKAGE: "*"}
    os.makedirs(node_modules, exist_ok=True)
    _write_json(lockfile, {"lockfileVersion": 3, "packages": {"": {"dependencies": dependencies}}})
    _write_json(package_json, {**(package or {}), "dependencies": dependencies})


def _leave_alone(config_dir: str, reason: str) -> None:
    logger.warning(
        "left opencode config dir %s unmarked (%s): opencode may npm-install its plugin there",
        config_dir,
        reason,
    )


class _UnreadablePackageFile(ValueError):
    """A package file that is not a JSON object of the shape npm writes."""


def _read_object(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise _UnreadablePackageFile(f"unreadable {os.path.basename(path)}") from e
    if not isinstance(data, dict):
        raise _UnreadablePackageFile(f"unreadable {os.path.basename(path)}")
    return data


def _section(obj: dict[str, Any], key: str) -> dict[str, Any]:
    value = obj.get(key, {})
    if not isinstance(value, dict):
        raise _UnreadablePackageFile(f"{key!r} is not an object")
    return value


def _package_names(obj: dict[str, Any]) -> set[str]:
    return {name for section in _DEPENDENCY_SECTIONS for name in _section(obj, section)}


def _write_json(path: str, data: dict[str, Any]) -> None:
    """Write a file whole, so a reader never sees half of it."""
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
