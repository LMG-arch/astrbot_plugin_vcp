"""Configuration parsing, Tailscale/SSRF endpoint validation, and secret redaction."""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import json
import re
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse


SAFE_AGENT_NAME_RE = re.compile(r"^[A-Za-z0-9._\-\u4e00-\u9fff]+$")
TAILSCALE_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
LOOPBACK_V4_NET = ipaddress.IPv4Network("127.0.0.0/8")


class ConfigError(ValueError):
    """Configuration or endpoint safety error."""


def is_endpoint_allowed(url: str) -> bool:
    """Validate backend endpoint URL against SSRF.

    Allowed:
    - Any valid ``https://`` URL with a non-empty hostname (e.g. ``*.ts.net``).
    - ``http://`` only on loopback (``localhost``, ``127.0.0.0/8``, ``::1``)
      or Tailscale CGNAT range ``100.64.0.0/10``.
    """
    raw = str(url or "").strip()
    if not raw or any(ch in raw for ch in ("\r", "\n", "\x00")):
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False

    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False

    if scheme == "https":
        return True
    if scheme != "http":
        return False

    if host == "localhost":
        return True

    # Strip IPv6 brackets if any remained
    clean_host = host.strip("[]")
    try:
        ip_obj = ipaddress.ip_address(clean_host)
    except ValueError:
        return False

    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.is_loopback:
            return True
        mapped = ip_obj.ipv4_mapped
        if mapped is not None:
            return mapped in LOOPBACK_V4_NET or mapped in TAILSCALE_CGNAT_NET
        return False

    return ip_obj in LOOPBACK_V4_NET or ip_obj in TAILSCALE_CGNAT_NET


def sanitize_agent_name(raw: str) -> str:
    """Validate and return a safe VCP agent name, blocking path traversal."""
    name = str(raw or "").strip()
    if not name or ".." in name or "/" in name or "\\" in name or not SAFE_AGENT_NAME_RE.fullmatch(name):
        raise ConfigError(f"非法的 VCP Agent 名称：{raw!r}")
    return name


def mask_secret(secret: str) -> str:
    """Return a masked token string safe for logs and status output."""
    val = str(secret or "").strip()
    if not val:
        return "(未配置)"
    if len(val) <= 8:
        return "***"
    return f"{val[:3]}***{val[-3:]}"


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace any occurrence of configured secret values with ``[REDACTED]``."""
    out = str(text or "")
    for sec in secrets:
        clean = str(sec or "").strip()
        if len(clean) >= 4 and clean in out:
            out = out.replace(clean, "[REDACTED]")
    return out


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


def _as_int(value: Any, default: int, *, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _as_str_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple, set)):
        return tuple(str(v).strip() for v in value if str(v or "").strip())
    if isinstance(value, str) and value.strip():
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return ()


@dataclass(frozen=True)
class FileWatchRule:
    """Generic background incremental file/JSONL subscription rule."""

    path: str
    agent_name: str
    fmt: str = "jsonl"  # "jsonl" or "text"
    label: str = "外部插件记录"
    max_lines_per_tick: int = 20


def parse_file_watch_rules(raw: Any) -> tuple[FileWatchRule, ...]:
    """Parse configured silent file watch rules defensively."""
    if not isinstance(raw, (list, tuple)):
        return ()
    rules: list[FileWatchRule] = []
    for item in raw:
        obj: Any = item
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                continue
        if not isinstance(obj, Mapping):
            continue
        path = str(obj.get("path") or "").strip()
        agent = str(obj.get("agent_name") or obj.get("agentName") or "").strip()
        if not path or not agent:
            continue
        try:
            agent = sanitize_agent_name(agent)
        except ConfigError:
            continue
        fmt = str(obj.get("format") or obj.get("fmt") or "jsonl").strip().lower()
        if fmt not in {"jsonl", "text"}:
            fmt = "jsonl"
        label = str(obj.get("label") or "外部插件记录").strip() or "外部插件记录"
        max_lines = _as_int(obj.get("max_lines_per_tick"), 20, minimum=1, maximum=200)
        rules.append(
            FileWatchRule(
                path=path,
                agent_name=agent,
                fmt=fmt,
                label=label,
                max_lines_per_tick=max_lines,
            )
        )
    return tuple(rules)


@dataclass(frozen=True)
class VcpPluginConfig:
    """Validated runtime configuration for astrbot_plugin_vcp."""

    # Connection
    vcp_url: str = "http://127.0.0.1:6005"
    human_tool_url: str = "http://127.0.0.1:6007"
    memory_token: str = ""
    human_tool_token: str = ""
    everything_url: str = ""
    everything_username: str = ""
    everything_password: str = ""
    vcp_toolbox_root: str = ""
    frontend_source: str = "AstrBot"
    default_user_name: str = "User"
    request_timeout_seconds: int = 45
    memory_timeout_seconds: int = 8

    # Access & sessions
    default_agent: str = ""
    session_bindings: dict[str, str] = field(default_factory=dict)
    allowed_user_ids: tuple[str, ...] = field(default_factory=tuple)
    admin_only: bool = False
    sync_persona_manager: bool = True

    # Memory & 4-gate integration
    enable_passive_recall: bool = True
    enable_onering_delta: bool = True
    enable_onering_sync: bool = True
    prefix_cache_friendly: bool = True
    recall_max_chars: int = 6000
    recall_k: int = 5
    onering_read_limit: int = 8
    enable_timeline_recall: bool = True
    onering_bootstrap_limit: int = 3
    smart_recall_filter: bool = True
    state_delta_capture: bool = True
    proactive_send_capture: bool = True
    sync_command_plugins: bool = False
    enable_companion_bridge: bool = True

    # Tool toggles
    enable_search_files_tool: bool = True
    enable_projectforge_tool: bool = False

    # Generic silent file watchers
    file_watchers_enabled: bool = False
    file_watchers_poll_interval: int = 60
    file_watch_rules: tuple[FileWatchRule, ...] = field(default_factory=tuple)

    @property
    def secret_values(self) -> tuple[str, ...]:
        return tuple(
            s
            for s in (self.memory_token, self.human_tool_token, self.everything_password)
            if s
        )

    def redact(self, text: str) -> str:
        return redact_secrets(text, self.secret_values)

    def is_user_allowed(self, user_id: str, *, is_admin: bool = False) -> bool:
        if self.admin_only and not is_admin:
            return False
        if not self.allowed_user_ids:
            return True
        return str(user_id or "").strip() in self.allowed_user_ids or is_admin

    def public_summary(self) -> dict[str, Any]:
        return {
            "vcp_url": self.vcp_url,
            "human_tool_url": self.human_tool_url,
            "everything_url": self.everything_url,
            "memory_token": mask_secret(self.memory_token),
            "human_tool_token": mask_secret(self.human_tool_token),
            "frontend_source": self.frontend_source,
            "default_user_name": self.default_user_name,
            "default_agent": self.default_agent,
            "prefix_cache_friendly": self.prefix_cache_friendly,
            "enable_companion_bridge": self.enable_companion_bridge,
            "enable_search_files_tool": self.enable_search_files_tool,
            "enable_projectforge_tool": self.enable_projectforge_tool,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "VcpPluginConfig":
        """Parse either nested AstrBot WebUI schema config or flat test dict safely."""
        data = raw if isinstance(raw, Mapping) else {}
        conn = data.get("connection") if isinstance(data.get("connection"), Mapping) else {}
        access = data.get("access_and_sessions") if isinstance(data.get("access_and_sessions"), Mapping) else {}
        mem = data.get("memory_and_gates") if isinstance(data.get("memory_and_gates"), Mapping) else {}
        tools = data.get("tools") if isinstance(data.get("tools"), Mapping) else {}
        watchers = data.get("file_watchers") if isinstance(data.get("file_watchers"), Mapping) else {}

        def pick(section: Mapping[str, Any], key: str, default: Any) -> Any:
            if key in section and section[key] is not None:
                return section[key]
            if key in data and data[key] is not None:
                return data[key]
            return default

        vcp_url = str(pick(conn, "vcp_url", "http://127.0.0.1:6005") or "").strip().rstrip("/")
        if not vcp_url:
            vcp_url = "http://127.0.0.1:6005"

        human_tool_url = str(pick(conn, "human_tool_url", "http://127.0.0.1:6007") or "").strip().rstrip("/")
        if not human_tool_url:
            human_tool_url = "http://127.0.0.1:6007"

        everything_url = str(pick(conn, "everything_url", "") or "").strip().rstrip("/")

        raw_bindings = pick(access, "session_bindings", {})
        clean_bindings: dict[str, str] = {}
        if isinstance(raw_bindings, Mapping):
            for umo, agent in raw_bindings.items():
                umo_s = str(umo or "").strip()
                agent_s = str(agent or "").strip()
                if umo_s and agent_s:
                    try:
                        clean_bindings[umo_s] = sanitize_agent_name(agent_s)
                    except ConfigError:
                        continue

        default_agent_raw = str(pick(access, "default_agent", "") or "").strip()
        default_agent = ""
        if default_agent_raw:
            try:
                default_agent = sanitize_agent_name(default_agent_raw)
            except ConfigError:
                default_agent = ""

        return cls(
            vcp_url=vcp_url,
            human_tool_url=human_tool_url,
            memory_token=str(pick(conn, "memory_token", "") or "").strip(),
            human_tool_token=str(pick(conn, "human_tool_token", "") or "").strip(),
            everything_url=everything_url,
            everything_username=str(pick(conn, "everything_username", "") or "").strip(),
            everything_password=str(pick(conn, "everything_password", "") or "").strip(),
            vcp_toolbox_root=str(pick(conn, "vcp_toolbox_root", "") or "").strip(),
            frontend_source=str(pick(conn, "frontend_source", "AstrBot") or "AstrBot").strip() or "AstrBot",
            default_user_name=str(pick(conn, "default_user_name", "User") or "User").strip() or "User",
            request_timeout_seconds=_as_int(pick(conn, "request_timeout_seconds", 45), 45, minimum=3, maximum=300),
            memory_timeout_seconds=_as_int(pick(conn, "memory_timeout_seconds", 8), 8, minimum=1, maximum=60),
            default_agent=default_agent,
            session_bindings=clean_bindings,
            allowed_user_ids=_as_str_list(pick(access, "allowed_user_ids", ())),
            admin_only=_as_bool(pick(access, "admin_only", False), False),
            sync_persona_manager=_as_bool(pick(access, "sync_persona_manager", True), True),
            enable_passive_recall=_as_bool(pick(mem, "enable_passive_recall", True), True),
            enable_onering_delta=_as_bool(pick(mem, "enable_onering_delta", True), True),
            enable_onering_sync=_as_bool(pick(mem, "enable_onering_sync", True), True),
            prefix_cache_friendly=_as_bool(pick(mem, "prefix_cache_friendly", True), True),
            recall_max_chars=_as_int(pick(mem, "recall_max_chars", 6000), 6000, minimum=800, maximum=24000),
            recall_k=_as_int(pick(mem, "recall_k", 5), 5, minimum=1, maximum=30),
            onering_read_limit=_as_int(pick(mem, "onering_read_limit", 8), 8, minimum=1, maximum=50),
            enable_timeline_recall=_as_bool(pick(mem, "enable_timeline_recall", True), True),
            onering_bootstrap_limit=_as_int(pick(mem, "onering_bootstrap_limit", 3), 3, minimum=0, maximum=15),
            smart_recall_filter=_as_bool(pick(mem, "smart_recall_filter", True), True),
            state_delta_capture=_as_bool(pick(mem, "state_delta_capture", True), True),
            proactive_send_capture=_as_bool(pick(mem, "proactive_send_capture", True), True),
            sync_command_plugins=_as_bool(pick(mem, "sync_command_plugins", False), False),
            enable_companion_bridge=_as_bool(pick(mem, "enable_companion_bridge", True), True),
            enable_search_files_tool=_as_bool(pick(tools, "enable_search_files_tool", True), True),
            enable_projectforge_tool=_as_bool(pick(tools, "enable_projectforge_tool", False), False),
            file_watchers_enabled=_as_bool(
                watchers.get("enabled", data.get("file_watchers_enabled", False)), False
            ),
            file_watchers_poll_interval=_as_int(
                watchers.get("poll_interval_seconds", data.get("file_watchers_poll_interval", 60)),
                60,
                minimum=10,
                maximum=3600,
            ),
            file_watch_rules=parse_file_watch_rules(
                watchers.get("rules", data.get("file_watch_rules", ()))
            ),
        )
