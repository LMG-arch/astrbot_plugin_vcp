"""Persistent session binding, OneRing watermarks, and sliding RAG dedup store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
from typing import Any, Mapping


RECENT_WINDOW_TURNS = 5


@dataclass
class SessionRecord:
    """Per-session (unified_msg_origin) VCP binding & sync state."""

    umo: str
    agent_name: str
    last_seen_onering_id: int = 0
    last_synced_turn_hash: str = ""
    last_state_hash: str = ""
    last_history_watermark: int = 0
    recent_injected_keys: list[list[str]] = field(default_factory=list)
    bound_at: str = ""

    def skip_key_set(self) -> set[str]:
        keys: set[str] = set()
        for turn_keys in self.recent_injected_keys[-RECENT_WINDOW_TURNS:]:
            for k in turn_keys:
                if k:
                    keys.add(k)
        return keys

    def push_injected_keys(self, keys: list[str]) -> None:
        clean = [str(k).strip() for k in keys if str(k or "").strip()]
        self.recent_injected_keys.append(clean)
        if len(self.recent_injected_keys) > RECENT_WINDOW_TURNS:
            self.recent_injected_keys = self.recent_injected_keys[-RECENT_WINDOW_TURNS:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "umo": self.umo,
            "agent_name": self.agent_name,
            "last_seen_onering_id": self.last_seen_onering_id,
            "last_synced_turn_hash": self.last_synced_turn_hash,
            "last_state_hash": self.last_state_hash,
            "last_history_watermark": self.last_history_watermark,
            "recent_injected_keys": self.recent_injected_keys[-RECENT_WINDOW_TURNS:],
            "bound_at": self.bound_at,
        }

    @classmethod
    def from_dict(cls, umo: str, data: Mapping[str, Any]) -> "SessionRecord":
        raw_recent = data.get("recent_injected_keys")
        recent: list[list[str]] = []
        if isinstance(raw_recent, list):
            for entry in raw_recent[-RECENT_WINDOW_TURNS:]:
                if isinstance(entry, list):
                    recent.append([str(k) for k in entry if k])
        return cls(
            umo=umo,
            agent_name=str(data.get("agent_name") or "").strip(),
            last_seen_onering_id=int(data.get("last_seen_onering_id") or 0),
            last_synced_turn_hash=str(data.get("last_synced_turn_hash") or ""),
            last_state_hash=str(data.get("last_state_hash") or ""),
            last_history_watermark=int(data.get("last_history_watermark") or 0),
            recent_injected_keys=recent,
            bound_at=str(data.get("bound_at") or ""),
        )


class SessionStore:
    """Atomic JSON persistence for session bindings and watermarks."""

    def __init__(self, data_dir: Path, preset_bindings: Mapping[str, str] | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.store_path = self.data_dir / "sessions.json"
        self._preset_bindings: dict[str, str] = dict(preset_bindings or {})
        self._sessions: dict[str, SessionRecord] = {}
        self._explicitly_unbound: set[str] = set()
        self._file_watch_offsets: dict[str, int] = {}

    def load(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        raw: dict[str, Any] = {}
        if self.store_path.is_file():
            try:
                loaded = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
            except (OSError, ValueError):
                raw = {}

        self._sessions.clear()
        raw_sessions = raw.get("sessions")
        if isinstance(raw_sessions, dict):
            for umo, rec_data in raw_sessions.items():
                if isinstance(rec_data, Mapping) and rec_data.get("agent_name"):
                    self._sessions[str(umo)] = SessionRecord.from_dict(str(umo), rec_data)

        raw_unbound = raw.get("explicitly_unbound")
        self._explicitly_unbound = (
            {str(u) for u in raw_unbound if u} if isinstance(raw_unbound, list) else set()
        )

        raw_offsets = raw.get("file_watch_offsets")
        self._file_watch_offsets = {}
        if isinstance(raw_offsets, dict):
            for k, v in raw_offsets.items():
                try:
                    self._file_watch_offsets[str(k)] = max(0, int(v))
                except (TypeError, ValueError):
                    continue

        # Apply preset WebUI bindings unless explicitly unbound at runtime
        for umo, agent_name in self._preset_bindings.items():
            if umo not in self._sessions and umo not in self._explicitly_unbound:
                self._sessions[umo] = SessionRecord(
                    umo=umo,
                    agent_name=agent_name,
                    bound_at=datetime.now(timezone.utc).isoformat(),
                )

    def save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "sessions": {umo: rec.to_dict() for umo, rec in self._sessions.items()},
            "explicitly_unbound": sorted(self._explicitly_unbound),
            "file_watch_offsets": self._file_watch_offsets,
        }
        tmp = self.data_dir / f".sessions.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.store_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def get(self, umo: str) -> SessionRecord | None:
        return self._sessions.get(str(umo or "").strip())

    def update_preset_bindings(self, preset_bindings: Mapping[str, str] | None) -> None:
        self._preset_bindings = {
            str(k).strip(): str(v).strip()
            for k, v in (preset_bindings or {}).items()
            if str(k).strip() and str(v).strip()
        }

    def get_agent(self, umo: str) -> str | None:
        rec = self.get(umo)
        return rec.agent_name if rec and rec.agent_name else None

    def bind(self, umo: str, agent_name: str) -> SessionRecord:
        clean_umo = str(umo or "").strip()
        clean_agent = str(agent_name or "").strip()
        existing = self._sessions.get(clean_umo)
        if existing and existing.agent_name == clean_agent:
            self._explicitly_unbound.discard(clean_umo)
            return existing
        rec = SessionRecord(
            umo=clean_umo,
            agent_name=clean_agent,
            bound_at=datetime.now(timezone.utc).isoformat(),
        )
        self._sessions[clean_umo] = rec
        self._explicitly_unbound.discard(clean_umo)
        self.save()
        return rec

    def unbind(self, umo: str) -> str | None:
        clean_umo = str(umo or "").strip()
        removed = self._sessions.pop(clean_umo, None)
        if clean_umo in self._preset_bindings:
            self._explicitly_unbound.add(clean_umo)
        self.save()
        return removed.agent_name if removed else None

    def all_bindings(self) -> dict[str, SessionRecord]:
        return dict(self._sessions)

    def find_umos_for_agent(self, agent_name: str) -> list[str]:
        low = str(agent_name or "").strip().lower()
        return [umo for umo, rec in self._sessions.items() if rec.agent_name.lower() == low]

    def get_file_offset(self, path: str) -> int:
        return self._file_watch_offsets.get(str(path), 0)

    def set_file_offset(self, path: str, offset: int) -> None:
        self._file_watch_offsets[str(path)] = max(0, int(offset))
        self.save()
