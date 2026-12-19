"""Generic background incremental file/JSONL watcher for silent third-party plugins."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Mapping

from .client import VcpAsyncClient, VcpClientError
from .config import FileWatchRule, VcpPluginConfig
from .ecosystem_collector import EcosystemExperienceCollector
from .memory_guard import summarize_for_onering
from .session_store import SessionStore


def _extract_jsonl_text(line: str) -> str:
    try:
        obj = json.loads(line)
    except ValueError:
        return line.strip()
    if isinstance(obj, Mapping):
        for key in ("content", "text", "summary", "message", "diary", "body"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return json.dumps(obj, ensure_ascii=False)
    return str(obj).strip()


class SilentFileWatcher:
    """Polls user-configured local files/JSONL incrementally and forwards deltas to VCP OneRing."""

    def __init__(
        self,
        *,
        config: VcpPluginConfig,
        client: VcpAsyncClient,
        sessions: SessionStore,
        logger: Any = None,
    ) -> None:
        self._config = config
        self._client = client
        self._sessions = sessions
        self._logger = logger
        self._task: asyncio.Task[None] | None = None
        self._collector = self._build_collector(config)

    def _build_collector(self, config: VcpPluginConfig) -> EcosystemExperienceCollector:
        output_jsonl: Path | None = None
        for rule in config.file_watch_rules:
            raw_path = str(rule.path or "").strip()
            if raw_path and (str(rule.fmt or "").lower() == "jsonl" or raw_path.lower().endswith(".jsonl")):
                output_jsonl = Path(raw_path)
                break
        return EcosystemExperienceCollector(
            output_jsonl=output_jsonl,
            user_name=config.default_user_name or "User",
            logger=self._logger,
        )

    async def update_config(self, config: VcpPluginConfig) -> None:
        self._config = config
        self._collector = self._build_collector(config)
        if not config.file_watchers_enabled or not config.file_watch_rules:
            await self.stop()
        else:
            self.start()

    def start(self) -> None:
        if not self._config.file_watchers_enabled or not self._config.file_watch_rules:
            return
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop(), name="astrbot_plugin_vcp_file_watcher")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        while True:
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._logger:
                    self._logger.debug("[VCP] 文件订阅轮询异常: %s", type(exc).__name__)
            await asyncio.sleep(max(10, self._config.file_watchers_poll_interval))

    async def poll_once(self) -> int:
        """Collect ecosystem plugin experiences and sync new JSONL entries to OneRing."""
        if self._config.file_watchers_enabled and self._config.file_watch_rules:
            try:
                await asyncio.to_thread(self._collector.collect_once)
            except Exception as exc:
                if self._logger:
                    self._logger.debug("[VCP] 生态经历采集异常: %s", type(exc).__name__)
        synced = 0
        for rule in self._config.file_watch_rules:
            synced += await self._poll_rule(rule)
        return synced

    async def _poll_rule(self, rule: FileWatchRule) -> int:
        path = Path(rule.path)
        if not path.is_file():
            return 0
        try:
            size = path.stat().st_size
        except OSError:
            return 0

        offset = self._sessions.get_file_offset(rule.path)
        if size < offset:
            # File truncated or rotated
            offset = 0
        if size == offset:
            return 0

        max_chunk = 128 * 1024
        try:
            with path.open("rb") as fh:
                fh.seek(offset)
                chunk = fh.read(max_chunk)
        except OSError:
            return 0

        if not chunk:
            return 0

        at_eof = (offset + len(chunk)) >= size
        raw_byte_lines = chunk.splitlines(keepends=True)
        if not at_eof and raw_byte_lines and not raw_byte_lines[-1].endswith((b"\n", b"\r")):
            raw_byte_lines = raw_byte_lines[:-1]
            if not raw_byte_lines:
                return 0

        bytes_consumed = 0
        raw_lines: list[str] = []
        for bline in raw_byte_lines:
            decoded = bline.decode("utf-8", errors="ignore").strip()
            if not decoded:
                bytes_consumed += len(bline)
                continue
            if len(raw_lines) >= rule.max_lines_per_tick:
                break
            raw_lines.append(decoded)
            bytes_consumed += len(bline)

        new_offset = offset + bytes_consumed
        if not raw_lines:
            if new_offset > offset:
                self._sessions.set_file_offset(rule.path, new_offset)
            return 0

        parsed_entries: list[str] = []
        for ln in raw_lines:
            extracted = _extract_jsonl_text(ln) if rule.fmt == "jsonl" else ln
            if extracted:
                parsed_entries.append(extracted)

        if not parsed_entries:
            self._sessions.set_file_offset(rule.path, new_offset)
            return 0

        merged = " | ".join(parsed_entries)
        summary = summarize_for_onering(f"[{rule.label}] {merged}", max_chars=480)
        try:
            await self._client.antigravity_record_onering(
                rule.agent_name,
                assistant_text=summary,
                frontend_source=f"{self._config.frontend_source}:FileWatch",
            )
            self._sessions.set_file_offset(rule.path, new_offset)
            return len(parsed_entries)
        except VcpClientError:
            return 0
