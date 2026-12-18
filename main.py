"""AstrBot v4.x+ full-featured remote VCP integration plugin (astrbot_plugin_vcp)."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime
import inspect
import json
from pathlib import Path
from typing import Any, Mapping

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import Image, Plain
from astrbot.api.star import Context, Star, register

try:
    from astrbot.api.star import StarTools
except Exception:  # pragma: no cover
    from astrbot.core.star.star_tools import StarTools  # type: ignore

try:
    from astrbot.core.provider.entities import ProviderRequest
except Exception:  # pragma: no cover
    ProviderRequest = Any  # type: ignore

try:
    from astrbot.core.agent.message import TextPart
except Exception:  # pragma: no cover
    TextPart = None  # type: ignore

try:
    from astrbot.core.star.filter.command import GreedyStr
except Exception:  # pragma: no cover
    GreedyStr = str  # type: ignore

from .vcp_core import (
    CleanedPersona,
    CompanionMemoryBridge,
    PersonaCache,
    SessionStore,
    SilentFileWatcher,
    StateDeltaTracker,
    TurnToolTrajectory,
    VcpAsyncClient,
    VcpClientError,
    VcpPluginConfig,
    build_recall_query,
    clean_vcp_persona,
    dedup_native_rag_text,
    extract_base64_images,
    filter_onering_delta,
    override_system_prompt,
    sanitize_agent_name,
    summarize_for_onering,
    sync_to_astrbot_persona_manager,
    unbind_from_astrbot_persona_manager,
)
from .vcp_core.config import ConfigError, is_endpoint_allowed
from .vcp_core.memory_guard import clamp_text, sha256_short


ALL_VCP_TOOL_NAMES: tuple[str, ...] = (
    "vcp_recall_memory",
    "vcp_diary_write",
    "vcp_diary_search",
    "vcp_onering_read",
    "vcp_discover_tools",
    "vcp_call_tool",
    "vcp_search_files",
    "vcp_projectforge",
)


def _extract_chain_text(message: Any) -> str:
    """Extract plain text safely from an AstrBot MessageChain or plain string."""
    if isinstance(message, str):
        return message.strip()
    chain = getattr(message, "chain", None)
    if isinstance(chain, list):
        parts: list[str] = []
        for comp in chain:
            txt = getattr(comp, "text", None)
            if isinstance(txt, str) and txt.strip():
                parts.append(txt.strip())
        return " ".join(parts).strip()
    return ""


def _extract_event_reply_text(event: Any) -> str:
    """Extract assistant reply text from AstrMessageEvent after sending."""
    get_res = getattr(event, "get_result", None)
    if callable(get_res):
        res = get_res()
        if res is not None:
            txt = _extract_chain_text(res)
            if txt:
                return txt
            get_plain = getattr(res, "get_plain_text", None)
            if callable(get_plain):
                val = str(get_plain() or "").strip()
                if val:
                    return val
    return ""


def _extract_recent_conversation(req: Any, *, limit: int = 6) -> list[dict[str, str]]:
    """Extract compact [{role, content}] history from ProviderRequest.contexts."""
    contexts = getattr(req, "contexts", None)
    if not isinstance(contexts, list):
        return []
    out: list[dict[str, str]] = []
    for item in contexts[-limit:]:
        if isinstance(item, Mapping):
            role = str(item.get("role") or "").strip().lower()
            content = item.get("content")
        else:
            role = str(getattr(item, "role", "") or "").strip().lower()
            content = getattr(item, "content", "")
        if role not in {"user", "assistant"}:
            continue
        if isinstance(content, list):
            text = " ".join(
                str(p.get("text") if isinstance(p, Mapping) else getattr(p, "text", "") or "").strip()
                for p in content
            ).strip()
        else:
            text = str(content or "").strip()
        if text:
            out.append({"role": role, "content": clamp_text(text, 1200)})
    return out


def _remove_tools_from_request(req: Any, tool_names: tuple[str, ...]) -> None:
    """Dynamically strip specified tool names from ProviderRequest.func_tool."""
    func_tool = getattr(req, "func_tool", None)
    if func_tool is None:
        return

    remove_fn = getattr(func_tool, "remove_tool", None)
    if callable(remove_fn):
        for name in tool_names:
            try:
                remove_fn(name)
            except Exception:
                pass
        empty_fn = getattr(func_tool, "empty", None)
        if callable(empty_fn):
            try:
                if empty_fn():
                    req.func_tool = None
            except Exception:
                pass
        return

    tools_attr = getattr(func_tool, "tools", None)
    if isinstance(tools_attr, list):
        drop = set(tool_names)
        func_tool.tools = [t for t in tools_attr if getattr(t, "name", None) not in drop]
        if not func_tool.tools:
            req.func_tool = None


def _inject_dynamic_block(req: Any, block: str, *, prefix_cache_friendly: bool) -> bool:
    """Inject dynamic per-turn memory/OneRing block without breaking LLM prompt prefix cache."""
    body = str(block or "").strip()
    if not body:
        return False

    if prefix_cache_friendly:
        parts = getattr(req, "extra_user_content_parts", None)
        if TextPart is not None and isinstance(parts, list):
            try:
                part = TextPart(text=body)
                mark_fn = getattr(part, "mark_as_temp", None)
                marked = mark_fn() if callable(mark_fn) else part
                parts.append(marked if isinstance(marked, TextPart) else part)
                return True
            except Exception:
                pass

    cur_sys = str(getattr(req, "system_prompt", "") or "")
    req.system_prompt = f"{cur_sys}\n\n{body}".strip() if cur_sys else body
    return True


@register(
    "astrbot_plugin_vcp",
    "VCP Community",
    "纯远程 Tailscale API 接入 VCPToolBox：会话级人设覆盖、双轨 RAG/OneRing 记忆、工具动态隔离与四总闸生态兼容",
    "1.0.0",
    "https://github.com/LMG-arch/astrbot_plugin_vcp",
)
class VcpPlugin(Star):
    """AstrBot v4.x+ VCP integration plugin."""

    def __init__(self, context: Context, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(context)
        self.context = context
        self.config = config if config is not None else {}
        self.raw_config = self.config
        self.vcp_config = VcpPluginConfig.from_mapping(self.config)

        try:
            self.data_dir = Path(StarTools.get_data_dir("astrbot_plugin_vcp"))
        except Exception:
            self.data_dir = Path("data") / "plugin_data" / "astrbot_plugin_vcp"

        self.sessions = SessionStore(self.data_dir, preset_bindings=self.vcp_config.session_bindings)
        self.personas = PersonaCache(self.data_dir)
        self.client = VcpAsyncClient(self.vcp_config)
        self.state_tracker = StateDeltaTracker()
        self.tool_trajectory = TurnToolTrajectory()
        self.companion_bridge = CompanionMemoryBridge(
            plugin=self,
            context=context,
            config=self.vcp_config,
            client=self.client,
            sessions=self.sessions,
            personas=self.personas,
            logger=logger,
        )
        self.file_watcher = SilentFileWatcher(
            config=self.vcp_config,
            client=self.client,
            sessions=self.sessions,
            logger=logger,
        )

        self._orig_send_message: Any = None
        self._send_wrapped: bool = False
        self._save_lock = asyncio.Lock()
        self._recent_synced_assistant: dict[str, list[tuple[str, str, float]]] = {}
        self._pending_turn_replies: dict[str, tuple[str, float]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        self.sessions.load()
        self.personas.load()

    async def initialize(self) -> None:
        """Install Gate-3 send_message wrapper, attach Companion bridge, and start file watcher."""
        if self.vcp_config.proactive_send_capture:
            self._install_send_message_hook()
        if self.vcp_config.enable_companion_bridge:
            self.companion_bridge.attach()
        self.file_watcher.start()
        for label, ep in (
            ("vcp_url", self.vcp_config.vcp_url),
            ("human_tool_url", self.vcp_config.human_tool_url),
            ("everything_url", self.vcp_config.everything_url),
        ):
            if ep and not is_endpoint_allowed(ep):
                logger.warning(
                    "[VCP] 配置项 %s=%s 未通过 SSRF 安全校验（仅允许 HTTPS、本机回环或 Tailscale 100.64.0.0/10）",
                    label,
                    ep,
                )
        logger.info(
            "[VCP] astrbot_plugin_vcp 已初始化 (vcp=%s, human_tool=%s, bound_sessions=%d)",
            self.vcp_config.vcp_url,
            self.vcp_config.human_tool_url,
            len(self.sessions.all_bindings()),
        )

    async def terminate(self) -> None:
        """Cleanly detach hooks, stop background tasks, and close pooled HTTP client."""
        self.companion_bridge.detach()
        self._uninstall_send_message_hook()
        await self.file_watcher.stop()
        for task in tuple(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()
        self.sessions.save()
        await self.client.aclose()

    def _spawn_bg(self, coro: Any, *, label: str = "bg") -> None:
        try:
            task = asyncio.create_task(coro, name=f"vcp_{label}")
        except RuntimeError:
            if inspect.iscoroutine(coro):
                coro.close()
            return
        self._bg_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    logger.debug("[VCP] 后台任务 %s 忽略异常: %s", label, self.vcp_config.redact(str(exc)))

        task.add_done_callback(_done)

    # ------------------------------------------------------------------
    # Gate 3: Non-invasive, read-only, exception-safe context.send_message wrapper
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_echo_text(text: str) -> str:
        s = re.sub(r"\s+", " ", str(text or "")).strip()
        s = re.sub(r"^\[(?:主动消息|工具轨迹:[^\]]*)\]\s*", "", s).strip()
        return s

    def _is_recent_assistant_echo(
        self,
        umo: str,
        text: str,
        *,
        ttl_seconds: float = 60.0,
        allow_contained_in_prev: bool = False,
        min_prev_coverage: float = 0.0,
    ) -> bool:
        norm = self._normalize_echo_text(text)
        if not norm:
            return False
        now = time.time()
        h = sha256_short(norm)
        bucket = [
            item for item in self._recent_synced_assistant.get(umo, [])
            if now - item[2] <= ttl_seconds
        ]
        self._recent_synced_assistant[umo] = bucket
        for prev_h, prev_norm, _ts in bucket:
            if prev_h == h:
                return True
            if len(norm) >= 6 and len(prev_norm) >= 6:
                if allow_contained_in_prev and norm in prev_norm:
                    return True
                if min_prev_coverage > 0.0 and prev_norm in norm:
                    if len(prev_norm) >= len(norm) * min_prev_coverage:
                        return True
        return False

    def _mark_recent_assistant(self, umo: str, text: str) -> None:
        norm = self._normalize_echo_text(text)
        if not norm:
            return
        now = time.time()
        bucket = [
            item for item in self._recent_synced_assistant.get(umo, [])
            if now - item[2] <= 60.0
        ]
        bucket.append((sha256_short(norm), norm, now))
        self._recent_synced_assistant[umo] = bucket[-20:]

    async def _reload_runtime_config(self) -> None:
        """Hot-reload VcpPluginConfig in-place from AstrBot WebUI ``self.config``."""
        new_cfg = VcpPluginConfig.from_mapping(self.config)
        self.vcp_config = new_cfg
        self.client.update_config(new_cfg)
        self.companion_bridge.update_config(new_cfg)
        if new_cfg.enable_companion_bridge:
            self.companion_bridge.attach()
        else:
            self.companion_bridge.detach()
        await self.file_watcher.update_config(new_cfg)
        self.sessions.update_preset_bindings(new_cfg.session_bindings)
        if new_cfg.proactive_send_capture:
            self._install_send_message_hook()
        else:
            self._uninstall_send_message_hook()
        for label, ep in (("vcp_url", new_cfg.vcp_url), ("human_tool_url", new_cfg.human_tool_url), ("everything_url", new_cfg.everything_url)):
            if ep and not is_endpoint_allowed(ep):
                logger.warning("[VCP] 配置项 %s=%s 未通过 SSRF 安全校验", label, ep)

    def _install_send_message_hook(self) -> None:
        if self._send_wrapped:
            return
        orig = getattr(self.context, "send_message", None)
        if not callable(orig):
            return
        self._orig_send_message = orig

        async def _wrapped_send_message(session: Any, message: Any, *args: Any, **kwargs: Any) -> Any:
            result = await orig(session, message, *args, **kwargs)
            try:
                umo = str(getattr(session, "unified_msg_origin", None) or session or "").strip()
                if umo:
                    agent_name = self.sessions.get_agent(umo)
                    if agent_name and self.vcp_config.enable_onering_sync:
                        text = _extract_chain_text(message)
                        if text and len(text) >= 2 and not self._is_recent_assistant_echo(umo, text, allow_contained_in_prev=True):
                            self._mark_recent_assistant(umo, text)
                            summary = summarize_for_onering(f"[主动消息] {text}", max_chars=480)
                            self._spawn_bg(
                                self._sync_onering_safe(
                                    umo,
                                    agent_name,
                                    assistant_text=summary,
                                    frontend_source=f"{self.vcp_config.frontend_source}:Proactive",
                                ),
                                label="proactive_send",
                            )
            except Exception:
                # Never disrupt message delivery
                pass
            return result

        setattr(self.context, "send_message", _wrapped_send_message)
        self._send_wrapped = True

    def _uninstall_send_message_hook(self) -> None:
        if self._send_wrapped and self._orig_send_message is not None:
            setattr(self.context, "send_message", self._orig_send_message)
        self._send_wrapped = False
        self._orig_send_message = None

    async def _sync_onering_safe(
        self,
        umo: str,
        agent_name: str,
        *,
        user_text: str = "",
        assistant_text: str = "",
        frontend_source: str = "",
    ) -> None:
        try:
            res = await self.client.antigravity_record_onering(
                agent_name,
                user_text=user_text,
                assistant_text=assistant_text,
                sender_name=self.vcp_config.default_user_name,
                frontend_source=frontend_source or self.vcp_config.frontend_source,
            )
            async with self._save_lock:
                rec = self.sessions.get(umo)
                if rec and isinstance(res, Mapping) and isinstance(res.get("inserted"), list):
                    changed = False
                    for item in res["inserted"]:
                        if isinstance(item, Mapping):
                            try:
                                item_id = int(item.get("id") or 0)
                            except (TypeError, ValueError):
                                continue
                            if item_id > rec.last_seen_onering_id:
                                rec.last_seen_onering_id = item_id
                                changed = True
                    if changed:
                        self.sessions.save()
        except VcpClientError as exc:
            logger.debug("[VCP] OneRing 异步写入降级忽略: %s", exc)

    async def _ensure_persona(self, agent_name: str, *, force_refresh: bool = False) -> CleanedPersona:
        if not force_refresh:
            cached = self.personas.get(agent_name)
            if cached is not None:
                return cached
        fetched = await self.client.fetch_remote_persona(agent_name)
        if fetched is not None:
            self.personas.put(fetched)
            return fetched
        cached = self.personas.get(agent_name)
        if cached is not None:
            return cached
        return clean_vcp_persona(agent_name, f"你是 {agent_name}。", source="fallback:minimal")

    def _check_permission(self, event: AstrMessageEvent) -> bool:
        user_id = str(getattr(event, "get_sender_id", lambda: "")() or "")
        is_admin = bool(getattr(event, "is_admin", lambda: False)())
        return self.vcp_config.is_user_allowed(user_id, is_admin=is_admin)

    # ------------------------------------------------------------------
    # Gate 1 + Gate 2 Front Door (priority=500000)
    # ------------------------------------------------------------------
    @filter.on_llm_request(priority=500000)
    async def on_llm_request_front(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """Front gate: isolate unbound sessions; override persona & inject dual-track memory for bound ones."""
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        rec = self.sessions.get(umo)
        if rec is None or not rec.agent_name:
            # Unbound session: zero VCP overhead, hide all vcp_* tools
            _remove_tools_from_request(req, ALL_VCP_TOOL_NAMES)
            return

        # Lazy-attach companion bridge if private_companion loaded after us
        if self.vcp_config.enable_companion_bridge and not self.companion_bridge.attached:
            self.companion_bridge.attach()

        # Respect optional tool toggles
        disabled_tools: list[str] = []
        if not self.vcp_config.enable_search_files_tool:
            disabled_tools.append("vcp_search_files")
        if not self.vcp_config.enable_projectforge_tool:
            disabled_tools.append("vcp_projectforge")
        if disabled_tools:
            _remove_tools_from_request(req, tuple(disabled_tools))

        agent_name = rec.agent_name

        # Gate 1: Override native persona cleanly with cleaned VCP Agent persona
        persona = await self._ensure_persona(agent_name)
        req.system_prompt = override_system_prompt(
            str(getattr(req, "system_prompt", "") or ""),
            persona,
            user_name=self.vcp_config.default_user_name,
            include_tool_hint=True,
        )

        # Dual-track passive memory recall + OneRing delta
        user_prompt = str(getattr(req, "prompt", "") or getattr(event, "message_str", "") or "").strip()
        dynamic_sections: list[str] = []
        store_dirty = False

        if user_prompt and (self.vcp_config.enable_passive_recall or self.vcp_config.enable_onering_delta):
            conv = _extract_recent_conversation(req, limit=8)
            if self.vcp_config.enable_passive_recall:
                if self.vcp_config.smart_recall_filter:
                    eff_query, _skipped = build_recall_query(user_prompt, conv)
                else:
                    eff_query = user_prompt
            else:
                eff_query = ""
            recalled = await self.client.dual_track_recall(
                agent_name,
                eff_query,
                diaries=persona.diaries,
                conversation=conv,
                k=self.vcp_config.recall_k,
                max_chars=self.vcp_config.recall_max_chars,
                include_onering=self.vcp_config.enable_onering_delta,
                onering_limit=self.vcp_config.onering_read_limit,
                passive=True,
            )

            expanded = str(recalled.get("expandedText") or "").strip()
            if expanded and self.vcp_config.enable_passive_recall:
                deduped_text, newly_injected = dedup_native_rag_text(
                    expanded,
                    skip_keys=rec.skip_key_set(),
                    explicit_keys=recalled.get("explicitKeys") or (),
                )
                if deduped_text:
                    dynamic_sections.append(
                        f"[vcp-memory-recall · {agent_name}]\n{clamp_text(deduped_text, self.vcp_config.recall_max_chars)}"
                    )
                if newly_injected:
                    rec.push_injected_keys(newly_injected)
                    store_dirty = True

            if self.vcp_config.enable_onering_delta and isinstance(recalled.get("oneRing"), Mapping):
                or_data = recalled["oneRing"]
                msgs = or_data.get("messages")
                memo_obj = or_data.get("memo")
                memo_summary = str(memo_obj.get("summary") or "").strip() if isinstance(memo_obj, Mapping) else ""
                delta_text, next_seen_id = filter_onering_delta(
                    msgs if isinstance(msgs, list) else [],
                    last_seen_id=rec.last_seen_onering_id,
                    own_frontend_source=self.vcp_config.frontend_source,
                    agent_name=agent_name,
                    default_user_name=self.vcp_config.default_user_name,
                    memo_summary=memo_summary,
                    bootstrap_limit=self.vcp_config.onering_bootstrap_limit,
                )
                if next_seen_id > rec.last_seen_onering_id:
                    rec.last_seen_onering_id = next_seen_id
                    store_dirty = True
                if delta_text:
                    dynamic_sections.append(delta_text)

        if dynamic_sections:
            weekdays = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
            now = datetime.now()
            time_hdr = f"[当前时间: {now.strftime('%Y-%m-%d %H:%M')} {weekdays[now.weekday()]}]"
            _inject_dynamic_block(
                req,
                time_hdr + "\n\n" + "\n\n".join(dynamic_sections),
                prefix_cache_friendly=self.vcp_config.prefix_cache_friendly,
            )

        raw_contexts = getattr(req, "contexts", None)
        if isinstance(raw_contexts, list):
            cur_len = len(raw_contexts)
            if rec.last_history_watermark > 0 and cur_len > rec.last_history_watermark and self.vcp_config.enable_onering_sync:
                delta_msgs = raw_contexts[rec.last_history_watermark:]
                for idx_m, msg in enumerate(delta_msgs):
                    role = str(msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", "") or "").strip().lower()
                    if role != "assistant":
                        continue
                    prev_role = ""
                    if idx_m > 0:
                        pm = delta_msgs[idx_m - 1]
                        prev_role = str(pm.get("role") if isinstance(pm, Mapping) else getattr(pm, "role", "") or "").strip().lower()
                    # Standalone assistant message with no preceding user turn in delta => proactive history injection
                    if prev_role == "user":
                        continue
                    content = msg.get("content") if isinstance(msg, Mapping) else getattr(msg, "content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            str(p.get("text") if isinstance(p, Mapping) else getattr(p, "text", "") or "").strip()
                            for p in content
                        ).strip()
                    body_txt = summarize_for_onering(str(content or ""), max_chars=420)
                    if body_txt and len(body_txt) >= 4:
                        h = sha256_short(f"{rec.agent_name}::wm::{body_txt[:160]}")
                        if h != rec.last_synced_turn_hash:
                            rec.last_synced_turn_hash = h
                            self._spawn_bg(
                                self._sync_onering_safe(
                                    umo,
                                    rec.agent_name,
                                    assistant_text=f"[主动历史补同步] {body_txt}",
                                    frontend_source=f"{self.vcp_config.frontend_source}:Proactive",
                                ),
                                label="history_wm_sync",
                            )
            if cur_len != rec.last_history_watermark:
                rec.last_history_watermark = cur_len
                store_dirty = True

        if store_dirty:
            self.sessions.save()

        # Gate 2 Front snapshot (taken AFTER our own persona & memory injection)
        if self.vcp_config.state_delta_capture:
            self.state_tracker.snapshot_front(
                umo,
                system_prompt=str(getattr(req, "system_prompt", "") or ""),
                contexts=getattr(req, "contexts", None),
                extra_user_content_parts=getattr(req, "extra_user_content_parts", None),
                request_id=id(req),
            )

    # ------------------------------------------------------------------
    # Gate 2 Back Door (priority=-999999)
    # ------------------------------------------------------------------
    @filter.on_llm_request(priority=-999999)
    async def on_llm_request_back(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """Back gate: capture state/mood/schedule deltas injected by other plugins after front gate."""
        if not self.vcp_config.state_delta_capture:
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        rec = self.sessions.get(umo)
        if rec is None or not rec.agent_name:
            return

        delta, new_hash = self.state_tracker.extract_back_delta(
            umo,
            system_prompt=str(getattr(req, "system_prompt", "") or ""),
            contexts=getattr(req, "contexts", None),
            extra_user_content_parts=getattr(req, "extra_user_content_parts", None),
            previous_hash=rec.last_state_hash,
            request_id=id(req),
        )
        if not delta:
            return

        rec.last_state_hash = new_hash
        self.sessions.save()
        self._spawn_bg(
            self._sync_onering_safe(
                umo,
                rec.agent_name,
                assistant_text=f"[生态状态更新] {delta}",
                frontend_source=f"{self.vcp_config.frontend_source}:State",
            ),
            label="state_delta",
        )

    # ------------------------------------------------------------------
    # Gate 4: Tool trajectory capture + after_message_sent OneRing sync
    # ------------------------------------------------------------------
    @filter.on_using_llm_tool()
    async def on_using_llm_tool(self, event: AstrMessageEvent, tool: Any, tool_args: Any) -> None:
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        if not self.sessions.get_agent(umo):
            return
        name = str(getattr(tool, "name", "") or "")
        if name:
            self.tool_trajectory.record_start(umo, name, tool_args)

    @filter.on_llm_tool_respond()
    async def on_llm_tool_respond(
        self,
        event: AstrMessageEvent,
        tool: Any,
        tool_args: Any,
        tool_result: Any = None,
    ) -> None:
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        if not self.sessions.get_agent(umo):
            return
        name = str(getattr(tool, "name", "") or "")
        if name:
            self.tool_trajectory.record_result(umo, name, tool_result)

    @filter.on_llm_response()
    async def on_llm_response_capture(self, event: AstrMessageEvent, resp: Any) -> None:
        """Capture complete LLM completion_text before streaming/segmented delivery."""
        if getattr(resp, "is_chunk", False) is True:
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        if not umo or not self.sessions.get_agent(umo):
            return
        text = str(getattr(resp, "completion_text", None) or "").strip()
        if not text:
            chain = getattr(resp, "result_chain", None)
            if chain is not None:
                text = _extract_chain_text(chain)
        if text:
            self._pending_turn_replies[umo] = (text, time.time())

    @filter.after_message_sent()
    async def after_message_sent(self, event: AstrMessageEvent) -> None:
        """Sync turn summary + tool trajectory to VCP OneRing after reply delivery."""
        if not self.vcp_config.enable_onering_sync:
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        rec = self.sessions.get(umo)
        if rec is None or not rec.agent_name:
            return

        raw_user = str(getattr(event, "message_str", "") or "").strip()
        if raw_user.startswith("/vcp"):
            self.tool_trajectory.clear(umo)
            self._pending_turn_replies.pop(umo, None)
            return
        if raw_user.startswith("/") and not self.vcp_config.sync_command_plugins:
            self.tool_trajectory.clear(umo)
            self._pending_turn_replies.pop(umo, None)
            return

        cached_reply = self._pending_turn_replies.pop(umo, None)
        raw_reply = ""
        if cached_reply and (time.time() - cached_reply[1] <= 120.0):
            raw_reply = cached_reply[0]
        if not raw_reply:
            raw_reply = _extract_event_reply_text(event)

        tool_summary = self.tool_trajectory.consume_summary(umo)
        if not raw_user and not raw_reply:
            return

        user_sum = summarize_for_onering(raw_user, max_chars=400)

        # Deduplicate against Gate-3 _wrapped_send_message proactive/segmented echo
        if raw_reply and self._is_recent_assistant_echo(umo, raw_reply, allow_contained_in_prev=True, min_prev_coverage=0.6):
            reply_sum = ""
        else:
            if raw_reply:
                self._mark_recent_assistant(umo, raw_reply)
            reply_sum = summarize_for_onering(raw_reply, max_chars=480)

        assistant_sum = (
            summarize_for_onering(f"[工具轨迹: {tool_summary}] {reply_sum}", max_chars=600)
            if tool_summary and reply_sum
            else (reply_sum or (f"[工具轨迹: {tool_summary}]" if tool_summary else ""))
        )
        if not user_sum and not assistant_sum:
            return

        turn_hash = sha256_short(f"{rec.agent_name}::{user_sum}::{assistant_sum[:160]}")
        if turn_hash == rec.last_synced_turn_hash:
            return
        async with self._save_lock:
            rec.last_synced_turn_hash = turn_hash
            self.sessions.save()

        self._spawn_bg(
            self._sync_onering_safe(
                umo,
                rec.agent_name,
                user_text=user_sum,
                assistant_text=assistant_sum,
                frontend_source=self.vcp_config.frontend_source,
            ),
            label="turn_sync",
        )

    # ------------------------------------------------------------------
    # LLM Tools (strictly flat primitive parameters — NO anyOf/oneOf schemas)
    # ------------------------------------------------------------------
    def _bound_agent_or_error(self, event: AstrMessageEvent) -> tuple[str | None, str]:
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        agent = self.sessions.get_agent(umo)
        if not agent:
            return None, "当前会话未绑定 VCP Agent，无法调用 VCP 工具。"
        return agent, ""

    @filter.llm_tool(name="vcp_recall_memory")
    async def vcp_recall_memory(
        self,
        event: AstrMessageEvent,
        query: str,
        deep: bool = False,
        include_onering: bool = True,
        limit: int = 6,
    ) -> str:
        """主动检索当前绑定 VCP Agent 的长期日记记忆（原生 RAG / RiverMemo）、OneRing 跨端流水，或开启 deep=True 调用 LightMemo 因果调查。

        Args:
            query(string): 检索关键词或问题
            deep(boolean): 是否启用 LightMemo 深度因果调查，默认 false
            include_onering(boolean): 是否附带 OneRing 跨端近期流水，默认 true
            limit(number): 返回条数上限，默认 6
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        persona = self.personas.get(agent)
        diaries = persona.diaries if persona else ()
        recalled = await self.client.dual_track_recall(
            agent,
            query,
            diaries=diaries,
            k=max(1, min(15, int(limit))),
            max_chars=self.vcp_config.recall_max_chars,
            include_onering=bool(include_onering),
            onering_limit=max(1, min(20, int(limit))),
            deep=bool(deep),
            passive=False,
        )
        parts: list[str] = []
        if recalled.get("expandedText"):
            parts.append(f"### 长期记忆 ({recalled.get('source')})\n{recalled['expandedText']}")
        if recalled.get("lightMemo"):
            lm = recalled["lightMemo"]
            lm_text = lm if isinstance(lm, str) else json.dumps(lm, ensure_ascii=False)[:1800]
            parts.append(f"### LightMemo 深度调查\n{lm_text}")
        if include_onering and isinstance(recalled.get("oneRing"), Mapping):
            msgs = recalled["oneRing"].get("messages") or []
            if isinstance(msgs, list) and msgs:
                lines = [
                    f"- [{m.get('timestamp', '')}] {m.get('senderName') or m.get('role')}@{m.get('frontendSource', 'VCP')}: {clamp_text(str(m.get('content', '')), 200)}"
                    for m in msgs[-max(1, int(limit)):]
                    if isinstance(m, Mapping)
                ]
                if lines:
                    parts.append("### OneRing 跨端流水\n" + "\n".join(lines))
        return "\n\n".join(parts) if parts else "未检索到匹配的 VCP 历史记忆。"

    @filter.llm_tool(name="vcp_diary_write")
    async def vcp_diary_write(
        self,
        event: AstrMessageEvent,
        content: str,
        title: str = "",
        tags: str = "",
        mode: str = "create",
        target: str = "",
        replace: str = "",
        folder: str = "",
    ) -> str:
        """创建或更新当前绑定 VCP Agent 的 DailyNote 长期日记。

        Args:
            content(string): 日记正文内容（create 模式必填）
            title(string): 可选日记标题/文件名
            tags(string): 逗号分隔标签，如 "工作, 决定"
            mode(string): create 或 update，默认 create
            target(string): update 模式要替换的原文（至少 15 字符）
            replace(string): update 模式替换后的新文本
            folder(string): 可选日记本或知识库目录；留空写当前角色日记本，传 "knowledge" 自动写入知识库，传 "public" 写入公共知识库
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        resolved_folder = str(folder or "").strip()
        low_f = resolved_folder.lower()
        if low_f in {"knowledge", "知识", "知识库"}:
            persona = self.personas.get(agent)
            kb = next((d for d in (persona.diaries if persona else ()) if "知识" in d and "公共" not in d), "")
            resolved_folder = kb or f"{agent}的知识"
        elif low_f in {"public", "公共", "公共知识", "公共知识库"}:
            resolved_folder = "公共的知识"
        try:
            res = await self.client.diary_write(
                agent_name=agent,
                mode=mode,
                folder=resolved_folder,
                title=title,
                content=content,
                tags=tags,
                target=target,
                replace=replace,
            )
            return json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res
        except VcpClientError as exc:
            return f"写入 VCP 日记失败：{exc}"

    @filter.llm_tool(name="vcp_diary_search")
    async def vcp_diary_search(
        self,
        event: AstrMessageEvent,
        query: str,
        mode: str = "bm25",
        folder: str = "",
        start_date: str = "",
        end_date: str = "",
        limit: int = 10,
    ) -> str:
        """按 BM25、正则或日期列表检索 VCP DailyNote 日记库。

        Args:
            query(string): 检索关键词或正则表达式（list 模式可留空）
            mode(string): bm25、text、regex 或 list，默认 bm25
            folder(string): 指定日记本目录，留空自动使用当前 Agent 目录
            start_date(string): list 模式起始日期 YYYY-MM-DD
            end_date(string): list 模式结束日期 YYYY-MM-DD
            limit(number): 返回条数上限，默认 10
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        clean_folder = folder.strip()
        if not clean_folder and mode == "bm25":
            persona = self.personas.get(agent)
            bound_folders = list(dict.fromkeys((persona.diaries if persona else ()) or (agent, f"{agent}的知识", "公共的知识")))[:4]
            if len(bound_folders) > 1:
                results = await asyncio.gather(
                    *(
                        self.client.diary_search(
                            mode="bm25",
                            query=query,
                            folder=f,
                            start_date=start_date,
                            end_date=end_date,
                            limit=max(2, int(limit) // len(bound_folders) + 2),
                        )
                        for f in bound_folders
                    ),
                    return_exceptions=True,
                )
                sections: list[str] = []
                for f_name, r in zip(bound_folders, results):
                    if isinstance(r, BaseException) or not r:
                        continue
                    txt, _ = extract_base64_images(r, max_text_chars=3500)
                    if txt and txt not in ("{}", "[]"):
                        sections.append(f"### [{f_name}]\n{txt}")
                if sections:
                    return clamp_text("\n\n".join(sections), 12000)
                return "未在关联日记本与知识库中检索到匹配内容。"

        target_folder = clean_folder or (agent if mode in {"bm25", "list"} else "")
        try:
            res = await self.client.diary_search(
                mode=mode,
                query=query,
                folder=target_folder,
                start_date=start_date,
                end_date=end_date,
                limit=limit,
            )
            text, _ = extract_base64_images(res, max_text_chars=12000)
            return text
        except VcpClientError as exc:
            return f"检索 VCP 日记失败：{exc}"

    @filter.llm_tool(name="vcp_onering_read")
    async def vcp_onering_read(
        self,
        event: AstrMessageEvent,
        limit: int = 10,
        keyword: str = "",
        frontend_source: str = "",
    ) -> str:
        """按条数或关键词回溯当前绑定 Agent 的 OneRing 跨端对话流水。

        Args:
            limit(number): 返回条数上限，默认 10
            keyword(string): 可选关键词，提供时调用 search_onering 历史检索
            frontend_source(string): 可选来源过滤（如 VCPChat、Antigravity、GeminiWeb）
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        try:
            if keyword.strip():
                res = await self.client.antigravity_search_onering(
                    agent,
                    keyword.strip(),
                    frontend_source=frontend_source,
                    limit=limit,
                )
            else:
                res = await self.client.antigravity_read_onering(agent, limit=limit)
            return json.dumps(res, ensure_ascii=False, indent=2)[:12000]
        except VcpClientError as exc:
            return f"读取 OneRing 流水失败：{exc}"

    @filter.llm_tool(name="vcp_discover_tools")
    async def vcp_discover_tools(
        self,
        event: AstrMessageEvent,
        keyword: str = "",
        plugin_name: str = "",
        limit: int = 20,
    ) -> str:
        """查询 VCP 宿主机可用插件目录或指定插件的详细命令参数清单。

        Args:
            keyword(string): 按插件名或描述过滤的关键词
            plugin_name(string): 传入具体插件名以查看完整指令参数
            limit(number): 列表返回数量上限，默认 20
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        res = await self.client.discover_tools(keyword=keyword, plugin_name=plugin_name, limit=limit)
        return json.dumps(res, ensure_ascii=False, indent=2)[:12000]

    @filter.llm_tool(name="vcp_call_tool")
    async def vcp_call_tool(
        self,
        event: AstrMessageEvent,
        tool_name: str,
        arguments_json: str = "{}",
    ) -> str:
        """直通 VCP HumanTool 执行任意已启用插件；返回中的 Base64 图片会自动剥离并直接发送到当前会话。

        Args:
            tool_name(string): VCP 插件名称（先用 vcp_discover_tools 确认）
            arguments_json(string): JSON 字符串形式的调用参数对象，默认 "{}"
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        try:
            args = json.loads(arguments_json) if str(arguments_json or "").strip() else {}
            if not isinstance(args, dict):
                return "arguments_json 必须是 JSON 对象字符串。"
        except ValueError as exc:
            return f"arguments_json 解析失败：{exc}"

        try:
            raw = await self.client.call_human_tool(tool_name, args)
        except VcpClientError as exc:
            return f"调用 VCP 插件 {tool_name} 失败：{exc}"

        sanitized_text, images = extract_base64_images(raw)
        if images:
            umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
            await self._send_extracted_images(umo, images)
        return sanitized_text

    async def _send_extracted_images(self, umo: str, images: list[Any]) -> int:
        """Send extracted Base64 images directly to the current AstrBot session."""
        if not umo or not images:
            return 0
        send_fn = self._orig_send_message if callable(self._orig_send_message) else getattr(self.context, "send_message", None)
        if not callable(send_fn):
            return 0
        sent = 0
        for img in images:
            try:
                from_b64 = getattr(Image, "fromBase64", None)
                comp = from_b64(img.base64_data) if callable(from_b64) else Image(file=f"base64://{img.base64_data}")
                chain = MessageChain([comp])
                await send_fn(umo, chain)
                sent += 1
            except Exception as exc:
                logger.debug("[VCP] 发送剥离图片失败: %s", type(exc).__name__)
        return sent

    @filter.llm_tool(name="vcp_search_files")
    async def vcp_search_files(
        self,
        event: AstrMessageEvent,
        query: str,
        limit: int = 15,
    ) -> str:
        """通过 Everything HTTP 或 ServerSearchController 按文件名快速搜索 VCP 宿主机文件。

        Args:
            query(string): 文件名或路径关键词
            limit(number): 返回条数上限，默认 15
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        if not self.vcp_config.enable_search_files_tool:
            return "vcp_search_files 工具已在配置中关闭。"
        try:
            hits = await self.client.search_everything(query, limit=limit)
            if not hits:
                return f"未找到匹配「{query}」的文件。"
            lines = [f"- {h.get('path') or h.get('name')}" for h in hits[:limit]]
            return "\n".join(lines)
        except VcpClientError as exc:
            return f"文件搜索失败：{exc}"

    @filter.llm_tool(name="vcp_projectforge")
    async def vcp_projectforge(
        self,
        event: AstrMessageEvent,
        command: str,
        params_json: str = "{}",
    ) -> str:
        """调用 VCP 同库 ProjectForge（V工程）执行工程协同命令。

        Args:
            command(string): ProjectForge 命令名（如 ListProjects、Outline、ReadCode）
            params_json(string): JSON 字符串形式的附加参数，默认 "{}"
        """
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            return err
        if not self.vcp_config.enable_projectforge_tool:
            return "vcp_projectforge 工具已在配置中关闭。"
        try:
            params = json.loads(params_json) if str(params_json or "").strip() else {}
            if not isinstance(params, dict):
                return "params_json 必须是 JSON 对象字符串。"
        except ValueError as exc:
            return f"params_json 解析失败：{exc}"
        try:
            res = await self.client.projectforge(command=command, agent_name=agent, params=params)
            text, _ = extract_base64_images(res, max_text_chars=12000)
            return text
        except VcpClientError as exc:
            return f"ProjectForge 调用失败：{exc}"

    # ------------------------------------------------------------------
    # User Command Group: /vcp
    # ------------------------------------------------------------------
    @filter.command_group("vcp")
    def vcp(self) -> None:
        """VCP 跨端记忆与 Agent 管理指令组。"""

    @vcp.command("bind")
    async def cmd_bind(self, event: AstrMessageEvent, agent_name: str = ""):
        """绑定当前会话到指定 VCP Agent。用法：/vcp bind <Agent名>"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        target = agent_name.strip() or self.vcp_config.default_agent
        if not target:
            yield event.plain_result("请指定 Agent 名称，例如：/vcp bind Jinghong")
            return
        try:
            clean_name = sanitize_agent_name(target)
        except ConfigError as exc:
            yield event.plain_result(str(exc))
            return

        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        self.sessions.bind(umo, clean_name)
        persona = await self._ensure_persona(clean_name, force_refresh=True)

        pm_note = ""
        if self.vcp_config.sync_persona_manager:
            ok, detail = await sync_to_astrbot_persona_manager(
                self.context,
                umo,
                clean_name,
                persona.render_prompt(self.vcp_config.default_user_name),
            )
            pm_note = f"\n原生人格同步：{'已同步 ' + detail if ok else '跳过（' + detail + '）'}"

        diaries_txt = ", ".join(persona.diaries) if persona.diaries else "默认"
        yield event.plain_result(
            f"已将当前会话绑定至 VCP Agent「{clean_name}」\n"
            f"人设来源：{persona.source}（{len(persona.prompt)} 字符）\n"
            f"关联日记本：{diaries_txt}{pm_note}"
        )

    @vcp.command("unbind")
    async def cmd_unbind(self, event: AstrMessageEvent):
        """解绑当前会话的 VCP Agent，恢复原生对话与零开销放行。"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        removed = self.sessions.unbind(umo)
        if removed:
            if self.vcp_config.sync_persona_manager:
                await unbind_from_astrbot_persona_manager(self.context, umo, removed)
            yield event.plain_result(f"已解绑当前会话的 VCP Agent「{removed}」，已恢复原生模式。")
        else:
            yield event.plain_result("当前会话尚未绑定任何 VCP Agent。")

    @vcp.command("agents")
    async def cmd_agents(self, event: AstrMessageEvent):
        """列出 VCP 宿主机可用的 Agent 列表。"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        agents = await self.client.fetch_remote_agents()
        cached = self.personas.list_names()
        merged = sorted(set(agents) | set(cached))
        if not merged:
            yield event.plain_result("暂未探测到 VCP Agent（请检查 HumanTool 连接与 VCPToolBox 路径）。")
            return
        yield event.plain_result("可用 VCP Agent（共 {} 个）：\n- {}".format(len(merged), "\n- ".join(merged)))

    @vcp.command("status")
    async def cmd_status(self, event: AstrMessageEvent):
        """查看当前会话绑定状态与 VCP 远程服务健康度。"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        rec = self.sessions.get(umo)
        health = await self.client.probe_health()
        summary = self.vcp_config.public_summary()
        lines = [
            f"当前会话绑定：{rec.agent_name if rec else '未绑定（原生放行）'}",
            f"VCP Memory API ({summary['vcp_url']})：{'在线' if health['memory_api'] else '离线'} | Token: {summary['memory_token']}",
            f"VCP HumanTool ({summary['human_tool_url']})：{'在线' if health['human_tool'] else '离线'} | Token: {summary['human_tool_token']}",
            f"AntigravityBridge：{'可用' if health['antigravity_bridge'] else '不可用'}",
            f"Everything HTTP：{'在线' if health['everything_http'] else '未启用/离线'}",
            f"Companion 外部记忆桥接：{'已注册' if self.companion_bridge.attached else '未探测到'}",
            f"已绑定会话数：{len(self.sessions.all_bindings())} | 缓存人设数：{len(self.personas.list_names())}",
        ]
        yield event.plain_result("\n".join(lines))

    @vcp.command("memo")
    async def cmd_memo(self, event: AstrMessageEvent):
        """查看当前绑定 Agent 的关联日记本/知识库与 OneRing 跨端短期记忆。"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            yield event.plain_result(err)
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        rec = self.sessions.get(umo)
        persona = self.personas.get(agent)
        diaries_txt = "、".join(persona.diaries) if (persona and persona.diaries) else "默认"
        lines = [
            f"当前 Agent：{agent}",
            f"关联日记本/知识库：{diaries_txt}",
            f"近期滑动去重记忆数：{len(rec.skip_key_set()) if rec else 0} 条 | OneRing 水位线：{rec.last_seen_onering_id if rec else 0}",
        ]
        try:
            or_data = await self.client.antigravity_read_onering(agent, limit=5)
            memo_obj = or_data.get("memo") if isinstance(or_data, Mapping) else None
            if isinstance(memo_obj, Mapping) and memo_obj.get("summary"):
                lines.append(f"\n【OneRing 短期摘要】\n{clamp_text(str(memo_obj['summary']), 500)}")
            msgs = or_data.get("messages") if isinstance(or_data, Mapping) else None
            if isinstance(msgs, list) and msgs:
                lines.append("\n【最近跨端流水】")
                for m in msgs[-5:]:
                    if isinstance(m, Mapping):
                        src = m.get("frontendSource") or "VCP"
                        who = m.get("senderName") or m.get("role") or ""
                        lines.append(f"- [{m.get('timestamp', '')}] {who}@{src}: {clamp_text(str(m.get('content', '')), 120)}")
        except VcpClientError as exc:
            lines.append(f"\nOneRing 读取失败：{exc}")
        yield event.plain_result("\n".join(lines))

    @vcp.command("recall")
    async def cmd_recall(self, event: AstrMessageEvent, keyword: GreedyStr = ""):
        """手动按关键词检索当前绑定 Agent 的 VCP 记忆。"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        if not keyword.strip():
            yield event.plain_result("用法：/vcp recall <关键词>")
            return
        res = await self.vcp_recall_memory(event, query=keyword.strip(), deep=False, include_onering=True, limit=6)
        yield event.plain_result(clamp_text(res, 2400))

    @vcp.command("save")
    async def cmd_save(self, event: AstrMessageEvent, title: GreedyStr = ""):
        """将当前会话近期要点写入 VCP DailyNote。用法：/vcp save [标题]"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            yield event.plain_result(err)
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        snippet = await self._read_recent_history_text(umo, limit=6)
        if not snippet:
            yield event.plain_result("当前会话暂无可归档的对话历史。")
            return
        try:
            await self.client.diary_write(
                agent_name=agent,
                mode="create",
                title=title.strip() or f"AstrBot归档_{datetime.now().strftime('%m%d_%H%M')}",
                content=snippet,
                tags=f"{agent}, {self.vcp_config.frontend_source}, 手动归档",
            )
            yield event.plain_result(f"已将近期对话归档至「{agent}」的 VCP DailyNote。")
        except VcpClientError as exc:
            yield event.plain_result(f"归档失败：{exc}")

    @vcp.command("tools")
    async def cmd_tools(self, event: AstrMessageEvent, keyword: GreedyStr = ""):
        """查询 VCP 宿主机已启用插件目录。用法：/vcp tools [关键词]"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        res = await self.client.discover_tools(keyword=keyword.strip(), limit=25)
        plugins = res.get("plugins") if isinstance(res, Mapping) else None
        if not isinstance(plugins, list) or not plugins:
            yield event.plain_result("未查询到匹配的 VCP 插件。")
            return
        names = [str(p.get("name") if isinstance(p, Mapping) else p) for p in plugins[:25]]
        yield event.plain_result("VCP 插件（{}）：\n- {}".format(len(names), "\n- ".join(names)))

    @vcp.command("find")
    async def cmd_find(self, event: AstrMessageEvent, keyword: GreedyStr = ""):
        """搜索 VCP 宿主机文件。用法：/vcp find <关键词>"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        if not keyword.strip():
            yield event.plain_result("用法：/vcp find <关键词>")
            return
        hits = await self.client.search_everything(keyword.strip(), limit=15)
        if not hits:
            yield event.plain_result(f"未找到匹配「{keyword}」的文件。")
            return
        lines = [f"- {h.get('path') or h.get('name')}" for h in hits[:15]]
        yield event.plain_result("搜索结果：\n" + "\n".join(lines))

    @vcp.command("refresh")
    async def cmd_refresh(self, event: AstrMessageEvent):
        """热重载 WebUI 配置，清除冷却熔断并强制刷新当前绑定 Agent 的远程人设缓存。"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        await self._reload_runtime_config()
        self.client.clear_cooldowns()
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        agent = self.sessions.get_agent(umo)
        if agent:
            self.personas.invalidate(agent)
            persona = await self._ensure_persona(agent, force_refresh=True)
            if self.vcp_config.sync_persona_manager:
                await sync_to_astrbot_persona_manager(
                    self.context,
                    umo,
                    agent,
                    persona.render_prompt(self.vcp_config.default_user_name),
                )
            yield event.plain_result(f"已刷新「{agent}」的远程人设缓存（{len(persona.prompt)} 字符，日记本：{', '.join(persona.diaries)}）。")
        else:
            self.personas.invalidate(None)
            yield event.plain_result("已清空全部人设缓存并重置连接熔断器。")

    @vcp.command("sync_history")
    async def cmd_sync_history(self, event: AstrMessageEvent, count: str = "10"):
        """将当前会话最近 N 条 AstrBot 历史补同步到 VCP OneRing。用法：/vcp sync_history [条数]"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            yield event.plain_result(err)
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
        try:
            n = max(1, min(50, int(str(count or "10").strip())))
        except ValueError:
            yield event.plain_result("条数必须为整数，例如：/vcp sync_history 10")
            return
        text = await self._read_recent_history_text(umo, limit=n)
        if not text:
            yield event.plain_result("未读取到可同步的会话历史。")
            return
        try:
            await self.client.antigravity_record_onering(
                agent,
                assistant_text=summarize_for_onering(f"[历史补同步·近{n}条] {text}", max_chars=900),
                frontend_source=f"{self.vcp_config.frontend_source}:Sync",
            )
            yield event.plain_result(f"已将近 {n} 条会话历史摘要同步至「{agent}」的 OneRing。")
        except VcpClientError as exc:
            yield event.plain_result(f"同步失败：{exc}")

    @vcp.command("import")
    async def cmd_import(self, event: AstrMessageEvent, file_path: GreedyStr = ""):
        """从本地文本/Markdown 文件导入内容至当前绑定 Agent 的 VCP DailyNote。用法：/vcp import <文件路径>"""
        if not self._check_permission(event):
            yield event.plain_result("无权限执行 /vcp 管理命令。")
            return
        agent, err = self._bound_agent_or_error(event)
        if not agent:
            yield event.plain_result(err)
            return
        clean_path = file_path.strip().strip('"').strip("'")
        if not clean_path:
            yield event.plain_result("用法：/vcp import <文件路径>")
            return
        target = Path(clean_path)
        if not target.is_file():
            yield event.plain_result(f"未找到文件：{clean_path}")
            return
        try:
            with target.open("rb") as fh:
                raw_bytes = fh.read(256 * 1024)
            body = raw_bytes.decode("utf-8", errors="ignore").strip()
        except OSError as exc:
            yield event.plain_result(f"读取文件失败：{exc}")
            return
        if not body:
            yield event.plain_result("文件内容为空。")
            return
        try:
            await self.client.diary_write(
                agent_name=agent,
                mode="create",
                title=target.stem[:64],
                content=body[:16000],
                tags=f"{agent}, 导入, {self.vcp_config.frontend_source}",
            )
            yield event.plain_result(f"已将「{target.name}」导入至「{agent}」的 VCP DailyNote。")
        except VcpClientError as exc:
            yield event.plain_result(f"导入失败：{exc}")

    async def _read_recent_history_text(self, umo: str, *, limit: int = 8) -> str:
        """Read recent conversation messages via AstrBot's conversation_manager."""
        conv_mgr = getattr(self.context, "conversation_manager", None)
        if conv_mgr is None:
            return ""
        try:
            get_cid = getattr(conv_mgr, "get_curr_conversation_id", None)
            get_conv = getattr(conv_mgr, "get_conversation", None)
            if not (callable(get_cid) and callable(get_conv)):
                return ""
            cid = get_cid(umo)
            if inspect.isawaitable(cid):
                cid = await cid
            if not cid:
                return ""
            conv = get_conv(umo, cid)
            if inspect.isawaitable(conv):
                conv = await conv
            raw_hist = getattr(conv, "history", None)
            if isinstance(raw_hist, str):
                raw_hist = json.loads(raw_hist)
            if not isinstance(raw_hist, list):
                return ""
            lines: list[str] = []
            for msg in raw_hist[-limit:]:
                if isinstance(msg, Mapping):
                    role = str(msg.get("role") or "user")
                    content = clamp_text(str(msg.get("content") or ""), 240)
                    if content:
                        lines.append(f"{role}: {content}")
            return "\n".join(lines)
        except Exception:
            return ""
