"""Adapter for astrbot_plugin_private_companion's companion.external-memory.v1 protocol."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from .client import VcpAsyncClient, VcpClientError
from .config import VcpPluginConfig
from .memory_guard import clamp_text, sha256_short, summarize_for_onering
from .persona import PersonaCache
from .session_store import SessionStore


COMPANION_REGISTRY_ATTR = "_private_companion_memory_providers"
PROVIDER_ID = "astrbot_plugin_vcp"
_LONG_TERM_KINDS = {"diary", "life_diary", "dream", "reflection", "milestone", "letter", "journal"}


class CompanionMemoryBridge:
    """Auto-detects astrbot_plugin_private_companion and registers VCP as primary memory owner.

    Setting ``handles_model_memory=True`` instructs private_companion to yield its built-in
    foreground memory injection to VCP while routing its background diary/dream/proactive
    writes into VCP DailyNote + OneRing.
    """

    def __init__(
        self,
        *,
        plugin: Any,
        context: Any,
        config: VcpPluginConfig,
        client: VcpAsyncClient,
        sessions: SessionStore,
        personas: PersonaCache,
        logger: Any = None,
    ) -> None:
        self._plugin = plugin
        self._context = context
        self._config = config
        self._client = client
        self._sessions = sessions
        self._personas = personas
        self._logger = logger
        self._registration_id: str | None = None
        self._registry: Any = None
        self._unregister_fn: Callable[[str], Any] | None = None
        self._attached = False

    @property
    def attached(self) -> bool:
        return self._attached and bool(self._registration_id)

    @property
    def registration_id(self) -> str | None:
        return self._registration_id

    def update_config(self, config: VcpPluginConfig) -> None:
        self._config = config

    def _is_active(self) -> bool:
        return self._attached and self._config.enable_companion_bridge

    def _resolve_agent_from_request(self, request: Mapping[str, Any]) -> str | None:
        """Resolve which VCP Agent owns the companion request."""
        # 1. Explicit session_id / umo match
        candidates: list[str] = []
        for key in ("session_id", "umo", "unified_msg_origin"):
            val = request.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())

        ctx = request.get("context")
        if isinstance(ctx, Mapping):
            scope = ctx.get("scope")
            if isinstance(scope, Mapping):
                for sk in ("session_id", "umo", "id", "key"):
                    sv = scope.get(sk)
                    if isinstance(sv, str) and sv.strip():
                        candidates.append(sv.strip())
            role = str(ctx.get("role") or "").strip()
            if role.startswith("[VCP]") and len(role) > 5:
                return role[5:].strip()

        for cand in candidates:
            bound = self._sessions.get_agent(cand)
            if bound:
                return bound
            # Partial match when companion passes bare session_id inside full umo
            for umo, rec in self._sessions.all_bindings().items():
                if cand == umo or umo.endswith(f":{cand}") or cand in umo:
                    return rec.agent_name

        # 2. Fallback to single active binding or configured default_agent
        bindings = self._sessions.all_bindings()
        if len(bindings) == 1:
            return next(iter(bindings.values())).agent_name
        if self._config.default_agent:
            return self._config.default_agent
        return None

    def attach(self) -> bool:
        """Detect companion registry on context (or via star extension_api) and register."""
        if not self._config.enable_companion_bridge:
            return False
        if self.attached:
            return True

        register_fn = None
        unregister_fn = None
        target_registry = getattr(self._context, COMPANION_REGISTRY_ATTR, None)

        if target_registry is not None and callable(getattr(target_registry, "register", None)):
            register_fn = target_registry.register
            unregister_fn = getattr(target_registry, "unregister", None)
        else:
            # Fallback: scan loaded stars for private_companion's extension_api
            get_stars = getattr(self._context, "get_all_stars", None)
            if callable(get_stars):
                try:
                    for star in get_stars():
                        cls_inst = getattr(star, "star_cls", None)
                        ext_api = getattr(cls_inst, "extension_api", None)
                        if ext_api is not None and callable(getattr(ext_api, "register_memory_provider", None)):
                            register_fn = ext_api.register_memory_provider
                            unregister_fn = getattr(ext_api, "unregister_memory_provider", None)
                            target_registry = ext_api
                            break
                except Exception:
                    return False

        if not callable(register_fn):
            return False

        try:
            reg_id = register_fn(
                PROVIDER_ID,
                plugin=self._plugin,
                read=self._handle_read,
                write=self._handle_write,
                summary=self._handle_summary,
                display_name="VCP 跨端记忆 (DailyNote + OneRing)",
                priority=100,
                handles_model_memory=True,
                is_active=self._is_active,
                timeout_seconds=float(max(5, self._config.memory_timeout_seconds)),
            )
            self._registration_id = str(reg_id)
            self._registry = target_registry
            self._unregister_fn = unregister_fn if callable(unregister_fn) else None
            self._attached = True
            if self._logger:
                self._logger.info("[VCP] 已注册 companion.external-memory.v1 外部记忆提供者 (handles_model_memory=True)")
            return True
        except Exception as exc:
            if self._logger:
                self._logger.warning("[VCP] 注册 companion.external-memory.v1 失败: %s", type(exc).__name__)
            return False

    def detach(self) -> bool:
        """Unregister cleanly on plugin termination."""
        self._attached = False
        reg_id = self._registration_id
        self._registration_id = None
        if reg_id and callable(self._unregister_fn):
            try:
                return bool(self._unregister_fn(reg_id))
            except Exception:
                return False
        return False

    async def _handle_read(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Serve background recall requests from private_companion using VCP dual-track recall."""
        agent_name = self._resolve_agent_from_request(request)
        if not agent_name:
            return {"items": []}

        query = str(request.get("query") or "").strip()
        try:
            limit = max(1, min(20, int(request.get("limit") or 6)))
        except (TypeError, ValueError):
            limit = 6
        try:
            max_chars = max(400, min(8000, int(request.get("max_chars") or 2400)))
        except (TypeError, ValueError):
            max_chars = 2400
        persona = self._personas.get(agent_name)
        diaries = persona.diaries if persona else ()

        try:
            recalled = await self._client.dual_track_recall(
                agent_name,
                query or "最近动态与重要记忆",
                diaries=diaries,
                k=min(limit, 8),
                max_chars=max_chars,
                include_onering=True,
                onering_limit=min(limit, 8),
                passive=True,
            )
        except VcpClientError:
            return {"items": []}

        items: list[dict[str, str]] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        expanded = str(recalled.get("expandedText") or "").strip()
        if expanded:
            items.append({
                "id": f"vcp-rag-{sha256_short(expanded)}",
                "content": clamp_text(expanded, max_chars // 2),
                "occurred_at": now_iso,
                "source": f"vcp:{recalled.get('source', 'rag')}",
            })

        onering = recalled.get("oneRing")
        if isinstance(onering, Mapping):
            msgs = onering.get("messages")
            if isinstance(msgs, list):
                for m in msgs[-limit:]:
                    if not isinstance(m, Mapping):
                        continue
                    body = str(m.get("content") or "").strip()
                    if not body:
                        continue
                    items.append({
                        "id": f"vcp-or-{m.get('id') or sha256_short(body)}",
                        "content": clamp_text(body, 400),
                        "occurred_at": str(m.get("timestamp") or now_iso),
                        "source": f"vcp:onering:{m.get('frontendSource') or 'VCP'}",
                    })
                    if len(items) >= limit:
                        break

        return {"items": items[:limit]}

    async def _handle_write(self, request: Mapping[str, Any]) -> str | None:
        """Route private_companion diary/dream/proactive writes into VCP DailyNote + OneRing."""
        agent_name = self._resolve_agent_from_request(request)
        if not agent_name:
            return None

        kind = str(request.get("kind") or request.get("memory_kind") or "note").strip().lower()
        title = str(request.get("title") or "").strip()
        content = str(
            request.get("content")
            or request.get("text")
            or request.get("summary")
            or ""
        ).strip()
        if not content:
            return None

        raw_tags = request.get("tags")
        tags_list = [str(t).strip() for t in raw_tags if str(t or "").strip()] if isinstance(raw_tags, list) else []
        if kind and kind not in tags_list:
            tags_list.append(kind)
        tags_list.append("CompanionV2")

        tasks: list[Any] = []
        # Long-term kinds (diary, dream, reflection, etc.) also write to VCP DailyNote
        if kind in _LONG_TERM_KINDS or len(content) >= 240:
            tasks.append(
                self._client.diary_write(
                    agent_name=agent_name,
                    mode="create",
                    title=title or f"{kind}_{datetime.now().strftime('%m%d_%H%M')}",
                    content=content,
                    tags=", ".join(dict.fromkeys(tags_list)),
                )
            )

        # Always record concise trace in OneRing for cross-client continuity
        summary = summarize_for_onering(f"[{kind}] {title + ': ' if title else ''}{content}", max_chars=480)
        tasks.append(
            self._client.antigravity_record_onering(
                agent_name,
                assistant_text=summary,
                frontend_source=f"{self._config.frontend_source}:Companion",
            )
        )

        results = await asyncio.gather(*tasks, return_exceptions=True)
        if all(isinstance(r, BaseException) for r in results):
            return None
        return f"vcp-{kind}-{sha256_short(content)}"

    async def _handle_summary(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Return compact VCP OneRing memo summary for companion linkage queries."""
        agent_name = self._resolve_agent_from_request(request)
        if not agent_name:
            return {"items": [], "summary": ""}
        try:
            data = await self._client.antigravity_read_onering(agent_name, limit=6, use_cooldown=True)
        except VcpClientError:
            return {"items": [], "summary": ""}
        memo_summary = str((data.get("memo") or {}).get("summary") or "").strip() if isinstance(data, Mapping) else ""
        items = (
            [{"id": f"vcp-summary-{sha256_short(memo_summary)}", "content": memo_summary, "source": "vcp:onering"}]
            if memo_summary
            else []
        )
        return {"summary": memo_summary, "items": items}
