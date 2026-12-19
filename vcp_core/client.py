"""Async VCP HTTP client: HumanTool, RiverMemo, AntigravityBridge, Everything HTTP, and Base64 image extraction."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping

import httpx

from .config import ConfigError, VcpPluginConfig, is_endpoint_allowed, sanitize_agent_name
from .persona import CleanedPersona, clean_vcp_persona


HUMAN_TOOL_SAFE_MAX_BYTES = 235 * 1024
MAX_INLINE_IMAGE_PARTS = 6
LARGE_TEXT_IMAGE_OMIT_MIN = 256
MAX_RESULT_CHARS = 32_000
SAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\r\n]')
_DATA_URI_IMG_RE = re.compile(r"data:(image/[a-zA-Z0-9+.-]+);base64,([A-Za-z0-9+/=\r\n]+)")


class VcpClientError(RuntimeError):
    """Sanitized VCP communication or protocol error."""


@dataclass(frozen=True)
class ExtractedImage:
    """Base64 image extracted from a VCP tool result for direct AstrBot delivery."""

    mime_type: str
    base64_data: str
    size_kb: int


def unwrap_tool_payload(raw: Any) -> Any:
    """Unwrap VCP HumanTool ``result`` or MCP ``content[0].text`` JSON strings."""
    if isinstance(raw, Mapping):
        res_val = raw.get("result")
        if isinstance(res_val, str):
            text = res_val.strip()
            if text.startswith("{") or text.startswith("["):
                try:
                    return json.loads(text)
                except ValueError:
                    return res_val
            return res_val
        content = raw.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, Mapping) and first.get("type") == "text" and isinstance(first.get("text"), str):
                text = first["text"].strip()
                if text.startswith("{") or text.startswith("["):
                    try:
                        return json.loads(text)
                    except ValueError:
                        return raw
    return raw


def _normalize_image_mime(raw_mime: str) -> str:
    clean = str(raw_mime or "").strip().lower()
    if clean == "image/jpg":
        return "image/jpeg"
    if clean in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        return clean
    return "image/png"


def extract_base64_images(raw: Any, *, max_text_chars: int = MAX_RESULT_CHARS) -> tuple[str, list[ExtractedImage]]:
    """Strip inline Base64 image blobs from tool results to protect LLM context.

    Returns ``(sanitized_text, extracted_images)``. Mirrors ``formatHumanToolMcpContent``
    from ``vcp-agent-studio/server/vcp-client.js``.
    """
    images: list[ExtractedImage] = []
    seen_sigs: set[str] = set()

    def _push_image(mime_type: str, b64_data: str) -> str:
        clean_b64 = re.sub(r"\s+", "", str(b64_data or ""))
        if len(clean_b64) < 16:
            return "[image omitted: invalid]"
        mime = _normalize_image_mime(mime_type)
        size_kb = max(1, round((len(clean_b64) * 3) / 4 / 1024))
        sig = f"{mime}:{clean_b64[:64]}:{len(clean_b64)}"
        if sig not in seen_sigs and len(images) < MAX_INLINE_IMAGE_PARTS:
            seen_sigs.add(sig)
            images.append(ExtractedImage(mime_type=mime, base64_data=clean_b64, size_kb=size_kb))
        return f"[图片已提取并直发会话: {mime}, ~{size_kb} KB]"

    def _sanitize(val: Any, depth: int = 0) -> Any:
        if val is None or depth > 8:
            return val
        if isinstance(val, str):
            if ";base64," not in val and not val.startswith("data:image/"):
                return val

            def _repl(match: re.Match[str]) -> str:
                mime, b64 = match.group(1), match.group(2)
                if len(b64) < LARGE_TEXT_IMAGE_OMIT_MIN:
                    return match.group(0)
                return _push_image(mime, b64)

            return _DATA_URI_IMG_RE.sub(_repl, val)
        if isinstance(val, list):
            return [_sanitize(item, depth + 1) for item in val]
        if isinstance(val, Mapping):
            if val.get("type") == "image" and isinstance(val.get("data"), str) and len(val["data"]) >= LARGE_TEXT_IMAGE_OMIT_MIN:
                marker = _push_image(str(val.get("mimeType") or "image/png"), val["data"])
                return {**val, "data": marker}
            if val.get("type") == "image_url" and isinstance(val.get("image_url"), Mapping):
                url_val = val["image_url"].get("url")
                if isinstance(url_val, str):
                    return {**val, "image_url": {**val["image_url"], "url": _sanitize(url_val, depth + 1)}}
            out: dict[str, Any] = {}
            for k, v in val.items():
                if k in {"imageBase64", "image_base64", "base64"} and isinstance(v, str) and len(v) >= LARGE_TEXT_IMAGE_OMIT_MIN:
                    out[k] = _push_image(str(val.get("mimeType") or val.get("mime_type") or "image/png"), v)
                else:
                    out[k] = _sanitize(v, depth + 1)
            return out
        return val

    sanitized = _sanitize(raw)
    text = sanitized if isinstance(sanitized, str) else json.dumps(sanitized, ensure_ascii=False, indent=2)
    if len(text) > max_text_chars:
        head = int(max_text_chars * 0.75)
        tail = max(200, max_text_chars - head - 80)
        omitted = len(text) - head - tail
        text = f"{text[:head]}\n\n... [中间已省略 {omitted} 字符] ...\n\n{text[-tail:]}"
    return text, images


def _format_river_memo_hits(mem_data: Mapping[str, Any], *, max_chars: int = 4000) -> tuple[str, list[str]]:
    """Format /v1/memory/search response into readable text and path keys."""
    lines: list[str] = []
    keys: list[str] = []
    direct = mem_data.get("direct") if isinstance(mem_data.get("direct"), list) else []
    associated = mem_data.get("associated") if isinstance(mem_data.get("associated"), list) else []
    results = mem_data.get("results") if isinstance(mem_data.get("results"), list) else []

    for hit in list(direct) + list(results):
        if not isinstance(hit, Mapping):
            continue
        body = str(hit.get("text") or hit.get("content") or hit.get("snippet") or "").strip()
        if not body:
            continue
        diary = str(hit.get("diary") or hit.get("folder") or "").strip()
        fname = str(hit.get("file") or hit.get("fileName") or "").strip()
        key = f"{diary}/{fname}".strip("/")
        if key:
            keys.append(key)
        score = hit.get("score")
        score_s = f" (score {float(score):.3f})" if isinstance(score, (int, float)) else ""
        lines.append(f"* [{key or 'RiverMemo'}{score_s}]\n{body[:900]}\n[路径: {key or 'unknown'}]")

    for hit in associated:
        if not isinstance(hit, Mapping):
            continue
        body = str(hit.get("text") or hit.get("content") or "").strip()
        if not body:
            continue
        diary = str(hit.get("diary") or "").strip()
        fname = str(hit.get("file") or "").strip()
        key = f"{diary}/{fname}".strip("/")
        if key:
            keys.append(key)
        lines.append(f"* [关联扩散 · {key or 'RiverMemo'}]\n{body[:600]}\n[路径: {key or 'unknown'}]")

    meta_formula = str(mem_data.get("metaFormula") or "").strip()
    if meta_formula:
        lines.append(f"[元思考拓扑]\n{meta_formula[:600]}")

    joined = "\n".join(lines).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 12] + "\n…（已裁剪）"
    return joined, keys


class VcpAsyncClient:
    """Pooled async HTTP client for remote Tailscale / HTTPS / loopback VCP services."""

    def __init__(
        self,
        config: VcpPluginConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.config = config
        self._transport = transport
        self._cooldown_seconds = cooldown_seconds
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self._failure_until: dict[str, float] = {}
        self._detected_toolbox_root: str = config.vcp_toolbox_root

    def update_config(self, config: VcpPluginConfig) -> None:
        self.config = config
        if config.vcp_toolbox_root:
            self._detected_toolbox_root = config.vcp_toolbox_root
        self._failure_until.clear()

    def _get_http_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._http_client.is_closed or self._http_loop is not loop:
            self._http_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=60.0),
                follow_redirects=False,
                transport=self._transport,
            )
            self._http_loop = loop
        return self._http_client

    async def aclose(self) -> None:
        client = self._http_client
        self._http_client = None
        self._http_loop = None
        if client is not None and not client.is_closed:
            await client.aclose()

    def _in_cooldown(self, scope: str) -> bool:
        until = self._failure_until.get(scope, 0.0)
        return time.monotonic() < until

    def _mark_failure(self, scope: str) -> None:
        self._failure_until[scope] = time.monotonic() + self._cooldown_seconds

    def _clear_failure(self, scope: str) -> None:
        self._failure_until.pop(scope, None)

    def clear_cooldowns(self) -> None:
        self._failure_until.clear()

    def _err(self, message: str) -> VcpClientError:
        return VcpClientError(self.config.redact(message))

    async def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any] | bytes,
        timeout_seconds: float,
        service_label: str,
        retry_on_read_error: bool = False,
        cooldown_scope: str = "",
    ) -> httpx.Response:
        if cooldown_scope and self._in_cooldown(cooldown_scope):
            raise self._err(f"{service_label}处于熔断冷却期，已自动跳过。")

        attempts = 3 if retry_on_read_error else 1
        for attempt in range(attempts):
            client = self._get_http_client()
            try:
                if isinstance(payload, (bytes, bytearray)):
                    resp = await client.post(
                        url,
                        headers=headers,
                        content=payload,
                        timeout=httpx.Timeout(timeout_seconds),
                    )
                else:
                    resp = await client.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=httpx.Timeout(timeout_seconds),
                    )
                if cooldown_scope and not resp.is_server_error:
                    self._clear_failure(cooldown_scope)
                return resp
            except httpx.TimeoutException:
                if cooldown_scope:
                    self._mark_failure(cooldown_scope)
                raise self._err(f"{service_label}调用超时（超过 {timeout_seconds:.1f}s）。") from None
            except httpx.ConnectError:
                if cooldown_scope:
                    self._mark_failure(cooldown_scope)
                raise self._err(f"无法连接{service_label}（服务离线或网络不可达）。") from None
            except (httpx.ReadError, httpx.RemoteProtocolError) as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.25 * (attempt + 1))
                    continue
                if cooldown_scope:
                    self._mark_failure(cooldown_scope)
                raise self._err(f"与{service_label}通信中断（{type(exc).__name__}）。") from None
            except httpx.HTTPError as exc:
                if cooldown_scope:
                    self._mark_failure(cooldown_scope)
                raise self._err(f"请求{service_label}失败（{type(exc).__name__}）。") from None
        raise self._err(f"请求{service_label}失败。")

    async def call_human_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout_seconds: float | None = None,
        retry_on_read_error: bool = False,
        use_cooldown: bool = False,
    ) -> Any:
        clean_name = str(tool_name or "").strip()
        if not clean_name:
            raise self._err("缺少工具名称 tool_name。")
        if not self.config.human_tool_token:
            raise self._err("未配置 HumanTool Token。")
        if not is_endpoint_allowed(self.config.human_tool_url):
            raise self._err(f"HumanTool 地址不安全（仅允许 HTTPS、本机回环或 Tailscale 100.64.0.0/10）：{self.config.human_tool_url}")

        body_bytes = json.dumps(
            {"name": clean_name, "arguments": dict(arguments) if isinstance(arguments, Mapping) else {}},
            ensure_ascii=False,
        ).encode("utf-8")
        if len(body_bytes) > HUMAN_TOOL_SAFE_MAX_BYTES:
            raise self._err(
                f"HumanTool 请求载荷过大（{len(body_bytes) // 1024} KB > {HUMAN_TOOL_SAFE_MAX_BYTES // 1024} KB 安全上限）。"
            )

        url = f"{self.config.human_tool_url}/v1/human/tool"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.human_tool_token}",
        }
        scope = f"ht:{self.config.human_tool_url}" if use_cooldown else ""
        resp = await self._post_json(
            url,
            headers=headers,
            payload=body_bytes,
            timeout_seconds=float(timeout_seconds or self.config.request_timeout_seconds),
            service_label="HumanTool",
            retry_on_read_error=retry_on_read_error,
            cooldown_scope=scope,
        )
        try:
            data = resp.json() if resp.text else None
        except ValueError:
            data = resp.text
        if resp.is_error:
            detail = json.dumps(data, ensure_ascii=False) if isinstance(data, (dict, list)) else str(data or "")
            raise self._err(f"HumanTool {clean_name} 失败（HTTP {resp.status_code}）：{detail[:600]}")
        return data

    async def call_memory_search_api(
        self,
        body: Mapping[str, Any],
        *,
        timeout_seconds: float | None = None,
        use_cooldown: bool = False,
    ) -> dict[str, Any]:
        if not self.config.memory_token:
            raise self._err("未配置 Memory Token。")
        if not is_endpoint_allowed(self.config.vcp_url):
            raise self._err(f"VCP 主服务地址不安全：{self.config.vcp_url}")

        url = f"{self.config.vcp_url}/v1/memory/search"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.memory_token}",
        }
        scope = f"mem:{self.config.vcp_url}" if use_cooldown else ""
        resp = await self._post_json(
            url,
            headers=headers,
            payload=dict(body),
            timeout_seconds=float(timeout_seconds or self.config.memory_timeout_seconds),
            service_label="VCP Memory API",
            retry_on_read_error=True,
            cooldown_scope=scope,
        )
        if resp.status_code == 403 and "metaThinking" in body:
            fallback = dict(body)
            fallback.pop("metaThinking", None)
            resp = await self._post_json(
                url,
                headers=headers,
                payload=fallback,
                timeout_seconds=float(timeout_seconds or self.config.memory_timeout_seconds),
                service_label="VCP Memory API",
                retry_on_read_error=True,
                cooldown_scope=scope,
            )
        if resp.is_error:
            raise self._err(f"Memory API 调用失败（HTTP {resp.status_code}）。")
        try:
            data = resp.json()
        except ValueError:
            raise self._err("Memory API 返回了非 JSON 数据。") from None
        if not isinstance(data, dict):
            raise self._err("Memory API 返回格式异常。")
        return data

    # ------------------------------------------------------------------
    # AntigravityBridge v1.2.0 wrappers
    # ------------------------------------------------------------------
    async def antigravity_recall(
        self,
        agent_name: str,
        query: str,
        *,
        conversation: list[dict[str, str]] | None = None,
        max_chars: int = 6000,
        include_meta_v3: bool = True,
        include_tdb: bool = True,
        include_meta_v2: bool = False,
        include_timeline: bool = False,
        timeout_seconds: float | None = None,
        use_cooldown: bool = False,
    ) -> dict[str, Any]:
        conv = list(conversation or [])
        if not conv or conv[-1].get("role") != "user" or conv[-1].get("content") != query:
            conv.append({"role": "user", "content": query})
        raw = await self.call_human_tool(
            "AntigravityBridge",
            {
                "command": "recall",
                "agentName": sanitize_agent_name(agent_name),
                "query": query,
                "conversation": conv[-12:],
                "includeMetaV3": include_meta_v3,
                "includeTdb": include_tdb,
                "includeMetaV2": include_meta_v2,
                "includeTimeline": include_timeline,
                "maxChars": max(1000, min(16000, int(max_chars))),
            },
            timeout_seconds=timeout_seconds or self.config.memory_timeout_seconds,
            retry_on_read_error=True,
            use_cooldown=use_cooldown,
        )
        parsed = unwrap_tool_payload(raw)
        return parsed if isinstance(parsed, dict) else {"expandedText": str(parsed or "")}

    async def antigravity_read_onering(
        self,
        agent_name: str,
        *,
        limit: int = 8,
        timeout_seconds: float = 5.0,
        use_cooldown: bool = False,
    ) -> dict[str, Any]:
        raw = await self.call_human_tool(
            "AntigravityBridge",
            {
                "command": "read",
                "agentName": sanitize_agent_name(agent_name),
                "limit": max(1, min(50, int(limit))),
            },
            timeout_seconds=timeout_seconds,
            retry_on_read_error=True,
            use_cooldown=use_cooldown,
        )
        parsed = unwrap_tool_payload(raw)
        return parsed if isinstance(parsed, dict) else {"messages": []}

    async def antigravity_record_onering(
        self,
        agent_name: str,
        *,
        user_text: str = "",
        assistant_text: str = "",
        sender_name: str = "",
        frontend_source: str = "",
        timeout_seconds: float = 6.0,
        use_cooldown: bool = True,
    ) -> dict[str, Any]:
        raw = await self.call_human_tool(
            "AntigravityBridge",
            {
                "command": "record",
                "agentName": sanitize_agent_name(agent_name),
                "userText": str(user_text or "").strip(),
                "assistantText": str(assistant_text or "").strip(),
                "senderName": str(sender_name or "").strip() or self.config.default_user_name,
                "frontendSource": str(frontend_source or "").strip() or self.config.frontend_source,
            },
            timeout_seconds=timeout_seconds,
            use_cooldown=use_cooldown,
        )
        parsed = unwrap_tool_payload(raw)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}

    async def antigravity_search_onering(
        self,
        agent_name: str,
        query: str,
        *,
        frontend_source: str = "",
        limit: int = 15,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "command": "search_onering",
            "agentName": sanitize_agent_name(agent_name),
            "query": str(query or "").strip(),
            "limit": max(1, min(50, int(limit))),
        }
        if str(frontend_source or "").strip():
            args["frontendSource"] = str(frontend_source).strip()
        raw = await self.call_human_tool(
            "AntigravityBridge",
            args,
            timeout_seconds=8.0,
            retry_on_read_error=True,
        )
        parsed = unwrap_tool_payload(raw)
        return parsed if isinstance(parsed, dict) else {"messages": []}

    async def antigravity_list_agents(self) -> list[str]:
        raw = await self.call_human_tool(
            "AntigravityBridge",
            {"command": "list"},
            timeout_seconds=5.0,
            retry_on_read_error=True,
        )
        parsed = unwrap_tool_payload(raw)
        if isinstance(parsed, dict):
            raw_list = parsed.get("agents") or parsed.get("list") or []
            if isinstance(raw_list, list):
                names = []
                for item in raw_list:
                    if isinstance(item, str) and item.strip():
                        names.append(item.strip())
                    elif isinstance(item, Mapping) and item.get("name"):
                        names.append(str(item["name"]).strip())
                return sorted(set(names))
        return []

    async def antigravity_catalog(
        self,
        *,
        query: str = "",
        plugin_name: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "command": "catalog",
            "limit": max(1, min(120, int(limit))),
        }
        if str(query or "").strip():
            args["query"] = str(query).strip()
        if str(plugin_name or "").strip():
            args["pluginName"] = str(plugin_name).strip()
        raw = await self.call_human_tool(
            "AntigravityBridge",
            args,
            timeout_seconds=10.0,
            retry_on_read_error=True,
        )
        parsed = unwrap_tool_payload(raw)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}

    # ------------------------------------------------------------------
    # Dual-track memory recall + DailyNote + LightMemo + ProjectForge
    # ------------------------------------------------------------------
    async def dual_track_recall(
        self,
        agent_name: str,
        query: str,
        *,
        diaries: tuple[str, ...] | list[str] = (),
        conversation: list[dict[str, str]] | None = None,
        k: int | None = None,
        max_chars: int | None = None,
        include_onering: bool = True,
        onering_limit: int | None = None,
        deep: bool = False,
        passive: bool = False,
    ) -> dict[str, Any]:
        """Concurrently run Native RAG (AntigravityBridge.recall) + OneRing read (+ LightMemo if deep).

        Automatically degrades to ``POST /v1/memory/search`` and ``DailyNoteSearcher`` BM25
        when AntigravityBridge is unavailable or returns empty.
        """
        eff_max_chars = int(max_chars or self.config.recall_max_chars)
        eff_k = int(k or self.config.recall_k)
        eff_or_limit = int(onering_limit or self.config.onering_read_limit)
        clean_query = str(query or "").strip()

        async def _recall_native() -> tuple[dict[str, Any] | None, str]:
            if not clean_query:
                return None, ""
            try:
                res = await self.antigravity_recall(
                    agent_name,
                    clean_query,
                    conversation=conversation,
                    max_chars=eff_max_chars,
                    include_timeline=self.config.enable_timeline_recall,
                    use_cooldown=passive,
                )
                return res, ""
            except VcpClientError as exc:
                return None, str(exc)

        async def _read_onering() -> tuple[dict[str, Any] | None, str]:
            if not include_onering:
                return None, ""
            try:
                res = await self.antigravity_read_onering(
                    agent_name,
                    limit=eff_or_limit,
                    use_cooldown=passive,
                )
                return res, ""
            except VcpClientError as exc:
                return None, str(exc)

        async def _deep_investigate() -> tuple[Any, str]:
            if not (deep and clean_query):
                return None, ""
            args: dict[str, Any] = {
                "command": "investigate",
                "query": clean_query,
                "tokenBudget": 10000,
            }
            if diaries:
                args["folder"] = "|".join(dict.fromkeys(str(d) for d in diaries if d))
            else:
                args["search_all_knowledge_bases"] = True
            try:
                raw_lm = await self.call_human_tool("LightMemo", args, timeout_seconds=18.0, retry_on_read_error=True)
                return unwrap_tool_payload(raw_lm), ""
            except VcpClientError as exc:
                return None, str(exc)

        (native_res, native_err), (onering_res, onering_err), (light_memo_res, lm_err) = await asyncio.gather(
            _recall_native(),
            _read_onering(),
            _deep_investigate(),
        )

        expanded_text = ""
        explicit_keys: list[str] = []
        source_track = "none"

        if isinstance(native_res, dict):
            expanded_text = str(native_res.get("expandedText") or "").strip()
            raw_keys = (
                native_res.get("recalledKeys")
                or native_res.get("injectedKeys")
                or native_res.get("keys")
                or []
            )
            if isinstance(raw_keys, list):
                explicit_keys = [str(x) for x in raw_keys if x]
            if expanded_text:
                source_track = "antigravity_native_rag"

        # Fallback 1: /v1/memory/search
        fallback_err = ""
        if clean_query and not expanded_text and self.config.memory_token:
            resolved_diaries = list(dict.fromkeys(str(d).strip() for d in diaries if str(d or "").strip()))
            if not resolved_diaries:
                resolved_diaries = [agent_name, f"{agent_name}的知识", "公共的知识", "公共的日常"]
            try:
                mem_res = await self.call_memory_search_api(
                    {
                        "query": clean_query,
                        "diaries": resolved_diaries,
                        "k": eff_k,
                        "associate": True,
                        "metaThinking": True,
                    },
                    use_cooldown=passive,
                )
                formatted, keys = _format_river_memo_hits(mem_res, max_chars=eff_max_chars)
                if formatted:
                    expanded_text = formatted
                    explicit_keys = keys
                    source_track = "river_memo_api"
            except VcpClientError as exc:
                fallback_err = str(exc)

        # Fallback 2: DailyNoteSearcher BM25
        if clean_query and not expanded_text and self.config.human_tool_token:
            try:
                folder = str(diaries[0]) if diaries else agent_name
                bm25_raw = await self.diary_search(
                    mode="bm25",
                    query=clean_query,
                    folder=folder,
                    limit=min(8, eff_k + 2),
                )
                parsed = unwrap_tool_payload(bm25_raw)
                if isinstance(parsed, dict):
                    items = parsed.get("results") or parsed.get("matches") or []
                    if isinstance(items, list) and items:
                        bm_lines = []
                        for item in items[:6]:
                            if isinstance(item, Mapping):
                                fn = str(item.get("file") or item.get("fileName") or item.get("path") or "日记")
                                txt = str(item.get("snippet") or item.get("text") or item.get("content") or "").strip()[:360]
                                if txt:
                                    bm_lines.append(f"* [BM25 · {fn}]\n{txt}\n[路径: {fn}]")
                        if bm_lines:
                            expanded_text = "\n".join(bm_lines)
                            source_track = "dailynote_bm25"
                elif isinstance(parsed, str) and parsed.strip():
                    expanded_text = parsed.strip()[:eff_max_chars]
                    source_track = "dailynote_bm25"
            except VcpClientError:
                pass

        return {
            "source": source_track,
            "expandedText": expanded_text,
            "explicitKeys": explicit_keys,
            "oneRing": onering_res,
            "lightMemo": light_memo_res,
            "errors": {
                k: v
                for k, v in {
                    "native": native_err,
                    "fallback": fallback_err,
                    "oneRing": onering_err,
                    "lightMemo": lm_err,
                }.items()
                if v
            },
        }

    async def diary_write(
        self,
        *,
        agent_name: str,
        mode: str = "create",
        folder: str = "",
        title: str = "",
        content: str = "",
        tags: str = "",
        target: str = "",
        replace: str = "",
        date: str = "",
    ) -> Any:
        clean_agent = sanitize_agent_name(agent_name)
        resolved_folder = str(folder or "").strip() or clean_agent

        if mode == "update":
            if len(str(target or "")) < 15:
                raise self._err("DailyNote update 模式要求 target 至少 15 个字符。")
            args: dict[str, Any] = {
                "command": "update",
                "folder": resolved_folder,
                "maid": clean_agent,
                "target": target,
                "replace": replace,
            }
            if str(title or "").strip():
                args["fileName"] = str(title).strip()
            return unwrap_tool_payload(await self.call_human_tool("DailyNote", args))

        clean_content = str(content or "").strip()
        if not clean_content:
            raise self._err("DailyNote create 模式要求非空 content。")
        now = datetime.now()
        date_str = date.strip() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date or "").strip()) else now.strftime("%Y-%m-%d")
        hhmm = f"[{now.strftime('%H:%M')}]"
        content_with_time = clean_content if re.match(r"^\[\d{2}:\d{2}\]", clean_content) else f"{hhmm}\n{clean_content}"

        clean_tags = re.sub(r"^Tag\s*[:：]\s*", "", str(tags or ""), flags=re.IGNORECASE).strip()
        if not clean_tags and not re.search(r"(?:^|\n)Tag\s*:", content_with_time, flags=re.IGNORECASE):
            clean_tags = f"{clean_agent}, {self.config.frontend_source}"

        args = {
            "command": "create",
            "folder": resolved_folder,
            "maid": clean_agent,
            "Date": date_str,
            "Content": content_with_time,
        }
        if str(title or "").strip():
            args["fileName"] = SAFE_FILENAME_RE.sub("_", str(title).strip())[:64]
        if clean_tags:
            args["Tag"] = clean_tags
        return unwrap_tool_payload(await self.call_human_tool("DailyNote", args))

    async def diary_search(
        self,
        *,
        mode: str = "bm25",
        query: str = "",
        folder: str = "",
        start_date: str = "",
        end_date: str = "",
        limit: int = 10,
    ) -> Any:
        if mode == "list":
            args: dict[str, Any] = {"command": "list"}
            if str(folder or "").strip():
                args["folder"] = str(folder).strip()
            if str(start_date or "").strip():
                args["startDate"] = str(start_date).strip()
            if str(end_date or "").strip():
                args["endDate"] = str(end_date).strip()
            return unwrap_tool_payload(
                await self.call_human_tool("DailyNoteManager", args, timeout_seconds=20.0, retry_on_read_error=True)
            )

        clean_query = str(query or "").strip()
        if not clean_query:
            raise self._err("diary_search 缺少 query。")

        search_args: dict[str, Any] = {
            "query": clean_query,
            "root_path": "dailynote",
            "max_results": max(1, min(100, int(limit))),
        }
        if str(folder or "").strip():
            search_args["folder"] = str(folder).strip()
        if mode == "bm25" and search_args.get("folder"):
            search_args["mode"] = "bm25"
            search_args["bm25_limit"] = max(1, min(50, int(limit)))
            search_args["bm25_search_mode"] = "body"
        else:
            search_args["is_regex"] = mode == "regex"
            search_args["context_lines"] = 2
        return unwrap_tool_payload(
            await self.call_human_tool("DailyNoteSearcher", search_args, timeout_seconds=20.0, retry_on_read_error=True)
        )

    async def projectforge(
        self,
        *,
        command: str,
        agent_name: str = "",
        params: Mapping[str, Any] | None = None,
    ) -> Any:
        clean_cmd = str(command or "").strip()
        if not clean_cmd:
            raise self._err("缺少 ProjectForge command。")
        pf_args: dict[str, Any] = dict(params or {})
        pf_args["command"] = clean_cmd
        if agent_name and not pf_args.get("maid") and not pf_args.get("valet"):
            pf_args["maid"] = agent_name
        return unwrap_tool_payload(await self.call_human_tool("ProjectForge", pf_args))

    # ------------------------------------------------------------------
    # Everything HTTP (8025) & Remote Agent / Tool Discovery
    # ------------------------------------------------------------------
    async def search_everything(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Query optional Everything HTTP server, falling back to ServerSearchController."""
        clean_q = str(query or "").strip()
        if not clean_q:
            return []

        if self.config.everything_url:
            if not is_endpoint_allowed(self.config.everything_url):
                raise self._err(f"Everything HTTP 地址不安全：{self.config.everything_url}")
            client = self._get_http_client()
            auth = None
            if self.config.everything_username:
                auth = (self.config.everything_username, self.config.everything_password)
            try:
                resp = await client.get(
                    f"{self.config.everything_url}/",
                    params={
                        "search": clean_q,
                        "json": "1",
                        "count": str(max(1, min(100, int(limit)))),
                        "path_column": "1",
                        "size_column": "1",
                        "date_modified_column": "1",
                    },
                    auth=auth,
                    timeout=httpx.Timeout(6.0),
                )
                if resp.is_success:
                    data = resp.json()
                    results = data.get("results") if isinstance(data, dict) else None
                    if isinstance(results, list):
                        out: list[dict[str, Any]] = []
                        for item in results[:limit]:
                            if not isinstance(item, Mapping):
                                continue
                            path_dir = str(item.get("path") or "").rstrip("\\/")
                            name = str(item.get("name") or "")
                            full_path = f"{path_dir}\\{name}" if path_dir and "\\" in path_dir else (f"{path_dir}/{name}" if path_dir else name)
                            out.append({
                                "name": name,
                                "path": full_path,
                                "type": str(item.get("type") or "file"),
                                "size": item.get("size"),
                            })
                        return out
            except (httpx.HTTPError, ValueError):
                pass

        # Fallback: ServerSearchController via HumanTool
        if self.config.human_tool_token:
            try:
                raw = await self.call_human_tool(
                    "ServerSearchController",
                    {"query": clean_q, "limit": max(1, min(50, int(limit)))},
                    timeout_seconds=12.0,
                    retry_on_read_error=True,
                )
                parsed = unwrap_tool_payload(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
                    return [dict(x) for x in parsed["results"][:limit] if isinstance(x, Mapping)]
                if isinstance(parsed, list):
                    return [dict(x) for x in parsed[:limit] if isinstance(x, Mapping)]
            except VcpClientError:
                pass
        return []

    async def detect_vcp_toolbox_root(self) -> str:
        """Auto-detect VCPToolBox root directory on the remote VCP host."""
        if self._detected_toolbox_root:
            return self._detected_toolbox_root

        # 1. Try Everything HTTP for VCPToolBox\Agent
        if self.config.everything_url:
            try:
                hits = await self.search_everything("VCPToolBox\\Agent", limit=10)
                for item in hits:
                    full = str(item.get("path") or "")
                    low = full.lower()
                    idx = low.find("vcptoolbox")
                    if idx != -1:
                        root = full[: idx + len("VCPToolBox")]
                        if root:
                            self._detected_toolbox_root = root
                            return root
            except VcpClientError:
                pass

        # 2. Try ServerFileOperator.ListAllowedDirectories
        if self.config.human_tool_token:
            try:
                raw = await self.call_human_tool(
                    "ServerFileOperator",
                    {"command": "ListAllowedDirectories"},
                    timeout_seconds=8.0,
                    retry_on_read_error=True,
                )
                detected = self._extract_toolbox_root_from_allowed(raw)
                if detected:
                    self._detected_toolbox_root = detected
                    return self._detected_toolbox_root
            except VcpClientError:
                pass

            # 3. Fallback hint: inspect AntigravityBridge.catalog for VCPToolBox path
            try:
                cat = await self.antigravity_catalog()
                detected = self._extract_toolbox_root_from_allowed(cat)
                if detected:
                    self._detected_toolbox_root = detected
                    return self._detected_toolbox_root
            except VcpClientError:
                pass

        return ""

    @staticmethod
    def _extract_toolbox_root_from_allowed(raw: Any) -> str:
        """Extract VCPToolBox root from ServerFileOperator.ListAllowedDirectories payload.

        Supports real FileOperator.js `{success, data: {allowedRoots}}`,
        wrapped `{details: {allowedRoots}}`, and top-level `{allowedRoots}`.
        """
        if isinstance(raw, Mapping):
            containers: list[Mapping[str, Any]] = []
            for key in ("data", "details"):
                sub = raw.get(key)
                if isinstance(sub, Mapping):
                    containers.append(sub)
            containers.append(raw)
            for box in containers:
                roots = box.get("allowedRoots")
                if isinstance(roots, Mapping):
                    for root_path, entries in roots.items():
                        rp = str(root_path or "").strip()
                        if not rp:
                            continue
                        if "vcptoolbox" in rp.lower():
                            return rp
                        if isinstance(entries, list) and any(
                            isinstance(e, Mapping) and e.get("name") == "Agent" and e.get("type") == "directory"
                            for e in entries
                        ):
                            return rp
        text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False).replace("\\\\", "\\")
        match = re.search(
            r"([A-Za-z]:[\\/][^\"'`\n\r<>|*?]*?VCPToolBox|/[A-Za-z0-9_./-]*?VCPToolBox)",
            text,
            flags=re.IGNORECASE,
        )
        return match.group(1) if match else ""

    @staticmethod
    def _extract_directory_items(raw: Any) -> list[dict[str, str]]:
        """Extract structured [{name, type}] from ServerFileOperator.ListDirectory response.

        Supports `{data: {items}}`, `{details: {items}}`, and top-level `{items}`.
        """
        if isinstance(raw, Mapping):
            containers: list[Mapping[str, Any]] = []
            for key in ("data", "details"):
                sub = raw.get(key)
                if isinstance(sub, Mapping):
                    containers.append(sub)
            containers.append(raw)
            for box in containers:
                items = box.get("items")
                if isinstance(items, list):
                    out: list[dict[str, str]] = []
                    for item in items:
                        if isinstance(item, Mapping) and item.get("name"):
                            out.append({
                                "name": str(item["name"]).strip(),
                                "type": str(item.get("type") or "").strip().lower(),
                            })
                    return out
        return []

    @staticmethod
    def _join_remote_path(base: str, *parts: str) -> str:
        sep = "\\" if "\\" in base and "/" not in base else "/"
        cleaned = base.rstrip("\\/")
        for p in parts:
            cleaned += sep + p.strip("\\/")
        return cleaned

    async def _fetch_agent_map(self, root: str) -> dict[str, str]:
        """Read ``VCPToolBox/agent_map.json`` (remote first, local fallback) to map display names to txt filenames."""
        if not root:
            return {}
        raw_text = ""
        if self.config.human_tool_token:
            map_path = self._join_remote_path(root, "agent_map.json")
            try:
                raw = await self.call_human_tool(
                    "ServerFileOperator",
                    {"command": "ReadFile", "filePath": map_path},
                    timeout_seconds=8.0,
                    retry_on_read_error=True,
                )
                raw_text = self._extract_readfile_text(raw)
            except VcpClientError:
                pass
        if not raw_text:
            local_map = Path(root) / "agent_map.json"
            if local_map.is_file():
                try:
                    raw_text = local_map.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    pass
        if not raw_text:
            return {}
        try:
            data = json.loads(raw_text.lstrip("\ufeff"))
        except ValueError:
            return {}
        if not isinstance(data, Mapping):
            return {}
        result: dict[str, str] = {}
        for k, v in data.items():
            name = str(k or "").strip()
            fname = str(v or "").strip()
            # 安全守卫：只接受纯文件名，拒绝路径穿越
            if name and fname and fname.lower().endswith(".txt") and "/" not in fname and "\\" not in fname and ".." not in fname:
                result[name] = fname
        return result

    async def fetch_remote_agents(self) -> list[str]:
        """Discover available VCP Agents remotely via agent_map.json + ServerFileOperator + AntigravityBridge.list."""
        names: set[str] = set()
        root = await self.detect_vcp_toolbox_root()

        if root:
            agent_map = await self._fetch_agent_map(root)
            for mapped_name in agent_map.keys():
                if mapped_name and not mapped_name.startswith(("Dream", "Tag")):
                    names.add(mapped_name)

        if root and self.config.human_tool_token:
            agent_dir = self._join_remote_path(root, "Agent")
            try:
                raw = await self.call_human_tool(
                    "ServerFileOperator",
                    {"command": "ListDirectory", "directoryPath": agent_dir},
                    timeout_seconds=10.0,
                    retry_on_read_error=True,
                )
                items = self._extract_directory_items(raw)
                if items:
                    for item in items:
                        fname = item["name"]
                        if item["type"] == "file" and fname.lower().endswith(".txt"):
                            stem = fname[:-4].strip()
                            if stem and not stem.startswith(("Dream", "Tag")):
                                names.add(stem)
                else:
                    text = json.dumps(raw, ensure_ascii=False) if not isinstance(raw, str) else raw
                    for m in re.finditer(r"([A-Za-z0-9._\-\u4e00-\u9fff]+)\.txt(?![.\w-])", text):
                        stem = m.group(1).strip()
                        if stem and not stem.startswith(("Dream", "Tag")):
                            names.add(stem)
            except VcpClientError:
                pass

        # Optional local fallback if vcp_toolbox_root is a readable local path
        if not names and root:
            local_dir = Path(root) / "Agent"
            if local_dir.is_dir():
                for f in local_dir.glob("*.txt"):
                    if f.stem and not f.stem.startswith(("Dream", "Tag")):
                        names.add(f.stem)

        # Merge with AntigravityBridge.list (agents that have OneRing history)
        if self.config.human_tool_token:
            try:
                for ag in await self.antigravity_list_agents():
                    names.add(ag)
            except VcpClientError:
                pass

        return sorted(names)

    async def fetch_remote_persona(self, agent_name: str) -> CleanedPersona | None:
        """Read ``VCPToolBox/Agent/<mapped_or_agent_name>.txt`` remotely via ServerFileOperator and clean it."""
        clean_name = sanitize_agent_name(agent_name)
        root = await self.detect_vcp_toolbox_root()

        candidate_files: list[str] = []
        if root:
            agent_map = await self._fetch_agent_map(root)
            mapped = agent_map.get(clean_name)
            if mapped:
                candidate_files.append(mapped)
        default_file = f"{clean_name}.txt"
        if default_file not in candidate_files:
            candidate_files.append(default_file)

        if root and self.config.human_tool_token:
            for fname in candidate_files:
                file_path = self._join_remote_path(root, "Agent", fname)
                try:
                    raw = await self.call_human_tool(
                        "ServerFileOperator",
                        {"command": "ReadFile", "filePath": file_path},
                        timeout_seconds=12.0,
                        retry_on_read_error=True,
                    )
                    content = self._extract_readfile_text(raw)
                    if content:
                        return clean_vcp_persona(clean_name, content, source="remote:ServerFileOperator")
                except VcpClientError:
                    pass

        # Optional local fallback
        if root:
            for fname in candidate_files:
                local_file = Path(root) / "Agent" / fname
                if local_file.is_file():
                    try:
                        return clean_vcp_persona(
                            clean_name,
                            local_file.read_text(encoding="utf-8", errors="ignore"),
                            source="local:fallback",
                        )
                    except OSError:
                        pass

        return None

    @staticmethod
    def _extract_readfile_text(raw: Any) -> str:
        """Extract actual file content from ServerFileOperator.ReadFile responses."""
        if isinstance(raw, str):
            return raw
        if isinstance(raw, Mapping):
            content = raw.get("content")
            if isinstance(content, list):
                # ServerFileOperator returns [header_text, file_body_text]
                texts = [
                    str(item.get("text") or "")
                    for item in content
                    if isinstance(item, Mapping) and item.get("type") == "text"
                ]
                if len(texts) >= 2:
                    return "\n".join(texts[1:]).strip()
                if texts:
                    return texts[0].strip()
            if isinstance(raw.get("result"), str):
                return raw["result"].strip()
        return ""

    async def discover_tools(
        self,
        *,
        keyword: str = "",
        plugin_name: str = "",
        limit: int = 20,
    ) -> dict[str, Any]:
        """Discover VCP tools via AntigravityBridge.catalog, degrading to ServerFileOperator scan."""
        try:
            res = await self.antigravity_catalog(query=keyword, plugin_name=plugin_name, limit=limit)
            if res and (res.get("plugins") is not None or res.get("plugin") is not None):
                return res
        except VcpClientError:
            pass

        # Remote fallback: scan VCPToolBox/Plugin via ServerFileOperator
        root = await self.detect_vcp_toolbox_root()
        if not root or not self.config.human_tool_token:
            return {"source": "unavailable", "plugins": [], "total": 0}

        plugin_dir = self._join_remote_path(root, "Plugin")
        try:
            raw_list = await self.call_human_tool(
                "ServerFileOperator",
                {"command": "ListDirectory", "directoryPath": plugin_dir},
                timeout_seconds=10.0,
                retry_on_read_error=True,
            )
            items = self._extract_directory_items(raw_list)
            if items:
                folders = sorted({it["name"] for it in items if it["type"] == "directory" and it["name"]})
            else:
                body = self._extract_readfile_text(raw_list)
                folders = sorted(set(re.findall(r"\*\*([A-Za-z0-9_-]{2,48})\*\*\s*\|\s*directory", body)))
        except VcpClientError:
            return {"source": "fallback_failed", "plugins": [], "total": 0}

        if plugin_name:
            target = plugin_name.strip()
            manifest_path = self._join_remote_path(plugin_dir, target, "plugin-manifest.json")
            try:
                raw_m = await self.call_human_tool(
                    "ServerFileOperator",
                    {"command": "ReadFile", "filePath": manifest_path},
                    timeout_seconds=8.0,
                    retry_on_read_error=True,
                )
                body = self._extract_readfile_text(raw_m)
                return {"source": "remote-manifest", "plugin": json.loads(body)}
            except (VcpClientError, ValueError):
                return {"source": "remote-manifest", "plugin": None}

        kw = keyword.strip().lower()
        matched = [f for f in folders if not kw or kw in f.lower()][:limit]
        return {
            "source": "remote-directory-fallback",
            "total": len(matched),
            "plugins": [{"name": name} for name in matched],
        }

    async def probe_health(self) -> dict[str, Any]:
        """Concurrently probe VCP Memory API, HumanTool, AntigravityBridge, and Everything HTTP."""
        async def _probe_mem() -> bool:
            if not (self.config.memory_token and is_endpoint_allowed(self.config.vcp_url)):
                return False
            try:
                resp = await self._get_http_client().post(
                    f"{self.config.vcp_url}/v1/memory/search",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.config.memory_token}",
                    },
                    json={},
                    timeout=httpx.Timeout(3.0),
                )
                return resp.status_code in (200, 400)
            except httpx.HTTPError:
                return False

        async def _probe_bridge() -> tuple[bool, bool]:
            if not (self.config.human_tool_token and is_endpoint_allowed(self.config.human_tool_url)):
                return False, False
            try:
                res = await self.call_human_tool(
                    "AntigravityBridge",
                    {"command": "list"},
                    timeout_seconds=4.0,
                    retry_on_read_error=True,
                )
                ok = isinstance(res, Mapping) and (res.get("status") == "success" or bool(res.get("result")))
                return True, ok
            except VcpClientError as exc:
                return ("HTTP 4" in str(exc) or "HTTP 5" in str(exc)), False

        async def _probe_everything() -> bool:
            if not (self.config.everything_url and is_endpoint_allowed(self.config.everything_url)):
                return False
            try:
                auth = (
                    (self.config.everything_username, self.config.everything_password)
                    if self.config.everything_username
                    else None
                )
                resp = await self._get_http_client().get(
                    f"{self.config.everything_url}/",
                    params={"search": "VCP", "json": "1", "count": "1"},
                    auth=auth,
                    timeout=httpx.Timeout(3.0),
                )
                return resp.is_success
            except httpx.HTTPError:
                return False

        mem_ok, (ht_ok, bridge_ok), ev_ok = await asyncio.gather(
            _probe_mem(),
            _probe_bridge(),
            _probe_everything(),
        )
        return {
            "memory_api": mem_ok,
            "human_tool": ht_ok,
            "antigravity_bridge": bridge_ok,
            "everything_http": ev_ok,
            "vcp_toolbox_root": self._detected_toolbox_root,
        }
