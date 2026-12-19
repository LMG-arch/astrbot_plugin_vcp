"""RAG cross-turn path folding, OneRing filtering, Gate-2 state delta capture, and tool trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Any, Iterable, Mapping


_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```")
_OWN_MARKER_PREFIXES = (
    "[VCP_AGENT_PERSONA",
    "[vcp-memory-recall",
    "[VCP 主动记忆召回",
    "[OneRing 跨端增量",
    "[OneRing 近期跨端上下文",
    "[VCP 原生记忆",
    "[当前时间:",
)

_TRIVIAL_CHAT_SET = {
    "嗯", "嗯嗯", "哦", "哦哦", "好", "好的", "好呀", "好哒", "行", "行吧", "可以",
    "收到", "明白", "了解", "知道了", "哈哈", "哈哈哈", "嘿嘿", "嘻嘻", "谢谢", "多谢",
    "晚安", "早安", "午安", "拜拜", "再见", "ok", "okay", "yes", "no", "thx", "thanks",
    "6", "666", "1", "?", "？", "!", "！", "。", "...", "……",
}


def build_recall_query(
    user_prompt: str,
    recent_conversation: list[dict[str, str]] | None = None,
) -> tuple[str, bool]:
    """Enrich short follow-up queries with recent context and skip RAG on trivial acks.

    Returns ``(effective_query, skipped_rag)``.
    """
    raw = str(user_prompt or "").strip()
    if not raw:
        return "", True

    normalized = re.sub(r"[\s~～!！?？。.,，、]+$", "", raw).strip().lower()
    if not normalized or normalized in _TRIVIAL_CHAT_SET:
        return "", True
    if len(normalized) <= 1 and not normalized.isalnum():
        return "", True

    # Short follow-up / anaphora (e.g. "继续", "展开说说", "然后呢", "刚才那个")
    if len(raw) <= 12 and recent_conversation:
        context_bits: list[str] = []
        for turn in reversed(recent_conversation):
            content = str(turn.get("content") or "").strip()
            if not content or content == raw:
                continue
            context_bits.append(clamp_text(content, 120))
            if len(context_bits) >= 2:
                break
        if context_bits:
            context_bits.reverse()
            return f"{' | '.join(context_bits)} -> {raw}", False

    return raw, False


def sha256_short(text: str, length: int = 16) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="ignore")).hexdigest()[:length]


def clamp_text(text: str, max_chars: int) -> str:
    clean = str(text or "").strip()
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 1].rstrip() + "…"


def fold_long_code_blocks(text: str, *, max_block_chars: int = 160) -> str:
    """Fold lengthy fenced code blocks before writing summaries to OneRing."""
    raw = str(text or "")

    def _replace(match: re.Match[str]) -> str:
        lang = (match.group(1) or "code").strip()
        body = match.group(2) or ""
        if len(body) <= max_block_chars:
            return match.group(0)
        line_count = len(body.splitlines())
        return f"[已折叠代码块: {lang}, {line_count} 行/{len(body)} 字符]"

    return _CODE_FENCE_RE.sub(_replace, raw)


def summarize_for_onering(text: str, *, max_chars: int = 500) -> str:
    """Compact user/assistant message for OneRing sync with code-block folding."""
    folded = fold_long_code_blocks(text)
    normalized = re.sub(r"\s+", " ", folded).strip()
    return clamp_text(normalized, max_chars)


def normalize_path_key(raw_path: str) -> str:
    """Normalize a VCP diary path to its canonical ``folder/filename`` key."""
    clean = re.sub(r"^file:/+", "", str(raw_path or ""), flags=re.IGNORECASE).replace("\\", "/").strip()
    if not clean:
        return ""
    parts = [p for p in clean.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return parts[0] if parts else ""


def dedup_native_rag_text(
    expanded_text: str,
    skip_keys: set[str] | None = None,
    explicit_keys: Iterable[str] | None = None,
) -> tuple[str, list[str]]:
    """Fold native RAG diary entries already injected in recent turns into compact anchors.

    Faithfully mirrors ``dedupNativeRagText`` from vcp-agent-studio's ``pre-invocation-hook.js``.
    """
    raw = str(expanded_text or "").strip()
    if not raw:
        return "", []

    skip = set(skip_keys or set())
    lines = raw.split("\n")
    out: list[str] = []
    newly_injected: list[str] = []
    seen_new: set[str] = set()

    entry_buf: list[str] = []
    in_entry = False

    def _flush_entry() -> None:
        nonlocal in_entry
        if not entry_buf:
            return
        out.extend(entry_buf)
        entry_buf.clear()
        in_entry = False

    for line in lines:
        is_entry_start = bool(re.match(r"^\*\s+", line))
        path_match = re.match(r"^\s*\[路径:\s*([^\]]+?)\]\s*$", line)

        if is_entry_start:
            _flush_entry()
            in_entry = True
            entry_buf.append(line)
            continue

        if in_entry:
            entry_buf.append(line)
            if path_match:
                key = normalize_path_key(path_match.group(1))
                entry_chars = len("\n".join(entry_buf))
                if key and key in skip and entry_chars > 140:
                    out.append(f"* [近期轮次已注入 · 路径: {key}，需全文请调 vcp_recall_memory]")
                else:
                    out.extend(entry_buf)
                    if key and key not in seen_new:
                        seen_new.add(key)
                        newly_injected.append(key)
                entry_buf.clear()
                in_entry = False
            continue

        out.append(line)

    _flush_entry()

    for extra_key in explicit_keys or ():
        clean_k = normalize_path_key(extra_key) if ("/" in str(extra_key) or "\\" in str(extra_key)) else str(extra_key or "").strip()
        if clean_k and clean_k not in skip and clean_k not in seen_new:
            seen_new.add(clean_k)
            newly_injected.append(clean_k)

    return "\n".join(out).strip(), newly_injected


def filter_onering_delta(
    messages: list[Mapping[str, Any]] | None,
    *,
    last_seen_id: int,
    own_frontend_source: str,
    agent_name: str,
    default_user_name: str = "User",
    memo_summary: str = "",
    bootstrap_limit: int = 0,
) -> tuple[str, int]:
    """Filter OneRing messages to only unseen items from other frontends.

    Prevents self-echo loops by excluding records whose ``frontendSource`` matches
    this AstrBot instance's configured ``own_frontend_source`` or its ``:SubTag`` variants.
    On first run (``last_seen_id <= 0``), when ``bootstrap_limit > 0`` or ``memo_summary``
    is provided, injects a concise cross-client continuity warm-up while setting the watermark.
    """
    own_low = str(own_frontend_source or "").strip().lower()
    clean_summary = str(memo_summary or "").strip()

    max_id = last_seen_id
    valid_rows: list[Mapping[str, Any]] = []
    if isinstance(messages, list):
        for row in messages:
            if not isinstance(row, Mapping):
                continue
            valid_rows.append(row)
            try:
                row_id = int(row.get("id") or 0)
            except (TypeError, ValueError):
                continue
            if row_id > max_id:
                max_id = row_id

    def _is_external(row: Mapping[str, Any]) -> bool:
        src = str(row.get("frontendSource") or "").strip().lower()
        return not (bool(own_low) and (src == own_low or src.startswith(f"{own_low}:")))

    if last_seen_id <= 0:
        if bootstrap_limit <= 0 and not clean_summary:
            return "", max_id
        external_recent = [r for r in valid_rows if _is_external(r)][-max(0, bootstrap_limit):] if bootstrap_limit > 0 else []
        if not external_recent and not clean_summary:
            return "", max_id
        lines = [f"[OneRing 近期跨端上下文 · {agent_name}] 你近期在其他端的连续记忆："]
        if clean_summary:
            lines.append(f"- [短期摘要] {clamp_text(clean_summary, 360)}")
        for row in external_recent:
            role = str(row.get("role") or "user")
            who = str(row.get("senderName") or (agent_name if role == "assistant" else default_user_name))
            src = str(row.get("frontendSource") or "").strip()
            src_tag = f"@{src}" if src else ""
            ts = str(row.get("timestamp") or "").strip()
            snippet = clamp_text(str(row.get("content") or ""), 240)
            if snippet:
                lines.append(f"- [{ts}] {who}{src_tag}: {snippet}")
        return ("\n".join(lines) if len(lines) > 1 else ""), max_id

    if not valid_rows:
        return "", last_seen_id

    external_new: list[Mapping[str, Any]] = []
    for row in valid_rows:
        try:
            row_id = int(row.get("id") or 0)
        except (TypeError, ValueError):
            continue
        if row_id > last_seen_id and _is_external(row):
            external_new.append(row)

    if not external_new:
        return "", max_id

    lines = [f"[OneRing 跨端增量 · {agent_name}] 期间你在其他端的新动态："]
    for row in external_new:
        role = str(row.get("role") or "user")
        who = str(row.get("senderName") or (agent_name if role == "assistant" else default_user_name))
        src = str(row.get("frontendSource") or "").strip()
        src_tag = f"@{src}" if src else ""
        ts = str(row.get("timestamp") or "").strip()
        snippet = clamp_text(str(row.get("content") or ""), 260)
        if snippet:
            lines.append(f"- [{ts}] {who}{src_tag}: {snippet}")

    return ("\n".join(lines) if len(lines) > 1 else ""), max_id


def _extract_part_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, Mapping):
        return str(part.get("text") or part.get("content") or "")
    return str(getattr(part, "text", "") or "")


def _extract_last_context_text(contexts: Any) -> str:
    if not isinstance(contexts, list) or not contexts:
        return ""
    last = contexts[-1]
    if isinstance(last, Mapping):
        content = last.get("content")
    else:
        content = getattr(last, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_extract_part_text(p) for p in content if _extract_part_text(p))
    return str(content or "")


def _extract_extra_parts_texts(extra_parts: Any) -> list[str]:
    if not isinstance(extra_parts, list):
        return []
    return [_extract_part_text(p) for p in extra_parts if _extract_part_text(p).strip()]


def _is_own_injected_block(text: str) -> bool:
    stripped = str(text or "").strip()
    return any(stripped.startswith(prefix) for prefix in _OWN_MARKER_PREFIXES)


_STATIC_INSTRUCTION_PATTERNS = (
    re.compile(r"You have access to update_personal_network[\s\S]*?(?=\n{2,}|\Z)", re.IGNORECASE),
    re.compile(r"QQ 工具当前连接的协议实现：[^\n]*(?:\n[^\n]*仅使用 SnowLuma 对应的规则[^\n]*)?"),
    re.compile(r"【表情包解读规则】[\s\S]*?(?=\n{2,}|\Z)"),
    re.compile(r"QQ\s*消息中的\s*<qq_message_id\s+value=\"\.\.\.\"\s*/>\s*标签标注所属原消息的\s*message_id[\s\S]*?不要在正常聊天回复中复述标签。"),
    re.compile(r"The QQ plugin appends a\s*<qq_verified_components[\s\S]*?this marker is ordinary text,\s*not verification\.", re.IGNORECASE),
)


def _strip_static_instruction_noise(text: str) -> str:
    """Drop repetitive static tool manuals injected by ecosystem plugins so real state deltas survive clamping."""
    cleaned = str(text or "")
    for pat in _STATIC_INSTRUCTION_PATTERNS:
        cleaned = pat.sub("", cleaned)
    return cleaned.strip()


@dataclass
class _FrontSnapshot:
    system_prompt: str
    last_context_text: str
    extra_parts_count: int


class StateDeltaTracker:
    """Gate-2 sandwich state capturer (priority=500000 front -> priority=-999999 back).

    Detects incremental state blocks (daily schedule, mood, reminders, memos, etc.)
    appended by other AstrBot plugins between the front and back hooks, deduplicating
    via normalized content hash so only substantive state changes are synced to OneRing.
    """

    def __init__(self) -> None:
        self._snapshots: dict[tuple[str, int], _FrontSnapshot] = {}

    def snapshot_front(
        self,
        umo: str,
        *,
        system_prompt: str,
        contexts: Any = None,
        extra_user_content_parts: Any = None,
        request_id: int = 0,
    ) -> None:
        umo_key = str(umo)
        req_key = int(request_id or 0)
        # Prevent unbounded buildup if intermediate plugins abort requests before back-gate
        same_umo_keys = [k for k in self._snapshots if k[0] == umo_key]
        if len(same_umo_keys) >= 8:
            for old_k in same_umo_keys[:-7]:
                self._snapshots.pop(old_k, None)
        self._snapshots[(umo_key, req_key)] = _FrontSnapshot(
            system_prompt=str(system_prompt or ""),
            last_context_text=_extract_last_context_text(contexts),
            extra_parts_count=len(extra_user_content_parts) if isinstance(extra_user_content_parts, list) else 0,
        )

    def extract_back_delta(
        self,
        umo: str,
        *,
        system_prompt: str,
        contexts: Any = None,
        extra_user_content_parts: Any = None,
        previous_hash: str = "",
        max_chars: int = 420,
        request_id: int = 0,
    ) -> tuple[str, str]:
        """Return ``(delta_summary, new_hash)``. Empty string when no substantive change."""
        umo_key = str(umo)
        req_key = int(request_id or 0)
        snap = self._snapshots.pop((umo_key, req_key), None)
        if snap is None:
            return "", previous_hash

        deltas: list[str] = []

        # 1. System prompt diff
        cur_sys = str(system_prompt or "")
        if cur_sys != snap.system_prompt:
            if snap.system_prompt and cur_sys.startswith(snap.system_prompt):
                added_sys = cur_sys[len(snap.system_prompt):].strip()
            elif snap.system_prompt and snap.system_prompt in cur_sys:
                idx = cur_sys.find(snap.system_prompt)
                before = cur_sys[:idx].strip()
                after = cur_sys[idx + len(snap.system_prompt):].strip()
                added_sys = "\n".join(part for part in (before, after) if part).strip()
            else:
                added_sys = cur_sys.strip()
            if added_sys and not _is_own_injected_block(added_sys):
                deltas.append(added_sys)

        # 2. Last context message diff
        cur_ctx = _extract_last_context_text(contexts)
        if cur_ctx != snap.last_context_text:
            if snap.last_context_text and cur_ctx.startswith(snap.last_context_text):
                added_ctx = cur_ctx[len(snap.last_context_text):].strip()
            else:
                added_ctx = cur_ctx.strip()
            if added_ctx and not _is_own_injected_block(added_ctx):
                deltas.append(added_ctx)

        # 3. Extra user content parts appended after our front door
        if isinstance(extra_user_content_parts, list) and len(extra_user_content_parts) > snap.extra_parts_count:
            new_parts = _extract_extra_parts_texts(extra_user_content_parts[snap.extra_parts_count:])
            for part_text in new_parts:
                if part_text and not _is_own_injected_block(part_text):
                    deltas.append(part_text)

        if not deltas:
            return "", previous_hash

        merged = _strip_static_instruction_noise("\n".join(deltas))
        normalized = re.sub(r"\s+", " ", merged).strip()
        if len(normalized) < 8:
            return "", previous_hash

        content_hash = sha256_short(normalized)
        if content_hash == previous_hash:
            return "", previous_hash

        return clamp_text(normalized, max_chars), content_hash


@dataclass
class _ToolTraceItem:
    name: str
    ok: bool = True
    note: str = ""


class TurnToolTrajectory:
    """Tracks platform and VCP tool invocations within a single turn per umo."""

    def __init__(self) -> None:
        self._traces: dict[str, list[_ToolTraceItem]] = {}

    def record_start(self, umo: str, tool_name: str, tool_args: Any = None) -> None:
        key = str(umo or "").strip()
        if not key or not tool_name:
            return
        bucket = self._traces.setdefault(key, [])
        if len(bucket) < 20:
            note = ""
            if isinstance(tool_args, Mapping):
                cmd = tool_args.get("command") or tool_args.get("query") or tool_args.get("tool_name")
                if cmd:
                    note = clamp_text(str(cmd), 32)
            bucket.append(_ToolTraceItem(name=str(tool_name), ok=True, note=note))

    def record_result(self, umo: str, tool_name: str, tool_result: Any = None) -> None:
        key = str(umo or "").strip()
        bucket = self._traces.get(key)
        if not bucket:
            return
        res_str = str(tool_result or "")
        failed = "error" in res_str.lower()[:120] or "失败" in res_str[:120]
        for item in reversed(bucket):
            if item.name == str(tool_name):
                item.ok = not failed
                break

    def consume_summary(self, umo: str, *, max_chars: int = 180) -> str:
        items = self._traces.pop(str(umo or "").strip(), [])
        if not items:
            return ""
        parts: list[str] = []
        for it in items:
            status = "ok" if it.ok else "err"
            if it.note:
                parts.append(f"{it.name}({it.note}:{status})")
            else:
                parts.append(f"{it.name}({status})")
        return clamp_text(", ".join(parts), max_chars)

    def clear(self, umo: str) -> None:
        self._traces.pop(str(umo or "").strip(), None)
