"""VCP persona cleaning, bound diary extraction, local caching, and AstrBot persona_manager sync."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import secrets
from typing import Any, Mapping


_PLACEHOLDER_IGNORE_PREFIXES = (
    "vcp元思考",
    "vcptimeline",
    "vcp_tdb",
    "tdb",
    "var",
    "maid",
    "system",
    "tool",
    "time",
    "date",
    "now",
    "onering",
)

_DIARY_DIRECTIVE_PREFIXES = (
    "vcp日记::",
    "日记::",
    "diary::",
    "dailynote::",
)

_DIARY_MODIFIER_TOKENS = {
    "time",
    "group",
    "rivermemo",
    "rerank",
    "rerank+",
    "truncate",
    "epa",
    "rag",
    "bm25",
    "tag",
    "body",
}


@dataclass(frozen=True)
class CleanedPersona:
    """Cleaned VCP Agent persona ready for AstrBot LLM injection."""

    agent_name: str
    prompt: str
    diaries: tuple[str, ...] = field(default_factory=tuple)
    maid: str = ""
    raw_hash: str = ""
    source: str = ""
    fetched_at: str = ""

    def render_prompt(self, user_name: str = "User") -> str:
        """Render cleaned prompt with runtime user name substituted."""
        return str(self.prompt or "").replace("__VCP_USER_NAME__", str(user_name or "User"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "prompt": self.prompt,
            "diaries": list(self.diaries),
            "maid": self.maid or self.agent_name,
            "raw_hash": self.raw_hash,
            "source": self.source,
            "fetched_at": self.fetched_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CleanedPersona":
        raw_diaries = data.get("diaries")
        diaries = (
            tuple(str(d).strip() for d in raw_diaries if str(d or "").strip())
            if isinstance(raw_diaries, (list, tuple))
            else ()
        )
        name = str(data.get("agent_name") or "").strip()
        return cls(
            agent_name=name,
            prompt=str(data.get("prompt") or ""),
            diaries=diaries,
            maid=str(data.get("maid") or name).strip(),
            raw_hash=str(data.get("raw_hash") or ""),
            source=str(data.get("source") or ""),
            fetched_at=str(data.get("fetched_at") or ""),
        )


def _is_diary_modifier(token: str) -> bool:
    low = str(token or "").strip().lower()
    if not low:
        return False
    base = low.split(":", 1)[0].strip()
    if base in _DIARY_MODIFIER_TOKENS or base.isdigit():
        return True
    return base.startswith((
        "k=",
        "top",
        "limit",
        "truncate",
        "aimemo",
        "rivermemo",
        "rerank",
        "time",
        "group",
    ))


def _normalize_diary_name(raw_name: str) -> str:
    clean = str(raw_name or "").strip()
    clean = re.sub(r":\d+(?:\.\d+)?$", "", clean).strip()
    for suffix in ("日记本", "知识库"):
        if clean.endswith(suffix) and len(clean) > len(suffix):
            clean = clean[: -len(suffix)].strip()
    if not clean or len(clean) > 48:
        return ""
    if any(ch in clean for ch in ("\n", "\r", "=", "{", "}", "<", ">")):
        return ""
    low = clean.lower()
    if low in _DIARY_MODIFIER_TOKENS or low.startswith(_PLACEHOLDER_IGNORE_PREFIXES):
        return ""
    return clean


def _extract_diary_tokens(inner: str) -> list[str]:
    """Parse a single VCP placeholder interior and return 0+ bound diary names."""
    text = str(inner or "").strip()
    if not text:
        return []
    low = text.lower()
    for prefix in _PLACEHOLDER_IGNORE_PREFIXES:
        if low.startswith(prefix):
            return []

    had_directive_prefix = False
    for directive in _DIARY_DIRECTIVE_PREFIXES:
        if low.startswith(directive):
            text = text[len(directive):].strip()
            had_directive_prefix = True
            break

    parts = [p.strip() for p in text.split("::") if p.strip()]
    if not parts:
        return []

    candidate_group = parts[0]
    if len(parts) > 1:
        rest = parts[1:]
        if not had_directive_prefix and not any(_is_diary_modifier(r) for r in rest):
            return []

    out: list[str] = []
    for piece in candidate_group.split("|"):
        norm = _normalize_diary_name(piece)
        if norm:
            out.append(norm)
    return out


def extract_bound_diaries(agent_name: str, raw_text: str) -> tuple[str, ...]:
    """Extract bound diary notebook names from raw VCP Agent.txt before stripping syntax."""
    text = str(raw_text or "")
    found: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        clean = str(name or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            found.append(clean)

    for pattern in (
        r"\[\[([^\[\]\n]{1,160})\]\]",
        r"《《([^《》\n]{1,160})》》",
        r"\{\{([^{}\n]{1,160})\}\}",
    ):
        for match in re.finditer(pattern, text):
            for diary in _extract_diary_tokens(match.group(1)):
                _add(diary)

    if not found and agent_name:
        for fallback in (agent_name, f"{agent_name}的知识", "公共的知识", "公共的日常"):
            _add(fallback)
    return tuple(found)


def clean_vcp_persona(
    agent_name: str,
    raw_text: str,
    *,
    source: str = "remote",
) -> CleanedPersona:
    """Strip VCPChat HTML <span>, <<<[TOOL_REQUEST]>>>, and memory placeholders cleanly."""
    original = str(raw_text or "").lstrip("\ufeff")
    diaries = extract_bound_diaries(agent_name, original)
    raw_hash = hashlib.sha256(original.encode("utf-8", errors="ignore")).hexdigest()[:16]

    text = original
    # 1. Remove VCP memory thinking zones and tool request blocks
    text = re.sub(r"<---VCP记忆思维区Start--->[\s\S]*?<---VCP记忆思维区End--->", "", text)
    text = re.sub(r"<<<\[TOOL_REQUEST\]>>>[\s\S]*?<<<\[END_TOOL_REQUEST\]>>>", "", text)
    text = re.sub(r"##\s*核心视觉交互协议[\s\S]*?(?=\n##\s|\n我是你的主人|\n————|$)", "", text)
    text = re.sub(r"————工具箱————[\s\S]*?(?=\n##\s*自主学习|\n##\s*运行原则|$)", "", text)

    # 2. Preserve {{VarUser}} for runtime user-name substitution, then remove other VCP placeholders
    text = re.sub(r"\{\{\s*VarUser\s*\}\}", "__VCP_USER_NAME__", text, flags=re.IGNORECASE)
    text = re.sub(r"\{\{[^}]+\}\}", "", text)
    text = re.sub(r"\[\[[^\]]+\]\]", "", text)
    text = re.sub(r"《《[^》]+》》", "", text)

    # 3. Remove VCPChat archery directives and inline HTML <span> tags
    text = re.sub(r"默认\s*archery\s*:\s*no_reply[。.]?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"archery\s*:\s*(?:「始」)?no_reply(?:「末」)?,?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<span\b[^>]*>|</span>", "", text, flags=re.IGNORECASE)

    # 4. Normalize whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return CleanedPersona(
        agent_name=agent_name,
        prompt=text,
        diaries=diaries,
        maid=agent_name,
        raw_hash=raw_hash,
        source=source,
        fetched_at=datetime.now(timezone.utc).isoformat(),
    )


def override_system_prompt(
    original_prompt: str,
    persona: CleanedPersona,
    *,
    user_name: str = "User",
    include_tool_hint: bool = True,
) -> str:
    """Replace AstrBot's native persona in req.system_prompt with cleaned VCP persona.

    Produces a stable static prefix so downstream plugins can append dynamic state
    and LLM prompt prefix caching remains effective.
    """
    _ = original_prompt  # Intentionally replaced at priority=500000
    lines = [
        f"[VCP_AGENT_PERSONA · {persona.agent_name}]",
        f"在本会话中，你的唯一身份是「{persona.agent_name}」（称呼用户为「{user_name}」）。"
        "请严格遵循以下人设的语气、性格与规则，不要漂移回默认助手。",
    ]
    if include_tool_hint:
        notebooks = "、".join(persona.diaries[:6]) if persona.diaries else f"{persona.agent_name}、{persona.agent_name}的知识"
        lines.extend([
            "【VCP 记忆与知识自然协同】",
            "- 自动注入的长期记忆、知识片段与 OneRing 跨端动态属于你自己的真实连续记忆，请自然融入回应，不要机械播报“根据记忆工具返回”或暴露内部标签。",
            "- 当用户提及历史约定、旧设定、项目进展或上下文出现折叠路径提示而细节不足时，主动调用 `vcp_recall_memory`（追查时间线因果时传 `deep=true`）或 `vcp_diary_search` 查阅日记与知识库，严禁凭空编造。",
            f"- 当前关联日记本/知识库：{notebooks}。当对话产生值得长期留存的重要约定、用户偏好、关键结论、技术/设定知识或珍贵日常时，自然调用 `vcp_diary_write` 沉淀（日常默认写入当前角色日记本；知识/方法/项目结论可传 `folder='knowledge'` 写入知识库）。",
            "- 【工具分工】平台日常、群聊、日程、媒体与生态交互使用当前平台已有插件工具；跨端记忆/知识库与 VCP 宿主机专属能力使用 `vcp_*` 工具。",
        ])
    rendered = persona.render_prompt(user_name)
    if rendered:
        lines.append("")
        lines.append(rendered)
    return "\n".join(lines).strip()


class PersonaCache:
    """In-memory + persistent JSON cache for cleaned VCP personas."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.cache_path = self.data_dir / "persona_cache.json"
        self._items: dict[str, CleanedPersona] = {}

    def load(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not self.cache_path.is_file():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        self._items.clear()
        for key, val in raw.items():
            if isinstance(val, Mapping) and val.get("agent_name"):
                self._items[str(key).lower()] = CleanedPersona.from_dict(val)

    def save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {k: v.to_dict() for k, v in self._items.items()}
        tmp = self.data_dir / f".persona_cache.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def get(self, agent_name: str) -> CleanedPersona | None:
        return self._items.get(str(agent_name or "").strip().lower())

    def put(self, persona: CleanedPersona) -> None:
        self._items[persona.agent_name.lower()] = persona
        self.save()

    def invalidate(self, agent_name: str | None = None) -> None:
        if agent_name:
            self._items.pop(str(agent_name).strip().lower(), None)
        else:
            self._items.clear()
        self.save()

    def list_names(self) -> list[str]:
        return sorted(item.agent_name for item in self._items.values())


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def sync_to_astrbot_persona_manager(
    context: Any,
    umo: str,
    agent_name: str,
    system_prompt: str,
) -> tuple[bool, str]:
    """Create or update ``[VCP]<AgentName>`` in AstrBot's persona_manager and bind to umo.

    Ensures background scheduled plugins (virtual_life, bili_scroll, qzone_ultra, etc.)
    automatically resolve the VCP persona when reading ``context.persona_manager``.
    """
    persona_manager = getattr(context, "persona_manager", None)
    if persona_manager is None:
        return False, "persona_manager 不可用"

    persona_id = f"[VCP]{agent_name}"
    existing = None
    get_persona = getattr(persona_manager, "get_persona", None)
    if callable(get_persona):
        try:
            existing = await _maybe_await(get_persona(persona_id))
        except Exception:
            existing = None

    try:
        if existing is not None and callable(getattr(persona_manager, "update_persona", None)):
            await _maybe_await(
                persona_manager.update_persona(
                    persona_id=persona_id,
                    system_prompt=system_prompt,
                )
            )
        elif callable(getattr(persona_manager, "create_persona", None)):
            await _maybe_await(
                persona_manager.create_persona(
                    persona_id=persona_id,
                    system_prompt=system_prompt,
                )
            )
        else:
            return False, "persona_manager 缺少 create_persona/update_persona 接口"
    except Exception as exc:
        return False, f"写入 persona_manager 失败：{type(exc).__name__}"

    # Bind persona_id to current conversation if conversation_manager supports it
    conv_manager = getattr(context, "conversation_manager", None)
    if conv_manager is not None and umo:
        try:
            updater = getattr(conv_manager, "update_conversation_persona_id", None)
            if callable(updater):
                await _maybe_await(updater(umo, persona_id))
            else:
                get_cid = getattr(conv_manager, "get_curr_conversation_id", None)
                update_conv = getattr(conv_manager, "update_conversation", None)
                if callable(get_cid) and callable(update_conv):
                    cid = await _maybe_await(get_cid(umo))
                    if cid:
                        await _maybe_await(update_conv(umo, cid, persona_id=persona_id))
        except Exception:
            # Persona was created/updated; conversation binding failure is non-fatal
            pass

    return True, persona_id


async def unbind_from_astrbot_persona_manager(
    context: Any,
    umo: str,
    agent_name: str = "",
) -> bool:
    """Clear ``[VCP]<AgentName>`` conversation persona binding when unbinding a session."""
    conv_manager = getattr(context, "conversation_manager", None)
    if conv_manager is None or not umo:
        return False
    expected_id = f"[VCP]{agent_name}" if agent_name else ""
    try:
        updater = getattr(conv_manager, "update_conversation_persona_id", None)
        if callable(updater):
            await _maybe_await(updater(umo, None))
            return True
        get_cid = getattr(conv_manager, "get_curr_conversation_id", None)
        get_conv = getattr(conv_manager, "get_conversation", None)
        update_conv = getattr(conv_manager, "update_conversation", None)
        if callable(get_cid) and callable(update_conv):
            cid = await _maybe_await(get_cid(umo))
            if not cid:
                return False
            if callable(get_conv) and expected_id:
                conv = await _maybe_await(get_conv(umo, cid))
                cur_pid = getattr(conv, "persona_id", None)
                if cur_pid and cur_pid != expected_id:
                    return False
            await _maybe_await(update_conv(umo, cid, persona_id=None))
            return True
    except Exception:
        return False
    return False
