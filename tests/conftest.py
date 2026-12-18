"""Pytest fixtures and lightweight AstrBot v4 mock stubs for offline unit testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
import types
from typing import Any, Callable


def install_mock_astrbot() -> None:
    """Install minimal AstrBot v4 API stubs into sys.modules if AstrBot is not installed."""
    if "astrbot" in sys.modules:
        return

    astrbot = types.ModuleType("astrbot")
    api = types.ModuleType("astrbot.api")
    event_mod = types.ModuleType("astrbot.api.event")
    comp_mod = types.ModuleType("astrbot.api.message_components")
    star_mod = types.ModuleType("astrbot.api.star")
    core = types.ModuleType("astrbot.core")
    agent_mod = types.ModuleType("astrbot.core.agent")
    agent_msg_mod = types.ModuleType("astrbot.core.agent.message")
    provider_mod = types.ModuleType("astrbot.core.provider")
    provider_ent_mod = types.ModuleType("astrbot.core.provider.entities")
    core_star_mod = types.ModuleType("astrbot.core.star")
    star_tools_mod = types.ModuleType("astrbot.core.star.star_tools")

    class _DummyLogger:
        def info(self, *args: Any, **kwargs: Any) -> None:
            pass

        def warning(self, *args: Any, **kwargs: Any) -> None:
            pass

        def debug(self, *args: Any, **kwargs: Any) -> None:
            pass

        def error(self, *args: Any, **kwargs: Any) -> None:
            pass

    api.logger = _DummyLogger()

    class Plain:
        def __init__(self, text: str = "") -> None:
            self.text = text

    class Image:
        def __init__(self, file: str = "") -> None:
            self.file = file

        @classmethod
        def fromBase64(cls, b64: str) -> "Image":
            return cls(file=f"base64://{b64}")

    comp_mod.Plain = Plain
    comp_mod.Image = Image

    class MessageChain:
        def __init__(self, chain: list[Any] | None = None) -> None:
            self.chain = list(chain or [])

        def get_plain_text(self) -> str:
            return " ".join(getattr(c, "text", "") for c in self.chain if getattr(c, "text", ""))

    class AstrMessageEvent:
        def __init__(
            self,
            umo: str = "qq:private:10001",
            message_str: str = "",
            sender_id: str = "10001",
            admin: bool = True,
            result: Any = None,
        ) -> None:
            self.unified_msg_origin = umo
            self.message_str = message_str
            self._sender_id = sender_id
            self._admin = admin
            self._result = result

        def get_sender_id(self) -> str:
            return self._sender_id

        def is_admin(self) -> bool:
            return self._admin

        def plain_result(self, text: str) -> MessageChain:
            return MessageChain([Plain(text)])

        def get_result(self) -> Any:
            return self._result

    class _CommandGroupProxy:
        def __init__(self, fn: Callable[..., Any]) -> None:
            self._fn = fn

        def command(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(sub: Callable[..., Any]) -> Callable[..., Any]:
                sub._vcp_subcommand = name
                return sub
            return _dec

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

    class _FilterNamespace:
        @staticmethod
        def on_llm_request(priority: int = 0) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                fn._llm_priority = priority
                return fn
            return _dec

        @staticmethod
        def on_using_llm_tool() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return lambda fn: fn

        @staticmethod
        def on_llm_tool_respond() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return lambda fn: fn

        @staticmethod
        def on_llm_response() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return lambda fn: fn

        @staticmethod
        def after_message_sent() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return lambda fn: fn

        @staticmethod
        def llm_tool(name: str = "") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                fn._llm_tool_name = name or fn.__name__
                return fn
            return _dec

        @staticmethod
        def command_group(name: str) -> Callable[[Callable[..., Any]], _CommandGroupProxy]:
            def _dec(fn: Callable[..., Any]) -> _CommandGroupProxy:
                return _CommandGroupProxy(fn)
            return _dec

    event_mod.AstrMessageEvent = AstrMessageEvent
    event_mod.MessageChain = MessageChain
    event_mod.filter = _FilterNamespace

    class Context:
        pass

    class Star:
        def __init__(self, context: Any) -> None:
            self.context = context

    class StarTools:
        _base_dir: Path = Path(".")

        @classmethod
        def get_data_dir(cls, plugin_name: str) -> Path:
            return cls._base_dir / plugin_name

    def register(*args: Any, **kwargs: Any) -> Callable[[type], type]:
        return lambda cls: cls

    star_mod.Context = Context
    star_mod.Star = Star
    star_mod.StarTools = StarTools
    star_mod.register = register
    star_tools_mod.StarTools = StarTools

    @dataclass
    class TextPart:
        text: str
        is_temp: bool = False

        def mark_as_temp(self) -> "TextPart":
            self.is_temp = True
            return self

    agent_msg_mod.TextPart = TextPart

    @dataclass
    class ProviderRequest:
        prompt: str = ""
        system_prompt: str = ""
        contexts: list[dict[str, Any]] = field(default_factory=list)
        func_tool: Any = None
        extra_user_content_parts: list[Any] = field(default_factory=list)

    provider_ent_mod.ProviderRequest = ProviderRequest

    for name, mod in [
        ("astrbot", astrbot),
        ("astrbot.api", api),
        ("astrbot.api.event", event_mod),
        ("astrbot.api.message_components", comp_mod),
        ("astrbot.api.star", star_mod),
        ("astrbot.core", core),
        ("astrbot.core.agent", agent_mod),
        ("astrbot.core.agent.message", agent_msg_mod),
        ("astrbot.core.provider", provider_mod),
        ("astrbot.core.provider.entities", provider_ent_mod),
        ("astrbot.core.star", core_star_mod),
        ("astrbot.core.star.star_tools", star_tools_mod),
    ]:
        sys.modules[name] = mod


# Ensure project parent is on sys.path and mock AstrBot is ready before test imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))
install_mock_astrbot()
