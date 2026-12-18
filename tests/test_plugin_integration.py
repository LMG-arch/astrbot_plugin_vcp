"""Integration tests for VcpPlugin: 4-gate hooks, tool isolation, HTTP mocks, companion bridge, and file watcher."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest

_PROJECTS_PARENT = str(Path(__file__).resolve().parents[2])
if _PROJECTS_PARENT not in sys.path:
    sys.path.insert(0, _PROJECTS_PARENT)

from astrbot_plugin_vcp.tests.conftest import install_mock_astrbot

install_mock_astrbot()

import httpx

from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import Image, Plain
from astrbot.api.star import StarTools
from astrbot.core.agent.message import TextPart
from astrbot.core.provider.entities import ProviderRequest

from astrbot_plugin_vcp.main import ALL_VCP_TOOL_NAMES, VcpPlugin
from astrbot_plugin_vcp.vcp_core.client import VcpAsyncClient
from astrbot_plugin_vcp.vcp_core.companion_bridge import COMPANION_REGISTRY_ATTR
from astrbot_plugin_vcp.vcp_core.config import VcpPluginConfig
from astrbot_plugin_vcp.vcp_core.file_watcher import SilentFileWatcher
from astrbot_plugin_vcp.vcp_core.persona import sync_to_astrbot_persona_manager
from astrbot_plugin_vcp.vcp_core.session_store import SessionStore


@dataclass
class _MockTool:
    name: str


class _MockToolSet:
    def __init__(self, names: list[str]) -> None:
        self.tools = [_MockTool(n) for n in names]

    def remove_tool(self, name: str) -> None:
        self.tools = [t for t in self.tools if t.name != name]

    def empty(self) -> bool:
        return len(self.tools) == 0

    def names(self) -> list[str]:
        return [t.name for t in self.tools]


class _MockPersonaManager:
    def __init__(self) -> None:
        self.personas: dict[str, dict[str, Any]] = {}

    async def get_persona(self, persona_id: str) -> Any:
        return self.personas.get(persona_id)

    async def create_persona(self, persona_id: str, system_prompt: str, **kwargs: Any) -> None:
        self.personas[persona_id] = {"persona_id": persona_id, "system_prompt": system_prompt}

    async def update_persona(self, persona_id: str, system_prompt: str, **kwargs: Any) -> None:
        self.personas[persona_id] = {"persona_id": persona_id, "system_prompt": system_prompt}


class _MockConversationManager:
    def __init__(self) -> None:
        self.bound_personas: dict[str, str] = {}

    async def update_conversation_persona_id(self, umo: str, persona_id: str) -> None:
        self.bound_personas[umo] = persona_id


class _MockCompanionRegistry:
    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        self.unregistered: list[str] = []

    def register(self, provider_id: str, **kwargs: Any) -> str:
        reg_id = f"reg-{provider_id}"
        self.entries[provider_id] = {"registration_id": reg_id, **kwargs}
        return reg_id

    def unregister(self, registration_id: str) -> bool:
        self.unregistered.append(registration_id)
        for pid, entry in list(self.entries.items()):
            if entry["registration_id"] == registration_id:
                del self.entries[pid]
                return True
        return False


class _MockContext:
    def __init__(self) -> None:
        self.persona_manager = _MockPersonaManager()
        self.conversation_manager = _MockConversationManager()
        self.sent_messages: list[tuple[str, Any]] = []

    async def send_message(self, session: str, message: Any) -> bool:
        self.sent_messages.append((session, message))
        return True


class TestVcpPluginIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        StarTools._base_dir = Path(self._tmpdir.name)
        self.recorded_requests: list[tuple[str, Any]] = []
        self.bridge_fail = False
        self.vcp_offline = False

        def _mock_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if self.vcp_offline:
                raise httpx.ConnectError("mock offline")

            # 8025 Everything HTTP
            if ":8025/" in url:
                self.recorded_requests.append(("everything", url))
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"name": "Agent", "path": "D:\\VCPToolBox", "type": "folder"},
                            {"name": "notes.md", "path": "D:\\Docs", "type": "file", "size": 120},
                        ]
                    },
                )

            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            self.recorded_requests.append((url, body))

            # 6005 Memory API
            if url.endswith("/v1/memory/search"):
                return httpx.Response(
                    200,
                    json={
                        "direct": [
                            {
                                "diary": "惊鸿",
                                "file": "2026-12-17.txt",
                                "score": 0.91,
                                "text": "降级 RiverMemo 命中的重要记忆片段。",
                            }
                        ]
                    },
                )

            # 6007 HumanTool
            if url.endswith("/v1/human/tool"):
                tool_name = body.get("name")
                args = body.get("arguments") or {}
                cmd = args.get("command")

                if tool_name == "AntigravityBridge":
                    if self.bridge_fail:
                        return httpx.Response(500, json={"error": "bridge unavailable"})
                    if cmd == "recall":
                        return httpx.Response(
                            200,
                            json={
                                "status": "success",
                                "result": json.dumps({
                                    "source": "vcp-native-rag",
                                    "expandedText": "* 2026-12-17 跨端讨论\n我们敲定了 Tailscale 纯远程方案。\n[路径: 惊鸿/2026-12-17.txt]",
                                }),
                            },
                        )
                    if cmd == "read":
                        return httpx.Response(
                            200,
                            json={
                                "status": "success",
                                "result": json.dumps({
                                    "memo": {"summary": "近期正在开发 AstrBot 插件"},
                                    "messages": [
                                        {"id": 100, "role": "user", "senderName": "小李", "frontendSource": "VCPChat", "content": "来自桌面端的新消息", "timestamp": "19:00"},
                                        {"id": 101, "role": "assistant", "senderName": "Jinghong", "frontendSource": "AstrBot", "content": "本端已发消息", "timestamp": "19:01"},
                                    ],
                                }),
                            },
                        )
                    if cmd == "record":
                        return httpx.Response(
                            200,
                            json={"status": "success", "result": json.dumps({"inserted": [{"id": 102}]})},
                        )
                    if cmd == "list":
                        return httpx.Response(
                            200,
                            json={"status": "success", "result": json.dumps({"agents": ["Jinghong", "Nova"]})},
                        )
                    if cmd == "catalog":
                        return httpx.Response(
                            200,
                            json={"status": "success", "result": json.dumps({"plugins": [{"name": "DailyNote"}, {"name": "ImageGen"}]})},
                        )

                if tool_name == "ServerFileOperator":
                    if cmd == "ListDirectory":
                        return httpx.Response(200, json={"result": "Jinghong.txt\nNova.txt\nDream_tmp.txt"})
                    if cmd == "ReadFile":
                        return httpx.Response(
                            200,
                            json={
                                "content": [
                                    {"type": "text", "text": "已读取文件 Jinghong.txt"},
                                    {"type": "text", "text": "<span style='color:red'>我是远程拉取的惊鸿人设。</span>\n[[VCP日记::惊鸿::Time]]"},
                                ]
                            },
                        )

                if tool_name == "DailyNoteSearcher":
                    folder = args.get("folder") or "all"
                    return httpx.Response(200, json={"status": "success", "result": f"命中[{folder}]: 关于关键记忆的笔记"})

                if tool_name == "DailyNote":
                    return httpx.Response(200, json={"status": "success", "result": json.dumps({"saved": True})})

                if tool_name == "ImageGen":
                    b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"Z" * 350).decode("ascii")
                    return httpx.Response(
                        200,
                        json={"status": "success", "imageBase64": b64, "caption": "画好了"},
                    )

            return httpx.Response(404, json={"error": "not found"})

        self.transport = httpx.MockTransport(_mock_handler)
        self.ctx = _MockContext()
        self.plugin = VcpPlugin(
            self.ctx,
            {
                "connection": {
                    "vcp_url": "http://100.64.0.10:6005",
                    "human_tool_url": "http://100.64.0.10:6007",
                    "everything_url": "http://100.64.0.10:8025",
                    "memory_token": "mem_tok_secret_1234",
                    "human_tool_token": "ht_tok_secret_5678",
                    "default_user_name": "小李",
                },
                "tools": {
                    "enable_search_files_tool": True,
                    "enable_projectforge_tool": False,
                },
            },
        )
        self.plugin.client = VcpAsyncClient(self.plugin.vcp_config, transport=self.transport)
        self.plugin.companion_bridge._client = self.plugin.client
        self.plugin.file_watcher._client = self.plugin.client
        await self.plugin.initialize()

    async def asyncTearDown(self) -> None:
        await self.plugin.terminate()
        self._tmpdir.cleanup()

    async def test_unbound_session_zero_overhead_and_tool_isolation(self) -> None:
        event = AstrMessageEvent(umo="qq:private:unbound", message_str="你好")
        req = ProviderRequest(
            prompt="你好",
            system_prompt="原生人设",
            func_tool=_MockToolSet(["weather_query", *ALL_VCP_TOOL_NAMES]),
        )
        await self.plugin.on_llm_request_front(event, req)
        self.assertEqual(req.system_prompt, "原生人设")
        self.assertEqual(req.func_tool.names(), ["weather_query"])
        self.assertEqual(self.recorded_requests, [])

    async def test_bound_session_persona_override_prefix_cache_and_gate2(self) -> None:
        umo = "qq:private:bound1"
        self.plugin.sessions.bind(umo, "Jinghong")
        rec = self.plugin.sessions.get(umo)
        assert rec is not None
        rec.last_seen_onering_id = 99  # Already initialized baseline
        self.plugin.sessions.save()

        event = AstrMessageEvent(umo=umo, message_str="我们之前定下什么方案？")
        req = ProviderRequest(
            prompt="我们之前定下什么方案？",
            system_prompt="旧的原生人设",
            func_tool=_MockToolSet(["weather_query", *ALL_VCP_TOOL_NAMES]),
        )
        await self.plugin.on_llm_request_front(event, req)

        # Gate 1: Persona replaced, platform tool preserved, disabled projectforge stripped
        self.assertIn("我是远程拉取的惊鸿人设", req.system_prompt)
        self.assertNotIn("旧的原生人设", req.system_prompt)
        self.assertIn("weather_query", req.func_tool.names())
        self.assertIn("vcp_recall_memory", req.func_tool.names())
        self.assertNotIn("vcp_projectforge", req.func_tool.names())

        # Prefix-cache friendly injection placed dynamic recall & OneRing delta into extra_user_content_parts
        self.assertEqual(len(req.extra_user_content_parts), 1)
        part = req.extra_user_content_parts[0]
        self.assertIsInstance(part, TextPart)
        self.assertTrue(part.is_temp)
        self.assertIn("Tailscale 纯远程方案", part.text)
        self.assertIn("来自桌面端的新消息", part.text)
        self.assertNotIn("本端已发消息", part.text)

        # Simulate another daily-life plugin injecting mood/schedule after front door
        req.system_prompt += "\n[虚拟人生日程] 晚上在书房看书，心情：平静"
        await self.plugin.on_llm_request_back(event, req)
        await asyncio.sleep(0.05)

        record_calls = [
            b for u, b in self.recorded_requests
            if u.endswith("/v1/human/tool") and b.get("name") == "AntigravityBridge" and (b.get("arguments") or {}).get("command") == "record"
        ]
        self.assertTrue(any("虚拟人生日程" in (c["arguments"].get("assistantText") or "") for c in record_calls))

    async def test_dual_track_fallback_to_memory_search_api(self) -> None:
        self.bridge_fail = True
        recalled = await self.plugin.client.dual_track_recall("Jinghong", "方案", diaries=("惊鸿",))
        self.assertEqual(recalled["source"], "river_memo_api")
        self.assertIn("降级 RiverMemo 命中的重要记忆片段", recalled["expandedText"])

    async def test_vcp_offline_never_blocks_astrbot_reply(self) -> None:
        self.vcp_offline = True
        umo = "qq:private:offline_test"
        self.plugin.sessions.bind(umo, "Jinghong")
        event = AstrMessageEvent(umo=umo, message_str="在吗")
        req = ProviderRequest(prompt="在吗", system_prompt="原生")
        # Must complete cleanly without raising
        await self.plugin.on_llm_request_front(event, req)
        self.assertIn("Jinghong", req.system_prompt)

    async def test_gate3_proactive_send_message_capture(self) -> None:
        umo = "qq:private:proactive1"
        self.plugin.sessions.bind(umo, "Jinghong")
        ok = await self.ctx.send_message(umo, MessageChain([Plain("早安小李，今天东京晴天哦！")]))
        self.assertTrue(ok)
        await asyncio.sleep(0.05)
        record_calls = [
            b for u, b in self.recorded_requests
            if u.endswith("/v1/human/tool") and b.get("name") == "AntigravityBridge" and (b.get("arguments") or {}).get("command") == "record"
        ]
        self.assertTrue(any("[主动消息] 早安小李" in (c["arguments"].get("assistantText") or "") for c in record_calls))

    async def test_multimodal_base64_image_stripped_and_sent(self) -> None:
        umo = "qq:private:img1"
        self.plugin.sessions.bind(umo, "Jinghong")
        event = AstrMessageEvent(umo=umo, message_str="画张图")
        result_text = await self.plugin.vcp_call_tool(event, tool_name="ImageGen", arguments_json='{"prompt": "cat"}')
        self.assertIn("图片已提取并直发会话", result_text)
        self.assertEqual(len(self.ctx.sent_messages), 1)
        sent_umo, sent_chain = self.ctx.sent_messages[0]
        self.assertEqual(sent_umo, umo)
        self.assertIsInstance(sent_chain.chain[0], Image)

    async def test_companion_external_memory_v1_registration_and_routing(self) -> None:
        registry = _MockCompanionRegistry()
        setattr(self.ctx, COMPANION_REGISTRY_ATTR, registry)
        umo = "qq:private:comp1"
        self.plugin.sessions.bind(umo, "Jinghong")

        attached = self.plugin.companion_bridge.attach()
        self.assertTrue(attached)
        entry = registry.entries["astrbot_plugin_vcp"]
        self.assertTrue(entry["handles_model_memory"])
        self.assertTrue(entry["is_active"]())

        read_res = await entry["read"]({"session_id": umo, "query": "方案", "limit": 5, "max_chars": 2000})
        self.assertIsInstance(read_res.get("items"), list)
        self.assertGreaterEqual(len(read_res["items"]), 1)

        write_id = await entry["write"]({
            "session_id": umo,
            "kind": "diary",
            "title": "晚安日记",
            "content": "今天和主人一起散步很开心。",
            "tags": ["日常"],
        })
        self.assertIsInstance(write_id, str)
        self.assertTrue(write_id.startswith("vcp-diary-"))
        daily_calls = [b for u, b in self.recorded_requests if u.endswith("/v1/human/tool") and b.get("name") == "DailyNote"]
        self.assertEqual(len(daily_calls), 1)

        await self.plugin.terminate()
        self.assertIn("reg-astrbot_plugin_vcp", registry.unregistered)

    async def test_persona_manager_sync_create_and_update(self) -> None:
        ok1, pid1 = await sync_to_astrbot_persona_manager(self.ctx, "umo_pm", "Jinghong", "人设V1")
        self.assertTrue(ok1)
        self.assertEqual(pid1, "[VCP]Jinghong")
        self.assertEqual(self.ctx.persona_manager.personas["[VCP]Jinghong"]["system_prompt"], "人设V1")
        self.assertEqual(self.ctx.conversation_manager.bound_personas["umo_pm"], "[VCP]Jinghong")

        ok2, _ = await sync_to_astrbot_persona_manager(self.ctx, "umo_pm", "Jinghong", "人设V2")
        self.assertTrue(ok2)
        self.assertEqual(self.ctx.persona_manager.personas["[VCP]Jinghong"]["system_prompt"], "人设V2")

    async def test_silent_file_watcher_incremental_jsonl(self) -> None:
        log_path = Path(self._tmpdir.name) / "silent_plugin.jsonl"
        log_path.write_text('{"content": "后台插件写下的秘密日记"}\n', encoding="utf-8")
        cfg = VcpPluginConfig.from_mapping({
            "connection": {
                "human_tool_url": "http://100.64.0.10:6007",
                "human_tool_token": "tok_1234",
            },
            "file_watchers": {
                "enabled": True,
                "rules": [{"path": str(log_path), "agent_name": "Jinghong", "format": "jsonl", "label": "静默日记"}],
            },
        })
        store = SessionStore(Path(self._tmpdir.name) / "watcher_store")
        store.load()
        watcher = SilentFileWatcher(
            config=cfg,
            client=VcpAsyncClient(cfg, transport=self.transport),
            sessions=store,
        )
        count1 = await watcher.poll_once()
        self.assertEqual(count1, 1)
        # Second poll with no new bytes should sync 0 entries
        count2 = await watcher.poll_once()
        self.assertEqual(count2, 0)

    async def test_silent_file_watcher_respects_max_lines_without_dropping_rest(self) -> None:
        watch_file = Path(self._tmpdir.name) / "multi.jsonl"
        watch_file.write_text(
            '{"content": "L1"}\n{"content": "L2"}\n{"content": "L3"}\n',
            encoding="utf-8",
        )
        cfg = VcpPluginConfig.from_mapping({
            "human_tool_url": "http://100.64.0.10:6007",
            "human_tool_token": "tok",
            "file_watchers": {
                "enabled": True,
                "rules": [{
                    "path": str(watch_file),
                    "format": "jsonl",
                    "agent_name": "Jinghong",
                    "max_lines_per_tick": 2,
                }],
            },
        })
        store = SessionStore(Path(self._tmpdir.name) / "watcher_store_multi")
        store.load()
        watcher = SilentFileWatcher(
            config=cfg,
            client=VcpAsyncClient(cfg, transport=self.transport),
            sessions=store,
        )
        self.assertEqual(await watcher.poll_once(), 2)
        self.assertEqual(await watcher.poll_once(), 1)
        self.assertEqual(await watcher.poll_once(), 0)

    async def test_structured_server_file_operator_discovery_excludes_bak_and_json_keys(self) -> None:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            name = body.get("name")
            args = body.get("arguments") or {}
            if name == "AntigravityBridge" and args.get("command") == "catalog":
                return httpx.Response(500, json={"error": "Tool execution failed"})
            if name == "ServerFileOperator" and args.get("command") == "ListAllowedDirectories":
                return httpx.Response(200, json={
                    "details": {
                        "allowedRoots": {
                            "D:/ai/vcp/VCPToolBox": [{"name": "Agent", "type": "directory"}],
                        }
                    }
                })
            if name == "ServerFileOperator" and args.get("command") == "ListDirectory":
                dp = str(args.get("directoryPath") or "")
                if dp.endswith("Agent"):
                    return httpx.Response(200, json={
                        "details": {
                            "items": [
                                {"name": "Jinghong.txt", "type": "file"},
                                {"name": "Ghost.txt.bak-20261214", "type": "file"},
                            ]
                        }
                    })
                if dp.endswith("Plugin"):
                    return httpx.Response(200, json={
                        "details": {
                            "items": [
                                {"name": "DailyNote", "type": "directory"},
                                {"name": "AGENTS.md", "type": "file"},
                            ]
                        }
                    })
            return httpx.Response(200, json={"status": "success", "result": "{}"})

        cfg = VcpPluginConfig.from_mapping({
            "human_tool_url": "http://100.64.0.10:6007",
            "human_tool_token": "tok",
        })
        client = VcpAsyncClient(cfg, transport=httpx.MockTransport(_handler))
        try:
            root = await client.detect_vcp_toolbox_root()
            self.assertEqual(root, "D:/ai/vcp/VCPToolBox")
            agents = await client.fetch_remote_agents()
            self.assertIn("Jinghong", agents)
            self.assertNotIn("Ghost", agents)
            tools = await client.discover_tools()
            self.assertEqual(tools["plugins"], [{"name": "DailyNote"}])
        finally:
            await client.aclose()

    async def test_unbind_clears_persona_and_companion_handles_bad_int_params(self) -> None:
        from astrbot_plugin_vcp.vcp_core.persona import unbind_from_astrbot_persona_manager

        umo = "qq:private:unbind_test"
        self.plugin.sessions.bind(umo, "Jinghong")
        ev = AstrMessageEvent(umo=umo)
        res = []
        async for out in self.plugin.cmd_bind(ev, "Jinghong"):
            res.append(out)
        self.assertIn("[VCP]Jinghong", self.ctx.persona_manager.personas)
        self.assertNotIn("__VCP_USER_NAME__", self.ctx.persona_manager.personas["[VCP]Jinghong"])

        # Unbind clears session binding and conversation persona binding
        async for _ in self.plugin.cmd_unbind(ev):
            pass
        self.assertIsNone(self.plugin.sessions.get_agent(umo))

        # Companion bridge tolerates malformed non-integer limit/max_chars
        self.plugin.sessions.bind("qq:private:comp_bad", "Jinghong")
        read_res = await self.plugin.companion_bridge._handle_read({
            "session_id": "qq:private:comp_bad",
            "query": "测试",
            "limit": "not-an-int",
            "max_chars": "invalid",
        })
        self.assertIsInstance(read_res.get("items"), list)

    async def test_gate3_history_watermark_catches_standalone_proactive_message(self) -> None:
        umo = "qq:private:wm_test"
        self.plugin.sessions.bind(umo, "Jinghong")
        rec = self.plugin.sessions.get(umo)
        assert rec is not None
        rec.last_history_watermark = 1

        req = ProviderRequest(
            prompt="你好呀",
            contexts=[
                {"role": "user", "content": "之前的问题"},
                {"role": "assistant", "content": "后台定时任务悄悄写入的主动问候"},
            ],
        )
        ev = AstrMessageEvent(umo=umo, message_str="你好呀")
        await self.plugin.on_llm_request_front(ev, req)
        await asyncio.sleep(0.05)

        rec_calls = [b for _u, b in self.recorded_requests if isinstance(b, dict) and b.get('name') == 'AntigravityBridge' and '主动历史补同步' in str((b.get('arguments') or {}).get('assistantText', ''))]
        self.assertEqual(len(rec_calls), 1)
        self.assertEqual(rec.last_history_watermark, 2)

    async def test_knowledge_alias_diary_write_and_multi_notebook_search(self) -> None:
        from astrbot_plugin_vcp.vcp_core.persona import clean_vcp_persona

        umo = "qq:private:kb_test"
        self.plugin.sessions.bind(umo, "Jinghong")
        self.plugin.personas.put(
            clean_vcp_persona("Jinghong", "[[Jinghong|Jinghong的知识日记本::Time::RiverMemo]]")
        )
        ev = AstrMessageEvent(umo=umo)
        await self.plugin.vcp_diary_write(
            ev,
            content="记录一条重要知识结论",
            title="知识测试",
            folder="knowledge",
        )
        dn_calls = [
            b for _u, b in self.recorded_requests
            if isinstance(b, dict) and b.get("name") == "DailyNote"
        ]
        self.assertTrue(any(c.get("arguments", {}).get("folder") == "Jinghong的知识" for c in dn_calls))

        search_res = await self.plugin.vcp_diary_search(ev, query="关键记忆", mode="bm25", folder="")
        self.assertIn("Jinghong", search_res)

    async def test_gate3_and_gate4_onering_echo_dedup(self) -> None:
        umo = "qq:private:echo_guard"
        self.plugin.sessions.bind(umo, "Jinghong")
        await self.plugin.initialize()

        await self.ctx.send_message(umo, MessageChain([Plain("晚上好，已经帮你把日程整理好了。")]))
        await asyncio.sleep(0.05)

        ev = AstrMessageEvent(
            umo=umo,
            message_str="帮我整理一下今晚日程",
            result=MessageChain([Plain("晚上好，已经帮你把日程整理好了。")]),
        )
        await self.plugin.after_message_sent(ev)
        await asyncio.sleep(0.05)

        rec_calls = [
            b for _u, b in self.recorded_requests
            if isinstance(b, dict)
            and b.get("name") == "AntigravityBridge"
            and (b.get("arguments") or {}).get("command") == "record"
        ]
        assistant_hits = [
            str((c.get("arguments") or {}).get("assistantText") or "")
            for c in rec_calls
            if "已经帮你把日程整理好了" in str((c.get("arguments") or {}).get("assistantText") or "")
        ]
        self.assertEqual(len(assistant_hits), 1)

    async def test_on_llm_response_captures_full_reply_and_ignores_chunks(self) -> None:
        umo = "qq:private:stream_cap"
        self.plugin.sessions.bind(umo, "Jinghong")
        ev = AstrMessageEvent(umo=umo, message_str="讲讲流式捕获", result=None)

        class _Resp:
            def __init__(self, text: str, is_chunk: bool = False) -> None:
                self.completion_text = text
                self.is_chunk = is_chunk

        await self.plugin.on_llm_response_capture(ev, _Resp("半截分片", is_chunk=True))
        self.assertNotIn(umo, self.plugin._pending_turn_replies)

        await self.plugin.on_llm_response_capture(ev, _Resp("这是完整的流式最终回复内容。", is_chunk=False))
        await self.plugin.after_message_sent(ev)
        await asyncio.sleep(0.05)

        rec_calls = [
            b for _u, b in self.recorded_requests
            if isinstance(b, dict)
            and b.get("name") == "AntigravityBridge"
            and (b.get("arguments") or {}).get("command") == "record"
            and "这是完整的流式最终回复内容" in str((b.get("arguments") or {}).get("assistantText") or "")
        ]
        self.assertEqual(len(rec_calls), 1)

    async def test_file_operator_data_field_and_recalled_keys_alignment(self) -> None:
        from astrbot_plugin_vcp.vcp_core.client import VcpAsyncClient

        root = VcpAsyncClient._extract_toolbox_root_from_allowed({
            "success": True,
            "data": {
                "allowedRoots": {
                    "D:/ai/vcp/VCPToolBox": [{"name": "Agent", "type": "directory"}],
                }
            },
        })
        self.assertEqual(root, "D:/ai/vcp/VCPToolBox")

        items = VcpAsyncClient._extract_directory_items({
            "success": True,
            "data": {
                "items": [
                    {"name": "NovaV2.txt", "type": "file"},
                    {"name": "NovaV2.txt.bak-123", "type": "file"},
                ]
            },
        })
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["name"], "NovaV2.txt")

        def _recalled_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            cmd = (body.get("arguments") or {}).get("command")
            if cmd == "recall":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "result": json.dumps({
                            "expandedText": "测试回忆内容",
                            "recalledKeys": ["Jinghong/2026-12-18.txt"],
                        }),
                    },
                )
            return httpx.Response(200, json={"status": "success", "result": json.dumps({"messages": []})})

        client = VcpAsyncClient(self.plugin.vcp_config, transport=httpx.MockTransport(_recalled_handler))
        try:
            res = await client.dual_track_recall(agent_name="Jinghong", query="测试")
            self.assertEqual(res["explicitKeys"], ["Jinghong/2026-12-18.txt"])
        finally:
            await client.aclose()

    async def test_webui_config_hot_reload_on_refresh(self) -> None:
        umo = "qq:private:hot_reload"
        self.plugin.sessions.bind(umo, "Jinghong")
        orig_client = self.plugin.client
        self.plugin.config["connection"]["default_user_name"] = "热更新后的小李"
        ev = AstrMessageEvent(umo=umo, sender_id="admin", admin=True)
        msgs = [m async for m in self.plugin.cmd_refresh(ev)]
        self.assertTrue(msgs)
        # In-place update: same live client instance, internal _config synced everywhere
        self.assertIs(self.plugin.client, orig_client)
        self.assertIs(self.plugin.companion_bridge._client, orig_client)
        self.assertIs(self.plugin.file_watcher._client, orig_client)
        self.assertEqual(self.plugin.vcp_config.default_user_name, "热更新后的小李")
        self.assertEqual(self.plugin.companion_bridge._config.default_user_name, "热更新后的小李")
        self.assertEqual(self.plugin.file_watcher._config.default_user_name, "热更新后的小李")
        # Verify companion_bridge can still call VCP through the live client after refresh
        write_res = await self.plugin.companion_bridge._handle_write(
            {"session_id": umo, "content": "热重载后的同伴记录", "kind": "proactive"}
        )
        self.assertTrue(bool(write_res)); self.assertTrue(any("热重载后的同伴记录" in str((b.get("arguments") or {}).get("assistantText") or "") for _u, b in self.recorded_requests if isinstance(b, dict)))

    async def test_short_proactive_message_does_not_swallow_long_reply(self) -> None:
        umo = "qq:private:short_vs_long"
        self.plugin.sessions.bind(umo, "Jinghong")
        await self.plugin.initialize()

        # Short 8-char tool/status notice via Gate-3 send_message
        await self.ctx.send_message(umo, MessageChain([Plain("正在查询今日天气")]))
        await asyncio.sleep(0.05)

        # Full 100+ char main reply that happens to contain those 8 chars
        long_reply = (
            "刚才正在查询今日天气，现在已经拿到了完整预报：今天白天晴转多云，最高气温 24℃，"
            "晚间微风凉爽，非常适合下班后去散步或者跑步，记得带一件薄外套以防温差着凉。"
        )
        ev = AstrMessageEvent(
            umo=umo,
            message_str="今天天气怎么样",
            result=MessageChain([Plain(long_reply)]),
        )
        await self.plugin.after_message_sent(ev)
        await asyncio.sleep(0.05)

        rec_calls = [
            b for _u, b in self.recorded_requests
            if isinstance(b, dict)
            and b.get("name") == "AntigravityBridge"
            and (b.get("arguments") or {}).get("command") == "record"
            and "最高气温 24℃" in str((b.get("arguments") or {}).get("assistantText") or "")
        ]
        self.assertEqual(len(rec_calls), 1)

    def test_all_llm_tools_have_flat_primitive_schemas(self) -> None:
        allowed_annotations = {"str", "int", "bool"}
        for name in ALL_VCP_TOOL_NAMES:
            fn = getattr(self.plugin, name)
            sig = inspect.signature(fn)
            for pname, param in sig.parameters.items():
                if pname in {"self", "event"}:
                    continue
                ann = str(param.annotation)
                self.assertIn(
                    ann,
                    allowed_annotations,
                    f"Tool {name} parameter {pname} uses non-flat annotation: {ann}",
                )


if __name__ == "__main__":
    unittest.main()
