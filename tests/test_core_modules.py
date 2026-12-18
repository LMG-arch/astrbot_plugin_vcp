"""Unit tests for vcp_core config, SSRF, persona cleaning, RAG folding, state delta, and image stripping."""

from __future__ import annotations

import base64
from pathlib import Path
import sys
import unittest

_PROJECTS_PARENT = str(Path(__file__).resolve().parents[2])
if _PROJECTS_PARENT not in sys.path:
    sys.path.insert(0, _PROJECTS_PARENT)

from astrbot_plugin_vcp.vcp_core.client import extract_base64_images
from astrbot_plugin_vcp.vcp_core.config import (
    ConfigError,
    VcpPluginConfig,
    is_endpoint_allowed,
    mask_secret,
    redact_secrets,
    sanitize_agent_name,
)
from astrbot_plugin_vcp.vcp_core.memory_guard import (
    StateDeltaTracker,
    TurnToolTrajectory,
    dedup_native_rag_text,
    filter_onering_delta,
    fold_long_code_blocks,
)
from astrbot_plugin_vcp.vcp_core.persona import (
    clean_vcp_persona,
    extract_bound_diaries,
    override_system_prompt,
)


class TestConfigAndSSRF(unittest.TestCase):
    def test_tailscale_loopback_and_https_allowed(self) -> None:
        allowed = [
            "http://127.0.0.1:6005",
            "http://localhost:6007",
            "http://[::1]:6005",
            "http://100.64.0.1:6005",
            "http://100.64.0.10:6007",
            "http://100.127.255.254:8025",
            "https://vcp-host.tail1234.ts.net",
            "https://example.com:8443/vcp",
        ]
        for url in allowed:
            with self.subTest(url=url):
                self.assertTrue(is_endpoint_allowed(url))

    def test_unsafe_cleartext_http_and_non_http_rejected(self) -> None:
        blocked = [
            "",
            "   ",
            "http://192.168.1.10:6005",
            "http://10.0.0.5:6005",
            "http://172.16.0.1:6005",
            "http://100.63.255.255:6005",
            "http://100.128.0.1:6005",
            "http://8.8.8.8:6005",
            "http://example.com:6005",
            "file:///etc/passwd",
            "ftp://127.0.0.1/test",
            "javascript:alert(1)",
        ]
        for url in blocked:
            with self.subTest(url=url):
                self.assertFalse(is_endpoint_allowed(url))

    def test_config_defaults_and_resilience(self) -> None:
        cfg_empty = VcpPluginConfig.from_mapping(None)
        self.assertEqual(cfg_empty.vcp_url, "http://127.0.0.1:6005")
        self.assertEqual(cfg_empty.human_tool_url, "http://127.0.0.1:6007")
        self.assertTrue(cfg_empty.prefix_cache_friendly)
        self.assertFalse(cfg_empty.enable_projectforge_tool)

        cfg_malformed = VcpPluginConfig.from_mapping({
            "connection": {
                "vcp_url": "http://100.64.0.10:6005/",
                "request_timeout_seconds": "not_an_int",
                "memory_token": "super_secret_token_999",
            },
            "access_and_sessions": {
                "session_bindings": {"qq:1": "Jinghong", "qq:2": "../evil"},
                "allowed_user_ids": "u1, u2",
            },
            "file_watchers": {
                "enabled": "true",
                "rules": [
                    '{"path": "/tmp/a.jsonl", "agent_name": "Jinghong", "format": "jsonl"}',
                    "not valid json",
                ],
            },
        })
        self.assertEqual(cfg_malformed.vcp_url, "http://100.64.0.10:6005")
        self.assertEqual(cfg_malformed.request_timeout_seconds, 45)
        self.assertEqual(cfg_malformed.session_bindings, {"qq:1": "Jinghong"})
        self.assertEqual(cfg_malformed.allowed_user_ids, ("u1", "u2"))
        self.assertEqual(len(cfg_malformed.file_watch_rules), 1)
        self.assertIn("***", mask_secret(cfg_malformed.memory_token))
        self.assertNotIn("super_secret_token_999", redact_secrets("err super_secret_token_999", cfg_malformed.secret_values))

    def test_sanitize_agent_name(self) -> None:
        self.assertEqual(sanitize_agent_name("Jinghong"), "Jinghong")
        self.assertEqual(sanitize_agent_name("小惊鸿-v2"), "小惊鸿-v2")
        for bad in ("", "../etc", "a/b", "a\\b", "bad name!"):
            with self.assertRaises(ConfigError):
                sanitize_agent_name(bad)


class TestPersonaCleaning(unittest.TestCase):
    def test_extract_diaries_and_clean_vcp_syntax(self) -> None:
        raw = """\ufeff<---VCP记忆思维区Start--->
[[VCP元思考V3::主池]]
[[VCP日记::惊鸿::Time::5]]
[[惊鸿的知识::RiverMemo]]
《《公共的日常》》
<---VCP记忆思维区End--->

<span style="color:#ff88aa">我是惊鸿，你的长期搭档。</span>
默认 archery: no_reply。
<<<[TOOL_REQUEST]>>>
tool_name:「始」DailyNote「末」,
command:「始」create「末」
<<<[END_TOOL_REQUEST]>>>
{{VarUser}} 喜欢简洁直接的沟通。
"""
        diaries = extract_bound_diaries("Jinghong", raw)
        self.assertIn("惊鸿", diaries)
        self.assertIn("惊鸿的知识", diaries)
        self.assertIn("公共的日常", diaries)
        self.assertFalse(any("元思考" in d for d in diaries))

        cleaned = clean_vcp_persona("Jinghong", raw)
        self.assertIn("我是惊鸿，你的长期搭档。", cleaned.prompt)
        self.assertNotIn("<span", cleaned.prompt)
        self.assertNotIn("TOOL_REQUEST", cleaned.prompt)
        self.assertNotIn("VCP记忆思维区Start", cleaned.prompt)
        self.assertNotIn("{{VarUser}}", cleaned.prompt)
        self.assertNotIn("no_reply", cleaned.prompt)

        overridden = override_system_prompt("我是默认助手", cleaned, user_name="小李")
        self.assertNotIn("我是默认助手", overridden)
        self.assertIn("我是惊鸿，你的长期搭档。", overridden)
        self.assertIn("小李", overridden)


class TestMemoryGuardAndMultimodal(unittest.TestCase):
    def test_dedup_native_rag_text_folds_recent_entries(self) -> None:
        long_body = "这是一段超过一百四十字符的历史日记正文内容。" * 8
        expanded = (
            f"* 2026-12-10 日记标题\n{long_body}\n[路径: D:\\VCP\\dailynote\\惊鸿\\2026-12-10.txt]\n"
            f"* 2026-12-18 新鲜日记\n今天讨论了 AstrBot 插件。\n[路径: D:\\VCP\\dailynote\\惊鸿\\2026-12-18.txt]"
        )
        deduped, new_keys = dedup_native_rag_text(expanded, skip_keys={"惊鸿/2026-12-10.txt"})
        self.assertIn("近期轮次已注入", deduped)
        self.assertIn("今天讨论了 AstrBot 插件", deduped)
        self.assertEqual(new_keys, ["惊鸿/2026-12-18.txt"])

    def test_onering_delta_filters_own_source_and_initializes_watermark(self) -> None:
        msgs = [
            {"id": 10, "role": "user", "senderName": "小李", "frontendSource": "VCPChat", "content": "旧消息"},
            {"id": 11, "role": "assistant", "senderName": "Jinghong", "frontendSource": "AstrBot", "content": "本端回显"},
            {"id": 12, "role": "user", "senderName": "小李", "frontendSource": "VCPChat", "content": "跨端新消息"},
        ]
        # First run initializes watermark without dumping old history
        text0, wm0 = filter_onering_delta(msgs, last_seen_id=0, own_frontend_source="AstrBot", agent_name="Jinghong")
        self.assertEqual(text0, "")
        self.assertEqual(wm0, 12)

        # Incremental run filters out id <= 10 and own_frontend_source == AstrBot
        text1, wm1 = filter_onering_delta(msgs, last_seen_id=10, own_frontend_source="AstrBot", agent_name="Jinghong")
        self.assertIn("跨端新消息", text1)
        self.assertNotIn("本端回显", text1)
        self.assertNotIn("旧消息", text1)
        self.assertEqual(wm1, 12)

    def test_gate2_state_delta_tracker_deduplicates(self) -> None:
        tracker = StateDeltaTracker()
        tracker.snapshot_front("umo1", system_prompt="BASE_PERSONA", contexts=[], extra_user_content_parts=[])
        delta1, hash1 = tracker.extract_back_delta(
            "umo1",
            system_prompt="BASE_PERSONA\n[今日日程] 下午三点喝咖啡，心情：开心",
            contexts=[],
            extra_user_content_parts=[],
            previous_hash="",
        )
        self.assertIn("下午三点喝咖啡", delta1)
        self.assertTrue(hash1)

        # Identical state on next turn should be suppressed
        tracker.snapshot_front("umo1", system_prompt="BASE_PERSONA", contexts=[], extra_user_content_parts=[])
        delta2, hash2 = tracker.extract_back_delta(
            "umo1",
            system_prompt="BASE_PERSONA\n[今日日程] 下午三点喝咖啡，心情：开心",
            contexts=[],
            extra_user_content_parts=[],
            previous_hash=hash1,
        )
        self.assertEqual(delta2, "")
        self.assertEqual(hash2, hash1)

    def test_fold_long_code_blocks_and_tool_trajectory(self) -> None:
        long_code = "print('x')\n" * 30
        folded = fold_long_code_blocks(f"说明如下：\n```python\n{long_code}```")
        self.assertIn("已折叠代码块: python", folded)
        self.assertNotIn("print('x')\nprint('x')\nprint('x')", folded)

        traj = TurnToolTrajectory()
        traj.record_start("u1", "weather_query", {"query": "Tokyo"})
        traj.record_result("u1", "weather_query", "Sunny 18C")
        self.assertEqual(traj.consume_summary("u1"), "weather_query(Tokyo:ok)")

    def test_extract_base64_images(self) -> None:
        fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"A" * 400).decode("ascii")
        payload = {
            "status": "success",
            "message": f"生成成功 data:image/png;base64,{fake_b64}",
            "imageBase64": fake_b64,
        }
        text, images = extract_base64_images(payload)
        self.assertNotIn(fake_b64[:40], text)
        self.assertIn("图片已提取并直发会话", text)
        self.assertEqual(len(images), 1)  # Duplicate same image deduplicated
        self.assertEqual(images[0].mime_type, "image/png")

    def test_onering_delta_filters_own_sub_sources(self) -> None:
        msgs = [
            {"id": 21, "role": "assistant", "frontendSource": "AstrBot:Proactive", "content": "早安主动消息"},
            {"id": 22, "role": "assistant", "frontendSource": "AstrBot:State", "content": "生态状态更新"},
            {"id": 23, "role": "assistant", "frontendSource": "AstrBot:Companion", "content": "伴侣日记"},
            {"id": 24, "role": "user", "senderName": "小李", "frontendSource": "GeminiMobile", "content": "手机端同步"},
        ]
        text, wm = filter_onering_delta(msgs, last_seen_id=20, own_frontend_source="AstrBot", agent_name="Jinghong")
        self.assertIn("手机端同步", text)
        self.assertNotIn("早安主动消息", text)
        self.assertNotIn("生态状态更新", text)
        self.assertNotIn("伴侣日记", text)
        self.assertEqual(wm, 24)

    def test_real_vcp_pipe_diaries_and_varuser_substitution(self) -> None:
        from astrbot_plugin_vcp.vcp_core.persona import override_system_prompt

        raw = """<---VCP记忆思维区Start--->
思维拓扑:[[VCP元思考V3]]
[[Nova|Nova的知识日记本::Time::Group::RiverMemo::Truncate0.25]]
[[公共的日常|公共的知识日记本::Group::Time::RiverMemo::AIMemo:0.6]]
《《VCP开发日记本::Time::Group::RiverMemo:0.8》》
《《MusicDiary知识库:10》》
<---VCP记忆思维区End--->
我是你的主人——{{VarUser}}。"""
        cleaned = clean_vcp_persona("Nova", raw)
        self.assertIn("Nova", cleaned.diaries)
        self.assertIn("Nova的知识", cleaned.diaries)
        self.assertIn("公共的日常", cleaned.diaries)
        self.assertIn("公共的知识", cleaned.diaries)
        self.assertIn("VCP开发", cleaned.diaries)
        self.assertIn("MusicDiary", cleaned.diaries)
        sys_prompt = override_system_prompt("", cleaned, user_name="小李")
        self.assertIn("我是你的主人——小李。", sys_prompt)
        self.assertNotIn("__VCP_USER_NAME__", sys_prompt)
        self.assertIn("VCP 记忆与知识自然协同", sys_prompt)

    def test_smart_recall_query_and_onering_bootstrap(self) -> None:
        from astrbot_plugin_vcp.vcp_core.memory_guard import build_recall_query

        q_ack, skipped = build_recall_query("嗯嗯！")
        self.assertEqual(q_ack, "")
        self.assertTrue(skipped)

        conv = [{"role": "user", "content": "我们在讨论青萍镇水乡战斗系统设计"}]
        q_short, skipped2 = build_recall_query("继续展开说说", conv)
        self.assertFalse(skipped2)
        self.assertIn("青萍镇水乡战斗系统设计", q_short)
        self.assertIn("继续展开说说", q_short)

        msgs = [
            {"id": 31, "role": "user", "senderName": "小李", "frontendSource": "GeminiMobile", "content": "手机端刚聊了新插件"},
            {"id": 32, "role": "assistant", "senderName": "Jinghong", "frontendSource": "AstrBot:State", "content": "本端状态不回显"},
        ]
        boot_txt, wm = filter_onering_delta(
            msgs,
            last_seen_id=0,
            own_frontend_source="AstrBot",
            agent_name="Jinghong",
            memo_summary="最近在开发 AstrBot VCP 插件",
            bootstrap_limit=3,
        )
        self.assertIn("OneRing 近期跨端上下文", boot_txt)
        self.assertIn("最近在开发 AstrBot VCP 插件", boot_txt)
        self.assertIn("手机端刚聊了新插件", boot_txt)
        self.assertNotIn("本端状态不回显", boot_txt)
        self.assertEqual(wm, 32)

    def test_gate2_state_delta_tracker_isolates_concurrent_request_ids(self) -> None:
        tracker = StateDeltaTracker()
        tracker.snapshot_front("qq:u1", system_prompt="BaseA", request_id=101)
        tracker.snapshot_front("qq:u1", system_prompt="BaseB", request_id=202)

        d2, _ = tracker.extract_back_delta("qq:u1", system_prompt="BaseB\n今日心情状态：心情非常开心，刚喝完冰美式", request_id=202)
        self.assertIn("今日心情状态：心情非常开心，刚喝完冰美式", d2)
        d1, _ = tracker.extract_back_delta("qq:u1", system_prompt="BaseA\n今日日程提醒：下午三点准时参加项目评审会议", request_id=101)
        self.assertIn("今日日程提醒：下午三点准时参加项目评审会议", d1)
        self.assertNotIn("BaseB", d1)


if __name__ == "__main__":
    unittest.main()
