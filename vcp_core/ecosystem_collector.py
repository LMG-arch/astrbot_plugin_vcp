"""Lightweight read-only ecosystem experience collector for AstrBot -> VCP OneRing.

Collects new experiences from sibling plugins without modifying their source files
and appends structured JSONL lines to the watched event file consumed by SilentFileWatcher:
  1. astrbot_plugin_bili_scroll (bilibot.sqlite3, read-only)
  2. astrbot_plugin_fish_home (state.json)
  3. astrbot_plugin_instant_memo (memos.json)
  4. astrbot_plugin_qzone_ultra (local daemon /feeds?scope=profile, throttled to 10 min)
  5. astrbot_plugin_Tricy_huawei_health (health.db sleep/hr/hrv snapshots, read-only, never touches token)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

_MAX_SEEN_KEYS = 2000
_QZONE_INTERVAL_SECONDS = 600.0
_DEFAULT_EMPTY_SUMMARIES = ("今日无可总结活动", "无可总结活动", "暂无")


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _normalize_speaker(text: str, user_name: str = "User") -> str:
    s = str(text or "").strip()
    if user_name and "主人" in s:
        s = s.replace("主人", user_name)
    return " ".join(s.split())


def _safe_load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
    except (OSError, ValueError):
        return None


def _item_summary(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Mapping):
        parts: list[str] = []
        for k in ("title", "name", "content", "text", "memo", "note", "summary", "desc"):
            v = val.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
        if parts:
            return "；".join(dict.fromkeys(parts))
        return json.dumps(val, ensure_ascii=False)[:180]
    return str(val).strip()[:180]


def _extract_qzone_feeds(payload: Any) -> list[tuple[str, str]]:
    """Extract (unique_id, readable_text) pairs from qzone_ultra daemon /feeds payload."""
    if not isinstance(payload, Mapping):
        return []
    data = payload.get("data") if isinstance(payload.get("data"), Mapping) else payload
    items = None
    for key in ("feeds", "items", "list", "posts", "records"):
        cand = data.get(key)
        if isinstance(cand, list):
            items = cand
            break
    if not items:
        return []
    out: list[tuple[str, str]] = []
    for it in items:
        if not isinstance(it, Mapping):
            continue
        fid = str(it.get("fid") or it.get("tid") or it.get("id") or "").strip()
        text = ""
        for k in ("content", "text", "summary", "con", "body", "title"):
            v = it.get(k)
            if isinstance(v, str) and v.strip():
                text = " ".join(v.split())
                break
        if not text:
            continue
        key = fid or _short_hash(text)
        out.append((key, text[:220]))
    return out


class EcosystemExperienceCollector:
    """Zero-extra-process read-only collector appending deduplicated experiences into a JSONL file."""

    def __init__(
        self,
        *,
        plugin_data_root: Path | None = None,
        output_jsonl: Path | None = None,
        state_file: Path | None = None,
        user_name: str = "User",
        logger: Any = None,
    ) -> None:
        default_root = Path(__file__).resolve().parents[3] / "plugin_data"
        self.plugin_data_root = plugin_data_root or default_root
        vcp_data_dir = self.plugin_data_root / "astrbot_plugin_vcp"
        self.output_jsonl = output_jsonl or (vcp_data_dir / "ecosystem_events.jsonl")
        self.state_file = state_file or (vcp_data_dir / "ecosystem_state.json")
        self.user_name = user_name or "User"
        self._logger = logger
        self._seen: list[str] = []
        self._seen_set: set[str] = set()
        self._last_qzone_poll: float = 0.0
        self._loaded = False

    def _load_state(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        data = _safe_load_json(self.state_file)
        if isinstance(data, Mapping):
            keys = data.get("seen_keys")
            if isinstance(keys, list):
                self._seen = [str(k) for k in keys[-_MAX_SEEN_KEYS:] if isinstance(k, str)]
                self._seen_set = set(self._seen)
            try:
                self._last_qzone_poll = float(data.get("last_qzone_poll") or 0.0)
            except (TypeError, ValueError):
                self._last_qzone_poll = 0.0

    def _save_state(self) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "last_qzone_poll": self._last_qzone_poll,
                "seen_keys": self._seen[-_MAX_SEEN_KEYS:],
            }
            self.state_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _remember(self, key: str) -> bool:
        if key in self._seen_set:
            return False
        self._seen.append(key)
        self._seen_set.add(key)
        while len(self._seen) > _MAX_SEEN_KEYS:
            old = self._seen.pop(0)
            self._seen_set.discard(old)
        return True

    def collect_once(self, *, now: float | None = None, force_qzone: bool = False) -> int:
        if not self.plugin_data_root.is_dir():
            return 0
        self._load_state()
        cur = float(now if now is not None else time.time())
        events: list[dict[str, Any]] = []

        for source, fn in (
            ("bili_scroll", self._collect_bili),
            ("fish_home", self._collect_fish_home),
            ("instant_memo", self._collect_instant_memo),
            ("huawei_health", self._collect_huawei_health),
        ):
            try:
                for key, text in fn():
                    if self._remember(f"{source}:{key}"):
                        events.append({"ts": int(cur), "source": source, "text": text})
            except Exception as exc:
                if self._logger:
                    self._logger.debug("[VCP] 采集 %s 异常: %s", source, type(exc).__name__)

        if force_qzone or (cur - self._last_qzone_poll) >= _QZONE_INTERVAL_SECONDS:
            self._last_qzone_poll = cur
            try:
                for key, text in self._collect_qzone():
                    if self._remember(f"qzone:{key}"):
                        events.append({"ts": int(cur), "source": "qzone_ultra", "text": text})
            except Exception as exc:
                if self._logger:
                    self._logger.debug("[VCP] 采集 qzone_ultra 异常: %s", type(exc).__name__)

        if events:
            try:
                self.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with self.output_jsonl.open("a", encoding="utf-8") as fh:
                    for ev in events:
                        fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            except OSError:
                return 0

        self._save_state()
        return len(events)

    def _collect_bili(self) -> list[tuple[str, str]]:
        db_path = self.plugin_data_root / "astrbot_plugin_bili_scroll" / "bilibot.sqlite3"
        if not db_path.is_file():
            return []
        uri = f"file:{db_path.as_posix()}?mode=ro"
        out: list[tuple[str, str]] = []
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            cur = conn.cursor()
            # 1. 看过的视频
            for bvid, title, owner_name, tname in cur.execute(
                "SELECT bvid, title, owner_name, tname FROM seen_videos ORDER BY last_related_at DESC LIMIT 10"
            ).fetchall():
                t = str(title or "").strip()
                if not t:
                    continue
                extra = " · ".join(x for x in (str(owner_name or "").strip(), str(tname or "").strip()) if x)
                desc = f"[B站看过] 《{t}》" + (f"（{extra}）" if extra else "")
                out.append((f"vid:{bvid}", _normalize_speaker(desc, self.user_name)))

            # 2. B站长期记忆
            for mid, mtype, text in cur.execute(
                "SELECT id, memory_type, text FROM memories ORDER BY id DESC LIMIT 15"
            ).fetchall():
                txt = str(text or "").strip()
                if txt:
                    out.append((f"mem:{mid}", _normalize_speaker(f"[B站记忆] {txt[:200]}", self.user_name)))

            # 3. 日/周总结（跳过空占位）
            for sid, kind, period_key, text in cur.execute(
                "SELECT id, kind, period_key, text FROM cycle_summaries ORDER BY id DESC LIMIT 6"
            ).fetchall():
                txt = str(text or "").strip()
                if not txt or any(flag in txt for flag in _DEFAULT_EMPTY_SUMMARIES):
                    continue
                out.append((f"sum:{sid}:{period_key}", _normalize_speaker(f"[B站{kind}总结 {period_key}] {txt[:240]}", self.user_name)))

            # 4. 已完成的自主计划
            for pid, pdate, activity, state, summary in cur.execute(
                "SELECT id, plan_date, activity, state, summary FROM day_plans ORDER BY id DESC LIMIT 12"
            ).fetchall():
                st = str(state or "").lower()
                sm = str(summary or "").strip()
                if st in ("done", "completed", "finished") or sm:
                    act = str(activity or "").strip()
                    txt = f"[B站活动 {pdate}] {act}" + (f"：{sm[:160]}" if sm else "")
                    out.append((f"plan:{pid}:{st}:{_short_hash(sm)}", _normalize_speaker(txt, self.user_name)))

            # 5. 有备注的生活状态
            for lid, mood, phase, note in cur.execute(
                "SELECT id, mood, phase, note FROM life_states ORDER BY id DESC LIMIT 5"
            ).fetchall():
                nt = str(note or "").strip()
                if nt and nt not in ("初始化", "init"):
                    out.append((f"life:{lid}", _normalize_speaker(f"[B站状态] {phase or ''} {mood or ''}：{nt[:160]}", self.user_name)))
        finally:
            conn.close()
        return out

    def _collect_fish_home(self) -> list[tuple[str, str]]:
        path = self.plugin_data_root / "astrbot_plugin_fish_home" / "state.json"
        data = _safe_load_json(path)
        if not isinstance(data, Mapping):
            return []
        out: list[tuple[str, str]] = []

        # life_log
        for it in (data.get("life_log") or [])[-20:]:
            if not isinstance(it, Mapping):
                continue
            txt = _normalize_speaker(str(it.get("text") or ""), self.user_name)
            ts = str(it.get("ts") or "")
            if txt:
                out.append((f"log:{ts}:{_short_hash(txt)}", f"[小窝日常] {txt[:200]}"))

        # history (礼物解锁/喂食等)
        for it in (data.get("history") or [])[-15:]:
            if not isinstance(it, Mapping):
                continue
            ts = str(it.get("ts") or "")
            name = str(it.get("name") or it.get("gift") or "").strip()
            src = str(it.get("source") or "").strip()
            kind = str(it.get("kind") or "").strip()
            if name:
                txt = f"[小窝] {kind}「{name}」" + (f"（{src}）" if src else "")
                out.append((f"hist:{ts}:{_short_hash(txt)}", _normalize_speaker(txt, self.user_name)))

        # letters
        for it in (data.get("letters") or [])[-10:]:
            if isinstance(it, Mapping):
                txt = _normalize_speaker(_item_summary(it), self.user_name)
                ts = str(it.get("ts") or it.get("id") or "")
                if txt:
                    out.append((f"let:{ts}:{_short_hash(txt)}", f"[小窝来信] {txt[:220]}"))

        # diy_log & daily_cards
        for field, label in (("diy_log", "小窝DIY"), ("daily_cards", "小窝日卡")):
            for it in (data.get(field) or [])[-10:]:
                txt = _normalize_speaker(_item_summary(it), self.user_name)
                if txt:
                    out.append((f"{field}:{_short_hash(txt)}", f"[{label}] {txt[:200]}"))

        # favor_log（过滤日常普通聊天 +1.0 流水）
        for it in (data.get("favor_log") or [])[-10:]:
            if not isinstance(it, Mapping):
                continue
            reason = str(it.get("reason") or "").strip()
            if not reason or reason == "你和她说的话":
                continue
            ts = str(it.get("ts") or "")
            delta = it.get("delta")
            txt = _normalize_speaker(f"[小窝心动 {delta:+}] {reason}" if isinstance(delta, (int, float)) else f"[小窝互动] {reason}", self.user_name)
            out.append((f"fav:{ts}:{_short_hash(txt)}", txt[:200]))

        return out

    def _collect_instant_memo(self) -> list[tuple[str, str]]:
        path = self.plugin_data_root / "astrbot_plugin_instant_memo" / "memos.json"
        data = _safe_load_json(path)
        if not isinstance(data, Mapping):
            return []
        out: list[tuple[str, str]] = []
        for section, label in (
            ("status_memos", "备忘状态"),
            ("tasks", "备忘任务"),
            ("keyword_triggers", "备忘触发"),
        ):
            bucket = data.get(section)
            if not isinstance(bucket, Mapping):
                continue
            for k, v in bucket.items():
                summary = _normalize_speaker(_item_summary(v), self.user_name)
                if not summary:
                    continue
                sig = _short_hash(f"{k}:{summary}")
                out.append((f"{section}:{k}:{sig}", f"[{label}] {k}：{summary[:200]}"))
        return out

    def _collect_qzone(self) -> list[tuple[str, str]]:
        state_path = self.plugin_data_root / "astrbot_plugin_qzone_ultra" / "state.json"
        state = _safe_load_json(state_path)
        if not isinstance(state, Mapping):
            return []
        runtime = state.get("runtime") if isinstance(state.get("runtime"), Mapping) else {}
        session = state.get("session") if isinstance(state.get("session"), Mapping) else {}
        port = int(runtime.get("daemon_port") or 18999)
        secret = str(runtime.get("secret") or "").strip()
        uin = int(session.get("uin") or 0)
        if not secret or not uin:
            return []
        params = urllib.parse.urlencode(
            {"hostuin": uin, "limit": 5, "scope": "profile", "record_recent": "false"}
        )
        url = f"http://127.0.0.1:{port}/feeds?{params}"
        req = urllib.request.Request(url, headers={"X-Qzone-Secret": secret}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status != 200:
                    return []
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return []
        out: list[tuple[str, str]] = []
        for fid, text in _extract_qzone_feeds(payload):
            out.append((f"feed:{fid}", _normalize_speaker(f"[QQ空间说说] {text}", self.user_name)))
        return out

    def _collect_huawei_health(self) -> list[tuple[str, str]]:
        """Read latest sleep / resting heart rate / HRV cached snapshots from health.db (never reads token)."""
        db_path = self.plugin_data_root / "astrbot_plugin_Tricy_huawei_health" / "health.db"
        if not db_path.is_file():
            return []
        uri = f"file:{db_path.as_posix()}?mode=ro"
        out: list[tuple[str, str]] = []
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            rows = conn.execute(
                "SELECT k, v FROM kv WHERE k != 'token' AND ("
                "k LIKE '[\"sleep:%' OR k LIKE '[\"hr:%' OR k LIKE '[\"hrv:%' "
                "OR k LIKE 'sleep:%' OR k LIKE 'hr:%' OR k LIKE 'hrv:%')"
            ).fetchall()
        finally:
            conn.close()

        # 按类型选一条最新有效快照（避免重复把 sleep:3 和 sleep:7 都写一遍）
        latest_sleep: Any = None
        latest_hr: Any = None
        latest_hrv: Any = None
        for raw_k, raw_v in rows:
            key0 = _extract_hw_cache_key(raw_k)
            try:
                val = json.loads(raw_v) if isinstance(raw_v, str) else raw_v
            except ValueError:
                continue
            if key0.startswith("sleep:") and (latest_sleep is None or key0 == "sleep:7"):
                latest_sleep = val
            elif key0.startswith("hr:") and (latest_hr is None or key0 in ("hr:1", "hr:7")):
                latest_hr = val
            elif key0.startswith("hrv:") and (latest_hrv is None or key0 == "hrv:7"):
                latest_hrv = val

        # 1. 睡眠摘要
        sleep_rec = _pick_latest_record(latest_sleep)
        if sleep_rec:
            day = str(sleep_rec.get("day") or sleep_rec.get("date") or sleep_rec.get("sleep_date") or "").strip()
            total_min = _pick_num(sleep_rec, ("all_sleep_time", "allSleepTime", "total_minutes"))
            deep_min = _pick_num(sleep_rec, ("deep_sleep_time", "deepSleepTime"))
            score = _pick_num(sleep_rec, ("sleep_score", "sleepScore"))
            parts: list[str] = []
            if total_min is not None:
                h, m = divmod(int(round(total_min)), 60)
                parts.append(f"睡眠{h}小时{m}分")
            if deep_min is not None:
                dh, dm = divmod(int(round(deep_min)), 60)
                parts.append(f"深睡{dh}小时{dm}分" if dh else f"深睡{dm}分")
            if score is not None:
                parts.append(f"评分{int(round(score))}")
            if parts:
                prefix = f"[华为睡眠 {day}]" if day else "[华为睡眠]"
                summary = f"{prefix} {self.user_name}：" + "，".join(parts)
                out.append((f"sleep:{day or _short_hash(summary)}:{_short_hash(summary)}", summary))

        # 2. 静息心率摘要
        hr_summary, hr_key = _summarize_metric(latest_hr, "静息心率", "bpm", field_key="restBpm")
        if hr_summary:
            out.append((f"hr:{hr_key}", f"[华为心率] {self.user_name}{hr_summary}"))

        # 3. 睡眠 HRV 摘要（华为云侧通常仅返回 count，兼容未来返回 avg）
        hrv_summary, hrv_key = _summarize_metric(latest_hrv, "睡眠HRV", "ms", field_key="avgHrv")
        if hrv_summary:
            out.append((f"hrv:{hrv_key}", f"[华为HRV] {self.user_name}{hrv_summary}"))

        return out


def _extract_hw_cache_key(raw_k: Any) -> str:
    s = str(raw_k or "").strip()
    if s.startswith("["):
        try:
            arr = json.loads(s)
            if isinstance(arr, list) and arr:
                return str(arr[0])
        except ValueError:
            pass
    return s


def _ns_to_day(ts_val: Any, tz_str: str = "+0800") -> str:
    if not isinstance(ts_val, (int, float)) or isinstance(ts_val, bool) or ts_val <= 0:
        return ""
    if ts_val >= 1e16:
        sec = float(ts_val) / 1e9
    elif ts_val >= 1e12:
        sec = float(ts_val) / 1e3
    else:
        sec = float(ts_val)
    tz = timezone(timedelta(hours=8))
    raw_tz = str(tz_str or "").strip().replace(":", "")
    if len(raw_tz) == 5 and raw_tz[0] in ("+", "-") and raw_tz[1:].isdigit():
        sign = 1 if raw_tz[0] == "+" else -1
        hh, mm = int(raw_tz[1:3]), int(raw_tz[3:5])
        tz = timezone(timedelta(minutes=sign * (hh * 60 + mm)))
    try:
        return datetime.fromtimestamp(sec, tz=tz).strftime("%Y-%m-%d")
    except (OSError, OverflowError, ValueError):
        return ""


def _flatten_hw_sample_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten real Huawei health sampleSet record (value=[{fieldName, longValue/...}]) into a flat dict."""
    val_list = rec.get("value")
    if not isinstance(val_list, list):
        return dict(rec)
    flat: dict[str, Any] = {}
    for entry in val_list:
        if not isinstance(entry, Mapping):
            continue
        fname = str(entry.get("fieldName") or "").strip()
        if not fname:
            continue
        for vk in ("longValue", "floatValue", "doubleValue", "integerValue", "intValue", "stringValue"):
            if vk in entry and entry[vk] is not None:
                flat[fname] = entry[vk]
                break
    end_ts = rec.get("endTime") or rec.get("startTime")
    if end_ts and not any(k in flat for k in ("day", "date", "sleep_date")):
        day_str = _ns_to_day(end_ts, str(rec.get("timeZone") or "+0800"))
        if day_str:
            flat["day"] = day_str
    flat["_sort_ts"] = float(end_ts) if isinstance(end_ts, (int, float)) else 0.0
    return flat


def _pick_num(obj: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        v = obj.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v.strip())
            except ValueError:
                continue
    return None


def _pick_latest_record(data: Any) -> dict[str, Any] | None:
    if isinstance(data, Mapping):
        if any(k in data for k in ("all_sleep_time", "allSleepTime", "sleep_score", "sleepScore")):
            return dict(data)
        if isinstance(data.get("value"), list):
            return _flatten_hw_sample_record(data)
        for list_key in ("records", "data", "items", "list"):
            sub = data.get(list_key)
            if isinstance(sub, list) and sub:
                return _pick_latest_record(sub)
        return None
    if isinstance(data, list):
        dicts = [_flatten_hw_sample_record(x) for x in data if isinstance(x, Mapping)]
        if not dicts:
            return None
        # 按时间戳与日期倒序取最新一条有总睡眠时长的记录
        dicts.sort(
            key=lambda d: (
                str(d.get("day") or d.get("date") or d.get("sleep_date") or ""),
                float(d.get("_sort_ts") or 0.0),
            ),
            reverse=True,
        )
        for d in dicts:
            if _pick_num(d, ("all_sleep_time", "allSleepTime", "total_minutes")):
                return d
        return dicts[0]
    return None


def _summarize_metric(data: Any, label: str, unit: str, *, field_key: str = "") -> tuple[str, str]:
    rec: Mapping[str, Any] | None = None
    if isinstance(data, Mapping):
        for list_key in ("daily", "records", "items", "data", "list"):
            sub = data.get(list_key)
            if isinstance(sub, list) and sub:
                res = _summarize_metric(sub, label, unit, field_key=field_key)
                if res[0]:
                    return res
        overall = data.get("overall")
        if isinstance(overall, Mapping) and field_key and isinstance(overall.get(field_key), Mapping):
            rec = overall[field_key]
        else:
            rec = data
    elif isinstance(data, list):
        dicts = [x for x in data if isinstance(x, Mapping)]
        if dicts:
            dicts.sort(key=lambda d: str(d.get("day") or d.get("date") or ""), reverse=True)
            for d in dicts:
                inner = d.get(field_key) if field_key and isinstance(d.get(field_key), Mapping) else d
                val = _pick_num(inner, ("avg", "value", "mean", "last", "latest", "hr", "hrv", "resting_hr", "score"))
                cnt = _pick_num(inner, ("count",))
                if val is not None or (cnt is not None and cnt > 0):
                    rec = d
                    break
            if rec is None:
                rec = dicts[0]
    if not rec:
        return "", ""
    day = str(rec.get("day") or rec.get("date") or "").strip()
    metric_obj = rec.get(field_key) if field_key and isinstance(rec.get(field_key), Mapping) else rec
    val = _pick_num(metric_obj, ("avg", "value", "mean", "last", "latest", "hr", "hrv", "resting_hr", "score"))
    if val is not None:
        txt = f"{'(' + day + ') ' if day else ''}{label}约 {int(round(val))} {unit}"
        return txt, f"{day or _short_hash(txt)}:{int(round(val))}"
    cnt = _pick_num(metric_obj, ("count",))
    if cnt is not None and cnt > 0:
        n = int(round(cnt))
        txt = f"{'(' + day + ') ' if day else ''}{label}有效记录 {n} 条"
        return txt, f"{day or _short_hash(txt)}:count:{n}"
    return "", ""
