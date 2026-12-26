import hashlib
import json
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional


class Telemetry:
    def __init__(self):
        self.started_at = int(time.time())
        self.requests = 0
        self.blocked_requests = 0
        self.cache_hits = 0
        self.coalesced_hits = 0
        self.repairs = 0
        self.failovers = 0
        self.verify_ok = 0
        self.verify_fail = 0
        self.lessons_learned = 0
        self.problems_forged = 0
        self.theorems_forged = 0
        self.latencies_ms: deque[float] = deque(maxlen=500)

    def record_latency(self, ms: float) -> None:
        self.latencies_ms.append(ms)

    def snapshot(self) -> dict:
        avg_ms = round(sum(self.latencies_ms) / len(self.latencies_ms), 1) if self.latencies_ms else 0.0
        return {
            "uptime_sec": int(time.time()) - self.started_at,
            "requests": self.requests,
            "blocked_requests": self.blocked_requests,
            "cache_hits": self.cache_hits,
            "coalesced_hits": self.coalesced_hits,
            "repairs": self.repairs,
            "failovers": self.failovers,
            "verify_ok": self.verify_ok,
            "verify_fail": self.verify_fail,
            "lessons_learned": self.lessons_learned,
            "problems_forged": self.problems_forged,
            "theorems_forged": self.theorems_forged,
            "avg_latency_ms": avg_ms,
        }


class RateLimiter:
    def __init__(self, max_per_minute: int):
        self.max_per_minute = max_per_minute
        self.buckets: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.buckets[key]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= self.max_per_minute:
                return False
            q.append(now)
            return True


class AgentMemoryStore:
    def __init__(self, path: str, telemetry: Telemetry, max_cache_rows: int = 50000, max_memory_rows: int = 20000, max_artifact_rows: int = 10000):
        self.path = path
        self.telemetry = telemetry
        self.max_cache_rows = max_cache_rows
        self.max_memory_rows = max_memory_rows
        self.max_artifact_rows = max_artifact_rows
        self.db_lock = threading.Lock()
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=10000;")
            conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, q_sig TEXT, ts INTEGER, hits INTEGER DEFAULT 0, payload TEXT)")
            conn.execute("CREATE TABLE IF NOT EXISTS learned_lessons (id TEXT PRIMARY KEY, day TEXT, domain TEXT, language TEXT, question_sig TEXT, lesson TEXT, source TEXT, weight INTEGER DEFAULT 1, ts INTEGER)")
            conn.execute("CREATE TABLE IF NOT EXISTS mistake_patterns (sig TEXT PRIMARY KEY, domain TEXT, verifier TEXT, error_msg TEXT, count INTEGER DEFAULT 1, last_ts INTEGER)")
            conn.execute("CREATE TABLE IF NOT EXISTS topic_knowledge (id TEXT PRIMARY KEY, topic TEXT, rule_text TEXT, language TEXT, ts INTEGER)")
            conn.execute("CREATE TABLE IF NOT EXISTS forged_artifacts (id TEXT PRIMARY KEY, kind TEXT, topic TEXT, level TEXT, language TEXT, payload TEXT, ts INTEGER)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)

    def get_cache(self, k: str) -> Optional[dict]:
        try:
            with self.db_lock, self._connect() as conn:
                row = conn.execute("SELECT payload FROM cache WHERE k=?", (k,)).fetchone()
                if not row:
                    return None
                conn.execute("UPDATE cache SET hits = hits + 1 WHERE k=?", (k,))
                return json.loads(row[0])
        except Exception:
            return None

    def set_cache(self, k: str, q_sig: str, v: dict) -> None:
        try:
            now = int(time.time())
            with self.db_lock, self._connect() as conn:
                conn.execute("INSERT OR REPLACE INTO cache (k, q_sig, ts, hits, payload) VALUES (?, ?, ?, COALESCE((SELECT hits FROM cache WHERE k=?), 0), ?)", (k, q_sig, now, k, json.dumps(v, ensure_ascii=False)))
                cnt = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
                if cnt > self.max_cache_rows:
                    conn.execute("DELETE FROM cache WHERE k IN (SELECT k FROM cache ORDER BY ts ASC LIMIT ?)", (cnt - self.max_cache_rows,))
        except Exception:
            pass

    def invalidate_cache_for_sig(self, question_sig: str) -> int:
        try:
            with self.db_lock, self._connect() as conn:
                cur = conn.execute("DELETE FROM cache WHERE q_sig=?", (question_sig,))
                return int(cur.rowcount or 0)
        except Exception:
            return 0

    def clear_cache(self) -> int:
        try:
            with self.db_lock, self._connect() as conn:
                cur = conn.execute("DELETE FROM cache")
                return int(cur.rowcount or 0)
        except Exception:
            return 0

    def save_artifact(self, kind: str, topic: str, level: str, language: str, payload: dict) -> str:
        aid = uuid.uuid4().hex[:12]
        now = int(time.time())
        try:
            with self.db_lock, self._connect() as conn:
                conn.execute("INSERT INTO forged_artifacts (id, kind, topic, level, language, payload, ts) VALUES (?, ?, ?, ?, ?, ?, ?)", (aid, kind, topic[:120], level[:32], language[:32], json.dumps(payload, ensure_ascii=False), now))
                cnt = conn.execute("SELECT COUNT(*) FROM forged_artifacts").fetchone()[0]
                if cnt > self.max_artifact_rows:
                    conn.execute("DELETE FROM forged_artifacts WHERE id IN (SELECT id FROM forged_artifacts ORDER BY ts ASC LIMIT ?)", (cnt - self.max_artifact_rows,))
        except Exception:
            pass
        return aid

    def list_artifacts(self, kind: Optional[str] = None, limit: int = 20) -> list[dict]:
        try:
            with self.db_lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, kind, topic, level, language, payload, ts FROM forged_artifacts WHERE kind=? ORDER BY ts DESC LIMIT ?",
                    (kind, limit),
                ).fetchall() if kind else conn.execute(
                    "SELECT id, kind, topic, level, language, payload, ts FROM forged_artifacts ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [{"id": r[0], "kind": r[1], "topic": r[2], "level": r[3], "language": r[4], "payload": json.loads(r[5]), "ts": r[6]} for r in rows]
        except Exception:
            return []

    def record_lesson(self, domain: str, language: str, question_sig: str, lesson: str, source: str) -> str:
        lid = uuid.uuid4().hex[:12]
        now = int(time.time())
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        clean_lesson = lesson.strip()[:1000]
        try:
            with self.db_lock, self._connect() as conn:
                existing = conn.execute("SELECT id, weight FROM learned_lessons WHERE question_sig=? AND lesson=?", (question_sig, clean_lesson)).fetchone()
                if existing:
                    lid = existing[0]
                    conn.execute("UPDATE learned_lessons SET weight = weight + 1, ts=? WHERE id=?", (now, lid))
                else:
                    conn.execute("INSERT INTO learned_lessons (id, day, domain, language, question_sig, lesson, source, weight, ts) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)", (lid, day, domain, language, question_sig, clean_lesson, source, now))
                cnt = conn.execute("SELECT COUNT(*) FROM learned_lessons").fetchone()[0]
                if cnt > self.max_memory_rows:
                    conn.execute("DELETE FROM learned_lessons WHERE id IN (SELECT id FROM learned_lessons ORDER BY weight ASC, ts ASC LIMIT ?)", (cnt - self.max_memory_rows,))
            self.telemetry.lessons_learned += 1
        except Exception:
            pass
        return lid

    def record_mistake(self, domain: str, verifier: str, error_msg: str) -> None:
        sig = hashlib.blake2b(f"{domain}|{verifier}|{error_msg[:120]}".encode("utf-8"), digest_size=12).hexdigest()
        now = int(time.time())
        try:
            with self.db_lock, self._connect() as conn:
                conn.execute("INSERT INTO mistake_patterns (sig, domain, verifier, error_msg, count, last_ts) VALUES (?, ?, ?, ?, 1, ?) ON CONFLICT(sig) DO UPDATE SET count = count + 1, last_ts = excluded.last_ts", (sig, domain or "general", verifier or "unknown", error_msg[:300], now))
        except Exception:
            pass

    def teach_topic(self, topic: str, rule_text: str, language: str = "AUTO") -> str:
        tid = uuid.uuid4().hex[:12]
        now = int(time.time())
        try:
            with self.db_lock, self._connect() as conn:
                conn.execute("INSERT OR REPLACE INTO topic_knowledge (id, topic, rule_text, language, ts) VALUES (?, ?, ?, ?, ?)", (tid, topic.strip()[:120], rule_text.strip()[:1200], language.strip()[:32], now))
        except Exception:
            pass
        return tid

    def retrieve_context(self, question: str, language: str = "AUTO", limit: int = 5) -> dict:
        import re
        tokens = [w for w in re.findall(r"[a-zA-Z0-9_]{3,}", question.lower())][:8]
        lessons, rules, mistakes = [], [], []
        try:
            with self.db_lock, self._connect() as conn:
                rows = conn.execute("SELECT domain, lesson, weight FROM learned_lessons ORDER BY weight DESC, ts DESC LIMIT 40").fetchall()
                scored = sorted(((wt + sum(2 for t in tokens if t in les.lower()), dom, les) for dom, les, wt in rows), key=lambda x: x[0], reverse=True)
                lessons = [{"domain": d, "lesson": l} for _, d, l in scored[:limit]]
                for top, rtxt in conn.execute("SELECT topic, rule_text FROM topic_knowledge ORDER BY ts DESC LIMIT 20").fetchall():
                    if any(t in (top + " " + rtxt).lower() for t in tokens) or len(rules) < 2:
                        rules.append({"topic": top, "rule": rtxt})
                        if len(rules) >= 3:
                            break
                mistakes = [{"domain": d, "verifier": v, "error": e, "count": c} for d, v, e, c in conn.execute("SELECT domain, verifier, error_msg, count FROM mistake_patterns ORDER BY count DESC LIMIT 3").fetchall()]
        except Exception:
            pass
        return {"lessons": lessons, "topic_rules": rules, "top_mistakes": mistakes}

    def evolution_report(self) -> dict:
        try:
            with self.db_lock, self._connect() as conn:
                cache_entries, total_hits = conn.execute("SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM cache").fetchone()
                lesson_count = conn.execute("SELECT COUNT(*) FROM learned_lessons").fetchone()[0]
                rule_count = conn.execute("SELECT COUNT(*) FROM topic_knowledge").fetchone()[0]
                artifact_count = conn.execute("SELECT COUNT(*) FROM forged_artifacts").fetchone()[0]
                by_day = conn.execute("SELECT day, COUNT(*) FROM learned_lessons GROUP BY day ORDER BY day DESC LIMIT 14").fetchall()
                top_mistakes = conn.execute("SELECT domain, verifier, error_msg, count FROM mistake_patterns ORDER BY count DESC LIMIT 10").fetchall()
                recent_lessons = conn.execute("SELECT day, domain, language, lesson, weight FROM learned_lessons ORDER BY ts DESC LIMIT 10").fetchall()
                return {
                    "cache": {"entries": int(cache_entries), "total_hits": int(total_hits), "max_rows": self.max_cache_rows},
                    "memory": {"learned_lessons": int(lesson_count), "topic_rules": int(rule_count), "forged_artifacts": int(artifact_count)},
                    "daily_learning": [{"day": d, "lessons": c} for d, c in by_day],
                    "top_mistakes": [{"domain": d, "verifier": v, "error": e, "count": c} for d, v, e, c in top_mistakes],
                    "recent_lessons": [{"day": d, "domain": dom, "lang": lg, "lesson": l, "weight": w} for d, dom, lg, l, w in recent_lessons],
                }
        except Exception:
            return {"cache": {"entries": 0, "total_hits": 0}, "memory": {"learned_lessons": 0, "topic_rules": 0, "forged_artifacts": 0}}
