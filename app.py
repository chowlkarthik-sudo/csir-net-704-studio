import asyncio
import hashlib
import hmac
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from google import genai
from google.genai import types

from math_engine import EXAM_RULES, log_failure, verify_claim
from memory_store import AgentMemoryStore, RateLimiter, Telemetry
from schemas import (
    FORGE_PROBLEM_CFG,
    FORGE_THEOREM_CFG,
    GEN_CFG,
    BatchSolveReq,
    CreateProblemReq,
    CreateTheoremReq,
    FeedbackReq,
    ScoreReq,
    SolveReq,
    TeachReq,
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"

API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()
APP_CLIENT_KEY = os.environ.get("APP_CLIENT_KEY", "").strip()
ENFORCE_CLIENT_KEY = os.environ.get("ENFORCE_CLIENT_KEY", "1") == "1"
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]

client = genai.Client(api_key=API_KEY) if API_KEY else None
PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
FALLBACK_MODELS = [m.strip() for m in os.environ.get("GEMINI_FALLBACK_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite").split(",") if m.strip()]
MODEL_CHAIN = list(dict.fromkeys([PRIMARY_MODEL, *FALLBACK_MODELS]))

DB_PATH = os.environ.get("CSIR_CACHE_DB", str(BASE_DIR / "math_cache.sqlite3"))
FAIL_LOG = os.environ.get("CSIR_FAIL_LOG", str(BASE_DIR / "sympy_failures.jsonl"))

AI_SEMAPHORE = asyncio.Semaphore(4)
VERIFY_TIMEOUT_SEC = float(os.environ.get("VERIFY_TIMEOUT_SEC", "8.0"))
GEMINI_TIMEOUT_SEC = float(os.environ.get("GEMINI_TIMEOUT_SEC", "45.0"))
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "30"))
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", "131072"))
MAX_MATRIX_DIM = int(os.environ.get("MAX_MATRIX_DIM", "8"))
ENABLE_SELF_REPAIR = os.environ.get("ENABLE_SELF_REPAIR", "1") == "1"
SCRAPER_UA_RE = re.compile(r"(curl|wget|python-requests|httpx|aiohttp|scrapy|go-http-client)", re.I)

METRICS = Telemetry()
RATE_LIMITER = RateLimiter(RATE_LIMIT_PER_MIN)
STORE = AgentMemoryStore(DB_PATH, METRICS)
IN_FLIGHT: dict[str, asyncio.Future] = {}
IN_FLIGHT_LOCK = asyncio.Lock()


def _safe_eq(a: Optional[str], b: str) -> bool:
    return bool(a and b and hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8")))


def _client_ip(request: Request) -> str:
    for h in ("CF-Connecting-IP", "True-Client-IP", "X-Real-IP"):
        if v := request.headers.get(h):
            return v.strip()
    if xff := request.headers.get("X-Forwarded-For"):
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _origin_allowed(request: Request) -> bool:
    if not ALLOWED_ORIGINS:
        return True
    origin = (request.headers.get("Origin") or "").strip()
    referer = (request.headers.get("Referer") or "").strip()
    if origin and origin not in ALLOWED_ORIGINS:
        return False
    if referer and not any(referer.startswith(o) for o in ALLOWED_ORIGINS):
        return False
    return True


def _extract_json_obj(raw: str) -> dict:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    s, e = txt.find("{"), txt.rfind("}")
    if s != -1 and e != -1 and e > s:
        txt = txt[s:e + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def _require_admin(token: Optional[str]) -> None:
    if ADMIN_TOKEN and not _safe_eq(token, ADMIN_TOKEN):
        raise HTTPException(status_code=403, detail="Admin authorization required")


def _require_client_key(request: Request) -> None:
    if ENFORCE_CLIENT_KEY and APP_CLIENT_KEY and not _safe_eq(request.headers.get("X-App-Key"), APP_CLIENT_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing client key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    STORE.evolution_report()
    yield


app = FastAPI(title="Apex Omni-Math Studio", version="13.0.0", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-App-Key", "X-Admin-Token", "X-Request-ID"])


@app.middleware("http")
async def security_mw(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    clen = request.headers.get("Content-Length")
    if clen and clen.isdigit() and int(clen) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413, content={"detail": "Payload too large"}, headers={"X-Request-ID": req_id})
    ua = request.headers.get("User-Agent") or ""
    if request.url.path.startswith("/api/") and SCRAPER_UA_RE.search(ua):
        METRICS.blocked_requests += 1
        return JSONResponse(status_code=403, content={"detail": "Automated client blocked"}, headers={"X-Request-ID": req_id})
    if request.url.path.startswith("/api/") and not _origin_allowed(request):
        METRICS.blocked_requests += 1
        return JSONResponse(status_code=403, content={"detail": "Origin not allowed"}, headers={"X-Request-ID": req_id})
    if request.url.path.startswith("/api/"):
        METRICS.requests += 1
        if not RATE_LIMITER.allow(_client_ip(request)):
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"}, headers={"X-Request-ID": req_id, "Retry-After": "60"})
    try:
        resp = await call_next(request)
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers={"X-Request-ID": req_id})
    except Exception as exc:
        log_failure(FAIL_LOG, {"path": str(request.url.path), "error": f"{type(exc).__name__}: {exc}"})
        return JSONResponse(status_code=500, content={"detail": "Internal server error"}, headers={"X-Request-ID": req_id})
    resp.headers.update({"X-Request-ID": req_id, "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "strict-origin-when-cross-origin"})
    return resp


@app.get("/", response_class=HTMLResponse)
def home():
    if INDEX_FILE.exists():
        return FileResponse(INDEX_FILE, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})
    return HTMLResponse("<h2>Apex Omni-Math Studio v13.0 is Live</h2>", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"ok": True, "version": "13.0.0", "api_key_configured": bool(API_KEY), "client_key_enforced": bool(ENFORCE_CLIENT_KEY and APP_CLIENT_KEY), "cors_locked": bool(ALLOWED_ORIGINS), "ui_present": INDEX_FILE.exists()}


@app.get("/metrics")
def metrics(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    rep = STORE.evolution_report()
    return {"telemetry": METRICS.snapshot(), "cache": rep["cache"], "memory": rep["memory"]}


@app.get("/api/agent/evolution")
def agent_evolution(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return STORE.evolution_report()


@app.get("/api/artifacts")
def get_artifacts(kind: Optional[str] = Query(default=None), limit: int = Query(default=20, ge=1, le=100), x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return {"artifacts": STORE.list_artifacts(kind=kind if kind in {"problem", "theorem"} else None, limit=limit)}


@app.post("/api/agent/teach")
def teach_agent(req: TeachReq, x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return {"ok": True, "rule_id": STORE.teach_topic(req.topic, req.rule_text, req.language)}


@app.post("/api/cache/clear")
def clear_cache(x_admin_token: Optional[str] = Header(default=None)):
    _require_admin(x_admin_token)
    return {"cleared": STORE.clear_cache()}


@app.post("/api/feedback")
def submit_feedback(req: FeedbackReq, request: Request):
    _require_client_key(request)
    q_sig = hashlib.blake2b(" ".join(req.question.lower().split()).encode("utf-8"), digest_size=12).hexdigest()
    lesson = req.user_correction.strip() or (f"Verified '{req.question[:120]}'" if req.rating == "up" else f"Flagged '{req.question[:120]}'; check assumptions.")
    lid = STORE.record_lesson(req.domain, req.language, q_sig, lesson, source=f"feedback:{req.rating}")
    invalidated = STORE.invalidate_cache_for_sig(q_sig) if (req.rating == "down" or req.user_correction.strip()) else 0
    return {"ok": True, "lesson_id": lid, "cache_invalidated": invalidated}


@app.post("/api/score")
def calc_score(req: ScoreReq, request: Request):
    _require_client_key(request)
    a = req.part_a_correct * EXAM_RULES["A"]["pos"] + req.part_a_wrong * EXAM_RULES["A"]["neg"]
    b = req.part_b_correct * EXAM_RULES["B"]["pos"] + req.part_b_wrong * EXAM_RULES["B"]["neg"]
    c = req.part_c_correct * EXAM_RULES["C"]["pos"] + req.part_c_wrong * EXAM_RULES["C"]["neg"]
    return {"part_a": round(a, 2), "part_b": round(b, 2), "part_c": round(c, 2), "total": round(a + b + c, 2)}


async def _call_gemini(prompt: str, cfg: types.GenerateContentConfig):
    if not client:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")
    t0, last_exc, fo = time.perf_counter(), None, 0
    for idx, model_name in enumerate(MODEL_CHAIN):
        try:
            async with AI_SEMAPHORE:
                resp = await asyncio.wait_for(client.aio.models.generate_content(model=model_name, contents=prompt, config=cfg), timeout=GEMINI_TIMEOUT_SEC)
            return _extract_json_obj(resp.text or "{}"), round((time.perf_counter() - t0) * 1000, 1), model_name, fo
        except Exception as exc:
            last_exc = exc
            if idx < len(MODEL_CHAIN) - 1:
                fo += 1
                METRICS.failovers += 1
    raise HTTPException(status_code=502, detail=f"Gemini API error: {type(last_exc).__name__}")


def _build_prompt(req: SolveReq, ctx: dict) -> str:
    tags = [t for t in (req.part_hint if req.part_hint != "AUTO" else "", f"Level:{req.level}" if req.level != "AUTO" else "", f"Lang:{req.language.upper()}" if req.language.upper() != "AUTO" else "") if t]
    mem = []
    if ctx.get("lessons"):
        mem.append("Lessons: " + "; ".join(x["lesson"] for x in ctx["lessons"]))
    if ctx.get("topic_rules"):
        mem.append("Rules: " + "; ".join(f"{x['topic']}:{x['rule']}" for x in ctx["topic_rules"]))
    return f"{'[' + ' | '.join(tags) + '] ' if tags else ''}{req.question}" + (f"\n[AGENT_MEMORY] {' | '.join(mem)}" if mem else "")


async def _solve_single(req: SolveReq) -> dict:
    norm_q = " ".join(req.question.lower().split())
    q_sig = hashlib.blake2b(norm_q.encode("utf-8"), digest_size=12).hexdigest()
    lang = (req.language or "AUTO").strip().upper()
    key = hashlib.blake2b(f"v13|{req.part_hint}|{req.level}|{lang}|{norm_q}".encode("utf-8"), digest_size=16).hexdigest()
    if hit := STORE.get_cache(key):
        METRICS.cache_hits += 1
        return {"cached": True, "coalesced": False, **hit}
    async with IN_FLIGHT_LOCK:
        fut = IN_FLIGHT.get(key)
        owner = fut is None
        if owner:
            fut = asyncio.get_running_loop().create_future()
            IN_FLIGHT[key] = fut
    if not owner:
        METRICS.coalesced_hits += 1
        return {"cached": False, "coalesced": True, **(await asyncio.shield(fut))}
    try:
        t0 = time.perf_counter()
        prompt = _build_prompt(req, STORE.retrieve_context(req.question, lang))
        data, gms, model_used, fo = await _call_gemini(prompt, GEN_CFG)
        check = await asyncio.wait_for(asyncio.to_thread(verify_claim, data.get("verifier", ""), data, FAIL_LOG, MAX_MATRIX_DIM), timeout=VERIFY_TIMEOUT_SEC)
        attempts = 1
        if not check.get("ok"):
            STORE.record_mistake(data.get("domain", ""), data.get("verifier", ""), str(check.get("error", "")))
            if ENABLE_SELF_REPAIR:
                METRICS.repairs += 1
                data, rms, model_used, rfo = await _call_gemini(f"{prompt}\n[SELF-REPAIR] Fix: {check}", GEN_CFG)
                gms, fo, attempts = round(gms + rms, 1), fo + rfo, 2
                check = await asyncio.wait_for(asyncio.to_thread(verify_claim, data.get("verifier", ""), data, FAIL_LOG, MAX_MATRIX_DIM), timeout=VERIFY_TIMEOUT_SEC)
        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        METRICS.record_latency(total_ms)
        ok = bool(check.get("ok"))
        if ok:
            METRICS.verify_ok += 1
            if takeaway := str(data.get("learned_takeaway") or "").strip():
                STORE.record_lesson(data.get("domain", "general"), data.get("detected_language", lang), q_sig, takeaway, "auto_verified")
        else:
            METRICS.verify_fail += 1
        out = {"status": "verified" if ok else "unverified", "model_used": model_used, "failovers": fo, "verification_attempts": attempts, "timing_ms": {"gemini": gms, "total": total_ms}, "data": data, "check": check}
        if ok:
            STORE.set_cache(key, q_sig, out)
        if not fut.done():
            fut.set_result(out)
        return {"cached": False, "coalesced": False, **out}
    except Exception as exc:
        if not fut.done():
            fut.set_exception(exc)
        raise
    finally:
        async with IN_FLIGHT_LOCK:
            if IN_FLIGHT.get(key) is fut:
                IN_FLIGHT.pop(key, None)


@app.post("/api/solve")
async def api_solve(req: SolveReq, request: Request):
    _require_client_key(request)
    return JSONResponse(content=await _solve_single(req), headers={"Cache-Control": "no-store"})


@app.post("/api/create/problem")
async def api_create_problem(req: CreateProblemReq, request: Request):
    _require_client_key(request)
    data, gms, model_used, fo = await _call_gemini(f"Topic:{req.topic}|Level:{req.level}|Format:{req.format}|Lang:{req.language.upper()}", FORGE_PROBLEM_CFG)
    check = await asyncio.to_thread(verify_claim, data.get("verifier", "proof"), data, FAIL_LOG, MAX_MATRIX_DIM)
    METRICS.problems_forged += 1
    aid = STORE.save_artifact("problem", req.topic, req.level, req.language.upper(), {"data": data, "check": check})
    return {"artifact_id": aid, "model_used": model_used, "failovers": fo, "timing_ms": {"gemini": gms}, "verified": bool(check.get("ok")), "data": data, "check": check}


@app.post("/api/create/theorem")
async def api_create_theorem(req: CreateTheoremReq, request: Request):
    _require_client_key(request)
    data, gms, model_used, fo = await _call_gemini(f"Domain:{req.domain}|Level:{req.level}|Lang:{req.language.upper()}\nContext:{req.inspiration}", FORGE_THEOREM_CFG)
    rigor = float(data.get("rigor_score") or 0.0)
    METRICS.theorems_forged += 1
    aid = STORE.save_artifact("theorem", req.domain, req.level, req.language.upper(), data)
    return {"artifact_id": aid, "model_used": model_used, "failovers": fo, "timing_ms": {"gemini": gms}, "proof_audit_passed": bool(rigor >= 0.7 and len(data.get("proof_steps") or []) >= 2), "data": data}


@app.post("/api/solve/stream")
async def api_solve_stream(req: SolveReq, request: Request):
    _require_client_key(request)
    async def gen():
        yield f"data: {json.dumps({'stage': 'auditing'})}\n\n"
        try:
            yield f"data: {json.dumps({'stage': 'complete', 'result': await _solve_single(req)}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'stage': 'error', 'detail': type(exc).__name__})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@app.post("/api/batch-solve")
async def api_batch_solve(req: BatchSolveReq, request: Request):
    _require_client_key(request)
    res = await asyncio.gather(*[_solve_single(x) for x in req.items], return_exceptions=True)
    return {"count": len(res), "results": [{"error": type(r).__name__} if isinstance(r, Exception) else r for r in res]}
