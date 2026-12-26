import asyncio, hashlib, json, math, os, re, sqlite3, time
from functools import lru_cache
import sympy as sp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=API_KEY) if API_KEY else None
MODEL_ID = "gemini-3.5-flash-lite"
DB_PATH = os.environ.get("CSIR_CACHE_DB", "csir_cache.sqlite3")
FAIL_LOG = os.environ.get("CSIR_FAIL_LOG", "sympy_failures.jsonl")
AI_SEMAPHORE = asyncio.Semaphore(4)

EXAM_RULES = {
    "A": {"pos": 2.0, "neg": -0.5, "label": "Part A (15/20)"},
    "B": {"pos": 3.0, "neg": -0.75, "label": "Part B (25/40)"},
    "C": {"pos": 4.75, "neg": 0.0, "label": "Part C (20/60)"},
}

RESERVED_LOCALS = {"pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo, "inf": sp.oo, "I": sp.I}
FUNCS = frozenset({"sin","cos","tan","cot","sec","csc","asin","acos","atan","sinh","cosh","tanh","exp","log","sqrt","Abs"})
TOKEN_RE = re.compile(r"\b[a-zA-Z_]\w*\b")

@lru_cache(maxsize=4096)
def parse_math(expr_str: str):
    cleaned = re.sub(r"\blambda\b", "lam", expr_str.replace("^", "**").strip())
    locals_map = dict(RESERVED_LOCALS)
    for tok in set(TOKEN_RE.findall(cleaned)):
        if tok not in FUNCS and tok not in locals_map:
            locals_map[tok] = sp.Symbol(tok)
    return sp.sympify(cleaned, locals=locals_map)

def verify_claim(verifier: str, payload: dict) -> dict:
    try:
        if verifier == "limit":
            v = parse_math(payload.get("var") or "x")
            pt = parse_math(payload.get("point") or "0")
            c = sp.limit(parse_math(payload["lhs"]), v, pt, dir=payload.get("dir") or "+-")
            return {"ok": bool(sp.simplify(c - parse_math(payload["rhs"])) == 0 or c == parse_math(payload["rhs"])), "computed": str(c)}
        if verifier == "derivative":
            v = parse_math(payload.get("var") or "x")
            order = int(payload.get("order") if payload.get("order") is not None else 1)
            c = sp.diff(parse_math(payload["lhs"]), v, order)
            return {"ok": bool(sp.simplify(c - parse_math(payload["rhs"])) == 0), "computed": str(c)}
        if verifier == "eigen":
            M = sp.Matrix(payload["matrix"])
            actual = {sp.simplify(k): v for k, v in M.eigenvals().items()}
            claimed = {}
            for item in payload.get("eigenvalues", []):
                val = sp.simplify(parse_math(str(item)))
                claimed[val] = claimed.get(val, 0) + 1
            return {"ok": actual == claimed, "actual": str(actual)}
        if verifier == "mod":
            m = int(sp.Integer(parse_math(str(payload["modulus"]))))
            return {"ok": int(sp.Integer(parse_math(payload["lhs"])) % m) == int(sp.Integer(parse_math(payload["rhs"])) % m)}
        if verifier == "numeric":
            tol = float(payload.get("tol") or 1e-6)
            a, b = complex(sp.N(parse_math(payload["lhs"]))), complex(sp.N(parse_math(payload["rhs"])))
            return {"ok": bool(math.isfinite(a.real) and abs(a - b) <= tol), "computed": str(a)}
        diff = sp.simplify(parse_math(payload["lhs"]) - parse_math(payload["rhs"]))
        return {"ok": bool(diff == 0), "residual": str(diff)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

class SQLiteCache:
    def __init__(self, path: str):
        self.path = path
        with sqlite3.connect(self.path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, ts INTEGER, payload TEXT)")
    def get(self, k: str):
        with sqlite3.connect(self.path) as conn:
            r = conn.execute("SELECT payload FROM cache WHERE k=?", (k,)).fetchone()
            return json.loads(r[0]) if r else None
    def set(self, k: str, v: dict):
        with sqlite3.connect(self.path) as conn:
            conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (k, int(time.time()), json.dumps(v)))

CACHE = SQLiteCache(DB_PATH)
AGENT_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "part": types.Schema(type=types.Type.STRING), "unit": types.Schema(type=types.Type.STRING),
        "verifier": types.Schema(type=types.Type.STRING), "shortcut": types.Schema(type=types.Type.STRING),
        "counterexample_or_edge": types.Schema(type=types.Type.STRING), "explanation": types.Schema(type=types.Type.STRING),
        "latex_summary": types.Schema(type=types.Type.STRING), "final_answer": types.Schema(type=types.Type.STRING),
        "lhs": types.Schema(type=types.Type.STRING), "rhs": types.Schema(type=types.Type.STRING),
        "var": types.Schema(type=types.Type.STRING), "point": types.Schema(type=types.Type.STRING),
        "order": types.Schema(type=types.Type.INTEGER), "modulus": types.Schema(type=types.Type.STRING),
        "matrix": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.NUMBER))),
        "eigenvalues": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
    },
    required=["part","unit","verifier","shortcut","counterexample_or_edge","explanation","latex_summary","final_answer","lhs","rhs"],
)
GEN_CFG = types.GenerateContentConfig(
    system_instruction="CSIR NET Math (704) solver. Strict JSON, SymPy syntax. Derivative: original in lhs, order-th in rhs.",
    response_mime_type="application/json", response_schema=AGENT_SCHEMA, temperature=0,
)

class SolveReq(BaseModel):
    question: str = Field(..., min_length=3, max_length=2500)
    part_hint: str = "AUTO"

app = FastAPI(title="CSIR NET 704 API")
app.add_middleware(GZipMiddleware, minimum_size=500)

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_ID}

@app.post("/api/solve")
async def api_solve(req: SolveReq):
    if not client:
        raise HTTPException(503, "Set GEMINI_API_KEY")
    key = hashlib.blake2b(f"{req.part_hint}|{' '.join(req.question.lower().split())}".encode(), digest_size=16).hexdigest()
    if (hit := CACHE.get(key)):
        return {"cached": True, **hit}
    async with AI_SEMAPHORE:
        resp = await client.aio.models.generate_content(model=MODEL_ID, contents=req.question, config=GEN_CFG)
    data = json.loads(resp.text)
    check = await asyncio.to_thread(verify_claim, data["verifier"], data)
    out = {"status": "verified" if check.get("ok") else "unverified", "data": data, "check": check}
    if check.get("ok"):
        CACHE.set(key, out)
    return {"cached": False, **out}
