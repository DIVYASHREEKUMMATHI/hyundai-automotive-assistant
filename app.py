"""Hyundai Automotive Assistant: FastAPI + SQLite + BM25 retrieval over PDF brochures."""
import hashlib, math, os, re, secrets, sqlite3, time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader

DATA = Path(os.getenv("DATA_DIR", "data")); UPLOADS = DATA / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA / "app.db"
ALLOW_SIGNUP = os.getenv("ALLOW_SIGNUP", "true").lower() == "true"
MAX_MB = int(os.getenv("MAX_UPLOAD_MB", "40"))
LLM_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
MODELS = ["alcazar", "creta", "i20", "aura", "venue", "verna", "exter", "tucson", "ioniq 5", "grand i10 nios", "i10", "santro", "kona"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, salt TEXT NOT NULL, pw_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, name TEXT NOT NULL, model TEXT,
  uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT DEFAULT 'processing', pages INTEGER DEFAULT 0, error TEXT, path TEXT);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE, page INTEGER, text TEXT);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""

@contextmanager
def db():
    con = sqlite3.connect(DB_PATH); con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    try:
        yield con; con.commit()
    finally:
        con.close()

with db() as c:
    c.executescript(SCHEMA)

app = FastAPI(title="Hyundai Automotive Assistant")

# ---------- auth ----------
def hash_pw(pw, salt): return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()

class Creds(BaseModel):
    email: str
    password: str

def start_session(res: Response, uid):
    tok = secrets.token_urlsafe(32)
    with db() as c: c.execute("INSERT INTO sessions VALUES(?,?,?)", (tok, uid, time.time() + 7 * 86400))
    res.set_cookie("sid", tok, httponly=True, samesite="lax", max_age=7 * 86400, secure=os.getenv("COOKIE_SECURE", "false") == "true")

def current_user(request: Request):
    tok = request.cookies.get("sid")
    with db() as c:
        r = c.execute("SELECT u.id, u.email FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=? AND s.expires>?", (tok, time.time())).fetchone()
    if not r: raise HTTPException(401, "Not authenticated")
    return dict(r)

@app.post("/api/register")
def register(b: Creds, res: Response):
    if not ALLOW_SIGNUP: raise HTTPException(403, "Sign-up is disabled")
    email = b.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email): raise HTTPException(400, "Enter a valid email address")
    if len(b.password) < 8: raise HTTPException(400, "Password must be at least 8 characters")
    salt = secrets.token_hex(16)
    try:
        with db() as c:
            uid = c.execute("INSERT INTO users(email,salt,pw_hash) VALUES(?,?,?)", (email, salt, hash_pw(b.password, salt))).lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists")
    start_session(res, uid); return {"email": email}

@app.post("/api/login")
def login(b: Creds, res: Response):
    with db() as c: u = c.execute("SELECT * FROM users WHERE email=?", (b.email.strip().lower(),)).fetchone()
    ok = u and secrets.compare_digest(u["pw_hash"], hash_pw(b.password, u["salt"]))
    if not ok: raise HTTPException(401, "Incorrect email or password")
    start_session(res, u["id"]); return {"email": u["email"]}

@app.post("/api/logout")
def logout(request: Request, res: Response):
    with db() as c: c.execute("DELETE FROM sessions WHERE token=?", (request.cookies.get("sid"),))
    res.delete_cookie("sid"); return {"ok": True}

@app.get("/api/me")
def me(u=Depends(current_user)): return u

# ---------- ingestion ----------
def detect_model(name, text):
    hay = (name + " " + text[:6000]).lower().replace("-", " ")
    scores = {m: hay.count(m) * (5 if m in name.lower().replace("-", " ") else 1) for m in MODELS}
    # "i10" is a substring of "grand i10 nios"; prefer the longer name
    if scores["grand i10 nios"]: scores["i10"] = 0
    best = max(scores, key=scores.get)
    return best.title() if scores[best] else "Unknown"

def chunk_page(text, size=110, overlap=25):
    words = text.split(); out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        if i + size >= len(words): break
        i += size - overlap
    return out

def process(doc_id, path, model_hint):
    try:
        reader = PdfReader(path); pages = []
        for n, p in enumerate(reader.pages, 1):
            t = re.sub(r"[ \t]+", " ", (p.extract_text() or "")).strip()
            if t: pages.append((n, t))
        if not pages: raise ValueError("No extractable text found (scanned/image-only PDF). Upload a text-based brochure.")
        with db() as c:
            name = c.execute("SELECT name FROM documents WHERE id=?", (doc_id,)).fetchone()["name"]
            model = model_hint or detect_model(name, " ".join(t for _, t in pages[:4]))
            rows = [(doc_id, n, ch) for n, t in pages for ch in chunk_page(t)]
            c.executemany("INSERT INTO chunks(doc_id,page,text) VALUES(?,?,?)", rows)
            c.execute("UPDATE documents SET status='ready', pages=?, model=? WHERE id=?", (len(reader.pages), model, doc_id))
    except Exception as e:
        with db() as c: c.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(e)[:300], doc_id))

@app.post("/api/documents")
async def upload(bg: BackgroundTasks, file: UploadFile = File(...), model: str = Form(""), u=Depends(current_user)):
    data = await file.read()
    if not data.startswith(b"%PDF"): raise HTTPException(400, "Only PDF files are supported")
    if len(data) > MAX_MB * 1024 * 1024: raise HTTPException(413, f"File exceeds {MAX_MB} MB")
    fname = Path(file.filename or "brochure.pdf").name
    path = UPLOADS / f"{secrets.token_hex(8)}.pdf"; path.write_bytes(data)
    with db() as c:
        did = c.execute("INSERT INTO documents(user_id,name,model,path) VALUES(?,?,?,?)", (u["id"], fname, model.strip().title() or None, str(path))).lastrowid
    bg.add_task(process, did, str(path), model.strip().title() or None)
    return {"id": did, "status": "processing"}

@app.get("/api/documents")
def list_docs(u=Depends(current_user)):
    with db() as c:
        return [dict(r) for r in c.execute("SELECT id,name,model,uploaded_at,status,pages,error FROM documents WHERE user_id=? ORDER BY id DESC", (u["id"],))]

@app.get("/api/documents/{did}/file")
def get_file(did: int, u=Depends(current_user)):
    with db() as c: r = c.execute("SELECT name,path FROM documents WHERE id=? AND user_id=?", (did, u["id"])).fetchone()
    if not r: raise HTTPException(404, "Document not found")
    return FileResponse(r["path"], media_type="application/pdf", filename=r["name"], content_disposition_type="inline")

@app.delete("/api/documents/{did}")
def delete_doc(did: int, u=Depends(current_user)):
    with db() as c:
        r = c.execute("SELECT path FROM documents WHERE id=? AND user_id=?", (did, u["id"])).fetchone()
        if not r: raise HTTPException(404, "Document not found")
        c.execute("DELETE FROM documents WHERE id=?", (did,))
    Path(r["path"]).unlink(missing_ok=True); return {"ok": True}

# ---------- retrieval (BM25) ----------
STOP = set("a an the and or of to in on for with is are was be what which who how do does can i me my we you your it its this that these those about between than from at as by vs versus tell show give list all please compare comparison".split())
VARIANT_HINT = "variant trim petrol diesel manual automatic dct turbo executive prestige platinum signature price"

def tok(s): return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()) if w not in STOP]

def mentioned_models(q):
    ql = q.lower().replace("-", " "); found = [m for m in MODELS if re.search(rf"\b{re.escape(m)}\b", ql)]
    return [m for m in found if not (m == "i10" and "grand i10 nios" in found)]

def bm25_rank(rows, query, k):
    docs = [tok(r["text"]) for r in rows]; N = len(docs) or 1
    avg = sum(map(len, docs)) / N or 1; df = Counter(t for d in docs for t in set(d))
    qt = set(tok(query)); scored = []
    for r, d in zip(rows, docs):
        tf = Counter(d); s = 0.0
        for t in qt:
            if t in tf:
                idf = math.log(1 + (N - df[t] + .5) / (df[t] + .5))
                s += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (.25 + .75 * len(d) / avg))
        if s > 0: scored.append((s, r))
    scored.sort(key=lambda x: -x[0]); return scored[:k]

def retrieve(uid, query, k=8):
    with db() as c:
        rows = [dict(r) for r in c.execute("SELECT c.id,c.page,c.text,d.name doc,d.model,d.id doc_id FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.user_id=? AND d.status='ready'", (uid,))]
    if not rows: return [], []
    q = query + (" " + VARIANT_HINT if re.search(r"variant|trim|grade", query, re.I) else "")
    models = mentioned_models(query); hits = []
    if models:  # model names are handled by per-model filtering, not scoring
        for m in models: q = re.sub(re.escape(m), " ", q, flags=re.I)
    if models:  # guarantee coverage of every vehicle in the question
        for m in models:
            sub = [r for r in rows if (r["model"] or "").lower() == m or m in r["doc"].lower().replace("-", " ")]
            hits += bm25_rank(sub, q, 7)
    else:
        hits = bm25_rank(rows, q, k)
    seen, out = set(), []
    for s, r in sorted(hits, key=lambda x: -x[0]):
        if r["id"] not in seen: seen.add(r["id"]); out.append({**r, "score": round(s, 2)})
    return out, models

SYSTEM = """You are a Hyundai automotive consultant. Answer ONLY from the numbered brochure excerpts provided.
Rules:
- Never invent or recall specifications from memory. If the excerpts do not contain a requested fact, say "The uploaded brochures do not specify this." Do not guess.
- Cite every factual claim with its source tag like [S2]. In tables, cite in the cell or an extra Source column.
- Use Markdown. For comparisons use a table (rows = attributes such as engine, power, torque, transmission, safety, comfort, technology, performance; columns = vehicles/variants). Mark missing cells "Not in brochure".
- For recommendations, ask which needs are unknown, state assumptions, give a primary pick and reasons tied to cited facts, plus trade-offs.
- If a requested vehicle has no uploaded brochure, say so explicitly.
- Be concise and structured."""

class ChatReq(BaseModel):
    message: str
    history: list[dict] = []

@app.post("/api/chat")
async def chat(b: ChatReq, u=Depends(current_user)):
    q = b.message.strip()
    if not q: raise HTTPException(400, "Message is empty")
    ctx_q = q if len(q.split()) > 4 else " ".join([m["content"] for m in b.history[-4:] if m.get("role") == "user"] + [q])
    hits, models = retrieve(u["id"], ctx_q)
    with db() as c: have = {(r["model"] or "").lower() for r in c.execute("SELECT model FROM documents WHERE user_id=? AND status='ready'", (u["id"],))}
    missing = [m.title() for m in models if m not in have]
    if not hits or hits[0]["score"] < 0.05:
        return {"answer": "The uploaded brochures do not contain information that answers this. Try uploading the relevant brochure in **Documents**, or rephrase with a model or feature name.", "sources": [], "grounded": False}
    sources = [{"tag": f"S{i+1}", "doc": h["doc"], "model": h["model"], "page": h["page"], "doc_id": h["doc_id"], "snippet": h["text"][:380]} for i, h in enumerate(hits[:14])]
    key = os.getenv("ANTHROPIC_API_KEY")
    note = (f"\n\n> No brochure is uploaded for **{', '.join(missing)}**, so it is not covered below." if missing else "")
    if not key:
        body = "\n\n".join(f"**[{s['tag']}] {s['doc']}, p.{s['page']}**\n> {s['snippet']}" for s in sources[:6])
        return {"answer": "Set `ANTHROPIC_API_KEY` to enable synthesized answers and comparison tables. Most relevant brochure passages:\n\n" + body + note, "sources": sources, "grounded": True}
    ctx = "\n\n".join(f"[{s['tag']}] ({s['doc']}, model {s['model']}, page {s['page']})\n{h['text']}" for s, h in zip(sources, hits))
    msgs = [m for m in b.history[-6:] if m.get("role") in ("user", "assistant")] + [{"role": "user", "content": f"Brochure excerpts:\n{ctx}\n\n" + (f"Note: no brochure uploaded for {', '.join(missing)}.\n\n" if missing else "") + f"Customer question: {q}"}]
    try:
        async with httpx.AsyncClient(timeout=90) as cl:
            r = await cl.post("https://api.anthropic.com/v1/messages", headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                              json={"model": LLM_MODEL, "max_tokens": 1800, "temperature": 0, "system": SYSTEM, "messages": msgs})
        r.raise_for_status(); text = "".join(p.get("text", "") for p in r.json()["content"])
    except Exception as e:
        raise HTTPException(502, f"The language model request failed: {type(e).__name__}")
    used = {m for m in re.findall(r"\[S(\d+)\]", text)}
    return {"answer": text + note, "sources": [s for s in sources if s["tag"][1:] in used] or sources[:5], "grounded": True}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
