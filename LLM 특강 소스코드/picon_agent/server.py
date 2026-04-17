"""
PICON External Agent Server — Kim Ha-eun v5
Exposes POST /v1/chat/completions (OpenAI-compatible)

── Approach flags (set via environment variables) ──────────────────────────────
  USE_PRESIM=1      Approach 1 — load presim_memory.json; inject as context seed
  USE_RT_MEMORY=1   Approach 2a — store every answer at runtime; reuse on similar questions
  USE_SEARCH=1      Approach 2b — web-search external fact questions via Serper API

Defaults: all three ON.  Set to 0 to disable individually.

Examples:
  USE_PRESIM=1 USE_RT_MEMORY=0 USE_SEARCH=0 python server.py   # Approach 1 only
  USE_PRESIM=0 USE_RT_MEMORY=1 USE_SEARCH=1 python server.py   # Approach 2 only
  python server.py                                               # Both (all ON)

── Design notes ────────────────────────────────────────────────────────────────
  Presim and Runtime use SEPARATE VectorStores with DIFFERENT thresholds:
    - Presim threshold  : 0.92  (high — presim answers from independent context)
    - Runtime threshold : 0.82  (standard — same-session answers are reliable)
  Presim hit → injected as REFERENCE HINT in system prompt (LLM re-generates
  in current context) rather than returned verbatim (avoids cache poisoning).
  Runtime hit → returned directly (same session, high reliability).
"""

import os, json, time, logging
import numpy as np
import requests
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
OPENAI_API_KEY    = os.environ["OPENAI_API_KEY"]
SERPER_KEY        = os.environ.get("SERPER_API_KEY", "")
LLM_MODEL         = os.environ.get("LLM_MODEL", "gpt-4o")
RT_THRESHOLD      = float(os.environ.get("SIM_THRESHOLD",        "0.82"))  # runtime memory
PRESIM_THRESHOLD  = float(os.environ.get("PRESIM_SIM_THRESHOLD", "0.92"))  # presim (higher)
EMBED_MODEL       = os.environ.get("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

# ── Approach flags ─────────────────────────────────────────────────────────────
USE_PRESIM    = os.environ.get("USE_PRESIM",    "1") == "1"
USE_RT_MEMORY = os.environ.get("USE_RT_MEMORY", "1") == "1"
USE_SEARCH    = os.environ.get("USE_SEARCH",    "1") == "1"
PERSONA_PATH  = os.environ.get(
    "PERSONA_PATH",
    os.path.join(os.path.dirname(__file__), "..", "persona_haeun_v5.txt")
)
PRESIM_PATH   = os.path.join(os.path.dirname(__file__), "presim_memory.json")

client   = OpenAI(api_key=OPENAI_API_KEY)
embedder = SentenceTransformer(EMBED_MODEL)
app      = FastAPI()

with open(os.path.normpath(PERSONA_PATH), encoding="utf-8") as f:
    PERSONA = f.read()

# ── Persona fact chunks (RAG source) ──────────────────────────────────────────
PERSONA_FACTS = [
    # Identity
    "Kim Ha-eun (김하은), born March 8 1993 in Seoul Seongdong-gu. French language specialist, 33 years old. Single, no children, lives alone. No religion.",
    # Home & neighbourhood
    "Lives in one-bedroom 오피스텔 near Hongdae Station (홍대입구역) in Mapo-gu. Gyeongui Line Forest Park (경의선숲길) nearby — linear park on former rail corridor. GS Supermarket for daily needs; Homeplus at Hapjeong for bigger trips.",
    # Transit & commute
    "Commute: Hongik Univ. Station (홍대입구역) serves Line 2, AREX, and Gyeongui-Jungang Line. Usual route: Line 2 direct to City Hall Station (시청역, Lines 1 & 2) → 5-min walk. ~35–40 min total, no transfer needed. Transit card: T-money rechargeable card.",
    # Education — HUFS
    "University: Hankuk University of Foreign Studies (HUFS, 한국외국어대학교), Seoul campus (이문동), Dongdaemun-gu. Major: French Language and Culture (프랑스어학부, 서양어대학). Nearest subway 외대앞역 (Gyeongui-Jungang Line). Seminars in 인문관 room 307. Graduated February 2015.",
    # Education — thesis
    "Thesis: 'Pragmatic Shifts in Korean-French Diplomatic Discourse: A Corpus-Based Analysis'. Supervisor: Prof. Choi Yeon-su (최연수), French Studies dept. (서양어대학 프랑스어학부). Classmate Park Min-seo (박민서), now a simultaneous interpreter.",
    # Paris university
    "Paris study abroad: Université Paris IV – Paris-Sorbonne (now Sorbonne Université after 2017 merger), Sept 2013 – June 2014. Registered under UFR de Langue Française. Main lectures at La Sorbonne, Rue des Écoles, 5th arrondissement. One phonetics elective at Clignancourt annex (18th arr.).",
    # Paris housing & commute
    "Paris housing: studio in 15th arrondissement near Convention station (Métro Line 12). Rent mid-€500/month via CAF subsidy. French roommate Camille (art history) for first ~3 months — key to fluency. Commute: Line 12 Convention → Montparnasse-Bienvenüe → Line 4 → Saint-Michel – Notre-Dame (~25 min). Favorite spot: Café de la Mairie near Place Saint-Sulpice (Fridays).",
    # Samsung C&T employer
    "Current employer: Samsung C&T Corporation (삼성물산㈜), South Korea's largest general trading company, part of Samsung Group. Four business groups: Engineering & Construction, Trading & Investment (T&I), Fashion, Resort. Office in Jung-gu, Seoul, near City Hall Station (시청역, Lines 1 & 2).",
    # Samsung C&T role & team
    "Job: French Language Specialist, Level 3 (대리급). Team: Global Business Support — Europe Desk, within the Trading & Investment (T&I) business group. Europe Desk covers: France, Belgium, Côte d'Ivoire, Morocco, Québec. Manager: Park Sung-won (박성원). Colleague Jung Ye-rin (정예린, German desk), adjacent desks, 11th floor.",
    # Samsung C&T work details
    "Work activities: executive interpretation, contract translation, partner correspondence with European clients. ~1 business trip/year to Paris or Brussels. Joined October 2019; promoted Level 3 in 2022.",
    # Previous job
    "Previous job: junior translator, boutique translation agency in Jongno-gu, Seoul (2015–2019). Mainly legal and technical French documents.",
    # Family
    "Father Kim Jae-ho (김재호): retired middle school history teacher (~30 years, retired 2021). Mother Lee Soo-kyung (이수경): runs 문구점 (stationery shop) in Seongdong-gu. Only child. Parents in Seongdong-gu ~40 min away; visits ~twice/month.",
    # Background
    "Grew up in Seongdong-gu, Seoul. Graduated high school February 2011. Quiet, non-religious household. Chose French deliberately for its literary and diplomatic weight.",
    # Hobbies & lifestyle
    "Hobbies: runs 3–4 km weeknights / 5–6 km weekends on Gyeongui Line Forest Park. Collects indie cafés in Mapo-gu and Yeonnam-dong. Watches French films; reads Annie Ernaux in French. Cooks ratatouille and galettes de sarrasin (learned in Paris). Uses T-money card daily.",
    # Health & finances
    "Health: no chronic conditions, no glasses. Occasional tension headaches from simultaneous interpretation. Finances: rents apartment; saved money last year; does not own property.",
]

# ── VectorStore ────────────────────────────────────────────────────────────────
class VectorStore:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self.facts:  list[dict] = []   # {text, embedding}
        self.memory: list[dict] = []   # {question, answer, embedding}

        log.info("Encoding persona facts …")
        embs = embedder.encode(PERSONA_FACTS, convert_to_numpy=True, show_progress_bar=False)
        for text, emb in zip(PERSONA_FACTS, embs):
            self.facts.append({"text": text, "embedding": emb})

    @staticmethod
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def add_qa(self, question: str, answer: str):
        emb = embedder.encode(question, convert_to_numpy=True)
        self.memory.append({"question": question, "answer": answer, "embedding": emb})

    def recall(self, question: str) -> tuple[Optional[str], float]:
        """Return (answer, similarity) of best match, or (None, 0)."""
        if not self.memory:
            return None, 0.0
        q_emb = embedder.encode(question, convert_to_numpy=True)
        best_sim, best_ans = 0.0, None
        for item in self.memory:
            sim = self._cos(q_emb, item["embedding"])
            if sim > best_sim:
                best_sim, best_ans = sim, item["answer"]
        if best_sim >= self.threshold:
            return best_ans, best_sim
        return None, best_sim

    def retrieve_facts(self, question: str, top_k=3) -> list[str]:
        q_emb = embedder.encode(question, convert_to_numpy=True)
        scored = sorted(self.facts, key=lambda x: self._cos(q_emb, x["embedding"]), reverse=True)
        return [x["text"] for x in scored[:top_k]]

    def load_presim(self, path: str):
        with open(path, encoding="utf-8") as f:
            pairs = json.load(f)
        for p in pairs:
            self.add_qa(p["question"], p["answer"])
        log.info(f"Loaded {len(pairs)} presim Q&A pairs (threshold={self.threshold})")

# Separate stores: presim uses higher threshold to avoid false-positive cache hits
presim_store  = VectorStore(threshold=PRESIM_THRESHOLD)
runtime_store = VectorStore(threshold=RT_THRESHOLD)

if USE_PRESIM and os.path.exists(PRESIM_PATH):
    presim_store.load_presim(PRESIM_PATH)
elif USE_PRESIM:
    log.warning(f"USE_PRESIM=1 but {PRESIM_PATH} not found. Run pre_simulate.py first.")

log.info(f"Modes → USE_PRESIM={USE_PRESIM}(t={PRESIM_THRESHOLD})  USE_RT_MEMORY={USE_RT_MEMORY}(t={RT_THRESHOLD})  USE_SEARCH={USE_SEARCH}")

# ── Web search ─────────────────────────────────────────────────────────────────
EXTERNAL_KEYWORDS = {
    "metro", "subway", "station", "line", "arrondissement", "rue", "street",
    "address", "building", "located", "exist", "sorbonne", "hufs", "samsung",
    "caf", "rer", "convention", "montparnasse", "saint-michel", "place",
    "t-money", "arex", "hongdae", "city hall", "jung-gu", "mapo",
}

def _is_external(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in EXTERNAL_KEYWORDS)

def web_search(query: str, n=3) -> str:
    if not SERPER_KEY:
        return ""
    try:
        r = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
            json={"q": query, "num": n},
            timeout=6,
        )
        items = r.json().get("organic", [])
        return "\n".join(f"{x.get('title','')}: {x.get('snippet','')}" for x in items[:n])
    except Exception as e:
        log.warning(f"Web search error: {e}")
        return ""

# ── OpenAI-compatible schema ───────────────────────────────────────────────────
class Msg(BaseModel):
    role: str
    content: str

class ChatReq(BaseModel):
    model: str = LLM_MODEL
    messages: list[Msg]
    temperature: float = 0.65
    max_tokens: int = 300
    stream: bool = False

# ── Main endpoint ──────────────────────────────────────────────────────────────
@app.post("/v1/chat/completions")
async def chat(req: ChatReq):
    user_msgs = [m for m in req.messages if m.role == "user"]
    if not user_msgs:
        return _resp(req.model, "(no question received)")

    question = user_msgs[-1].content

    # ── 1. [Approach 2a] Runtime memory — direct return (same-session, reliable)
    rt_hint = ""
    if USE_RT_MEMORY:
        rt_ans, rt_sim = runtime_store.recall(question)
        if rt_ans:
            log.info(f"[RT HIT sim={rt_sim:.2f}] {question[:60]}")
            return _resp(req.model, rt_ans)

    # ── 2. [Approach 1] Presim memory — inject as seed hint (not verbatim return)
    #    High threshold (0.92) prevents false positives from out-of-context presim answers.
    #    Injected as reference so LLM adapts it to current conversational context.
    presim_hint = ""
    if USE_PRESIM:
        ps_ans, ps_sim = presim_store.recall(question)
        if ps_ans:
            log.info(f"[PRESIM HINT sim={ps_sim:.2f}] {question[:60]}")
            presim_hint = f"\n\n[MEMORY HINT — answer this question consistently with this reference]\n{ps_ans}"

    # ── 3. Retrieve relevant persona facts (always on) ────────────────────────
    facts = runtime_store.retrieve_facts(question, top_k=3)
    fact_block = "\n".join(f"- {f}" for f in facts)

    # ── 4. [Approach 2b] Web search for external fact questions ──────────────
    search_block = ""
    if USE_SEARCH and _is_external(question) and SERPER_KEY:
        results = web_search(question)
        if results:
            search_block = f"\n\n[WEB SEARCH — use for factual grounding only]\n{results}"
            log.info(f"[WEB SEARCH] {question[:60]}")

    # ── 5. Build system prompt ────────────────────────────────────────────────
    system = (
        PERSONA
        + f"\n\n[RETRIEVED MEMORY — most relevant to this question]\n{fact_block}"
        + presim_hint
        + search_block
    )

    # ── 6. Build LLM message list ─────────────────────────────────────────────
    # Limit history to last 16 messages to prevent timeout on long sessions.                                                            
    # RT_MEMORY already handles consistency for repeated questions.   
    llm_msgs = [{"role": "system", "content": system}]
    for m in req.messages[-16:]:   
        if m.role in ("user", "assistant"):
            llm_msgs.append({"role": m.role, "content": m.content})

    # ── 7. Generate ───────────────────────────────────────────────────────────
    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=llm_msgs,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
    answer = completion.choices[0].message.content.strip()

    # ── 8. [Approach 2a] Store for future consistency ────────────────────────
    if USE_RT_MEMORY:
        runtime_store.add_qa(question, answer)

    return _resp(req.model, answer)

def _resp(model: str, content: str) -> dict:
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    log.info(f"Starting PICON agent server on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
