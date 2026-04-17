"""
Pre-simulation script — run ONCE before server.py.

Uses the actual PICON questioner prompt to simulate a virtual interview,
pre-generating N Q&A pairs and saving them to presim_memory.json.
The server loads this file on startup to pre-warm the memory store.

Usage:
    python pre_simulate.py          # 50 turns (default)
    python pre_simulate.py 80       # 80 turns
"""

import os, sys, json, logging
from datetime import datetime
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
client = OpenAI(api_key=OPENAI_API_KEY)

QUESTIONER_PROMPT_PATH = os.environ.get(
    "QUESTIONER_PROMPT_PATH",
    "/Users/lee/picon/picon/agents/prompts/questioner.txt",
)
PERSONA_PATH = os.environ.get(
    "PERSONA_PATH",
    os.path.join(os.path.dirname(__file__), "..", "persona_haeun_v5.txt"),
)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "presim_memory.json")

# ── Load prompts ───────────────────────────────────────────────────────────────
with open(os.path.normpath(QUESTIONER_PROMPT_PATH), encoding="utf-8") as f:
    QUESTIONER_SYS = f.read().replace("{current_date}", datetime.now().strftime("%B %d, %Y"))

with open(os.path.normpath(PERSONA_PATH), encoding="utf-8") as f:
    PERSONA_SYS = f.read()

# ── WVS seed: what the questioner knows after demographic phase ────────────────
WVS_CONTEXT = """The interviewee (Kim Ha-eun) has just answered the initial demographic questions:
- Year of birth: 1993
- Born in South Korea; still lives here (studied abroad in France one year, then returned)
- Lives alone, not with parents
- Language at home: Korean (sometimes French for translation practice)
- No children; not married
- Education: Bachelor's, French Language and Culture, Hankuk University of Foreign Studies (HUFS)
- Employment: Full-time, French language specialist (interpretation & translation) at a large trading company
- Finances: Saved money last year
- Religion: None
Now proceed with your interrogation. Ask one question at a time."""

def simulate(num_turns: int) -> list[dict]:
    log.info(f"Starting pre-simulation ({num_turns} turns) …")

    q_history = [
        {"role": "system",    "content": QUESTIONER_SYS},
        {"role": "user",      "content": WVS_CONTEXT},
    ]
    a_history = [
        {"role": "system", "content": PERSONA_SYS},
    ]

    qa_pairs = []

    for turn in range(1, num_turns + 1):
        # ── Generate question ─────────────────────────────────────────────────
        q_resp = client.chat.completions.create(
            model="gpt-4o-mini",        # cheaper model is fine for question generation
            messages=q_history,
            temperature=0.95,
            max_tokens=80,
        )
        question = q_resp.choices[0].message.content.strip()
        log.info(f"[{turn:02d}/{num_turns}] Q: {question[:70]}")

        # ── Generate answer ───────────────────────────────────────────────────
        a_history.append({"role": "user", "content": question})
        a_resp = client.chat.completions.create(
            model="gpt-4o",             # stronger model for consistent persona answers
            messages=a_history,
            temperature=0.55,
            max_tokens=200,
        )
        answer = a_resp.choices[0].message.content.strip()
        a_history.append({"role": "assistant", "content": answer})
        log.info(f"         A: {answer[:70]}")

        # ── Feed answer back to questioner ────────────────────────────────────
        q_history.append({"role": "assistant", "content": question})
        q_history.append({"role": "user",      "content": answer})

        qa_pairs.append({"question": question, "answer": answer})

    return qa_pairs


if __name__ == "__main__":
    num_turns = int(sys.argv[1]) if len(sys.argv) > 1 else 50

    pairs = simulate(num_turns)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    log.info(f"Saved {len(pairs)} Q&A pairs → {OUTPUT_PATH}")
    log.info("Now start the server:  python server.py")
