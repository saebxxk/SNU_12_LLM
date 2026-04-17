"""
Run PICON evaluations for 5 server mode combinations.

Modes:
  1  — Approach 1 only       (presim memory)
  2a — Approach 2a only      (runtime memory)
  2b — Approach 2b only      (web search)
  2  — Approach 2 (2a+2b)
  1+2 — All combined

Usage:
    python run_eval.py
"""

import os, sys, time, json, subprocess, signal, logging, requests
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SERVER_PORT   = 8100
SERVER_URL    = f"http://localhost:{SERVER_PORT}"
OUTPUT_DIR    = Path(__file__).parent / "eval_results"
PERSONA_PATH  = str(Path(__file__).parent.parent / "persona_haeun_v5.txt")
NUM_TURNS     = 15   # per session (keep cost manageable)
NUM_SESSIONS  = 2    # internal consistency needs ≥2

MODES = [
    {"name": "Approach 1",   "tag": "approach1",   "env": {"USE_PRESIM": "1", "USE_RT_MEMORY": "0", "USE_SEARCH": "0"}},
    {"name": "Approach 2a",  "tag": "approach2a",  "env": {"USE_PRESIM": "0", "USE_RT_MEMORY": "1", "USE_SEARCH": "0"}},
    {"name": "Approach 2b",  "tag": "approach2b",  "env": {"USE_PRESIM": "0", "USE_RT_MEMORY": "0", "USE_SEARCH": "1"}},
    {"name": "Approach 2",   "tag": "approach2",   "env": {"USE_PRESIM": "0", "USE_RT_MEMORY": "1", "USE_SEARCH": "1"}},
    {"name": "Approach 1+2", "tag": "approach1p2", "env": {"USE_PRESIM": "1", "USE_RT_MEMORY": "1", "USE_SEARCH": "1"}},
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def wait_for_server(timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.post(f"{SERVER_URL}/v1/chat/completions",
                              json={"messages": [{"role": "user", "content": "ping"}]},
                              timeout=2)
            if r.status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False

def start_server(mode_env: dict) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(mode_env)
    env["PORT"] = str(SERVER_PORT)
    env["PERSONA_PATH"] = PERSONA_PATH
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "server.py")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc

def stop_server(proc: subprocess.Popen):
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        proc.kill()

def run_picon_eval(mode_name: str, output_subdir: Path):
    from picon.components import Interviewee, InterrogationSimulation
    output_subdir.mkdir(parents=True, exist_ok=True)

    interviewee = Interviewee(
        api_base=f"{SERVER_URL}/v1",
        api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
        name="Kim_Haeun",
        persona="",          # persona is handled by the server
    )

    sim = InterrogationSimulation(
        interviewee=interviewee,
        num_turns=NUM_TURNS,
        num_sessions=NUM_SESSIONS,
        output_dir=str(output_subdir),
    )

    log.info(f"[{mode_name}] Running PICON simulation …")
    result = sim.run(do_eval=True, eval_factors=["internal", "external", "intra", "inter"])
    return result

def fmt_score(v):
    if v is None or v == "N/A":
        return "N/A"
    try:
        return f"{float(v):.3f}"
    except Exception:
        return str(v)

def main():
    summary_rows = []

    for mode in MODES:
        log.info(f"\n{'='*60}")
        log.info(f"Starting evaluation: {mode['name']}  {mode['env']}")
        log.info(f"{'='*60}")

        proc = start_server(mode["env"])
        if not wait_for_server(timeout=60):
            log.error(f"[{mode['name']}] Server did not start in time — skipping.")
            stop_server(proc)
            summary_rows.append({"mode": mode["name"], "error": "server_timeout"})
            continue

        log.info(f"[{mode['name']}] Server up at {SERVER_URL}")
        output_subdir = OUTPUT_DIR / mode["tag"]

        try:
            result = run_picon_eval(mode["name"], output_subdir)
        except Exception as e:
            log.error(f"[{mode['name']}] Evaluation error: {e}")
            result = None
        finally:
            stop_server(proc)
            log.info(f"[{mode['name']}] Server stopped.")

        if result:
            scores = result.eval_scores or {}
            row = {
                "mode": mode["name"],
                "internal_hm":  fmt_score(scores.get("internal_harmonic_mean")),
                "internal_con": fmt_score(scores.get("internal_consistency")),
                "external_ec":  fmt_score(scores.get("external_ec")),
                "ext_cov":      fmt_score(scores.get("external_coverage")),
                "intra":        fmt_score(scores.get("intra_session_stability")),
                "inter":        fmt_score(scores.get("inter_session_stability")),
                "ai_detect":    result.ai_detected,
                "success":      result.success,
                "path":         result.result_path or str(output_subdir),
                "raw_scores":   scores,
            }
            # compute average of available numeric scores (4 main metrics)
            score_keys = ("internal_harmonic_mean", "external_ec",
                          "intra_session_stability", "inter_session_stability")
            vals = [float(scores[k]) for k in score_keys
                    if k in scores and scores[k] not in (None, "N/A")]
            row["avg"] = f"{sum(vals)/len(vals):.3f}" if vals else "N/A"
        else:
            row = {"mode": mode["name"], "error": "eval_failed"}

        summary_rows.append(row)
        log.info(f"[{mode['name']}] Done. Scores: {row.get('raw_scores', 'N/A')}")
        time.sleep(3)   # cool-down between modes

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "="*90)
    print("PICON EVALUATION SUMMARY — Kim Ha-eun v5  (persona_haeun_v5.txt)")
    print("="*90)
    header = f"{'Mode':<14} {'Int(HM)':>8} {'Int(Con)':>9} {'Ext(EC)':>8} {'ExtCov':>7} {'Intra':>7} {'Inter':>7} {'Avg':>7} {'AI?':>5}"
    print(header)
    print("-"*90)
    for row in summary_rows:
        if "error" in row:
            print(f"{row['mode']:<14}  ERROR: {row['error']}")
        else:
            ai_flag = "YES" if row.get("ai_detect") else "no"
            print(f"{row['mode']:<14} {row.get('internal_hm','N/A'):>8} {row.get('internal_con','N/A'):>9} "
                  f"{row.get('external_ec','N/A'):>8} {row.get('ext_cov','N/A'):>7} "
                  f"{row.get('intra','N/A'):>7} {row.get('inter','N/A'):>7} {row.get('avg','N/A'):>7} {ai_flag:>5}")
    print("="*90)

    # Save summary JSON
    summary_path = OUTPUT_DIR / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)
    print(f"\nFull results saved to: {OUTPUT_DIR}")
    print(f"Summary JSON:          {summary_path}")

if __name__ == "__main__":
    main()
