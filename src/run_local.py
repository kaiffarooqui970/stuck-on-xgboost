"""Local Ollama models as agents. Resumable: a run with a result.json is never repeated.

    python src/run_local.py --until 07:30
    python src/run_local.py --tables t01,t02 --rounds 1 --out results/trial      (trial)
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import tempfile
import time
import traceback
import zlib
from pathlib import Path

import requests

from common import PROMPTS, RESULTS, ROOT, read_json, set_study_env, write_json
from run_common import make_work_dir, score_run, sha, tables
from sandbox import run_script

OLLAMA = "http://localhost:11434"
MODELS = ["qwen3.5:9b", "gemma4:12b-it-qat"]     # never a tag containing "cloud"
ARMS = ["list", "hint"]
TURNS, NUM_CTX, NUM_PREDICT, TEMPERATURE, OUTPUT_TAIL = 5, 16384, 3000, 0.7, 2000
NO_CODE = "No Python code block found. Reply with exactly one Python code block, or only the word DONE."


def time_limit():
    """Three times the slowest reference fit+predict on the largest table, at least 300 s."""
    largest = max(tables(), key=lambda t: t["rows"])["table"]
    files = list((RESULTS / "reference").glob(f"{largest}_*.json"))
    if len(files) < 8:
        raise SystemExit(f"reference models for the largest table ({largest}) are not finished")
    # a reference run fits four times (3 folds + final), so the final fit+predict is what is timed
    return max(300, round(3 * max(read_json(f)["seconds_fit_predict"] for f in files)))


def extract_code(reply):
    blocks = re.findall(r"^[ \t]*```([\w+-]*)[^\n]*\n(.*?)(?:^[ \t]*```|\Z)", reply, re.S | re.M)
    python = [code for lang, code in blocks if lang.lower() in ("python", "py", "python3")]
    python = python or [code for lang, code in blocks if lang == ""]
    return "\n".join(python) if python else None


def is_done(reply):
    return re.sub(r"[`*.\s]", "", reply).upper() == "DONE"


def chat(model, messages, seed):
    assert "cloud" not in model
    r = requests.post(f"{OLLAMA}/api/chat", timeout=1200, json={
        "model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "30m",
        "options": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE, "seed": seed}})
    r.raise_for_status()
    return r.json()


def unload_others(model):
    """Keep only one language model in memory."""
    for m in requests.get(f"{OLLAMA}/api/ps", timeout=30).json().get("models", []):
        if m["name"] != model:
            requests.post(f"{OLLAMA}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=120)


def run_one(run_id, table, arm, model, rnd, out_root, limit, chat_fn=chat):
    run_dir = out_root / run_id
    if (run_dir / "result.json").exists():
        return None
    shutil.rmtree(run_dir, ignore_errors=True)          # a half-finished run starts again
    work, scripts = run_dir / "work", run_dir / "scripts"
    make_work_dir(work, table)
    scripts.mkdir()
    prompt = (PROMPTS / f"{arm}.txt").read_text().rstrip("\n")
    seed = 1000 * rnd + int(table["table"][1:])         # same seed for both prompts
    messages = [{"role": "user", "content": prompt}]
    transcript, started, stop, turn = [], time.time(), "turn limit", 0
    with tempfile.TemporaryDirectory() as trace_dir:
        for turn in range(1, TURNS + 1):
            answer = chat_fn(model, messages, seed)
            reply = answer["message"].get("content", "")
            messages.append({"role": "assistant", "content": reply})
            entry = {"turn": turn, "reply": reply, "prompt_tokens": answer.get("prompt_eval_count"),
                     "reply_tokens": answer.get("eval_count"), "done_reason": answer.get("done_reason")}
            transcript.append(entry)
            if is_done(reply):
                stop = "DONE"
                break
            code = extract_code(reply)
            if code is None:
                feedback = NO_CODE
            else:
                (scripts / f"turn_{turn}.py").write_text(code)
                (work / f"turn_{turn}.py").write_text(code)
                t0 = time.time()
                output, exit_code = run_script(work / f"turn_{turn}.py", work, trace_dir, table["test_rows"], limit)
                entry.update(exit_code=exit_code, seconds=round(time.time() - t0, 1), output=output[-OUTPUT_TAIL:])
                status = f"timed out after {limit} seconds" if exit_code is None else f"exit code {exit_code}"
                feedback = f"Output ({status}):\n{output[-OUTPUT_TAIL:] or '(no output)'}"
            entry["sent_back"] = feedback
            if turn < TURNS:
                messages.append({"role": "user", "content": feedback})
            write_json(run_dir / "transcript.json", transcript)
        result = score_run(work, trace_dir, table)
        shutil.copytree(trace_dir, run_dir / "trace")
    for f in work.rglob("*"):                           # agents sometimes save large model files
        if f.is_file() and f.stat().st_size > 5_000_000:
            f.unlink()
    write_json(run_dir / "transcript.json", transcript)
    write_text = [f"# {run_id}", "", "## PROMPT", prompt]
    for e in transcript:
        write_text += ["", f"## REPLY {e['turn']}", e["reply"]]
        if "sent_back" in e:
            write_text += ["", f"## SENT BACK {e['turn']}", e["sent_back"]]
    (run_dir / "transcript.md").write_text("\n".join(write_text) + "\n")
    result.update(run_id=run_id, table=table["table"], arm=arm, agent=model, round=rnd, seed=seed,
                  turns=turn, stopped=stop, script_errors=sum(e.get("exit_code") not in (0, None) for e in transcript),
                  timeouts=sum("exit_code" in e and e["exit_code"] is None for e in transcript),
                  seconds=round(time.time() - started), time_limit=limit, prompt_sha=sha(prompt),
                  finished=dt.datetime.now().isoformat(timespec="seconds"))
    write_json(run_dir / "result.json", result)
    return result


def next_clock(hhmm, now):
    h, m = map(int, hhmm.split(":"))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + dt.timedelta(days=1)


def complete_tables(out_root):
    done = {p.parent.name for p in out_root.glob("*/result.json")}
    return sum(all(run_id(t, a, m, 1) in done for m in MODELS for a in ARMS) for t in tables())


def run_id(table, arm, model, rnd):
    return f"{table['table']}_{arm}_{model.replace(':', '-')}_r{rnd}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", help="start no new runs after this time, HH:MM")
    ap.add_argument("--hard-stop", default="09:00")
    ap.add_argument("--min-tables", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tables", help="comma separated, e.g. t01,t02")
    ap.add_argument("--out", default="results/runs")
    a = ap.parse_args()
    set_study_env()
    out_root = (ROOT / a.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now()
    until = next_clock(a.until, now) if a.until else None
    hard = next_clock(a.hard_stop, now)
    chosen = [t for t in tables() if not a.tables or t["table"] in a.tables.split(",")]
    limit = time_limit()
    digests = {m["name"]: m["digest"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=30).json()["models"]}
    write_json(out_root / "config.json", {
        "models": {m: digests[m] for m in MODELS}, "turns": TURNS, "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT, "temperature": TEMPERATURE, "think": False, "time_limit": limit,
        "ollama": requests.get(f"{OLLAMA}/api/version", timeout=30).json()["version"]})
    errors = 0
    for rnd in range(1, a.rounds + 1):
        for table in chosen:
            for model in MODELS:
                for arm in ARMS:
                    rid = run_id(table, arm, model, rnd)
                    if (out_root / rid / "result.json").exists():
                        continue
                    now = dt.datetime.now()
                    if until and (now >= hard or (now >= until and complete_tables(out_root) >= a.min_tables)):
                        print("STOP: time", now.isoformat(timespec="seconds"), flush=True)
                        return
                    if shutil.disk_usage(ROOT).free < float(os.environ.get("MIN_FREE_GB", 10.5)) * 1e9:
                        print("STOP: too little disk space left", flush=True)
                        return
                    try:
                        unload_others(model)
                        r = run_one(rid, table, arm, model, rnd, out_root, limit)
                        errors = 0
                        print(f"{dt.datetime.now():%H:%M:%S} {rid} failed={r['failed']} family={r['family']} "
                              f"auc={r['test_auc']} turns={r['turns']} {r['seconds']}s", flush=True)
                    except Exception:
                        errors += 1
                        print(f"INFRASTRUCTURE ERROR in {rid}\n{traceback.format_exc()}", flush=True)
                        with open(ROOT / "logs" / "infra_errors.jsonl", "a") as f:
                            f.write(json.dumps({"run_id": rid, "time": time.time(),
                                                "error": traceback.format_exc(limit=3)}) + "\n")
                        if errors >= 5:
                            print("STOP: five errors in a row", flush=True)
                            return
                        time.sleep(60)
    print("ALL ROUNDS DONE", flush=True)


if __name__ == "__main__":
    main()
