#!/usr/bin/env python3
"""Gemini 4 Live, one session per location (live_session.mjs): every sentence is read with the earlier ones in
context, so the voice and accent hold across the location. Failed sentences are re-read inside the same session.
Each location's session is transcript-checked (narrate.check_clip); if any sentence still fails, the WHOLE location
is read again in a new session (up to --sessions), and the session with the fewest failures is kept: sessions are
never mixed. Kept takes go into narrate's cache as attempt 0, so `narrate.py generate --attempts 1` assembles.

  live_tour.py <narration dir> [--only 1,4-6] [--workers 3] [--sessions 3]
Needs Node.js 18+ (for live_session.mjs), Python 3 with numpy, ffmpeg and GEMINI_API_KEY.
"""
import argparse, base64, concurrent.futures as cf, json, os, subprocess, sys, threading
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrate as N

HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_session.mjs")
lock = threading.Lock()


def log(m):
    with lock:
        print(m, flush=True)


def session(st, texts):
    req = {"model": st["model"], "voice": st["voice"], "texts": texts, "retakes": 2,
           "system": st.get("live_system") or N.LIVE_SYSTEM.format(style=st.get("style") or N.CLONE_STYLE),
           "temperature": st.get("temperature"), "timeout_s": 1500, "template": st.get("live_turn_template")}
    r = subprocess.run(["node", HELPER], input=json.dumps(req), capture_output=True, text=True,
                       env={**os.environ, "GEMINI_API_KEY": N.key()})
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    return json.loads(r.stdout)


def evaluate(st, text, take, rate):
    x = N.decode_audio({"mimeType": f"audio/pcm;rate={rate}", "data": take["pcm_b64"]}) if take["pcm_b64"] else np.zeros(0, np.float32)
    x = N.trim(x)
    dur = len(x) / N.SR
    res = {"attempt": 1, "dur": round(dur, 2), "wpm": round(N.words(text) / max(dur, 0.1) * 60, 1),
           "sps": round(N.syllables(text) / max(dur, 0.1), 2), "inner_silence": round(N.longest_inner_silence(x), 2),
           "issues": [], "ratio": 1.0, "transcript": "", "live_transcript": take["transcript"], "live_ratio": take["ratio"]}
    if len(x) == 0:
        res["issues"].append({"type": "garbled", "detail": "no audio"})
    else:
        c = N.check_clip(st, x, text)
        res["transcript"], res["issues"] = c["transcript"], c["issues"]
        res["ratio"] = round(N.word_ratio(text, c["transcript"]), 3)
    res["score"] = N.score(res)
    return x, res


def do_location(st, L, cache, max_sessions):
    units = [u for u in L["units"] if u["type"] == "speech"]
    texts = [u["text"] for u in units]
    best = None
    for s in range(max_sessions):
        try:
            out = session(st, texts)
        except Exception as e:  # noqa: BLE001
            log(f"  loc {L['n']}: session {s + 1} failed: {e}")
            continue
        picked = []
        for t, turn in zip(texts, out["turns"]):
            # within a session: prefer the last take whose live transcript matched, else the best-matching one
            take = max(turn["takes"], key=lambda k: (k["ratio"] >= 0.95, k["ratio"]))
            picked.append(evaluate(st, t, take, out["rate"]))
        fails = sum(r["score"] > 0 for _, r in picked)
        log(f"  loc {L['n']}: session {s + 1}: {len(picked) - fails}/{len(picked)} sentences pass"
            + (" " + ", ".join(f"{L['n']}.{i + 1} {[x['type'] for x in r['issues']] or r['score']}"
                               for i, (_, r) in enumerate(picked) if r["score"] > 0) if fails else ""))
        if best is None or fails < best[0]:
            best = (fails, picked)
        if fails == 0:
            break
    if best is None:
        raise RuntimeError(f"loc {L['n']}: no session succeeded")
    # a re-run only replaces the location's current session if it is better (fewer failing sentences)
    cur = [os.path.join(cache, N.unit_key(st, t, 0) + ".json") for t in texts]
    if all(os.path.exists(p) for p in cur):
        old = sum(N.score(json.load(open(p))) > 0 for p in cur)
        if old <= best[0]:
            log(f"  loc {L['n']}: kept the earlier session ({len(texts) - old}/{len(texts)} passing)")
            return L["n"], old, len(texts)
    for t, (x, res) in zip(texts, best[1]):
        k = N.unit_key(st, t, 0)
        N.save_wav24(x, os.path.join(cache, k + ".wav"))
        json.dump(res, open(os.path.join(cache, k + ".json"), "w"), indent=1, ensure_ascii=False)
    return L["n"], best[0], len(texts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir"); ap.add_argument("--only"); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sessions", type=int, default=3)
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    data = json.load(open(os.path.join(d, "narration.json"), encoding="utf-8"))
    st, cache = data["settings"], os.path.join(d, ".cache")
    os.makedirs(cache, exist_ok=True)
    only = set()
    if a.only:
        for part in a.only.split(","):
            lo, _, hi = part.partition("-"); only.update(range(int(lo), int(hi or lo) + 1))
    locs = [L for L in data["locations"] if not only or L["n"] in only]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for n, fails, total in ex.map(lambda L: do_location(st, L, cache, a.sessions), locs):
            log(f"loc {n}: kept session with {total - fails}/{total} passing")
    print("Now assemble: narrate.py generate <dir> --attempts 1")


if __name__ == "__main__":
    main()
