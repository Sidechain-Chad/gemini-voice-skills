#!/usr/bin/env python3
"""Accent and voice judge for generated clips: Gemini 4 listens to ONE clip next to the approved reference voice.

  accent_judge.py --accent "<label>" tour <narration dir> --reference ref.wav [--attempts N] [--only 1,4-6] [--workers 8]
  accent_judge.py files ref.wav a.wav b.wav ...          (judge loose files, e.g. A/B test takes)

Why: on one project the cohesion pass (3.8 Flash, a whole section at once) said every section "matched the
reference perfectly" while a human listener heard 21 of 30 sections drift, some sentences into an Irish accent
(Dec 2026). A per-sentence judgement by the strongest listener, with a forced accent label, is the gate.

The prompt never says which accent is expected: it asks what accent is heard, then how close the clip is
to Audio 1. Results are cached per take (<take>.judge.json next to the cache WAV).
Needs Python 3 with numpy, ffmpeg and GEMINI_API_KEY.
"""
import argparse, base64, concurrent.futures as cf, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrate as N
import cohesion as C

MODEL_CHAIN = ["gemini-4-carbon", "gemini-3.1-pro-preview"]
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
ACCENTS = ["Italian speaker of English", "Irish", "Scottish", "Northern English", "Standard Southern British",
           "American", "Australian", "South African", "Indian", "Spanish speaker of English",
           "Latin American Spanish speaker of English", "Brazilian Portuguese speaker of English",
           "Portuguese speaker of English", "French speaker of English", "German speaker of English",
           "Dutch speaker of English", "Greek speaker of English", "Eastern European", "Arabic speaker of English",
           "Japanese speaker of English", "Chinese speaker of English", "Other"]
TARGET = None     # the accent a take must have to pass (set with --accent)
PROMPT = (
    "Audio 1 is the approved narrator of a long-form narration (reference). Audio 2 is one sentence from the same narration, "
    "made with text-to-speech. Listen closely to Audio 2.\n"
    "1. accent: which accent does the speaker in Audio 2 have? Choose the closest from the list. Judge the "
    "vowels, the r sounds and the intonation, not the words.\n"
    "2. accent_strength: how strong is that accent (0 none, 1 slight, 2 clear, 3 heavy).\n"
    "3. same_voice: 1-10, how much does Audio 2 sound like the SAME narrator as Audio 1 (timbre, age, accent, "
    "energy, delivery). 10 = indistinguishable, 7 = same person on a slightly different day, 4 = a different "
    "person of a similar type, 1 = clearly a different person.\n"
    "4. differences: in a few words, what differs from Audio 1 (or 'none').")
SCHEMA = {"type": "OBJECT", "properties": {
    "accent": {"type": "STRING", "enum": ACCENTS}, "accent_strength": {"type": "INTEGER"},
    "same_voice": {"type": "INTEGER"}, "differences": {"type": "STRING"}},
    "required": ["accent", "accent_strength", "same_voice", "differences"]}
_model = None


def mp3_b64(path=None, x=None):
    if x is not None:
        args = ["-f", "f32le", "-ar", str(N.SR), "-ac", "1", "-i", "-"]
        inp = x.astype(np.float32).tobytes()
    else:
        args, inp = ["-i", path], None
    r = subprocess.run(["ffmpeg", "-v", "error", *args, "-ac", "1", "-ar", "24000", "-b:a", "96k", "-f", "mp3", "-"],
                       input=inp, capture_output=True, check=True)
    return base64.b64encode(r.stdout).decode()


def ask(model, ref_b64, clip_b64):
    body = {"contents": [{"parts": [
        {"text": "Audio 1 (reference):"}, {"inline_data": {"mime_type": "audio/mp3", "data": ref_b64}},
        {"text": "Audio 2 (clip to judge):"}, {"inline_data": {"mime_type": "audio/mp3", "data": clip_b64}},
        {"text": PROMPT}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0}}
    d = N.post_json(API.format(model), body, ok=lambda d: d.get("candidates"))
    return json.loads(d["candidates"][0]["content"]["parts"][0]["text"])


def judge(ref_b64, wav, cache_path=None):
    global _model
    if cache_path and os.path.exists(cache_path):
        return json.load(open(cache_path))
    b = mp3_b64(x=N.load_wav24(wav)) if wav.endswith(".wav") else mp3_b64(wav)
    err = None
    for m in ([_model] if _model else MODEL_CHAIN):
        try:
            r = ask(m, ref_b64, b)
            _model = m
            r["model"] = m
            if cache_path:
                json.dump(r, open(cache_path, "w"), indent=1)
            return r
        except Exception as e:  # noqa: BLE001
            err = e
    raise RuntimeError(f"judge failed: {err}")


def set_target(accent):
    """Make `accent` the target label, adding it to the judge's list if it isn't there."""
    global TARGET
    TARGET = accent
    if accent not in ACCENTS:
        ACCENTS.insert(0, accent)
        SCHEMA["properties"]["accent"]["enum"] = ACCENTS


def passes(r, min_voice=7):
    return r["accent"] == TARGET and r["same_voice"] >= min_voice


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tour", help="judge every kept take of a parsed narration"); t.add_argument("dir"); t.add_argument("--reference", required=True)
    t.add_argument("--attempts", type=int, default=16); t.add_argument("--only"); t.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("files"); f.add_argument("reference"); f.add_argument("files", nargs="+")
    f.add_argument("--workers", type=int, default=8)
    ap.add_argument("--accent", required=True, help='target accent label, e.g. "Italian speaker of English"')
    a = ap.parse_args()
    set_target(a.accent)
    ref_b64 = mp3_b64(a.reference)
    if a.cmd == "files":
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for p, r in zip(a.files, ex.map(lambda p: judge(ref_b64, p, p + ".judge.json"), a.files)):
                print(f"{'PASS' if passes(r) else 'FAIL'}  {r['same_voice']:2}  {r['accent']:28} s{r['accent_strength']}  "
                      f"{os.path.basename(p)}  | {r['differences'][:80]}")
        return
    d = os.path.abspath(a.dir)
    data = json.load(open(os.path.join(d, "narration.json"), encoding="utf-8"))
    st, cache = data["settings"], os.path.join(d, ".cache")
    only = set()
    if a.only:
        for part in a.only.split(","):
            lo, _, hi = part.partition("-"); only.update(range(int(lo), int(hi or lo) + 1))
    jobs = []
    for L in data["locations"]:
        if only and L["n"] not in only:
            continue
        for ui, u in enumerate(L["units"]):
            if u["type"] == "speech":
                wp = C.kept_take(st, u["text"], cache, a.attempts)[0]
                jobs.append((f"{L['n']}.{ui + 1}", u["text"], wp))
    out = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for (cid, text, wp), r in zip(jobs, ex.map(lambda j: judge(ref_b64, j[2], j[2][:-4] + ".judge.json"), jobs)):
            out[cid] = dict(r, take=os.path.basename(wp), text=text, passes=passes(r))
            print(f"{cid:>6} {'PASS' if passes(r) else 'FAIL'} {r['same_voice']:2} {r['accent']:28} s{r['accent_strength']} | "
                  f"{r['differences'][:70]}", flush=True)
    json.dump(out, open(os.path.join(d, "accent_judge.json"), "w"), indent=1, ensure_ascii=False)
    fails = [c for c, r in out.items() if not r["passes"]]
    print(f"\n{len(out) - len(fails)}/{len(out)} pass ({TARGET} and same_voice >= 7). Model: {_model}")


if __name__ == "__main__":
    main()
