#!/usr/bin/env python3
"""
Cohesion pass for a generated narration: does every clip sound like the same narrator, at the same pace,
in the same room, as the rest of the narration and (for a clone) the speaker's real voice?

  cohesion.py <narration dir> [--reference wav] [--reject] [--attempts N]

1. Finds the take narrate.py kept for every clip (same cache, same choice rule).
2. Measures each clip: pace (syllables/s) and brightness (spectral centroid of the speech), and
   flags clips far from the narration's median.
3. Gemini listens to each section next to the reference voice, with a table of where each clip
   starts and ends, and names the clips that clearly stand out (voice, accent, energy, pace, mic).
4. Writes <dir>/Cohesion.md and cohesion.json. With --reject, each clearly flagged clip's kept take
   is marked 'voice_change' in the cache, so the next `narrate.py generate --attempts N` gives it
   new takes and rebuilds the WAVs. Run at most two rounds; then list what's left for a listen.

Needs Python 3 with numpy, ffmpeg and GEMINI_API_KEY.
"""
import argparse, base64, concurrent.futures as cf, io, json, os, subprocess, sys, tempfile, wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrate as N


def kept_take(st, text, cache, attempts):
    """Mirror narrate.render_unit's choice: first passing take, else the lowest score."""
    best = None
    for attempt in range(attempts):
        k = N.unit_key(st, text, attempt)
        wp, jp = os.path.join(cache, k + ".wav"), os.path.join(cache, k + ".json")
        if not (os.path.exists(wp) and os.path.exists(jp)):
            break
        res = json.load(open(jp))
        res["sps"] = round(N.syllables(text) / max(res["dur"], 0.1), 2)
        res["score"] = N.score(res)
        if best is None or res["score"] < best[2]["score"]:
            best = (wp, jp, res)
        if res["score"] == 0:
            break
    wp, jp = (os.path.join(cache, N.split_key(st, text) + e) for e in (".wav", ".json"))
    if best and best[2]["score"] > 0 and os.path.exists(wp) and os.path.exists(jp):
        res = json.load(open(jp))
        res["score"] = N.score(res)
        if res["score"] < best[2]["score"]:
            best = (wp, jp, res)
    return best


def centroid(x):
    """Mean spectral centroid (Hz) over the speech frames: a rough brightness/mic fingerprint."""
    n = 1024
    if len(x) < n:
        return float("nan")
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[:: n // 2]
    e = (fr ** 2).mean(axis=1)
    fr = fr[e > np.percentile(e, 50)]
    spec = np.abs(np.fft.rfft(fr * np.hanning(n), axis=1))
    f = np.fft.rfftfreq(n, 1 / N.SR)
    return float(((spec * f).sum(axis=1) / (spec.sum(axis=1) + 1e-9)).mean())


def robust_outliers(vals, k):
    v = np.array([x for x in vals.values() if np.isfinite(x)])
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826 or 1e-9
    return med, mad, {c: x for c, x in vals.items() if np.isfinite(x) and abs(x - med) > k * mad}


def to_mp3_b64(x):
    with tempfile.TemporaryDirectory() as t:
        w, m = os.path.join(t, "a.wav"), os.path.join(t, "a.mp3")
        N.save_wav24(x, w)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, "-b:a", "64k", m], check=True)
        return base64.b64encode(open(m, "rb").read()).decode()


LISTEN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "outliers": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "clip": {"type": "STRING"},
            "aspect": {"type": "STRING", "enum": ["voice", "accent", "energy", "pace", "mic_or_room",
                                                  "pronunciation", "other"]},
            "severity": {"type": "STRING", "enum": ["minor", "clear"]},
            "detail": {"type": "STRING"}}, "required": ["clip", "aspect", "severity", "detail"]}},
        "overall": {"type": "STRING"},
    },
    "required": ["outliers", "overall"],
}


def listen(model, ref_b64, loc_b64, table, loc_name):
    prompt = (
        "You are the audio producer checking one section of a long narration for cohesion.\n"
        "Audio 1 is the narrator's real voice (reference). Audio 2 is one section of the narration, "
        "made of separately generated clips laid end to end; the table gives each clip's start and "
        "end time in Audio 2.\n"
        "Name only the clips that stand out from the rest of the location or from the reference: a "
        "different-sounding voice or timbre, a stronger or weaker or different accent, a jump in "
        "energy or emotion, a noticeably faster or slower pace, a different mic or room sound, or "
        "an odd pronunciation. Mark 'clear' only when a listener would notice the change without "
        "trying; otherwise 'minor'. Ordinary variation in intonation is fine. If every clip "
        "belongs together, return an empty list. In 'overall', say in one sentence how well the "
        "location matches the reference voice.\n\n"
        f"Location: {loc_name}\nClips:\n{table}")
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "audio/mpeg", "data": ref_b64}},
        {"inlineData": {"mimeType": "audio/mpeg", "data": loc_b64}},
        {"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": LISTEN_SCHEMA}}
    d = N.gemini(model, body, timeout=600)
    return json.loads("".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--reference", help="the narrator's real voice (default: the clone profile's clip)")
    ap.add_argument("--attempts", type=int, default=8, help="the --attempts the narration was generated with")
    ap.add_argument("--reject", action="store_true", help="mark clearly flagged clips for new takes")
    ap.add_argument("--only", help="locations, e.g. 1,4-6")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--listen-model", help="listening model, e.g. gemini-4-carbon (3.8 Flash missed accent drift, 14 Dec 2026)")
    a = ap.parse_args()

    d = os.path.abspath(a.dir)
    data = json.load(open(os.path.join(d, "narration.json"), encoding="utf-8"))
    st, cache = data["settings"], os.path.join(d, ".cache")
    ref = a.reference
    if not ref and st.get("profile"):
        prof = N.load_profile(st["profile"])
        ref = (prof.get("reference") or {}).get("file")
    if not ref:
        N.die("give --reference (the narrator's real voice)")
    # decode any format/rate to 24 kHz mono: a 44.1 kHz WAV read as 24 kHz plays slow and an octave down
    import subprocess
    pr = subprocess.run(["ffmpeg", "-v", "error", "-i", ref, "-ac", "1", "-ar", str(N.SR), "-f", "s16le", "-"],
                        capture_output=True)
    if pr.returncode or not pr.stdout:
        N.die(f"could not read --reference: {pr.stderr.decode()[:200]}")
    rx = np.frombuffer(pr.stdout, dtype="<i2").astype(np.float32) / 32768.0
    ref_b64 = to_mp3_b64(rx)

    only = set()
    if a.only:
        for part in a.only.split(","):
            lo, _, hi = part.partition("-")
            only.update(range(int(lo), int(hi or lo) + 1))
    locs = [l for l in data["locations"] if not only or l["n"] in only]

    clips, pace, bright = {}, {}, {}
    for loc in locs:
        for ui, u in enumerate(loc["units"]):
            if u["type"] != "speech":
                continue
            cid = f"{loc['n']}.{ui + 1}"
            kt = kept_take(st, u["text"], cache, a.attempts)
            if kt is None:
                N.die(f"clip {cid} has no cached take; run generate first")
            x = N.load_wav24(kt[0])
            clips[cid] = {"loc": loc, "ui": ui, "text": u["text"], "wav": kt[0], "json": kt[1],
                          "res": kt[2], "x": x}
            pace[cid], bright[cid] = kt[2]["sps"], centroid(x)

    pm, pmad, pace_out = robust_outliers(pace, 3.0)
    bm, bmad, bright_out = robust_outliers(bright, 3.5)
    pace_out = {c: v for c, v in pace_out.items() if abs(v - pm) / pm > 0.2 and N.words(clips[c]["text"]) >= 6}
    bright_out = {c: v for c, v in bright_out.items() if abs(v - bm) / bm > 0.12}

    def run(loc):
        parts, rows, t = [np.zeros(int(N.EDGE_PAD * N.SR), np.float32)], [], N.EDGE_PAD
        units = loc["units"]
        for ui, u in enumerate(units):
            if u["type"] == "pause":
                parts.append(np.zeros(int(u["secs"] * N.SR), np.float32)); t += u["secs"]
                continue
            cid = f"{loc['n']}.{ui + 1}"
            y = N.level(clips[cid]["x"])
            rows.append(f"{cid}  {t:6.1f}-{t + len(y) / N.SR:6.1f}s  \"{' '.join(u['text'].split()[:8])}...\"")
            parts.append(y); t += len(y) / N.SR
            gap = u.get("gap_after", N.PARA_GAP)
            parts.append(np.zeros(int(gap * N.SR), np.float32)); t += gap
        res = listen(a.listen_model or st["check_model"], ref_b64, to_mp3_b64(np.concatenate(parts)), "\n".join(rows),
                     loc["name"])
        return loc["n"], res

    heard = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for n, res in ex.map(run, locs):
            heard[n] = res
            print(f"  {n}: {len(res['outliers'])} noted  {res['overall'][:110]}", flush=True)

    flags = {}
    for n, res in heard.items():
        for o in res["outliers"]:
            if o["clip"] in clips:
                flags.setdefault(o["clip"], []).append(
                    {"source": "listen", "aspect": o["aspect"], "severity": o["severity"], "detail": o["detail"]})
    for c, v in pace_out.items():
        flags.setdefault(c, []).append({"source": "measure", "aspect": "pace", "severity": "clear",
                                        "detail": f"{v} syl/s against a narration median of {pm:.2f}"})
    for c, v in bright_out.items():
        flags.setdefault(c, []).append({"source": "measure", "aspect": "mic_or_room", "severity": "minor",
                                        "detail": f"brightness {v:.0f} Hz against a median of {bm:.0f} Hz"})

    # A listen-flag counts as clear on its own; a measured flag only adds weight.
    clear = sorted((c for c, fs in flags.items() if any(f["severity"] == "clear" for f in fs)),
                   key=lambda c: [int(p) for p in c.split(".")])
    rejected = []
    if a.reject:
        for c in clear:
            jp = clips[c]["json"]
            r = json.load(open(jp))
            if not any(i["type"] == "voice_change" for i in r["issues"]):
                why = "; ".join(f"{f['aspect']}: {f['detail']}" for f in flags[c] if f["severity"] == "clear")
                r["issues"].append({"type": "voice_change", "detail": f"cohesion: {why}"})
                json.dump(r, open(jp, "w"), indent=1, ensure_ascii=False)
                rejected.append(c)

    rep = [f"# Cohesion check: {data['tour']}", "",
           f"Reference voice: `{ref}`. Listened by `{a.listen_model or st['check_model']}`. "
           f"Tour pace median {pm:.2f} syllables/s; brightness median {bm:.0f} Hz.", "",
           "## How each location matches the reference", ""]
    rep += [f"- **{n}** {next(l['name'] for l in locs if l['n'] == n)}: {heard[n]['overall']}" for n in sorted(heard)]
    rep += ["", "## Clips that stand out", ""]
    for c in sorted(flags, key=lambda c: [int(p) for p in c.split(".")]):
        tag = "**clear**" if c in clear else "minor"
        rep.append(f"- **{c}** ({tag}{', new takes requested' if c in rejected else ''}): "
                   + "; ".join(f"{f['aspect']}: {f['detail']}" for f in flags[c])
                   + f"\n  > {clips[c]['text']}")
    if not flags:
        rep.append("None.")
    open(os.path.join(d, "Cohesion.md"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    json.dump({"pace_median": pm, "bright_median": bm, "flags": flags, "clear": clear, "rejected": rejected,
               "overall": {str(n): heard[n]["overall"] for n in heard}},
              open(os.path.join(d, "cohesion.json"), "w"), indent=1, ensure_ascii=False)
    print(f"\nFlagged {len(flags)} clips ({len(clear)} clear). "
          + (f"Marked {len(rejected)} for new takes: rerun generate with --attempts {a.attempts + 2}." if rejected else "")
          + f"\nReport: {os.path.join(d, 'Cohesion.md')}")


if __name__ == "__main__":
    main()
