#!/usr/bin/env python3
"""Gemini Voice Design: make a stored voice_... ID, audition and stress-test candidates, lock the winner as a profile.

  voice_design.py describe <audio.wav> --dir <design dir>
      Gemini 4 listens to an approved recording and writes a 1-2 sentence design description (+ accent details).
  voice_design.py create <design dir> --label R1 --input "<1-2 sentences>" [--count 4] [--gender female]
                  [--language-code en-GB] [--base-voice Kore|voice_...]
      Creates --count voices (labels R1_A, R1_B, ...). Each call makes a NEW voice: design is not repeatable.
      With --base-voice it is a remix: --input then describes only the CHANGE ("a touch lower", "more Italian").
  voice_design.py audition <design dir> --prefix R1 --script <narration.json> --accent "Italian speaker of English"
                  [--reference approved.wav] [--stress 2.4,21.18,...] [--takes 3]
      Each candidate reads the script's opening plus stress sentences (several takes); Gemini 4 judges each take's accent.
      Writes audition/LISTEN_<label>.wav and audition_results.json.
  voice_design.py listen <design dir> --name "<Project> voice - LISTEN" [--reference approved.wav] [--green R4_] [--out <parent>]
      (Re)builds a listening folder (default under ~/Desktop): 00 = reference, then candidates numbered by accent score, voice ID in each name.
  voice_design.py lock <design dir> --label R4_ItFirst_A --name "<profile name>" [--style "<one short line>"]
      Saves the profile for narrate.py parse --profile. Never describe the accent in the style.
  voice_design.py import voice_... --name "<profile name>" [--style "<one short line>"] [--tour "<project>"]
      Make a local profile from an existing voice ID (any machine whose key is on the same Google project).
  voice_design.py delete <voice_id>          (remove a stored voice; there is a 200-voice limit per project)

Facts (docs + tests, Dec 2026): design and remix only work on gemini-3.8-flash-tts / -lite (gemini-4-live refuses
prompted voices). A design is made from text or from a base voice, never from audio. Cloned (replicated) voices
cannot be a remix base (403). Remixes keep the base voice's accent (Kore = General American). Voices expire a year
after last use. Needs Python 3 with numpy, ffmpeg and GEMINI_API_KEY.
"""
import argparse, base64, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrate as N
import accent_judge as J

MODEL = "gemini-3.8-flash-tts"
DEFAULT_STYLE = "relaxed, warm, unhurried and conversational, like chatting to a friend"
LISTEN_MODEL = "gemini-4-carbon"


def vfile(d):
    return os.path.join(d, "designed_voices.json")


def load(d):
    return json.load(open(vfile(d))) if os.path.exists(vfile(d)) else {}


def save(d, V):
    json.dump(V, open(vfile(d), "w"), indent=1, ensure_ascii=False)


def cmd_describe(a):
    os.makedirs(a.dir, exist_ok=True)
    mp3 = subprocess.run(["ffmpeg", "-v", "error", "-t", "60", "-i", a.audio, "-ac", "1", "-ar", "24000", "-b:a", "96k",
                          "-f", "mp3", "-"], capture_output=True, check=True).stdout
    prompt = ("You are a voice designer. Listen to this narrator and write a description to recreate EXACTLY this voice "
              "with Gemini Voice Design. Return JSON with: 'description' (1-2 sentences, max 55 words, permanent vocal "
              "traits only: gender, approximate age, pitch, timbre/texture, the precise accent - where from, how strong, "
              "which features - and delivery), 'accent_detail', 'pitch_hz_estimate', 'pace', 'notes'. Be precise about "
              "the accent: do not exaggerate or soften what you hear.")
    keys = ["description", "accent_detail", "pitch_hz_estimate", "pace", "notes"]
    schema = {"type": "OBJECT", "properties": {k: {"type": "STRING"} for k in keys}, "required": keys}
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "audio/mp3", "data": base64.b64encode(mp3).decode()}},
                                    {"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema, "temperature": 0}}
    d = N.post_json(N.API.format(model=LISTEN_MODEL), body, ok=lambda d: d.get("candidates"))
    r = json.loads(d["candidates"][0]["content"]["parts"][0]["text"])
    r["source"] = os.path.abspath(a.audio)
    json.dump(r, open(os.path.join(a.dir, "reference_description.json"), "w"), indent=1, ensure_ascii=False)
    for k in keys:
        print(f"{k}: {r[k]}\n")
    print("Tip: lead with the target accent. A description that mentions British/RP first designs a British voice.")


def cmd_create(a):
    os.makedirs(os.path.join(a.dir, "audition"), exist_ok=True)
    V = load(a.dir)
    for i in range(a.count):
        label = f"{a.label}_{chr(65 + i)}" if a.count > 1 else a.label
        prompted = {"input": a.input}
        if a.base_voice:
            prompted["base_voice"] = a.base_voice
        voice = {"model": MODEL, "type": "prompted", "display_name": f"{a.display or 'design'} {label}", "prompted": prompted}
        if a.gender:
            voice["gender"] = a.gender
        if a.language_code:
            voice["language_code"] = a.language_code
        d = N.post_json(N.VOICES_API, {"store": True, "voice": voice}, ok=lambda d: bool(d.get("id")), tries=2)
        V[label] = {"id": d["id"], "model": MODEL, "base_voice": a.base_voice, "description": a.input,
                    "gender": a.gender, "language_code": a.language_code, "expires": d.get("expire_time"),
                    "created": time.strftime("%Y-%m-%d %H:%M")}
        sa = d.get("sample_audio") or d.get("sampleAudio")
        if sa:
            open(os.path.join(a.dir, "audition", f"{label}__preview.wav"), "wb").write(base64.b64decode(sa["data"]))
        print(f"{label:22} {d['id']}")
        save(a.dir, V)


def tour_texts(script, stress, n_open=4):
    d = json.load(open(script, encoding="utf-8"))
    sents = []                                    # (id, text) per sentence, ids as loc.unit[.k]
    for L in d["locations"]:
        for ui, u in enumerate(L["units"]):
            if u["type"] != "speech":
                continue
            ss = N.sentences(u["text"])
            for k, s in enumerate(ss):
                sents.append((f"{L['n']}.{ui + 1}" + (f".{k + 1}" if len(ss) > 1 else ""), s))
    opening = [s for i, s in sents if i.split(".")[0] == "1"][:n_open]
    if stress:
        want = stress.split(",")
        chosen = [(i, s) for i, s in sents if i in want or i.rsplit(".", 1)[0] in want and i not in want]
        seen, out = set(), []
        for w in want:                           # keep the order given; a unit id takes its first sentence
            for i, s in chosen:
                if (i == w or i.startswith(w + ".")) and w not in seen:
                    out.append((w, s)); seen.add(w)
        return opening, out
    locs = sorted({int(i.split(".")[0]) for i, _ in sents})
    picks = [locs[round(j * (len(locs) - 1) / 5)] for j in range(6)]   # six locations spread over the tour
    out = []
    for n in picks:
        cands = [(i, s) for i, s in sents if i.split(".")[0] == str(n) and 8 <= N.words(s) <= 30]
        if cands:
            out.append(max(cands, key=lambda c: N.words(c[1])))
    return opening, out


def cmd_audition(a):
    J.set_target(a.accent)
    V = {k: v for k, v in load(a.dir).items() if k.startswith(a.prefix)}
    if not V:
        N.die(f"no voices with prefix {a.prefix} in {vfile(a.dir)}")
    opening, stress = tour_texts(a.script, a.stress)
    au = os.path.join(a.dir, "audition"); os.makedirs(au, exist_ok=True)

    def st(lab):
        return {"model": MODEL, "voice": V[lab]["id"], "style": a.style, "temperature": None, "seed": None,
                "api": "interactions"}

    def gen(job):
        lab, kind, key, text, k = job
        p = os.path.join(au, f"{lab}__{kind}_{key}_{k}.wav")
        if not os.path.exists(p):
            N.save_wav24(N.trim(N.tts(st(lab), text, None)), p)
        return job, p
    jobs = [(lab, "open", str(i), t, 0) for lab in V for i, t in enumerate(opening)] + \
           [(lab, "stress", c, t, k) for lab in V for c, t in stress for k in range(a.takes)]
    paths = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for job, p in ex.map(gen, jobs):
            paths[(job[0], job[1], job[2], job[4])] = p
    for lab in V:
        parts = []
        for i in range(len(opening)):
            parts += [N.level(N.load_wav24(paths[(lab, "open", str(i), 0)])), np.zeros(int(0.6 * N.SR), np.float32)]
        parts.append(np.zeros(int(1.0 * N.SR), np.float32))
        for c, _ in stress:
            parts += [N.level(N.load_wav24(paths[(lab, "stress", c, 0)])), np.zeros(int(0.8 * N.SR), np.float32)]
        N.save_wav24(np.concatenate(parts), os.path.join(au, f"LISTEN_{lab}.wav"))
    ref = a.reference or os.path.join(au, f"LISTEN_{next(iter(V))}.wav")
    ref_b64 = J.mp3_b64(ref)
    sj = [(lab, c, k, paths[(lab, "stress", c, k)]) for lab in V for c, _ in stress for k in range(a.takes)]
    res = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for (lab, c, k, p), r in zip(sj, ex.map(lambda j: J.judge(ref_b64, j[3], j[3] + ".judge.json"), sj)):
            res.setdefault(lab, []).append(r)
    rp = os.path.join(a.dir, "audition_results.json")
    allres = json.load(open(rp)) if os.path.exists(rp) else {}
    print(f"Target accent: {a.accent}   stress sentences: {', '.join(c for c, _ in stress)}   x{a.takes} takes\n")
    print(f"{'voice':22} {'on target':>9} {'same_voice':>10}  accents heard")
    for lab, rs in res.items():
        hit = sum(r["accent"] == a.accent for r in rs)
        allres[lab] = {"id": V[lab]["id"], "on_target": hit, "takes": len(rs), "accent": a.accent,
                       "same_voice": round(sum(r["same_voice"] for r in rs) / len(rs), 1),
                       "heard": dict(collections.Counter(r["accent"] for r in rs)), "reference": os.path.abspath(ref)}
        print(f"{lab:22} {hit:>4}/{len(rs):<4} {allres[lab]['same_voice']:>8}     "
              f"{dict(collections.Counter(r['accent'][:20] for r in rs))}")
    json.dump(allres, open(rp, "w"), indent=1, ensure_ascii=False)
    print("\nCalibrate before choosing: a light accent is often heard as British or American. Judge the approved "
          "voice's own sentences the same way (accent_judge.py) to know what score 'approved strength' is.")


def cmd_listen(a):
    res = json.load(open(os.path.join(a.dir, "audition_results.json")))
    dst = os.path.join(os.path.expanduser(a.out or "~/Desktop"), a.name)
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(dst):
        if f.endswith(".wav"):
            os.remove(os.path.join(dst, f))
    if a.reference:
        ref_dst = os.path.join(dst, f"00 APPROVED reference - {os.path.basename(a.reference)}")
        subprocess.run(["cp", a.reference, ref_dst], check=True)
    order = sorted(res.items(), key=lambda kv: (-kv[1]["on_target"], kv[0]))
    green = []
    for n, (lab, r) in enumerate(order, 1):
        src = os.path.join(a.dir, "audition", f"LISTEN_{lab}.wav")
        if not os.path.exists(src):
            continue
        p = os.path.join(dst, f"{n:02d} - on target {r['on_target']:>2}of{r['takes']} - {lab} - {r['id']}.wav")
        os.link(src, p)
        if a.green and lab.startswith(a.green):
            green.append(p)
    if sys.platform == "darwin":       # macOS: tag the --green round in Finder and open the folder
        for p in green:
            subprocess.run(["osascript", "-e", f'tell application "Finder" to set label index of (POSIX file "{p}" as alias) to 6'],
                           capture_output=True)
        subprocess.run(["open", dst])
    print(f"Listening folder: {dst}")
    print("\n".join(sorted(os.listdir(dst))))


def cmd_lock(a):
    V = load(a.dir)
    if a.label not in V:
        N.die(f"{a.label} is not in {vfile(a.dir)}")
    v = V[a.label]
    res = json.load(open(os.path.join(a.dir, "audition_results.json"))).get(a.label, {})
    prof = {"name": a.name, "type": "designed", "label": a.short or a.name.split()[0],
            "voice": v["id"], "model": MODEL, "api": "interactions", "temperature": None, "seed": None,
            "expires": {MODEL: v.get("expires")}, "base_voice": v.get("base_voice"), "gender": v.get("gender"),
            "description": v["description"], "accent": f"{res.get('accent', '?')} (designed into the voice; never describe it in style)",
            "strength": "-", "style": a.style,
            "notes": (f"Gemini Voice Design, chosen on {time.strftime('%d %b %Y')} ({a.label}). Judge: "
                      f"{res.get('on_target', '?')}/{res.get('takes', '?')} takes on target. Design is not repeatable: "
                      "this ID IS the voice. 3.8 Flash / Flash-Lite TTS only. Expires 1 year after last use."),
            "design_dir": os.path.abspath(a.dir), "used_on": [a.tour] if a.tour else [], "saved": time.strftime("%Y-%m-%d")}
    p = os.path.join(N.PROFILES, f"{N.safe_name(a.name)}.json")
    json.dump(prof, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"Locked {a.label} = {v['id']} as profile '{a.name}' -> {p}\n"
          f"Use it: narrate.py parse <script> --out <dir> --profile \"{a.name}\"")


def cmd_import(a):
    vid = a.voice_id.split("/")[-1]
    r = subprocess.run(["curl", "-s", f"{N.VOICES_API}/{vid}", "-H", f"x-goog-api-key: {N.key()}"], capture_output=True, text=True)
    d = json.loads(r.stdout or "{}")
    if "error" in d:
        N.die(f"{vid}: {d['error'].get('message')} (is the key on the Google project that made this voice?)")
    model = d.get("model", "").replace("models/", "") or MODEL
    kind = {"prompted": "designed", "replicated": "clone"}.get(d.get("type"), d.get("type"))
    prof = {"name": a.name, "type": kind, "label": a.short or a.name.split()[0], "voice": vid, "model": model,
            "api": "interactions", "temperature": None, "seed": None, "expires": {model: d.get("expire_time")},
            "style": a.style, "accent": "in the voice (never describe it in style)", "strength": "-",
            "notes": f"Imported from an existing voice ID ({d.get('display_name', '')}).",
            "used_on": [a.tour] if a.tour else [], "saved": time.strftime("%Y-%m-%d")}
    if kind == "clone":
        prof["voices"] = {model: vid}
    p = os.path.join(N.PROFILES, f"{N.safe_name(a.name)}.json")
    os.makedirs(N.PROFILES, exist_ok=True)
    json.dump(prof, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"Imported {vid} ({kind}, {model}) as profile '{a.name}' -> {p}")


def cmd_delete(a):
    vid = a.voice_id.split("/")[-1]
    r = subprocess.run(["curl", "-s", "-X", "DELETE", f"{N.VOICES_API}/{vid}", "-H", f"x-goog-api-key: {N.key()}"],
                       capture_output=True, text=True)
    print("deleted" if '"error"' not in r.stdout else r.stdout[:300])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("describe"); s.add_argument("audio"); s.add_argument("--dir", required=True); s.set_defaults(fn=cmd_describe)
    s = sub.add_parser("create"); s.add_argument("dir"); s.add_argument("--label", required=True)
    s.add_argument("--input", required=True); s.add_argument("--count", type=int, default=4)
    s.add_argument("--gender"); s.add_argument("--language-code"); s.add_argument("--base-voice")
    s.add_argument("--display", help="display-name prefix, e.g. the project"); s.set_defaults(fn=cmd_create)
    s = sub.add_parser("audition"); s.add_argument("dir"); s.add_argument("--prefix", required=True)
    s.add_argument("--script", required=True, help="the project's narration.json (from narrate.py parse)")
    s.add_argument("--accent", required=True, help='target accent label, e.g. "Italian speaker of English"')
    s.add_argument("--reference"); s.add_argument("--stress", help="unit ids, e.g. 2.4,21.18 (default: 6 spread over the script)")
    s.add_argument("--takes", type=int, default=3); s.add_argument("--style", default=DEFAULT_STYLE); s.set_defaults(fn=cmd_audition)
    s = sub.add_parser("listen"); s.add_argument("dir"); s.add_argument("--name", required=True)
    s.add_argument("--reference"); s.add_argument("--green", help="label prefix to tag green (macOS Finder)")
    s.add_argument("--out", help="parent folder for the listening folder (default ~/Desktop)"); s.set_defaults(fn=cmd_listen)
    s = sub.add_parser("lock"); s.add_argument("dir"); s.add_argument("--label", required=True); s.add_argument("--name", required=True)
    s.add_argument("--short"); s.add_argument("--style", default=DEFAULT_STYLE); s.add_argument("--tour"); s.set_defaults(fn=cmd_lock)
    s = sub.add_parser("import"); s.add_argument("voice_id"); s.add_argument("--name", required=True)
    s.add_argument("--short"); s.add_argument("--style", default=DEFAULT_STYLE); s.add_argument("--tour"); s.set_defaults(fn=cmd_import)
    s = sub.add_parser("delete"); s.add_argument("voice_id"); s.set_defaults(fn=cmd_delete)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
