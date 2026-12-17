#!/usr/bin/env python3
"""Check a narrator's recording before cloning their voice.

Prints the file's tags (and refuses audio marked by a voice service), the pauses in it,
and a timed Gemini transcript. Says whether Google's consent sentence is there word for
word, suggests --consent-start/--consent-end cut at pauses, and lists pause-bounded
20-30 s stretches after it for the reference clip.

  clone_check.py "<recording>"                # the untouched original
  clone_check.py "<recording>" --no-transcript  # tags and pauses only
"""
import argparse, base64, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrate  # noqa: E402

CONSENT = ("I am the owner of this voice and I consent to Google using this voice "
           "to create a synthetic voice model.")
MARKERS = re.compile(rb"fish\.audio|fishaudio|elevenlabs|eleven ?labs|c2pa|jumbf|"
                     rb"resemble|play\.ht|synthes", re.I)
SCHEMA = {"type": "OBJECT", "properties": {"segments": {"type": "ARRAY", "items": {
    "type": "OBJECT", "properties": {"start": {"type": "STRING"}, "end": {"type": "STRING"},
                                     "text": {"type": "STRING"}},
    "required": ["start", "end", "text"]}}}, "required": ["segments"]}


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def tags(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags",
                        "-of", "json", path], capture_output=True, text=True)
    d = json.loads(r.stdout or "{}")
    out = dict(d.get("format", {}).get("tags", {}))
    for s in d.get("streams", []):
        out.update({f"stream.{k}": v for k, v in s.get("tags", {}).items()})
    return out


def pauses(path, db=-40, min_len=0.35):
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", path, "-af",
                        f"silencedetect=noise={db}dB:d={min_len}", "-f", "null", "-"],
                       capture_output=True, text=True)
    st, out = None, []
    for line in r.stderr.splitlines():
        m = re.search(r"silence_start: ([\d.]+)", line)
        if m:
            st = float(m.group(1))
        m = re.search(r"silence_end: ([\d.]+)", line)
        if m and st is not None:
            end = float(m.group(1))
            if out and st - out[-1][1] < 0.1:      # touching pauses count as one
                out[-1] = (out[-1][0], end)
            else:
                out.append((st, end))
            st = None
    return out


def secs(v):
    """'1:02.5' or '62.5' -> 62.5"""
    v = str(v).strip()
    if ":" in v:
        m, s = v.rsplit(":", 1)
        return int(m or 0) * 60 + float(s)
    return float(v)


def transcribe(path):
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        narrate.to_wav24(path, wav)
        data = base64.b64encode(open(wav, "rb").read()).decode()
    prompt = ("Transcribe this recording verbatim, exactly as spoken, in short segments of one "
              "sentence or phrase each, with start and end times written as M:SS.s (e.g. 1:02.5). Do not correct, "
              "tidy or complete anything the speaker says.")
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "audio/wav", "data": data}}, {"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": SCHEMA}}
    d = narrate.gemini(narrate.CHECK_MODEL, body)
    segs = json.loads("".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]))["segments"]
    for x in segs:
        x["start"], x["end"] = secs(x["start"]), secs(x["end"])
    return segs


def norm(s):
    return re.sub(r"[^a-z' ]", "", s.lower().replace("’", "'")).split()


def snap(t, gaps, side):
    """Move a time to the middle of the nearest pause (within 1.5 s)."""
    best = min(gaps, key=lambda g: abs((g[0] if side == "end" else g[1]) - t), default=None)
    if best and abs((best[0] if side == "end" else best[1]) - t) <= 1.5:
        return round(best[0] + min(0.3, (best[1] - best[0]) / 2), 1) if side == "end" \
            else round(max(best[0], best[1] - 0.3), 1)
    return round(t, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--no-transcript", action="store_true")
    a = ap.parse_args()
    path = a.recording
    dur = duration(path)
    print(f"File: {path}\nLength: {dur:.1f} s")

    t = tags(path)
    print("Tags:", ", ".join(f"{k}={v}" for k, v in t.items()) or "none")
    hits = sorted({m.decode(errors="ignore").lower() for m in MARKERS.findall(open(path, "rb").read())})
    tag_hits = [k for k, v in t.items() if MARKERS.search(f"{k}={v}".encode())]
    if hits or tag_hits:
        print(f"\nREFUSE: voice-service or provenance markers found ({', '.join(hits + tag_hits)}). "
              "The consent must be an authentic, unprocessed recording of the speaker. "
              "Ask for the original file.")
        sys.exit(2)
    print("Markers: none found (no fish.audio, ElevenLabs, C2PA or similar)")

    gaps = pauses(path)
    print(f"Pauses (≥0.35 s under −40 dB): " + (", ".join(f"{s:.1f}–{e:.1f}" for s, e in gaps) or "none"))
    if a.no_transcript:
        return

    segs = transcribe(path)
    print("\nTranscript:")
    for s in segs:
        print(f"  {s['start']:6.1f}–{s['end']:6.1f}  {s['text']}")

    # Find the consent sentence: the shortest run of segments whose words contain it.
    want, found = norm(CONSENT), None
    for i in range(len(segs)):
        for j in range(i, min(i + 4, len(segs))):
            got = norm(" ".join(s["text"] for s in segs[i:j + 1]))
            if " ".join(want) in " ".join(got):
                found = (i, j, True)
                break
            if narrate.word_ratio(" ".join(want), " ".join(got)) > 0.8 and found is None:
                found = (i, j, False)
        if found and found[2]:
            break
    print()
    if not found:
        print("CONSENT: not found. Ask the speaker to record Google's sentence word for word:\n"
              f'  "{CONSENT}"')
        sys.exit(1)
    i, j, exact = found
    heard = " ".join(s["text"] for s in segs[i:j + 1])
    cs, ce = snap(segs[i]["start"], gaps, "start"), snap(segs[j]["end"], gaps, "end")
    if exact:
        print(f"CONSENT: word for word at {cs}–{ce} s  →  --consent-start {cs} --consent-end {ce}")
    else:
        print(f"CONSENT: NOT word for word. Heard: \"{heard}\"\n"
              f"  Ask for a new take of: \"{CONSENT}\"")
    print("  Listen to the cut before cloning; the times come from Gemini, snapped to pauses.")

    # Reference: pause-bounded stretches of 20-30 s after the consent.
    starts = [g[1] for g in gaps if g[1] > ce] or [ce]
    ends = [g[0] for g in gaps if g[0] > ce]
    opts = []
    for s in starts:
        for e in ends:
            if 20 <= e - s <= 30:
                opts.append((round(max(s - 0.1, 0), 1), round(e + 0.1, 1)))
    opts = sorted(set(opts), key=lambda o: -(o[1] - o[0]))[:5]
    print("\nREFERENCE options (pause to pause, 20–30 s, after the consent):")
    for s, e in opts or []:
        text = " ".join(x["text"] for x in segs if x["end"] > s + 0.3 and x["start"] < e - 0.3)
        print(f"  --source-start {s} --source-end {e}  ({e - s:.1f} s)  {text[:110]}…")
    if not opts:
        print("  none found: the narration after the consent has no 20–30 s pause-bounded stretch. "
              "Ask for about a minute of narration in the same sitting.")


if __name__ == "__main__":
    main()
