#!/usr/bin/env python3
"""
Gemini narration: a headless "ElevenLabs" for long-form narration (audio tours, audiobooks, courses).

  parse     script (.txt/.md with headings, or HTML with <h1>/<p>/<break>) -> narration.json + HTML copy
  generate  narration.json -> one 44.1 kHz / 16-bit mono WAV per section, zipped, plus a QC report

Stability comes from generating short units (one script paragraph, or one break-delimited section
of formatter HTML), with the same voice, style prompt and seed every time, then transcribing each
clip with Gemini and regenerating any clip that skips, adds or garbles words. Pauses are real
silence inserted here, never asked of the model.

Needs Python 3 with numpy, curl, ffmpeg and GEMINI_API_KEY in the environment. API calls go through
curl, which avoids Python SSL certificate-store problems on some systems.

In this code a "location" is one section of the script (a tour stop, a chapter, a lesson): one output file.
"""
import argparse, base64, concurrent.futures as cf, difflib, hashlib, html, io, json, os, re
import shutil, subprocess, sys, tempfile, threading, time, unicodedata, wave, zipfile

import numpy as np

# ------------------------------------------------------------------ defaults
TTS_MODEL = "gemini-2.5-pro-preview-tts"   # 3.8 Flash TTS read paragraphs twice in testing
# Models already A/B tested against the default, and why they lost. Add to this after each test.
TESTED = {
    "gemini-3.8-flash-tts": "25 Nov 2026, A/B on section 1 with a built-in voice: read 4 of 12 paragraphs twice",
}
CHECK_MODEL = "gemini-3.8-flash"
VOICE = "Charon"
TEMPERATURE = 0.7
SEED = 1234
SR = 24000                 # Gemini TTS native rate
OUT_SR = 44100
PARA_GAP = 0.6             # silence between paragraphs / units
SPLIT_GAP = 0.35           # silence where one long paragraph had to be split in two
EDGE_PAD = 0.25            # silence at the head and tail of each location file
MAX_UNIT_WORDS = 90        # longer paragraphs are split at sentence boundaries
ATTEMPTS = 3
# Pace check in syllables/s (words/min wrongly failed clean takes full of long words).
# One full narration: median 3.5, 1st-99th percentile 2.4-4.5. The range only catches doubled reads or
# stretched silence; the transcript check does the real work.
PACE_MIN, PACE_MAX = 1.8, 5.5
TARGET_RMS_DB = -20.0      # speech-active RMS every clip is matched to
PEAK_CEIL_DB = -1.0

STYLE_DEFAULT = (
    "You are the narrator of a long-form spoken piece, speaking directly to one listener. "
    "Warm, clear, calm and unhurried, like a knowledgeable friend. "
    "Keep the same voice, pace, energy and loudness throughout; no dramatic swings."
)

LANG_STYLES = {
    "it-uk": ("Accent: the narrator is Italian and has lived in the UK for many years. English is "
              "fluent, with a light British cadence and only a subtle Italian lilt. Never a "
              "stereotyped or exaggerated Italian accent, and never a caricature. "
              "Italian names, places and words are pronounced correctly, the way a native "
              "Italian speaker says them, then the sentence carries on in natural English."),
}

# ------------------------------------------------------------------ voice design
# Gemini's 30 prebuilt voices. Character words are Google's; gender is as commonly reported,
# so auditions confirm by ear. "tour" marks voices that suit calm long-form narration.
VOICES = {
    "female": {"Sulafat": "Warm", "Kore": "Firm", "Vindemiatrix": "Gentle", "Gacrux": "Mature",
               "Erinome": "Clear", "Despina": "Smooth", "Achernar": "Soft", "Callirrhoe": "Easy-going",
               "Aoede": "Breezy", "Autonoe": "Bright", "Zephyr": "Bright", "Leda": "Youthful",
               "Laomedeia": "Upbeat", "Pulcherrima": "Forward"},
    "male": {"Charon": "Informative", "Orus": "Firm", "Sadaltager": "Knowledgeable", "Iapetus": "Clear",
             "Schedar": "Even", "Algieba": "Smooth", "Rasalgethi": "Informative", "Achird": "Friendly",
             "Umbriel": "Easy-going", "Alnilam": "Firm", "Enceladus": "Breathy", "Algenib": "Gravelly",
             "Zubenelgenubi": "Casual", "Puck": "Upbeat", "Sadachbia": "Lively", "Fenrir": "Excitable"},
}
TOUR_PICKS = {"female": ["Sulafat", "Kore", "Vindemiatrix", "Gacrux"],
              "male": ["Charon", "Orus", "Sadaltager", "Iapetus"]}

ACCENTS = {
    "it-uk": "the narrator is Italian and has lived in the UK for many years, so the English has a "
             "British cadence with an Italian lilt",
    "british": "neutral, modern British English (not posh RP, not regional)",
    "american": "neutral General American English",
    "irish": "a natural Irish accent",
    "scottish": "a natural Scottish accent",
    "australian": "a natural Australian accent",
    "south-african": "a natural South African English accent",
    "french-uk": "the narrator is French and has lived in the UK for many years, so the English has a "
                 "British cadence with a French lilt",
    "spanish-uk": "the narrator is Spanish and has lived in the UK for many years, so the English has a "
                  "British cadence with a Spanish lilt",
}
STRENGTHS = {
    "subtle": "subtle. Only a light lilt in the rhythm and a few vowels; otherwise fluent and easy "
              "for any listener to follow",
    "moderate": "moderate. Clearly noticeable in the vowels and rhythm, but relaxed and natural, the "
                "way this person really speaks",
    "strong": "strong. A full, authentic accent, while every word stays clear for an international "
              "listener",
}
# Saved voice profiles. GEMINI_VOICE_PROFILES moves them out of the tool folder. Never commit this folder:
# it holds voice IDs and, for clones, a real person's voice and consent recording.
PROFILES = os.path.expanduser(os.environ.get("GEMINI_VOICE_PROFILES") or
                              os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles"))


def compose_style(accent, strength="subtle", notes=""):
    """Style direction from the voice-design answers. accent = preset key or free text."""
    s = STYLE_DEFAULT
    if accent == "it-uk" and strength == "subtle":
        s += "\n" + LANG_STYLES["it-uk"]        # the wording that tested best for a subtle accent
    elif accent:
        desc = ACCENTS.get(accent, accent)
        s += (f"\nAccent: {desc}. Accent strength: {STRENGTHS.get(strength, strength)}. Never a "
              f"stereotyped, exaggerated or caricatured accent. Local names, places and words are "
              f"pronounced correctly, the way a native speaker says them, then the sentence carries "
              f"on naturally.")
    if notes:
        s += f"\nProducer's direction (follow it closely): {notes.strip()}"
    return s


def load_profile(name):
    p = name if os.path.exists(name) else os.path.join(PROFILES, f"{safe_name(name)}.json")
    if not os.path.exists(p):
        die(f"no profile '{name}' (see: narrate.py profile list)")
    return json.load(open(p, encoding="utf-8"))


API ="https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
INTERACTIONS_API = "https://generativelanguage.googleapis.com/v1beta/interactions"
VOICES_API = "https://generativelanguage.googleapis.com/v1beta/voices"
LIVE_HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_tts.mjs")

# ------------------------------------------------------------------ cloned (replicated) voices
# A clone is a voice_... ID made from a 10-30 s clip plus the speaker's spoken consent
# (POST /v1beta/voices). Only gemini-3.8-flash-tts, gemini-3.8-flash-lite-tts and gemini-4-live
# take one, and the ID only works on the model it was made for, so a clone profile keeps one ID
# per model. Google's guidance: keep the style short and let the voice clip carry the accent;
# long style blocks are "the most common cause of voice drift".
CLONE_MODELS = ["gemini-3.8-flash-tts", "gemini-4-live"]
CLONE_STYLE = "warm, calm and unhurried, speaking directly to the listener"
LIVE_SYSTEM = ("You are a text-to-speech reader for long-form narration. Read the user "
               "message aloud exactly as written, word for word, then stop. Never answer, greet, "
               "comment on it, or add any words. Delivery: {style}.")


def is_clone_voice(v):
    return str(v).startswith(("voice_", "voicekey_"))


def die(msg):
    sys.exit(f"error: {msg}")


# ------------------------------------------------------------------ text helpers
SENT_RE = re.compile(r'(?<=[.!?…])["”’)]?\s+(?=["“‘(]?[A-Z0-9À-Ý])')
ABBR = ("St.", "Mr.", "Mrs.", "Dr.", "Ms.", "e.g.", "i.e.", "c.", "approx.", "No.")


def sentences(text):
    parts, buf = [], ""
    for piece in SENT_RE.split(text.strip()):
        buf = f"{buf} {piece}".strip() if buf else piece
        if buf.split()[-1] not in ABBR:   # whole word: 'epidemic.' is not 'c.'
            parts.append(buf)
            buf = ""
    if buf:
        parts.append(buf)
    return [p.strip() for p in parts if p.strip()]


def words(text):
    return len(re.findall(r"\w+(?:['’]\w+)?", text))


def chunk_sentences(sents, limit):
    """Group sentences into chunks of at most ~limit words."""
    chunks, cur = [], []
    for s in sents:
        if cur and words(" ".join(cur + [s])) > limit:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def safe_name(s):
    s = s.replace(":", "")
    s = re.sub(r'[\\/?*<>|"]', "", s)
    s = re.sub(r"\s+", "_", s.strip())
    return s


PAUSE_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
                      r"(?:sec|secs|second|seconds|s)\.?\s*(?:pause)?\s*\]", re.I)
NUMWORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten".split())}


def pause_secs(tok):
    tok = tok.lower()
    return float(NUMWORDS.get(tok, tok))


# ------------------------------------------------------------------ parsing
def units_from_paragraphs(paras):
    """paras: list of ('text', str) | ('pause', secs). -> location units."""
    units = []
    for kind, val in paras:
        if kind == "pause":
            units.append({"type": "pause", "secs": val})
            continue
        chunks = chunk_sentences(sentences(val), MAX_UNIT_WORDS)
        for j, c in enumerate(chunks):
            units.append({"type": "speech", "text": c,
                          "gap_after": SPLIT_GAP if j < len(chunks) - 1 else PARA_GAP})
    return units


def parse_text(path):
    """Plain text or Markdown. A section starts at a heading line: '# Name', '## Name' or '1. Name'
    (alone on its line). Paragraphs are separated by blank lines. '::' alone gives 2 s of silence and
    '[N sec pause]' gives N s."""
    txt = open(path, encoding="utf-8").read().replace("\r", "\n")
    head = re.compile(r"^(?:#{1,2}\s+(?:(\d{1,3})[.:]\s*)?(.+?)|(\d{1,3})\.\s+(.+?))\s*$", re.M)
    seq = [m for m in head.finditer(txt)
           if m.group(2) or (m.group(4) and len(m.group(4).split()) <= 12 and not m.group(4).endswith((".", "!", "?")))]
    if not seq:
        die("no section headings found: start each section with '# Name' (or '1. Name' on its own line)")
    locs = []
    for i, m in enumerate(seq):
        num = m.group(1) or m.group(3)
        name = (m.group(2) or m.group(4)).strip()
        body = txt[m.end(): seq[i + 1].start() if i + 1 < len(seq) else len(txt)]
        paras, notes = [], []
        for block in re.split(r"\n\s*\n", body):
            block = re.sub(r"\s*\n\s*", " ", block).strip()
            if not block:
                continue
            if block == "::":
                paras.append(("pause", 2.0))
                continue
            # inline pauses split a block
            pos = 0
            for pm in PAUSE_RE.finditer(block):
                pre = block[pos:pm.start()].strip()
                if pre:
                    paras.append(("text", pre))
                paras.append(("pause", pause_secs(pm.group(1))))
                pos = pm.end()
            rest = block[pos:].strip()
            if rest:
                if re.search(r"\[[^\]]*\]", rest):
                    notes.append(f"bracketed text will be spoken: {re.findall(r'\[[^\]]*\]', rest)}")
                paras.append(("text", rest))
        # collapse consecutive pauses into the longest one
        merged = []
        for p in paras:
            if p[0] == "pause" and merged and merged[-1][0] == "pause":
                merged[-1] = ("pause", max(merged[-1][1], p[1]))
            else:
                merged.append(p)
        while merged and merged[-1][0] == "pause":
            merged.pop()
        while merged and merged[0][0] == "pause":
            merged.pop(0)
        locs.append({"n": int(num) if num else i + 1, "name": name, "max_secs": None,
                     "notes": notes, "units": units_from_paragraphs(merged)})
    return locs


def parse_html(path):
    raw = open(path, encoding="utf-8").read()
    toks = re.finditer(r"<h1>(.*?)</h1>|<p>(.*?)</p>|<break\s+time=['\"]([\d.]+)s['\"]\s*/>", raw, re.S)
    locs, cur = [], None
    for t in toks:
        if t.group(1) is not None:
            title = html.unescape(re.sub(r"<[^>]+>", "", t.group(1))).strip()
            m = re.match(r"(?:Chapter\s+)?(\d+)[:.]\s*(.*)", title)
            n, name = (int(m.group(1)), m.group(2).strip()) if m else (len(locs) + 1, title)
            cur = {"n": n, "name": name, "max_secs": None, "notes": [], "_items": []}
            locs.append(cur)
        elif cur is None:
            continue
        elif t.group(2) is not None:
            cur["_items"].append(("s", html.unescape(re.sub(r"<[^>]+>", "", t.group(2))).strip()))
        else:
            cur["_items"].append(("pause", float(t.group(3))))
    if not locs:
        die("no <h1> sections found in the HTML")
    for loc in locs:
        # sentences between breaks form one section; long sections split at ~MAX_UNIT_WORDS
        paras, sec = [], []
        for kind, val in loc.pop("_items") + [("pause", None)]:
            if kind == "s":
                if val:
                    sec.append(val)
                continue
            if sec:
                paras.append(("text", " ".join(sec)))
                sec = []
            if val is not None:
                if paras and paras[-1][0] == "pause":
                    paras[-1] = ("pause", max(paras[-1][1], val))
                elif paras:
                    paras.append(("pause", val))
        while paras and paras[-1][0] == "pause":
            paras.pop()
        units = units_from_paragraphs(paras)
        # within one break section the chunks are paragraph-equivalents: use the normal gap
        for u in units:
            if u["type"] == "speech":
                u["gap_after"] = PARA_GAP
        loc["units"] = units
    return locs


def write_formatter_html(locs, path):
    out = ["<!DOCTYPE html><html><head><title>Audio Script</title></head><body>"]
    for loc in locs:
        out.append(f"<h1>Chapter {loc['n']}: {html.escape(loc['name'], quote=False)}</h1>")
        for u in loc["units"]:
            if u["type"] == "pause":
                out.append(f"<break time='{u['secs']:g}s' />")
            else:
                for s in sentences(u["text"]):
                    out.append(f"<p>{html.escape(s, quote=False)}</p>")
    out.append("</body></html>")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")


def cmd_parse(a):
    src = os.path.abspath(a.script)
    if not os.path.exists(src):
        die(f"not found: {src}")
    locs = parse_html(src) if src.lower().endswith((".html", ".htm")) else parse_text(src)
    tour = a.tour or os.path.splitext(os.path.basename(src))[0].strip()
    os.makedirs(a.out, exist_ok=True)
    voice, model, voices, label = a.voice, a.model or TTS_MODEL, None, None
    if a.profile:
        prof = load_profile(a.profile)
        style, voice = prof["style"], prof["voice"]
        model = a.model or prof.get("model") or TTS_MODEL
        if prof.get("voices"):                      # a clone: one voice ID per model
            voices, label = prof["voices"], prof.get("label")
            if model not in voices:
                die(f"profile '{a.profile}' has no voice for {model} (has: {', '.join(voices)})")
            voice = voices[model]
    else:
        style = STYLE_DEFAULT
        if a.lang in LANG_STYLES:
            style += "\n" + LANG_STYLES[a.lang]
        elif a.lang:
            style += "\n" + a.lang
    data = {"tour": tour, "source": src,
            "settings": {"voice": voice, "model": model, "check_model": CHECK_MODEL,
                         "temperature": TEMPERATURE, "seed": SEED, "style": style,
                         "profile": a.profile or None, "voices": voices, "voice_label": label},
            "locations": locs}
    if a.profile:                                   # a profile may fix the API and sampling too
        for k in ("api", "prompt", "temperature", "seed"):
            if k in prof:
                data["settings"][k] = prof[k]
    jp = os.path.join(a.out, "narration.json")
    if os.path.exists(jp) and not a.force:
        die(f"{jp} exists; pass --force to overwrite it (cached audio is kept)")
    json.dump(data, open(jp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_formatter_html(locs, os.path.join(a.out, f"{safe_name(tour)}_Gemini.html"))
    tw = 0
    print(f"Title: {tour}\nSections: {len(locs)}\n")
    for loc in locs:
        sp = [u for u in loc["units"] if u["type"] == "speech"]
        w = sum(words(u["text"]) for u in sp)
        tw += w
        pz = [f"{u['secs']:g}" for u in loc["units"] if u["type"] == "pause"]
        mx = f"{loc['max_secs']}s" if loc.get("max_secs") else "-"
        print(f"{loc['n']:>3}. {loc['name'][:60]:<60} {w:>4} w  {len(sp):>2} units  "
              f"pauses[{','.join(pz)}]  max {mx}")
        for n in loc["notes"]:
            print(f"      ! {n}")
    print(f"\nTotal words: {tw}  (~{tw / 150:.0f} min at 150 wpm)")
    print(f"Wrote {jp}")


# ------------------------------------------------------------------ Gemini calls
_key = None


def key():
    global _key
    if _key is None:
        _key = os.environ.get("GEMINI_API_KEY")
        kf = os.path.expanduser("~/.config/gemini/api_key")      # optional key file, never in the repo
        if not _key and os.path.exists(kf):
            _key = open(kf).read().strip()
        if not _key:
            die("GEMINI_API_KEY is not set (export it in your shell profile)")
    return _key


def post_json(url, body, ok, timeout=300, tries=6):
    """POST via curl with retries on transient errors. ok(d) says whether a 200 is usable."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(body, f)
        req = f.name
    try:
        last = ""
        for attempt in range(tries):
            r = subprocess.run(
                ["curl", "-sS", "--max-time", str(timeout), "-w", "\n%{http_code}",
                 url, "-H", f"x-goog-api-key: {key()}",
                 "-H", "Content-Type: application/json", "--data-binary", f"@{req}"],
                capture_output=True, text=True)
            out = r.stdout
            code = out.rsplit("\n", 1)[-1] if "\n" in out else "000"
            payload = out.rsplit("\n", 1)[0] if "\n" in out else out
            if code == "200":
                d = json.loads(payload)
                if ok(d):
                    return d
                last = f"empty response: {payload[:300]}"
            else:
                last = f"HTTP {code}: {payload[:300]} {r.stderr[:200]}"
                if code not in ("000", "429", "500", "502", "503", "504"):
                    raise RuntimeError(last)
            time.sleep(min(60, 4 * 2 ** attempt))
        raise RuntimeError(last)
    finally:
        os.unlink(req)


def gemini(model, body, timeout=300):
    """generateContent. Returns parsed JSON."""
    return post_json(API.format(model=model), body, timeout=timeout,
                     ok=lambda d: d.get("candidates")
                     and d["candidates"][0].get("content", {}).get("parts"))


def decode_audio(part):
    mime = part["mimeType"]
    raw = base64.b64decode(part["data"])
    if raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw)) as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            pcm = w.readframes(w.getnframes())
        if sw != 2:
            raise RuntimeError(f"unexpected sample width {sw}")
    else:
        m = re.search(r"rate=(\d+)", mime)
        sr, ch, pcm = (int(m.group(1)) if m else SR), 1, raw
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        raise RuntimeError(f"unexpected sample rate {sr}")
    return x


def tts_prompt(style, text, plain=False):
    if plain:                                   # Iain's Nov 2026 test format: instruction, then the text
        return f"{style}\n\nTranscript:\n{text}"
    return (f"{style}\n\nRead the transcript below aloud exactly as written, word for word. "
            f"Do not add, skip, repeat or change any words, and do not read these notes aloud.\n\n"
            f"TRANSCRIPT:\n{text}")


def tts_clone(settings, text, seed):
    """3.8 TTS models with a voice_... ID: the Interactions API. The text is read verbatim;
    delivery goes in speech_metadata.style, kept short."""
    content = {"type": "text", "text": text}
    if settings.get("style"):
        content["annotations"] = [{"type": "speech_metadata", "style": settings["style"]}]
    body = {"model": settings["model"],
            "input": [{"type": "user_input", "content": [content]}],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": settings["voice"]}]}}
    if settings.get("temperature") is not None:
        body["generation_config"]["temperature"] = settings["temperature"]
    if seed is not None:
        body["generation_config"]["seed"] = seed

    def audio_of(d):
        return [c for s in d.get("steps", []) if s.get("type") == "model_output"
                for c in s.get("content", []) if c.get("type") == "audio" and c.get("data")]
    d = post_json(INTERACTIONS_API, body, ok=lambda d: bool(audio_of(d)))
    a = audio_of(d)[-1]
    return decode_audio({"mimeType": a.get("mime_type", "audio/wav"), "data": a["data"]})


def tts_live(settings, text, seed):
    """Live models (gemini-4-live) only speak over the Live API WebSocket: live_tts.mjs."""
    req = {"model": settings["model"], "voice": settings["voice"], "text": text,
           "system": settings.get("live_system") or LIVE_SYSTEM.format(style=settings.get("style") or CLONE_STYLE),
           "temperature": settings["temperature"], "timeout_s": 240}
    last = ""
    for attempt in range(4):
        r = subprocess.run(["node", LIVE_HELPER], input=json.dumps(req), capture_output=True,
                           text=True, env={**os.environ, "GEMINI_API_KEY": key()})
        if r.returncode == 0:
            d = json.loads(r.stdout)
            pcm = base64.b64encode(base64.b64decode(d["pcm_b64"])).decode()
            if pcm:
                return decode_audio({"mimeType": f"audio/pcm;rate={d['rate']}", "data": pcm})
            last = "no audio"
        else:
            last = r.stderr.strip()[:300]
            if "API key" in last or "not found" in last.lower():
                break
        time.sleep(4 * 2 ** attempt)
    raise RuntimeError(f"Live TTS failed: {last}")


def tts(settings, text, seed):
    if is_clone_voice(settings["voice"]) or settings.get("api") == "interactions":
        # stored voices always; built-in voices too when the project asks for the 3.8 style field
        return (tts_live if "live" in settings["model"] else tts_clone)(settings, text, seed)
    gc = {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {
        "prebuiltVoiceConfig": {"voiceName": settings["voice"]}}}}
    if settings.get("temperature") is not None:
        gc["temperature"] = settings["temperature"]
    if seed is not None:
        gc["seed"] = seed
    body = {"contents": [{"role": "user", "parts": [
        {"text": tts_prompt(settings["style"], text, settings.get("prompt") == "plain")}]}],
        "generationConfig": gc}
    d = gemini(settings["model"], body)
    for p in d["candidates"][0]["content"]["parts"]:
        if "inlineData" in p:
            return decode_audio(p["inlineData"])
    raise RuntimeError("no audio in response")


CHECK_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "transcript": {"type": "STRING"},
        "issues": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "type": {"type": "STRING", "enum": ["skipped", "added", "repeated", "substituted",
                                                "garbled", "instructions_read", "noise",
                                                "long_silence", "mispronounced", "voice_change"]},
            "detail": {"type": "STRING"}}, "required": ["type", "detail"]}},
    },
    "required": ["transcript", "issues"],
}


def check_clip(settings, x, text):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    prompt = (
        "You are proof-listening a recorded line of narration against its script.\n"
        "1. Transcribe the audio verbatim into 'transcript' (write numbers the way the script does).\n"
        "2. List every real problem in 'issues': words skipped, added, repeated or substituted; "
        "garbled or unintelligible words; any of the director's notes read aloud; non-speech noise "
        "or artefacts; a silence longer than about 1.5 seconds inside the speech; a clear "
        "mispronunciation; or the voice suddenly changing character or accent. A number read in any "
        "normal spoken form (1807 as 'eighteen oh seven') is not a problem. Ordinary pauses, "
        "breaths and intonation are not problems. If there are none, return an empty list.\n\n"
        f"SCRIPT:\n{text}")
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(buf.getvalue()).decode()}},
        {"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": CHECK_SCHEMA}}
    d = gemini(settings["check_model"], body)
    txt = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        # A cut-off answer usually means a runaway take (minutes of looping audio): retake it.
        return {"transcript": "", "issues": [{"type": "garbled", "detail":
                "the checker's answer was cut off or unreadable (likely a runaway take)"}]}


# ------------------------------------------------------------------ audio helpers
FR = int(SR * 0.01)


def frame_db(x):
    n = len(x) // FR
    if n == 0:
        return np.array([-120.0])
    f = x[: n * FR].reshape(n, FR)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-9)


def trim(x, thr=-45.0, pre=0.06, post=0.15):
    db = frame_db(x)
    act = np.where(db > thr)[0]
    if len(act) == 0:
        return x[:0]
    a = max(0, act[0] * FR - int(pre * SR))
    b = min(len(x), (act[-1] + 1) * FR + int(post * SR))
    y = x[a:b].copy()
    fi, fo = min(len(y), int(0.01 * SR)), min(len(y), int(0.03 * SR))
    y[:fi] *= np.linspace(0, 1, fi)
    y[len(y) - fo:] *= np.linspace(1, 0, fo)
    return y


def longest_inner_silence(x, thr=-45.0):
    db = frame_db(x) > thr
    act = np.where(db)[0]
    if len(act) < 2:
        return 0.0
    gaps = np.diff(act) - 1
    return float(gaps.max()) * 0.01


def level(x):
    db = frame_db(x)
    act = db[db > -45]
    if len(act) == 0:
        return x
    rms_db = 10 * np.log10(np.mean(10 ** (act / 10)))
    g = 10 ** ((TARGET_RMS_DB - rms_db) / 20)
    pk = np.abs(x).max() * g
    ceil = 10 ** (PEAK_CEIL_DB / 20)
    if pk > ceil:
        g *= ceil / pk
    return x * g


def write_out(x, path):
    """float32 @24k -> 44.1 kHz 16-bit mono WAV via ffmpeg (high-quality swr, triangular dither)."""
    tmp = path + ".part.wav"
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
         "-af", f"aresample={OUT_SR}:filter_size=64:phase_shift=10:cutoff=0.97:dither_method=triangular",
         "-ar", str(OUT_SR), "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", tmp],
        input=x.astype("<f4").tobytes(), capture_output=True)
    if p.returncode:
        die(f"ffmpeg failed: {p.stderr.decode()[:400]}")
    os.replace(tmp, path)


def save_wav24(x, path):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def load_wav24(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


# ------------------------------------------------------------------ generate
def norm_words(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'")
    return re.findall(r"[a-z]+(?:'[a-z]+)?", s)   # digits dropped: numbers are judged by the checker


def word_ratio(a, b):
    wa, wb = norm_words(a), norm_words(b)
    if not wa:
        return 1.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


SERIOUS = {"skipped", "added", "repeated", "substituted", "garbled", "instructions_read", "noise",
           "long_silence", "voice_change"}


def score(res):
    """Lower is better. A clip passes when it scores 0."""
    serious = [i for i in res["issues"] if i["type"] in SERIOUS]
    pen = 10 * len(serious) + len(res["issues"]) - len(serious)
    if res["ratio"] < 0.9:
        pen += 10
    if res["inner_silence"] > 1.6:
        pen += 10
    if not PACE_MIN <= res["sps"] <= PACE_MAX:
        pen += 10
    j = res.get("judge")
    if j and not judge_passes(j):
        pen += 10 + max(0, 10 - j["same_voice"])      # closest-sounding failure wins if nothing passes
    return pen


# ------------------------------------------------------------------ Gemini 4 accent/voice gate (14 Dec 2026)
# In one project, per-sentence takes with a built-in voice passed the transcript check but drifted in accent
# (some Irish) on 21 of 30 sections. With --judge-ref, every take that passes the transcript check is also
# judged by Gemini 4 against the approved voice (accent_judge.py) and must have the --judge-accent label with
# same_voice >= 7.
JUDGE_MIN_VOICE = 7
_judge_ref = {}


JUDGE_ACCENT = None     # set per project with --judge-accent (required with --judge-ref)


def judge_passes(j):
    return j["accent"] == JUDGE_ACCENT and j["same_voice"] >= JUDGE_MIN_VOICE


def judge_take(settings, wp, res):
    """Attach a Gemini 4 judgement to a take that otherwise passes; cached next to the WAV."""
    import accent_judge as J
    ref = settings["judge_ref"]
    if ref not in _judge_ref:
        _judge_ref[ref] = J.mp3_b64(ref)
    res["judge"] = J.judge(_judge_ref[ref], wp, wp[:-4] + ".judge.json")
    return res


def syllables(text):
    n = 0
    for w in re.findall(r"[A-Za-zÀ-ÿ']+", text.lower()):
        k = len(re.findall(r"[aeiouyàèéìòù]+", w))
        if w.endswith("e") and len(w) > 3 and not w.endswith(("le", "ee")):
            k -= 1
        n += max(1, k)
    return n


def unit_key(settings, text, attempt):
    seed = settings["seed"] + attempt if settings.get("seed") is not None else f"noseed-{attempt}"
    parts = [settings["model"], settings["voice"], settings["style"], settings["temperature"], seed, text]
    extra = {k: settings[k] for k in ("api", "prompt") if settings.get(k)}
    if extra:
        parts.append(extra)
    h = hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:16]
    return h


def split_key(settings, text):
    return "split_" + unit_key(settings, text, 0)


def render_split(settings, text, cache, log, label, check, attempts):
    """Fallback for a paragraph still flagged after every take: generate it sentence by sentence
    (each with its own takes and check), level each sentence and join them with SPLIT_GAP.
    Cached under split_key, so reruns reuse it."""
    wp, jp = (os.path.join(cache, split_key(settings, text) + e) for e in (".wav", ".json"))
    if os.path.exists(wp) and os.path.exists(jp):
        x, res = load_wav24(wp), json.load(open(jp))
        res["score"] = score(res)
        return x, res
    sents = sentences(text)
    log(f"  {label}: rebuilding sentence by sentence ({len(sents)} sentences)")
    parts, rs = [], []
    for si, s in enumerate(sents):
        x, r = render_unit(settings, s, cache, log, f"{label} s{si + 1}", check, attempts, split=False)
        parts.append(level(x))
        if si < len(sents) - 1:
            parts.append(np.zeros(int(SPLIT_GAP * SR), np.float32))
        rs.append(r)
    x = np.concatenate(parts)
    dur = len(x) / SR
    res = {"attempt": attempts + 1, "split": len(sents), "dur": round(dur, 2),
           "wpm": round(words(text) / max(dur, 0.1) * 60, 1),
           "sps": round(syllables(text) / max(dur, 0.1), 2),
           "inner_silence": max(r["inner_silence"] for r in rs),
           "issues": [dict(i, detail=f"sentence {si + 1}: {i['detail']}")
                      for si, r in enumerate(rs) for i in r["issues"]],
           "ratio": min(r["ratio"] for r in rs),
           "transcript": " ".join(r.get("transcript", "") for r in rs)}
    res["score"] = score(res)
    save_wav24(x, wp)
    json.dump(res, open(jp, "w"), indent=1, ensure_ascii=False)
    return x, res


def render_unit(settings, text, cache, log, label, check=True, attempts=ATTEMPTS, split=True):
    best = render_takes(settings, text, cache, log, label, check, attempts)
    if split and check and best[1]["score"] > 0 and len(sentences(text)) > 1:
        alt = render_split(settings, text, cache, log, label, check, attempts)
        if alt[1]["score"] < best[1]["score"]:
            log(f"  {label}: kept the sentence-by-sentence version (score {alt[1]['score']} "
                f"against {best[1]['score']})")
            return alt
    return best


def render_takes(settings, text, cache, log, label, check=True, attempts=ATTEMPTS):
    best = None
    for attempt in range(attempts):
        k = unit_key(settings, text, attempt)
        wp, jp = os.path.join(cache, k + ".wav"), os.path.join(cache, k + ".json")
        if os.path.exists(wp) and os.path.exists(jp):
            x, res = load_wav24(wp), json.load(open(jp))
            res["sps"] = round(syllables(text) / max(res["dur"], 0.1), 2)
            res["score"] = score(res)          # re-score so check changes apply to cached takes
        else:
            x = trim(tts(settings, text, None if settings.get("seed") is None else settings["seed"] + attempt))
            dur = len(x) / SR
            res = {"attempt": attempt + 1, "dur": round(dur, 2),
                   "wpm": round(words(text) / max(dur, 0.1) * 60, 1),
                   "sps": round(syllables(text) / max(dur, 0.1), 2),
                   "inner_silence": round(longest_inner_silence(x), 2), "issues": [], "ratio": 1.0,
                   "transcript": ""}
            if len(x) == 0:
                res["issues"].append({"type": "garbled", "detail": "no audio"})
            elif check:
                c = check_clip(settings, x, text)
                res["transcript"], res["issues"] = c["transcript"], c["issues"]
                res["ratio"] = round(word_ratio(text, c["transcript"]), 3)
            res["score"] = score(res)
            save_wav24(x, wp)
            json.dump(res, open(jp, "w"), indent=1, ensure_ascii=False)
        if settings.get("judge_ref") and check and res["score"] == 0 and "judge" not in res:
            judge_take(settings, wp, res)
            res["score"] = score(res)
            json.dump(res, open(jp, "w"), indent=1, ensure_ascii=False)
        if best is None or res["score"] < best[1]["score"]:
            best = (x, res)
        if res["score"] == 0:
            break
        jd = res.get("judge")
        log(f"  {label}: attempt {attempt + 1} flagged "
            + (f"by the judge ({jd['accent']}, same voice {jd['same_voice']}: {jd['differences'][:60]}) " if jd and not judge_passes(jd) else "")
            + f"{[i['type'] for i in res['issues']] or ''} ratio {res['ratio']} {res['sps']} syl/s "
            f"gap {res['inner_silence']}s")
    return best


def cmd_generate(a):
    d = os.path.abspath(a.dir)
    jp = os.path.join(d, "narration.json")
    data = json.load(open(jp, encoding="utf-8"))
    st = dict(data["settings"])
    for k in ("voice", "model"):
        if getattr(a, k):
            st[k] = getattr(a, k)
    if a.model and not a.voice and st.get("voices"):     # a clone: switch to that model's voice ID
        if a.model not in st["voices"]:
            die(f"this clone has no voice for {a.model} (has: {', '.join(st['voices'])})")
        st["voice"] = st["voices"][a.model]
    if a.style_file:
        st["style"] = open(a.style_file, encoding="utf-8").read().strip()
    if a.temperature is not None:
        st["temperature"] = a.temperature
    if a.check_model:            # only new takes are checked by it; cached takes keep their results
        st["check_model"] = a.check_model
    if a.judge_ref:              # Gemini 4 accent/voice gate against the approved voice
        if not a.judge_accent:
            die('--judge-ref needs --judge-accent, e.g. "Spanish speaker of English"')
        st["judge_ref"] = os.path.abspath(a.judge_ref)
    if a.judge_accent:
        global JUDGE_ACCENT
        JUDGE_ACCENT = a.judge_accent
        import accent_judge
        accent_judge.set_target(a.judge_accent)
    if a.judge_min_voice is not None:   # 0 = accent guard only (the same-voice score didn't track the human ear)
        global JUDGE_MIN_VOICE
        JUDGE_MIN_VOICE = a.judge_min_voice
    cache = os.path.join(d, ".cache")
    os.makedirs(cache, exist_ok=True)
    only = set()
    if a.only:
        for part in a.only.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                only.update(range(int(lo), int(hi) + 1))
            else:
                only.add(int(part))
    locs = [l for l in data["locations"] if not only or l["n"] in only]
    tag = a.tag or (f"Gemini_{safe_name(st['voice_label'])}_{st['model']}" if st.get("voice_label")
                    else f"Gemini_{st['voice']}")
    folder = f"{tag}_{safe_name(data['tour'])}"
    outdir = os.path.join(d, folder)
    os.makedirs(outdir, exist_ok=True)

    lock = threading.Lock()

    def log(m):
        with lock:
            print(m, flush=True)

    jobs = [(li, ui, u["text"]) for li, l in enumerate(locs)
            for ui, u in enumerate(l["units"]) if u["type"] == "speech"]
    log(f"{len(locs)} locations, {len(jobs)} clips, voice {st['voice']}, model {st['model']}")
    results, done = {}, [0]
    t0 = time.time()

    def run(job):
        li, ui, text = job
        lab = f"{locs[li]['n']}.{ui + 1}"
        r = render_unit(st, text, cache, log, lab, check=not a.no_check, attempts=a.attempts)
        with lock:
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == len(jobs):
                print(f"  {done[0]}/{len(jobs)} clips ({time.time() - t0:.0f}s)", flush=True)
        return job, r

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for fut in cf.as_completed([ex.submit(run, j) for j in jobs]):
            (li, ui, _), r = fut.result()
            results[(li, ui)] = r

    report = [f"# Gemini narration QC: {data['tour']}", "",
              f"Voice **{st.get('voice_label') or st['voice']}**"
              + (f" (`{st['voice']}`)" if st.get("voice_label") else "")
              + f", model `{st['model']}`, temperature {st['temperature']}, "
              f"seed {st['seed']}. Checked by `{st['check_model']}`.", "",
              "| # | Section | Length | Max | Clips | Retried | Still flagged |",
              "|---|---|---|---|---|---|---|"]
    flagged_detail, files, levels, rebuilt = [], [], [], []
    for li, loc in enumerate(locs):
        parts = [np.zeros(int(EDGE_PAD * SR), np.float32)]
        retried, flagged = 0, 0
        units = loc["units"]
        for ui, u in enumerate(units):
            if u["type"] == "pause":
                parts.append(np.zeros(int(u["secs"] * SR), np.float32))
                continue
            x, res = results[(li, ui)]
            if res["attempt"] > 1:
                retried += 1
            if res.get("split"):
                rebuilt.append(f"- **{loc['n']}.{ui + 1}** ({loc['name']}), {res['split']} sentences")
            if res["score"] > 0:
                flagged += 1
                flagged_detail.append(
                    f"- **{loc['n']}.{ui + 1}** ({loc['name']}): "
                    + "; ".join(f"{i['type']}: {i['detail']}" for i in res["issues"])
                    + (f"; transcript match {res['ratio']}" if res["ratio"] < 0.9 else "")
                    + (f"; {res['inner_silence']}s silence" if res["inner_silence"] > 1.6 else "")
                    + (f"; pace {res['sps']} syllables/s" if not PACE_MIN <= res["sps"] <= PACE_MAX else "")
                    + f"\n  > {u['text']}")
            parts.append(level(x))
            nxt = units[ui + 1] if ui + 1 < len(units) else None
            if nxt is not None and nxt["type"] == "speech":
                parts.append(np.zeros(int(u["gap_after"] * SR), np.float32))
        parts.append(np.zeros(int(EDGE_PAD * SR), np.float32))
        y = np.concatenate(parts)
        name = f"{loc['n'] - 1:02d}_Chapter_{loc['n']}_{safe_name(loc['name'])}.wav"
        write_out(y, os.path.join(outdir, name))
        files.append(name)
        dur = len(y) / SR
        mx = loc.get("max_secs")
        over = " ⚠" if mx and dur > mx else ""
        report.append(f"| {loc['n']} | {loc['name']} | {dur:.0f}s{over} | {mx or '-'}{'s' if mx else ''} | "
                      f"{sum(1 for u in units if u['type'] == 'speech')} | {retried} | {flagged} |")
    report += ["", "## Clips still flagged after retries", ""]
    report += flagged_detail or ["None. Every clip passed the transcript check."]
    if rebuilt:
        report += ["", "## Paragraphs rebuilt sentence by sentence",
                   "", "These failed every whole-paragraph take. Listen to the joins.", ""] + rebuilt
    report += ["", "⚠ = longer than the location's Max Audio Time.", ""]
    rp = os.path.join(d, f"{tag}_QC.md")
    open(rp, "w", encoding="utf-8").write("\n".join(report))
    zp = os.path.join(d, folder + ".zip")
    if not a.only:
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(os.listdir(outdir)):
                if f.endswith(".wav"):
                    z.write(os.path.join(outdir, f), f"{folder}/{f}")
        log(f"Zip: {zp}")
    log(f"Folder: {outdir}\nQC: {rp}\nFlagged clips: {len(flagged_detail)}  "
        f"Time: {time.time() - t0:.0f}s")


def cmd_models(a):
    """List the TTS models this key can use and flag any newer than the default."""
    r = subprocess.run(["curl", "-sS", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=500",
                        "-H", f"x-goog-api-key: {key()}"], capture_output=True, text=True)
    names = sorted(m["name"].split("/", 1)[1] for m in json.loads(r.stdout).get("models", [])
                   if "tts" in m["name"].lower())

    def ver(n):
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return float(m.group(1)) if m else 0.0

    cur = ver(TTS_MODEL)
    print(f"Default: {TTS_MODEL}\n\nTTS models available:")
    newer = []
    for n in names:
        tag = ""
        if n == TTS_MODEL:
            tag = "  <- default"
        elif n in TESTED:
            tag = f"  (tested: {TESTED[n]})"
        elif "pro" in n and ver(n) > cur:
            tag = "  NEW PRO MODEL: A/B it on section 1 before switching"
            newer.append(n)
        print(f"  {n}{tag}")
    print("\nNEWER PRO TTS MODEL AVAILABLE: " + ", ".join(newer) if newer
          else "\nUp to date: no Pro TTS model newer than the default.")


def cmd_voices(a):
    for g in ([a.gender] if a.gender else ["female", "male"]):
        print(f"{g.capitalize()} voices (* = narration pick):")
        for n, c in VOICES[g].items():
            print(f"  {'*' if n in TOUR_PICKS[g] else ' '} {n:<14} {c}")
        print()


def audition_sample(a):
    if a.text:
        return [a.text.strip()]
    if not a.dir:
        die("give --dir (a parsed narration folder) or --text")
    data = json.load(open(os.path.join(a.dir, "narration.json"), encoding="utf-8"))
    units, w = [], 0
    for u in data["locations"][0]["units"]:
        if u["type"] == "speech":
            units.append(u["text"])
            w += words(u["text"])
            if w >= 60 or len(units) == 3:
                break
    return units


def cmd_audition(a):
    sample = audition_sample(a)
    voices = [v.strip() for v in a.voices.split(",")] if a.voices else TOUR_PICKS[a.gender]
    known = {n for g in VOICES.values() for n in g}
    for v in voices:
        if v not in known:
            die(f"unknown voice {v} (see: narrate.py voices)")
    style = compose_style(a.accent, a.strength, a.notes)
    out = os.path.abspath(a.out or os.path.join(a.dir or PROFILES, "Auditions"))
    cache = os.path.join(out, ".cache")
    os.makedirs(cache, exist_ok=True)
    label = safe_name(a.label)
    lock = threading.Lock()

    def log(m):
        with lock:
            print(m, flush=True)

    def run(voice):
        st = {"model": a.model or TTS_MODEL, "check_model": CHECK_MODEL, "voice": voice,
              "temperature": TEMPERATURE, "seed": SEED, "style": style}
        parts, flags = [np.zeros(int(EDGE_PAD * SR), np.float32)], []
        for i, t in enumerate(sample):
            x, res = render_unit(st, t, cache, log, f"{voice} {i + 1}", attempts=2, split=False)
            if res["score"] > 0:
                flags += [i["type"] for i in res["issues"]] or ["pace/silence"]
            parts += [level(x), np.zeros(int((PARA_GAP if i < len(sample) - 1 else EDGE_PAD) * SR),
                                         np.float32)]
        y = np.concatenate(parts)
        path = os.path.join(out, f"{label}_{voice}.wav")
        write_out(y, path)
        return voice, path, len(y) / SR, flags

    with cf.ThreadPoolExecutor(4) as ex:
        results = list(ex.map(run, voices))
    char = {n: c for g in VOICES.values() for n, c in g.items()}
    prof = {"label": a.label, "accent": a.accent, "strength": a.strength, "notes": a.notes,
            "style": style, "voices": voices, "model": a.model or TTS_MODEL, "sample": sample}
    pp = os.path.join(out, f"{label}_profile.json")
    json.dump(prof, open(pp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nAudition {a.label}: accent '{a.accent or 'none'}', strength {a.strength}"
          + (f", notes: {a.notes}" if a.notes else ""))
    for voice, path, dur, flags in results:
        print(f"  {voice:<14} {char[voice]:<14} {dur:5.1f}s  "
              f"{'check: ' + ', '.join(flags) if flags else 'passed check'}")
    print(f"\nFolder: {out}\nProfile draft: {pp}\n\nStyle direction sent:\n{style}")


def to_wav24(src, dst, start=None, end=None):
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    subprocess.run(cmd + ["-i", src, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", dst], check=True)
    with wave.open(dst) as w:
        return w.getnframes() / w.getframerate()


def cmd_clone(a):
    """Clone a real speaker's voice (with their recorded consent) and save it as a profile."""
    models = [m.strip() for m in a.models.split(",")] if a.models else CLONE_MODELS
    folder = os.path.join(PROFILES, "clones", safe_name(a.name))
    os.makedirs(folder, exist_ok=True)
    src_wav, con_wav = os.path.join(folder, "reference.wav"), os.path.join(folder, "consent.wav")
    sd = to_wav24(a.source, src_wav, a.source_start, a.source_end)
    cd = to_wav24(a.consent, con_wav, a.consent_start, a.consent_end)
    if not 10 <= sd <= 30:
        die(f"the reference clip is {sd:.1f}s; Google needs 10-30 s (use --source-start/--source-end)")
    b64 = lambda p: base64.b64encode(open(p, "rb").read()).decode()
    S, C = b64(src_wav), b64(con_wav)
    voices, expires, failed = {}, {}, {}
    for m in models:
        body = {"store": True, "voice": {"model": m, "type": "replicated",
                                         "display_name": f"{a.name} ({m})",
                                         "replicated": {"source_audio": {"mime_type": "audio/wav", "data": S},
                                                        "consent_audio": {"mime_type": "audio/wav", "data": C}}}}
        try:
            d = post_json(VOICES_API, body, ok=lambda d: bool(d.get("id")), tries=3)
            voices[m], expires[m] = d["id"], d.get("expire_time")
            print(f"  {m}: {d['id']} (kept until {d.get('expire_time', '?')[:10]}, renewed on use)")
        except RuntimeError as e:
            failed[m] = str(e)
            print(f"  {m}: FAILED {e}")
    if not voices:
        die("no voice was created; nothing saved. 'Voice mismatch' means the consent and reference "
            "clips need the same mic and room.")
    prof = {"name": a.name, "type": "clone", "label": a.label or a.name.split()[0],
            "speaker": a.speaker or a.name, "voice": voices[next(m for m in models if m in voices)],
            "voices": voices, "expires": expires, "model": next(m for m in models if m in voices),
            "accent": "from the speaker's own voice", "strength": "-", "style": a.style,
            "notes": a.notes or "", "publisher": a.publisher or "",
            "reference": {"file": src_wav, "from": os.path.abspath(a.source),
                          "start": a.source_start, "end": a.source_end, "secs": round(sd, 2)},
            "consent": {"file": con_wav, "from": os.path.abspath(a.consent),
                        "start": a.consent_start, "end": a.consent_end, "secs": round(cd, 2)},
            "failed": failed, "saved": time.strftime("%Y-%m-%d")}
    p = os.path.join(PROFILES, f"{safe_name(a.name)}.json")
    json.dump(prof, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"Saved clone profile '{a.name}' -> {p}\nUse it with: parse ... --profile \"{a.name}\" "
          f"[--model {'|'.join(voices)}]")


def cmd_profile(a):
    os.makedirs(PROFILES, exist_ok=True)
    if a.action == "list":
        names = sorted(f[:-5] for f in os.listdir(PROFILES) if f.endswith(".json"))
        for n in names:
            p = json.load(open(os.path.join(PROFILES, n + ".json"), encoding="utf-8"))
            if p.get("type") == "clone":
                print(f"  {n:<36} CLONE of {p.get('speaker')}  models: {', '.join(p['voices'])}"
                      + (f"  publisher: {p['publisher']}" if p.get("publisher") else ""))
                continue
            print(f"  {n:<36} {p['voice']:<12} {p.get('accent') or '-'} / {p.get('strength', '-')}"
                  + (f"  notes: {p['notes']}" if p.get("notes") else ""))
        if not names:
            print("No saved profiles yet.")
        return
    if a.action == "show":
        print(json.dumps(load_profile(a.name), indent=1, ensure_ascii=False))
        return
    if not (a.src and a.voice and a.name):
        die("profile save needs --from <round>_profile.json --voice <Voice> --name <name>")
    d = json.load(open(a.src, encoding="utf-8"))
    prof = {"name": a.name, "voice": a.voice, "accent": d["accent"], "strength": d["strength"],
            "notes": d["notes"], "style": d["style"], "model": d.get("model", TTS_MODEL),
            "saved": time.strftime("%Y-%m-%d")}
    p = os.path.join(PROFILES, f"{safe_name(a.name)}.json")
    json.dump(prof, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"Saved profile '{a.name}' ({a.voice}) -> {p}\nUse it with: parse ... --profile \"{a.name}\"")


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse", help="script (.txt/.md with headings, or .html) -> narration.json")
    p.add_argument("script")
    p.add_argument("--out", required=True, help="output folder for this narration")
    p.add_argument("--title", "--tour", dest="tour", help="project title (default: from the file name)")
    p.add_argument("--voice", default=VOICE)
    p.add_argument("--model", help=f"TTS model (default: the profile's, else {TTS_MODEL})")
    p.add_argument("--lang", default="",
                   help=f"accent preset ({', '.join(LANG_STYLES)}) or free-text accent direction (default: none)")
    p.add_argument("--profile", help="saved voice profile (sets voice and style; overrides --lang)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_parse)

    v = sub.add_parser("voices", help="list Gemini voices by gender, with narration picks")
    v.add_argument("--gender", choices=["female", "male"])
    v.set_defaults(fn=cmd_voices)

    au = sub.add_parser("audition", help="render the script's opening with several voices to compare")
    au.add_argument("--dir", help="parsed narration folder (sample = opening of section 1)")
    au.add_argument("--text", help="sample text instead of the script's opening")
    au.add_argument("--voices", help="comma list (default: the 4 narration picks for --gender)")
    au.add_argument("--gender", choices=["female", "male"], default="female")
    au.add_argument("--accent", default="", help=f"preset ({', '.join(ACCENTS)}) or free text")
    au.add_argument("--strength", default="subtle", help="subtle | moderate | strong")
    au.add_argument("--notes", default="", help="the producer's own direction, in their words")
    au.add_argument("--label", default="v1", help="round name, e.g. v1, v2-more-lilt")
    au.add_argument("--out", help="audition folder (default <dir>/Auditions)")
    au.add_argument("--model")
    au.set_defaults(fn=cmd_audition)

    pr = sub.add_parser("profile", help="save or list reusable voice profiles")
    pr.add_argument("action", choices=["save", "list", "show"])
    pr.add_argument("--from", dest="src", help="save: an audition round's _profile.json")
    pr.add_argument("--voice", help="save: the voice chosen from the audition")
    pr.add_argument("--name", help="save/show: profile name")
    pr.set_defaults(fn=cmd_profile)

    cl = sub.add_parser("clone", help="clone a real speaker's voice (needs their spoken consent)")
    cl.add_argument("--name", required=True, help="profile name, e.g. the speaker's full name")
    cl.add_argument("--label", help="short name for output folders (default: first word of --name)")
    cl.add_argument("--speaker", help="the speaker's full name (default: --name)")
    cl.add_argument("--source", required=True, help="audio with 10-30 s of clean natural speech")
    cl.add_argument("--source-start", type=float)
    cl.add_argument("--source-end", type=float)
    cl.add_argument("--consent", required=True,
                    help="the speaker reciting Google's consent statement, same mic and room")
    cl.add_argument("--consent-start", type=float)
    cl.add_argument("--consent-end", type=float)
    cl.add_argument("--models", help=f"comma list (default {','.join(CLONE_MODELS)})")
    cl.add_argument("--style", default=CLONE_STYLE, help="short delivery note; keep it short")
    cl.add_argument("--publisher", help="client or rights holder the speaker records for")
    cl.add_argument("--notes")
    cl.set_defaults(fn=cmd_clone)
    g = sub.add_parser("generate", help="narration.json -> WAVs, zip and QC report")
    g.add_argument("dir")
    g.add_argument("--only", help="sections, e.g. 1 or 1,4-6 (no zip is made)")
    g.add_argument("--voice")
    g.add_argument("--model")
    g.add_argument("--style-file", help="replace the style direction with this file's text")
    g.add_argument("--temperature", type=float, help="override the project's temperature (test runs)")
    g.add_argument("--check-model", help="transcript-check model for new takes, e.g. gemini-3.1-pro-preview "
                                         "(stricter ear) when retaking clips a listening pass flagged")
    g.add_argument("--judge-ref", help="approved voice WAV: every passing take must also pass the Gemini 4 "
                                       "accent/voice judge against it (accent_judge.py)")
    g.add_argument("--judge-accent", help='target accent label for --judge-ref, e.g. "Italian speaker of English"')
    g.add_argument("--judge-min-voice", type=int, help=f"same-voice score a take needs (default {JUDGE_MIN_VOICE}; 0 = accent only)")
    g.add_argument("--tag", help="output name prefix (default Gemini_<voice>)")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--no-check", action="store_true", help="skip the transcript check")
    g.add_argument("--attempts", type=int, default=ATTEMPTS,
                   help="max takes per clip; raise it to retry flagged clips (passing clips stay cached)")
    g.set_defaults(fn=cmd_generate)
    m = sub.add_parser("models", help="list TTS models and flag any newer than the default")
    m.set_defaults(fn=cmd_models)
    a = ap.parse_args()
    if a.cmd == "generate" and not shutil.which("ffmpeg"):
        die("ffmpeg not found")
    a.fn(a)


if __name__ == "__main__":
    main()
