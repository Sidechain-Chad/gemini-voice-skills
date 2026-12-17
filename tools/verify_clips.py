#!/usr/bin/env python3
"""
Unbiased word check for generated clips: is a flagged word really wrong?

  verify_clips.py <narration dir> <section.clip:word> [<section.clip:word> ...] [--attempts N]

e.g.  verify_clips.py "<narration dir>" 22.3:shade 26.3:They're

For each clip it takes the take narrate.py kept and transcribes it four times (2 x Gemini 3.1 Pro,
2 x Gemini 3.8 Flash) with a prompt that never names the expected words, then prints what each run
heard around the word. Treat a claim as confirmed when both Pro runs hear the wrong word, or when
Pro and Flash agree. On one project a whole-section listening pass was wrong on 21 of 30 claims, and a
prompt that named the expected word "confirmed" a misread, so never hint at the answer.

--attempts must be the value the narration was generated with (default 16), so the same take is chosen.
Needs Python 3 with numpy, ffmpeg and GEMINI_API_KEY.
"""
import argparse, concurrent.futures as cf, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrate as N
import cohesion as C

PROMPT = ("Transcribe this audio verbatim, exactly as spoken, including any misread words. Do not correct "
          "anything toward what the speaker probably meant. Spell numbers as words. Output only the transcript.")
MODELS = ["gemini-3.1-pro-preview", "gemini-3.1-pro-preview", "gemini-3.8-flash", "gemini-3.8-flash"]


def window(text, word, n=5):
    ws = text.split()
    key = word.lower()[:4]
    for i, w in enumerate(ws):
        if key in w.lower():
            return " ".join(ws[max(0, i - n):i + n + 1])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("claims", nargs="+", help="loc.clip:word, e.g. 22.3:shade")
    ap.add_argument("--attempts", type=int, default=16)
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    data = json.load(open(os.path.join(d, "narration.json"), encoding="utf-8"))
    st, cache = data["settings"], os.path.join(d, ".cache")

    def run(claim):
        cid, word = claim.split(":", 1)
        loc, cn = (int(x) for x in cid.split("."))
        u = next(l for l in data["locations"] if l["n"] == loc)["units"][cn - 1]
        if u["type"] != "speech":
            N.die(f"{cid} is a pause, not a clip")
        wp, jp, res = C.kept_take(st, u["text"], cache, a.attempts)
        b64 = C.to_mp3_b64(N.load_wav24(wp))
        body = {"contents": [{"parts": [{"inlineData": {"mimeType": "audio/mpeg", "data": b64}}, {"text": PROMPT}]}],
                "generationConfig": {"temperature": 0}}
        heard = ["".join(p.get("text", "") for p in N.gemini(m, body)["candidates"][0]["content"]["parts"]).strip()
                 for m in MODELS]
        return cid, word, u.get("script_text", u["text"]), res, heard

    with cf.ThreadPoolExecutor(8) as ex:
        for cid, word, text, res, heard in ex.map(run, a.claims):
            print(f"\n== {cid} [{word}] kept take {res['attempt']}{' (sentence-by-sentence)' if res.get('split') else ''}")
            print(f"   script  …{window(text, word) or text[:120]}…")
            for m, h in zip(["pro", "pro", "flash", "flash"], heard):
                w = window(h, word)
                print(f"   {m:<7} {('…' + w + '…') if w else '(word not found) ' + h[:150]}")


if __name__ == "__main__":
    main()
