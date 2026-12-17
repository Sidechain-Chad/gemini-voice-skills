# Tools

The scripts behind the three skills. Everything reads `GEMINI_API_KEY` from the environment; no key is stored in any file.

**Requirements:** Python 3.10+ with numpy (`pip install -r requirements.txt`), `curl`, `ffmpeg`, and Node.js 18+ only for the optional Gemini Live path.

| Script | Used by | What it does |
|---|---|---|
| `narrate.py` | all three | Core: `parse` a script, `voices`, `audition` built-in voices, `profile save/list/show`, `clone` a consented voice, `generate` the narration with transcript checks and retakes, `models` |
| `voice_design.py` | ai-gen-voice-design | `describe`, `create`, `audition`, `listen`, `lock`, `import`, `delete` designed voices |
| `accent_judge.py` | design, narration | Gemini 4 judges each clip's accent and similarity to a reference voice |
| `cohesion.py` | narration | Pace/brightness outliers plus a Gemini listen of each section against the reference |
| `verify_clips.py` | narration | Unbiased re-transcription to confirm or reject flagged words |
| `clone_check.py` | ai-gen-voice-clone | Checks a consent recording: tags, pauses, consent sentence, reference cut points |
| `live_tour.py`, `live_session.mjs`, `live_tts.mjs` | optional | Gemini 4 Live rendering (one session per section) for clones on Paid Tier 3 |

Quick start:

```bash
export GEMINI_API_KEY="your-key-here"          # in your shell profile, never in a file you commit
python3 narrate.py parse script.md --out work --title "My Audiobook"
python3 narrate.py audition --dir work --gender female --accent british --label v1
python3 narrate.py profile save --from work/Auditions/v1_profile.json --voice Kore --name "Kore British"
python3 narrate.py parse script.md --out work --title "My Audiobook" --profile "Kore British" --force
python3 narrate.py generate work --only 1      # listen, then the full run:
python3 narrate.py generate work --workers 6 --attempts 8
```

A script is plain text or Markdown with a heading line per section (`# Name`, `## Name` or `1. Name`), a blank line between paragraphs, `::` alone for 2 s of silence and `[3 sec pause]` for a timed pause. HTML with `<h1>` per section, `<p>` per sentence and `<break time='2s' />` also works.

Saved profiles live in `tools/profiles/` (or `$GEMINI_VOICE_PROFILES`). That folder is ignored by git: it holds voice IDs and, for clones, a real person's voice and consent recording.
