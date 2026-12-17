# Gemini voice skills for Claude Code

Three [Claude Code](https://claude.com/claude-code) skills for producing long-form narration with Google's Gemini text-to-speech: make a **permanent, reusable narrator voice**, then **narrate a whole script** with it, checked word by word:

| Skill | What it makes | Starts from |
|---|---|---|
| [`ai-gen-voice-design`](skills/ai-gen-voice-design/SKILL.md) | A **designed** voice: a made-up narrator with a fixed accent and timbre | A written brief, or an approved recording you want to match |
| [`ai-gen-voice-clone`](skills/ai-gen-voice-clone/SKILL.md) | A **cloned** voice: a real narrator's own voice | A short recording of the narrator, including Google's consent sentence |
| [`ai-gen-narration`](skills/ai-gen-narration/SKILL.md) | **Finished narration:** one checked, level-matched WAV per section | A script, plus a voice ID or a built-in voice |

The voice skills end with a `voice_...` ID saved in a small JSON profile; the narration skill uses it. Use them together, or on their own.

## Who it's for

Anyone producing long-form spoken audio where one voice has to stay the same across hundreds of clips:

- **Audio tours and location-based guides:** one clip per stop, re-recorded whenever a stop changes.
- **Audiobooks and podcasts:** chapters rendered sentence by sentence, with pick-ups months later.
- **E-learning, explainers and in-app narration:** content that gets updated often.
- **Localisation:** a narrator who speaks English with a particular accent (e.g. a Spanish-accented guide for a city tour).

## The problem these solve

Gemini's built-in voices take their accent from the *style prompt*, and the model re-reads that prompt on every call. When you render a long script one sentence at a time, the accent drifts: one test narrator moved between British, American and Irish within a single chapter, and most of the chapters were rejected.

A **designed** or **cloned** voice has the accent and timbre built into the voice ID itself, so every call sounds the same. The voice skills go through that process with you, and the narration skill takes the result to finished audio:

**Voice design:** brief → describe a reference recording (optional) → write the description → create candidates → stress-test each candidate's accent with a Gemini judge over several takes → numbered listening folder → remix the favourite → lock the profile.

**Voice clone:** check for an existing clone → draft the consent-recording request → check the file (authentic, unedited, consent sentence word for word) → choose clean cut points → create the clone on each model → save the profile with a record of consent.

**Narration:** pick the model → split the script into sections and paragraphs → choose or audition the voice → render section 1 for a listen → full run with a transcript check on every take (up to 8 takes per paragraph, then sentence by sentence) → cohesion pass against the reference voice → confirm stricter-ear flags with unbiased transcriptions before retaking → one WAV per section plus a QC report.

The skills also record what was learned in testing (Dec 2026): which models accept which voices, what fails and why (skipped, repeated or garbled words, instructions read aloud, accent drift), how to read the judge's scores, storage limits and expiry.

## Install

```bash
git clone https://github.com/Sidechain-Chad/gemini-voice-skills.git
mkdir -p ~/.claude/skills
cp -R gemini-voice-skills/skills/* ~/.claude/skills/
```

Then in Claude Code run `/ai-gen-voice-design`, `/ai-gen-voice-clone` or `/ai-gen-narration`, or just ask, e.g. "design a warm Spanish-accented narrator voice", "clone our narrator's voice" or "narrate this audiobook chapter with that voice".

## What you need

- **A Gemini API key** with access to `gemini-3.8-flash-tts` (Paid Tier 1+). `gemini-4-live` clones need Paid Tier 3. Set the key as an environment variable, for example in `~/.zshrc`:
  ```bash
  export GEMINI_API_KEY="your-key-here"
  ```
  Never commit your key. The skills only ever read it from the environment.
- **ffmpeg** (`brew install ffmpeg` on macOS).
- For narration with a built-in voice, access to a Pro TTS model.
- **Python 3** (with numpy, for level and pace measurements) if you build or use a helper script (see below).

### About helper scripts

Each skill names the operations a small helper script would run (`create`, `audition`, `lock`, `clone`, `parse`, `generate`, `cohesion` and so on), and says what each takes in and gives back. No script is included in this repository. Claude can do each step directly against the Gemini API, or you can ask it to write a helper script for your setup from the skill.

## Consent and ethics

Cloning is only for **a real person's own voice, with their explicit consent**. That means consent for how the clone will be used, *and* Google's own spoken consent sentence. The clone skill stops if consent isn't confirmed. It refuses audio that has passed through another voice or AI service, and it never edits a consent recording to get it past Google's check.

Keep your `profiles/` folder (voice IDs, clone audio, consent recordings) **out of version control**. The included `.gitignore` excludes it.

## License

[MIT](LICENSE)
