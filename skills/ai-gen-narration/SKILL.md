---
name: ai-gen-narration
description: Generates long-form narration audio (audio tours, audiobooks, courses, podcasts) with Gemini text-to-speech, like a headless ElevenLabs. Splits the script into sections and paragraphs, sets up the voice (a saved designed or cloned voice ID, or a built-in voice auditioned with the user), renders section 1 for a listen, then renders one WAV per section with a quality loop - every clip is transcribed to catch skipped, repeated or garbled words and retaken (up to 8 takes per paragraph, then sentence by sentence), a cohesion pass compares every section with the reference voice, and stricter-ear flags are confirmed with unbiased transcriptions before retaking. Use when the user runs /ai-gen-narration, or asks to generate, synthesise or AI-voice narration, make Gemini TTS audio for a script, replace ElevenLabs, voice a script with a designed voice or a narrator's clone, or audition a built-in narrator voice, even if they don't say "skill". To make a new voice ID first, use /ai-gen-voice-design (made-up voice) or /ai-gen-voice-clone (real narrator).
---

# AI-generated narration (Gemini TTS)

Turns a script into finished narration: one clean, level-matched WAV per section (a tour stop, a chapter, a lesson), checked word by word against the script.

"Quality, stability and cohesion" are the goal. A long narration is hundreds of separate TTS calls, and Gemini fails in known ways: it skips, repeats or garbles words, reads notes aloud, leaves long silences, and drifts in accent or pace. This recipe catches each of those failures and retakes only the clips that need it.

## Setup

- A Gemini API key in the environment as `GEMINI_API_KEY`. Never write the key into a file, a profile or a commit.
- `ffmpeg` on the PATH, and Python 3 with numpy for level and pace measurements.
- A project folder with the script and a `narration/` working folder. Voice profiles (JSON) come from `/ai-gen-voice-design` or `/ai-gen-voice-clone`, or are saved in step 3 here.

The scripts are in this repository's `tools/` folder. Set `GEMINI_VOICE_TOOLS` to that folder (e.g. `export GEMINI_VOICE_TOOLS=~/gemini-voice-skills/tools`) and install the Python needs once with `pip install -r "$GEMINI_VOICE_TOOLS/requirements.txt"`. Saved profiles go to `$GEMINI_VOICE_TOOLS/profiles/` unless `GEMINI_VOICE_PROFILES` points elsewhere. Below, `NR` means `python3 "$GEMINI_VOICE_TOOLS/narrate.py"`. Every take (audio, transcript, verdict) is cached in `<narration dir>/.cache/`, so re-runs only pay for the clips that change.

## 0. Pick the model (every run)

| Voice | Model | Why |
|---|---|---|
| A saved **voice ID** (designed or cloned) | `gemini-3.8-flash-tts` | Only 3.8 Flash TTS plays designed and cloned voices. With a clone, Flash plus this recipe gave a stable 32-section narration and beat `gemini-4-live` (which read its instructions aloud, left a 57 s silence, and skipped and repeated words) |
| A **built-in** voice (Kore, Charon…) | The newest Pro TTS model | In an A/B test with a built-in voice, 3.8 Flash TTS read whole paragraphs twice on 4 of 12 clips, and Pro passed every clip |

Run `NR models` each run; it flags any Pro TTS model newer than the default. If a newer model shows up for your voice type, render section 1 with both (`NR generate <dir> --only 1 --model <new> --tag AB_new` and `--tag AB_current`), compare the QC results (retakes, flags), and ask the user to listen to both. Keep the winner (set `TTS_MODEL` in `narrate.py`), and add the loser to `TESTED` with the date and reason so it isn't re-tested.

## 1. Parse the script

```
NR parse "<script.md | script.txt | script.html>" --out "<narration dir>" --title "<project>" [--profile "<name>"]
```

In a text or Markdown script, start each section with a heading line (`# Name`, `## Name` or `1. Name`) and separate paragraphs with a blank line. In HTML, use `<h1>` per section, `<p>` per sentence and `<break time='2s' />` for pauses.

The parser splits the script into **sections** (one output file each) and **units** (one TTS call each):
- **Unit = one paragraph.** Split paragraphs over about 90 words at a sentence boundary.
- **Pauses are real silence inserted afterwards; never ask the model to pause.** Support simple markers in the script, e.g. `::` for 2 s and `[N sec pause]` for N s.
- **Flag bracketed text** (stage directions, notes) that would otherwise be spoken, and show it to the user.
- For each unit, keep `script_text` (the original) and `text` (what is sent to the model). They differ only where a spoken form is needed (see step 4c).

It writes `narration.json` and prints a table to show the user: sections, words, units, pauses, and any flags.

## 2. Choose the voice

**For accented narration, a saved voice ID beats a built-in voice.** A built-in voice gets its accent from the style text, which is re-read on every call, so it can drift from sentence to sentence. On one project it drifted between British, American and even Irish, and 21 of 30 sections were rejected. A designed or cloned voice has the accent built in. So:

- **Accented narrator, no voice ID yet:** run `/ai-gen-voice-design` first, then come back to step 3 with the profile.
- **A real narrator's own voice:** run `/ai-gen-voice-clone` (or use their saved clone, if it hasn't expired). A clone needs no audition: it *is* the narrator.
- **A neutral native accent is fine:** audition built-in voices.

**Auditioning built-in voices.** Ask everything in one question round: gender (or both), accent (preset or free text, e.g. "French who has lived in London"), strength (subtle · moderate · strong), and the user's own direction (age, warmth, pace, what to avoid, words to say a certain way). Pass their direction through in their own words.

Render four voices reading the script's opening (about 20 s each):
```
NR audition --dir "<narration dir>" --gender <female|male> --accent <preset or "free text"> --strength <subtle|moderate|strong> --notes "<their words>" --label v1 [--voices A,B,C,D]
```
Presets: `british`, `american`, `irish`, `scottish`, `australian`, `south-african`, `it-uk`, `french-uk`, `spanish-uk`; `NR voices` lists every built-in voice with its character word. Good tour-narrator starting points: female Sulafat, Kore, Vindemiatrix, Gacrux; male Charon, Orus, Sadaltager, Iapetus. Swap in others if the direction suggests a different character. Open the folder for the user, and list the files with a one-word character for each voice.

Then let the user pick one or refine. Turn their feedback into the next round:

| They say | Change |
|---|---|
| More / less accent | Strength one step up or down, or say it in the direction ("a little more Italian in the vowels") |
| Too theatrical, salesy, "tour-guidey" | "understated, conversational, never performing" |
| Too flat or bored | "more warmth and curiosity, gentle smile in the voice" |
| Too fast / too slow | "slightly slower, unhurried" / "a little brisker" |
| A word said wrong | "Say <word> as <sound-alike>". Check it in the next round |
| Wrong kind of voice | Try different voices |

Run refinement rounds with only the shortlisted voices and a new label each time. Keep earlier rounds for comparison.

**Sentence or paragraph per call:** with a voice ID, one clip per sentence is fine (408 sentences came back with 1 flag). With a built-in voice and an accent in the style, use one clip per paragraph, because each new call re-rolls the accent.

## 3. Save the profile and lock it in

Save the chosen voice as a profile (voice, model, style line, temperature, seed), then re-parse the script with it so every unit uses the same settings:
```
NR profile save --from "<narration dir>/Auditions/<label>_profile.json" --voice <Voice> --name "<name>"
NR parse "<script>" --out "<narration dir>" --title "<project>" --profile "<name>" --force
```
Profiles from `/ai-gen-voice-design` or `/ai-gen-voice-clone` are used the same way with `--profile`.

**Keep the style to one short line.** Google warns that long style blocks are "the most common cause of voice drift". With a voice ID, never describe the accent in the style, because the voice carries it.

## 4. Generate

Render **section 1 first** (`NR generate "<narration dir>" --only 1`) and ask the user to listen before the whole script is spent.

With a clone, expect some single-word "substituted" flags. A clone copies the narrator's own English, including dropped endings ("life" for "lives", "attack" for "attacked") and the way they say names. Ask the user whether those are acceptable rather than retaking forever.

### 4a. Full run, iterating per paragraph

Render every unit in parallel, with up to 8 takes per paragraph. That's about 15 minutes for 175 clips. Run it in the background with a log:
```
NR generate "<narration dir>" --workers 6 --attempts 8 > "<narration dir>/generate.log" 2>&1
```

**The check (every take):** a fast Gemini model (e.g. `gemini-3.8-flash`) transcribes the clip, and you compare the transcript with `text`. Retake with a new seed on any of:
- skipped, added, repeated, substituted or garbled words;
- notes or instructions read aloud, or noise;
- a silence inside the clip over 1.6 s;
- a transcript match under 0.9;
- a pace outside 1.8–5.5 syllables/s.

Measure pace in syllables, not words per minute: a clean take of a sentence full of long words failed 8 times on words per minute. Narration medians are about 3.5 syl/s for designed voices, and about 3.0 for one clone.

**Sentence fallback:** if a paragraph fails every whole-paragraph take, rebuild it sentence by sentence. Each sentence gets its own takes and check, each one is levelled, and they're joined with 0.35 s gaps. Keep the rebuild only if it scores better. Whole paragraphs come first because they keep the paragraph's natural intonation; generating every sentence separately sounds pieced together. List the rebuilt paragraphs so the user can check the joins.

**The cache:** re-runs take passing clips from the cache, so only flagged or changed clips cost anything. Never lower the take limit below a value already used on the project: the kept take may sit beyond the new limit, and the clip would then be rebuilt.

### 4b. Cohesion pass

Run this once every clip passes:
```
python3 "$GEMINI_VOICE_TOOLS/cohesion.py" "<narration dir>" --attempts <N> --reject [--reference <approved.wav>]
NR generate "<narration dir>" --attempts <N+2>      # new takes for the clips it marked
```
- **Measure** each clip's pace (syllables/s) and brightness against the project median.
- **Listen:** Gemini listens to every section next to the reference voice (the clone's own clip, or an approved reference for a designed or built-in voice), and names any clip that stands out in voice, accent, energy, pace, or mic and room sound.
- **Retake** the clearly flagged clips with 2 more takes allowed. Run at most two rounds.
- **False alarms:** brightness flags on lines full of "s" and "ch" sounds are usually false. Short directions read briskly ("Keep walking to the corner…") are fine under about 4.6 syl/s.

### 4c. Stricter ear: confirm, then retake

The fast check is lenient. When a stricter pass flags words (a Pro model listening to a whole section, or the user), **confirm before you act**:
- `python3 "$GEMINI_VOICE_TOOLS/verify_clips.py" "<narration dir>" 22.3:shade 26.3:They're --attempts <N>` transcribes the kept take 2× with a Pro model and 2× with a Flash model, with a prompt that **never names the expected word**.
- Treat a misread as real only when both Pro runs hear it, or when Pro and Flash agree.
- On one project, 21 of 30 whole-section Pro claims were false ("hit"/"hid", "novels"/"nobles", "end"/"pause"). A prompt that named the expected word wrongly "confirmed" that the clip was right.

For AI narration the script is right, so retake every confirmed misread: mark the kept take's cache JSON with an issue, run `NR generate "<narration dir>" --attempts <N> --check-model gemini-3.1-pro-preview`, then confirm the new take with `verify_clips.py`.

**Accent gate (optional):** if the accent still drifts on a voice, `NR generate … --judge-ref <approved.wav> --judge-accent "<label>"` makes every passing take also pass a Gemini 4 accent judge (`accent_judge.py`).
- **Roman numerals and similar:** the model reads "Alfonso XIII" as "the thirteen". Put the spoken form in that unit's `text` ("Alfonso the Thirteenth") and keep the original in `script_text`. Redo this edit after any re-parse.
- **A name a cloned narrator says their own way:** respelling it usually makes things worse. Keep the take that matches the narrator's delivery and leave a note for the user's ear.
- Accent and pronunciation preferences (Genoa, cholera, frigate) aren't misreads. Leave those to the user's ear.

### 4d. Outputs

- **One WAV per section,** named in order: `NN_<Section name>.wav`, 44.1 kHz, 16-bit, mono (or whatever your edit or delivery needs).
- **A zip of the folder,** for full runs.
- **`QC.md`:** each section's length, retakes, clips still flagged, and paragraphs rebuilt sentence by sentence.
- **`Cohesion.md`:** how each section matches the reference voice, and the clips that stand out.

## 5. Report

Give:
- the output folder or zip, the total length and the QC summary;
- the clips still flagged, quoting their text;
- the paragraphs rebuilt sentence by sentence;
- the cohesion result;
- for a voice ID, its new expiry date (each render renews it for a year).

Say what the checks can't hear. The transcript check catches wrong, missing, repeated or garbled words and long silences. The cohesion pass compares voice, pace and sound, but neither replaces a human listen for accent and emphasis.

**Mapping files to sections downstream:** match by section number, not by name. Two sections both called "Turn left" were swapped once by name matching.

## How it keeps generation stable

| Rule | Value | Why |
|---|---|---|
| Model | Voice IDs: `gemini-3.8-flash-tts`. Built-in voices: newest Pro TTS | See step 0 |
| Unit | One paragraph; split over 90 words; sentence-by-sentence only as a fallback | Short units stop accent and pace drift, and a bad take costs one paragraph; whole paragraphs keep their intonation |
| Same voice, style, temperature 0.7 and seed for every unit | — | Takes stay consistent |
| Check | Flash transcription against the script on every take; Pro for retakes of confirmed misreads | Catches the known Gemini failure modes cheaply |
| Cohesion | Pace and brightness against the median, plus Gemini listening against the reference voice | Catches a clip that passes on words but sounds different |
| Gaps | 0.6 s between paragraphs, 0.35 s inside a split paragraph, 0.25 s at the file edges | Close to ElevenLabs; easy to re-space in an editor |
| Level | Every clip matched to −20 dBFS speech RMS (peak ≤ −1 dBFS) | Even level across clips. A section lands around −21 LUFS with an LRA of about 3–5 LU; do final loudness in mastering |
| Output | Native 24 kHz upsampled with ffmpeg swr (filter size 64, triangular dither) to 44.1 kHz s16 | Delivery format; upsampling doesn't add detail |

If the user reports a problem by ear (accent drift, a wrong pronunciation, a rushed line), fix it in the inputs or settings, not by hand-editing audio, then re-run so the narration stays consistent. For one stubborn word, a pronunciation hint in the style line usually works better than respelling the script.
