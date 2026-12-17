---
name: ai-gen-voice-design
description: Designs a narrator voice with Gemini Voice Design and gives it a permanent voice ID (voice_...). Works from a brief (gender, age, accent, character) or from an approved recording that Gemini describes, creates several candidate voices, stress-tests each one's accent over several takes with a Gemini judge, builds a numbered listening folder, remixes the favourite if it needs adjusting, and locks the winner as a reusable voice profile for /ai-gen-narration. Use when the user runs /ai-gen-voice-design, or asks to design, create, make or redesign a voice, get or make a voice ID for a voice, give an approved voice an ID, remix a voice, or fix an accent that drifts between sentences, even if they don't say "skill". For a real narrator's own voice (needs their consent recording) use /ai-gen-voice-clone instead.
---

# AI voice design (Gemini Voice Design → voice ID)

A designed voice is a stored voice with its own permanent ID (`voice_...`). The accent and timbre are built into the voice, so every call holds them, even when you generate one sentence per call.

**Why bother:** a built-in voice (such as Kore) gets its accent from the style text, and that text is re-read on every call. On a long narration (an audio tour, an audiobook chapter, an e-learning course) the accent then drifts from sentence to sentence. On one past project the narrator came out British, then American, then even Irish, and 21 of 30 chapters were rejected. Designing the voice fixed that.

## Setup

- A Gemini API key in the environment as `GEMINI_API_KEY`. Never write the key into a file, a profile or a commit.
- `ffmpeg` on the PATH.
- A working folder for the project, e.g. `<project>/voice_design/`. Keep in it `designed_voices.json` (every ID made, with its description and expiry), `audition/` (the clips) and `audition_results.json` (the scores).
- A `profiles/` folder where locked voices are saved as JSON, for `/ai-gen-narration` to read.

The scripts are in this repository's `tools/` folder. Set `GEMINI_VOICE_TOOLS` to that folder (e.g. `export GEMINI_VOICE_TOOLS=~/gemini-voice-skills/tools`) and install the Python needs once with `pip install -r "$GEMINI_VOICE_TOOLS/requirements.txt"`. Saved profiles go to `$GEMINI_VOICE_TOOLS/profiles/` unless `GEMINI_VOICE_PROFILES` points elsewhere. Below, `VD` means `python3 "$GEMINI_VOICE_TOOLS/voice_design.py"`, and every command takes the design folder as its first argument.

## Facts to know before starting (Google docs + tests, Dec 2026)

- **Only 3.8 Flash TTS** (`gemini-3.8-flash-tts`, also `-lite`) makes or plays designed voices. `gemini-4-live` refuses them ("Prompted voices are not supported by this model"). Here Gemini 4 only listens and judges.
- **A design is made from text, or remixed from a base voice. Never from audio.** An existing recording, even an approved one, can't "get an ID". The closest you can get: Gemini describes the recording, then you make designs from that description (step 2).
- **Design isn't repeatable.** Every create call makes a new, different voice. The ID *is* the voice, so make several and pick one.
- **Remixes keep the base voice's accent.** Kore's native accent is General American, so Kore-based designs with another accent kept slipping into American (best score 13/18). Designs made from a description alone held the accent better.
- **Cloned voices can't be remixed** (403 "Editing or remixing a replicated base_voice is currently disabled").
- **Limits:** a project can store 200 voices, shared with clones. A voice expires 1 year after its last use, and every render renews it. Delete rejected candidates when a project is done (`VD delete <voice_id>`).
- **Check the built-in catalogue first.** It has about 490 locale voices: British regions, American, Canadian, Australian, and native-language voices. If the accent you need is already there (as a native accent, not a second-language one), you may not need a design.

## 1. Brief (one question round)

Ask the user everything in one go:
- **Start from:** an approved recording, or a new description.
- **Gender.**
- **Accent and strength,** e.g. "Italian, light" or "Spanish, moderate".
- **Character:** age, warmth, pace, and anything to avoid.

If there's an approved recording, get its path and ask whether it's the target sound.

Choose the judge's **target accent label** to match, e.g. `"Italian speaker of English"`, `"Spanish speaker of English"` or `"German speaker of English"`.

## 2. Describe (only when starting from a recording)

`VD describe <approved.wav> --dir <design dir>`: Gemini 4 listens to the recording and writes a 1–2 sentence voice description, the accent details it hears, the pitch and the pace.

**Then rewrite it with the target accent first.** In one test, Gemini's faithful description ("light Italian accent featuring British RP influences") designed British voices: only 1 and 3 of 18 takes came out Italian. The "Italian first" rewrite held the accent (9 and 11 of 18) and became the chosen voice.

## 3. Write the description (docs rules)

- **1–2 sentences, specific and concise.** The docs say short descriptions are cleaner and more consistent than long paragraphs.
- **Permanent traits only:** gender, age, pitch, timbre, accent (where from, how strong, which features) and delivery. Situational mood belongs in the style line later.
- **Lead with the target accent, and never mention another accent first.** "British-leaning English with a soft Italian accent" made a perfectly stable **British** voice (18/18 Standard Southern British).
- Phrasing that worked for a light accent: *"A warm, clear Italian woman in her late 30s with a mid-low alto voice. Her English has a light but constant Italian accent (dentalised t and d, tapped r's, pure vowels), softened by years in London, and she says Italian names natively; calm, unhurried and welcoming."*
- A stronger variant (18/18 Italian, but a heavier accent): "English is her second language … a clear, natural Italian accent that never fades …".

## 4. Create candidates

`VD create <design dir> --label R1 --input "<description>" --count 4 --gender female [--language-code en-GB]`

Make 2 description variants × 2 voices each, and label each round `R1_`, `R2_` and so on. For each voice, keep its `voice_...` ID and save Google's preview clip as `audition/<label>__preview.wav`. Write every ID, description and expiry date to `designed_voices.json`.

## 5. Audition and stress-test

`VD audition <design dir> --prefix R1 --script <narration dir>/narration.json --accent "<target label>" --reference <approved.wav>`

- The script is parsed first with `narrate.py parse` (see `/ai-gen-narration`). Each candidate reads the opening of the script (about 4 sentences), plus 6 stress sentences × 3 takes. By default the stress sentences are spread over the script; on a re-render, pass the ones that drifted last time with `--stress 2.4,21.18,…` (section.unit).
- Gemini 4 judges every take: which accent it hears, and how close the take is to the reference. Print the result as "on target N/18" and save it to `audition_results.json`. Build `audition/LISTEN_<label>.wav` from the opening plus one take of each stress sentence.
- **Calibrate before you trust a score.** The judge often hears a light accent as British or American. In one test, the client-approved reference's own sentences scored only about 66% "Italian", so about 12/18 *was* the approved strength. 18/18 usually means a stronger accent, not a better voice. A "same voice" similarity score (about 4/10 for every designed voice against the reference) did not match the human ear, so don't choose by it.

## 6. Listening folder (the user picks by ear)

`VD listen <design dir> --name "<Project> voice - LISTEN" --reference <approved.wav> [--green R4_] [--out <parent folder>]`

Build one folder, e.g. on the Desktop:
- `00 APPROVED reference…` first;
- then the candidates, numbered by score, each file named with its score, label and voice ID.

Use hard links so the folder takes no extra space. Open the folder for the user in list view, and keep everything in that one folder.

## 7. Adjust (optional): remix the favourite

If the user says "close, but …", remix from the favourite's own ID and describe only the **change**, one or two traits per step:

`VD create <design dir> --label R5 --base-voice voice_<favourite> --input "Slightly lower pitch; keep everything else." --count 2`

Then audition (step 5) and listen (step 6) again. Each remix gets a new ID.

## 8. Lock it in

`VD lock <design dir> --label <label> --name "<Project> <Name> - designed (3.8)" [--style "<one short line>"]`

Save `profiles/<name>.json` with: type `designed`, the voice ID, model `gemini-3.8-flash-tts`, its expiry, and a short style line.

**Keep the style to one short delivery line, and never describe the accent in it.** The accent is in the voice. The docs say: "put permanent vocal traits in Voice design, not style".

To use a voice ID made elsewhere on the same Google project: `VD import voice_... --name "<profile name>"`.

Then render the first section of the script with `/ai-gen-narration` for sign-off, both one sentence per call and one paragraph per call. On the past project, rendering one sentence per call with the designed voice was chosen, and the full narration (408 sentences) came back with 1 flagged clip.

## Report

Tell the user:
- the chosen ID, the profile name and its expiry date;
- the score table for the round (on-target takes per candidate);
- the path to the listening folder;
- what still needs a human ear (the judge is noisy on light accents, and timbre is the user's call).

Mention that rejected candidates can be deleted to stay under the 200-voice limit.

## What a past run looked like

4 rounds, 18 voices, for an Italian-accented English narrator:
- R1 (long description that mentioned British; Kore base): British or mixed.
- R2 ("English is her second language…", no base): 18/18 Italian, but a strong accent.
- R3 (short docs-style Kore remixes, en-GB): drifted American, best 13/18.
- R4 (Gemini's description of the approved recording, rewritten Italian first): **chosen**.
