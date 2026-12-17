---
name: ai-gen-voice-clone
description: Makes a voice ID (voice_...) from a real narrator's own voice with Gemini voice replication. Checks for a saved clone first, drafts the request for the narrator's consent recording, checks the file that comes back (no voice-service tags, Google's consent sentence word for word, pause-bounded cut points), creates the clone on 3.8 Flash TTS (and Gemini 4 Live where the project allows), and saves it as a profile with one voice ID per model. Use when the user runs /ai-gen-voice-clone, or asks to clone a narrator's voice, make or renew a clone / voice ID from a real person's recording, or get a consent recording from a narrator, even if they don't say "skill". For a made-up voice (no real speaker) use /ai-gen-voice-design.
---

# AI voice clone (a real narrator's voice → voice ID)

A clone (Google calls it a "replicated" voice) is a stored voice made from 10–30 s of a real person's speech, plus that person reading Google's consent sentence. It returns one `voice_...` ID per model.

This skill only makes and saves the ID. To voice the narration with it (an audio tour, an audiobook, a course), use `/ai-gen-narration`.

**Why bother:** a narrator records a short sample once, and later fixes, pick-ups, new chapters or updated sections come out in their own voice, without booking them for another session.

## Setup

- A Gemini API key in the environment as `GEMINI_API_KEY`. Never write the key into a file, a profile or a commit.
- `ffmpeg` on the PATH.
- A project folder per narrator, e.g. `<Narrator> - <Project>/`, with `Raw Audio/` (everything the narrator sent, untouched) next to the script.
- A `profiles/` folder where clones are saved as JSON, with the clips in `profiles/clones/<Full_Name>/`.

The scripts are in this repository's `tools/` folder. Set `GEMINI_VOICE_TOOLS` to that folder (e.g. `export GEMINI_VOICE_TOOLS=~/gemini-voice-skills/tools`) and install the Python needs once with `pip install -r "$GEMINI_VOICE_TOOLS/requirements.txt"`. Saved profiles go to `$GEMINI_VOICE_TOOLS/profiles/` unless `GEMINI_VOICE_PROFILES` points elsewhere. Below, `NR` means `python3 "$GEMINI_VOICE_TOOLS/narrate.py"`.

**Never publish a clone folder.** It holds a real person's voice and consent recording. Keep `profiles/` out of any public repository.

## Facts to know (Google docs + tests, Dec 2026)

- **Only a real person's own voice, with their own consent.** Google rejects synthetic speech and audio carrying a SynthID or C2PA watermark, so output from Gemini, ElevenLabs or any other TTS can never be cloned. For a made-up voice with an ID, use `/ai-gen-voice-design`.
- **Models:** `gemini-3.8-flash-tts` and `-lite` (Paid Tier 1+), and `gemini-4-live` (Paid Tier 3 only). An ID only works on the model it was made for, so the profile keeps one ID per model.
- **A clone can't be edited or remixed.** A remix with a clone as `base_voice` returns 403 "Editing or remixing a replicated base_voice is currently disabled". Remixing would also go beyond what the narrator agreed to.
- **Storage:** `store: true` gives a `voice_...` that lasts 1 year after its last use, and each use renews it. A project can store 200 voices, shared with designed voices. `store: false` gives a `voicekey_...` that expires after 7 days.
- The output carries Google's inaudible SynthID watermark.

## 1. Is there a saved clone?

Run `NR profile list`; clones show as `CLONE of <speaker>`. If the narrator already has a clone, read its JSON and check `expires`.
- **Still valid:** go to step 5.
- **Expired, or generation reports the voice as missing:** the narrator needs a new consent recording (step 2).

## 2. Ask for the recording

Two kinds of consent are needed, and Google's sentence covers only the second:
1. **The narrator agrees to having the work voiced with a clone of their voice.** Ask the user to confirm that the narrator agreed, and the rights holder too (publisher, client, author) if that's someone else. If the user isn't sure, stop here.
2. **Google's consent sentence,** which Google checks automatically against the reference clip.

Draft the request for the user to send. Never send it yourself. Ask for **one recording, in one take, in one sitting, on the same mic, in the same quiet room**:
- First, Google's sentence, word for word: *"I am the owner of this voice and I consent to Google using this voice to create a synthetic voice model."* Saying "the voice" instead of "this voice" fails. Google accepts the sentence in 30 languages; use the narrator's working language.
- Then, without stopping, the **first section** of the script (first location, chapter opening or similar) in their normal narrating voice. Only the first section, never the whole script: the clone needs just 10–30 s. A full section gives several clean stretches to choose from, and keeps consent and reading in the same take.
- Sent as the original file (for example, a phone voice memo shared as a file), with no editing, noise removal or enhancement, and never passed through any voice or AI service.

A request template to adapt:

> Hi {narrator}, to keep {project} in your voice for future updates, we'd like to make a private AI clone of your voice with Google. Could you record one voice memo, in one take, somewhere quiet?
> 1. Say exactly: "I am the owner of this voice and I consent to Google using this voice to create a synthetic voice model."
> 2. Carry straight on and read the first section of the script in your normal narrating voice.
> Please send the original file, unedited, with no noise removal or apps applied. Thank you!

**Why one recording:** Google compares the consent voice with the reference voice. When the two come from a different mic, room or sitting, it returns `Voice mismatch detected` (`FINISH_REASON_INPUT_VR_TAKEDOWN`). In testing, a phone consent memo paired with clips from the narrator's earlier studio recordings failed 3 times. A single same-sitting memo passed first time.

## 3. Check the file

Save the file into `Raw Audio/` with its name unchanged, then run `python3 "$GEMINI_VOICE_TOOLS/clone_check.py" "<file>"`. It reports:
- **Tags and length (ffprobe).** **Refuse** a file with fish.audio, ElevenLabs, C2PA or similar markers, because the consent has to be an authentic recording of the speaker. Google refused a fish.audio-tagged "consent" in testing. Never create, edit or "fix" a consent recording, and never EQ or process audio to get it past Google's check.
- **Pauses** (ffmpeg `silencedetect`) and a **timed Gemini transcript**.
- **Consent:** is the sentence there word for word, and at what start and end times (printed as `--consent-start/--consent-end`)? If it isn't word for word, go back to step 2 for a new take.
- **Reference options:** up to five pause-to-pause stretches of 20–30 s after the consent, with their text. Pick one with no stumbles, false starts, laughs or background noise, and prefer one that sounds like the narrator's normal delivery.

Before cloning, cut both clips and listen to them (or have Gemini transcribe each cut):
```
ffmpeg -v error -ss <s> -to <e> -i "<file>" -ac 1 ref_check.wav
```

**Speech enhancement (optional, reference only):** an enhanced copy of the narration can give a cleaner reference. In testing, Google accepted an enhanced reference with the consent cut from the untouched original. The consent clip always comes from the untouched original. If Google refuses the enhanced reference, use the original instead.

## 4. Create and save the clone

`NR clone --name "<Full Name>" --label <First> --source <reference file> --source-start <s> --source-end <e> --consent <untouched original> --consent-start <s> --consent-end <e>`

- Convert both clips to 24 kHz mono WAV in `profiles/clones/<Full_Name>/`.
- Create a stored voice on every model you use (3.8 Flash TTS, and Gemini 4 Live if your tier allows it).
- Write `profiles/<Full_Name>.json` with one voice ID and expiry date per model.
- If it stops with `Voice mismatch`, don't retry with other cuts of the same files. Go back to step 2 for a single same-sitting recording.
- If only one model fails, save the profile with the models that worked and list the failures under `failed`.

**Then complete the profile:**
- `accent`: "from the speaker's own voice (<where they're from>)"
- `consent.recorded`: the date and device, e.g. "2026-12-08 (phone voice memo, unedited)"; `consent.statement`: the sentence
- `reference.note`: if the reference was enhanced
- `used_on`: `[ "<project name>" ]`
- Copy the untouched original into the clone folder as `original_recording_<date>.<ext>`, so the record of consent sits next to the voice.

**Adding a model to an existing clone:** `clone` rewrites the whole profile, so back it up first. Run `NR clone … --models <new model>` with the same clips and `--name`, then merge the old `voices` and `expires` entries back in.

## 5. Hand over

Report:
- the profile name;
- each model's voice ID and expiry date;
- the clips used (reference and consent, with their times).

Then voice the narration with the clone using `/ai-gen-narration`. Note the speaker, the profile name, the IDs and the date of consent wherever you keep project records.
