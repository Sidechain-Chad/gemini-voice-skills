// Read one text aloud with a Gemini Live model (e.g. gemini-4-live) and a voice ID.
// Live models only speak over the Live API WebSocket, so narrate.py calls this helper.
// stdin:  JSON {model, voice, system, text, temperature, timeout_s}
// env:    GEMINI_API_KEY
// stdout: JSON {rate, pcm_b64, transcript}   (16-bit little-endian mono PCM)
import { stdin } from "node:process";

const chunks = [];
for await (const c of stdin) chunks.push(c);
const req = JSON.parse(Buffer.concat(chunks).toString("utf8"));
const key = process.env.GEMINI_API_KEY;
if (!key) { console.error("GEMINI_API_KEY is not set"); process.exit(2); }

const url = "wss://generativelanguage.googleapis.com/ws/" +
  "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=" + key;
const ws = new WebSocket(url);
const audio = [];
let rate = 24000, transcript = "", finished = false;

const timer = setTimeout(() => fail("timed out"), (req.timeout_s || 180) * 1000);
function fail(msg) {
  if (finished) return;
  finished = true;
  clearTimeout(timer);
  console.error(msg);
  try { ws.close(); } catch {}
  process.exit(1);
}
function done() {
  if (finished) return;
  finished = true;
  clearTimeout(timer);
  const pcm = Buffer.concat(audio);
  try { ws.close(); } catch {}
  // Exit only once the pipe has taken all of it: a large write is flushed asynchronously.
  process.stdout.write(JSON.stringify({ rate, pcm_b64: pcm.toString("base64"), transcript }),
    () => process.exit(0));
}

ws.addEventListener("open", () => {
  const generationConfig = {
    responseModalities: ["AUDIO"],
    speechConfig: { voiceConfig: /^voice(key)?_/.test(req.voice) ? { voice: req.voice } : { prebuiltVoiceConfig: { voiceName: req.voice } } },
  };
  if (req.temperature != null) generationConfig.temperature = req.temperature;
  ws.send(JSON.stringify({
    setup: {
      model: `models/${req.model}`,
      generationConfig,
      systemInstruction: { parts: [{ text: req.system }] },
      outputAudioTranscription: {},
    },
  }));
});

ws.addEventListener("message", async (ev) => {
  const raw = typeof ev.data === "string" ? ev.data : Buffer.from(await ev.data.arrayBuffer()).toString("utf8");
  let m;
  try { m = JSON.parse(raw); } catch { return; }
  if (m.setupComplete) {
    ws.send(JSON.stringify({
      clientContent: { turns: [{ role: "user", parts: [{ text: req.text }] }], turnComplete: true },
    }));
    return;
  }
  if (m.error) return fail("server error: " + JSON.stringify(m.error));
  const sc = m.serverContent;
  if (!sc) return;
  for (const p of sc.modelTurn?.parts || []) {
    if (p.inlineData?.data) {
      const r = /rate=(\d+)/.exec(p.inlineData.mimeType || "");
      if (r) rate = Number(r[1]);
      audio.push(Buffer.from(p.inlineData.data, "base64"));
    }
  }
  if (sc.outputTranscription?.text) transcript += sc.outputTranscription.text;
  const status = sc.interactionStatus || sc.interaction_status;
  if (sc.turnComplete && (!status || status === "IDLE")) done();
  else if (status === "IDLE" && audio.length) done();
});

ws.addEventListener("close", (ev) => {
  if (!finished) {
    if (audio.length) done();
    else fail(`socket closed (${ev.code}) ${ev.reason || ""}`);
  }
});
ws.addEventListener("error", () => fail("socket error"));
