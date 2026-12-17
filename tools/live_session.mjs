// Read a whole location in ONE Gemini Live session, one text per turn, so every sentence is spoken with the
// earlier ones in context (14 Dec 2026: a fresh session per sentence re-rolled Kore's accent every sentence).
// A turn whose live transcript doesn't match its text is read again in the same session (up to `retakes`).
// stdin:  JSON {model, voice, system, texts:[...], temperature, retakes, timeout_s}
// env:    GEMINI_API_KEY
// stdout: JSON {rate, turns:[{text, takes:[{pcm_b64, transcript, ratio}]}]}   16-bit LE mono PCM
import { stdin } from "node:process";

const chunks = [];
for await (const c of stdin) chunks.push(c);
const req = JSON.parse(Buffer.concat(chunks).toString("utf8"));
const key = process.env.GEMINI_API_KEY;
if (!key) { console.error("GEMINI_API_KEY is not set"); process.exit(2); }

const norm = (s) => s.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "").replace(/’/g, "'")
  .match(/[a-z0-9]+(?:'[a-z]+)?/g) || [];
function ratio(a, b) {               // LCS-based word similarity, like difflib's ratio
  const x = norm(a), y = norm(b);
  if (!x.length && !y.length) return 1;
  const dp = Array(y.length + 1).fill(0);
  for (let i = 1; i <= x.length; i++) {
    let prev = 0;
    for (let j = 1; j <= y.length; j++) {
      const tmp = dp[j];
      dp[j] = x[i - 1] === y[j - 1] ? prev + 1 : Math.max(dp[j], dp[j - 1]);
      prev = tmp;
    }
  }
  return (2 * dp[y.length]) / (x.length + y.length);
}

const url = "wss://generativelanguage.googleapis.com/ws/" +
  "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=" + key;
const ws = new WebSocket(url);
let rate = 24000, finished = false;
const turns = req.texts.map((t) => ({ text: t, takes: [] }));
let ti = 0, audio = [], transcript = "", tries = 0;
const maxRetakes = req.retakes ?? 2;

const timer = setTimeout(() => fail("timed out"), (req.timeout_s || 900) * 1000);
function fail(msg) {
  if (finished) return;
  finished = true; clearTimeout(timer);
  console.error(msg + ` (at turn ${ti + 1}/${turns.length})`);
  try { ws.close(); } catch {}
  process.exit(1);
}
function send() {
  audio = []; transcript = "";
  const say = req.template ? req.template.replace("{text}", turns[ti].text) : turns[ti].text;   // spoken text is still checked against .text
  ws.send(JSON.stringify({ clientContent: { turns: [{ role: "user", parts: [{ text: say }] }], turnComplete: true } }));
}
function turnDone() {
  const r = ratio(turns[ti].text, transcript);
  turns[ti].takes.push({ pcm_b64: Buffer.concat(audio).toString("base64"), transcript, ratio: Math.round(r * 1000) / 1000 });
  if (r < 0.95 && tries < maxRetakes) { tries++; return send(); }   // read it again, same session
  ti++; tries = 0;
  if (ti < turns.length) return send();
  finished = true; clearTimeout(timer);
  try { ws.close(); } catch {}
  process.stdout.write(JSON.stringify({ rate, turns }), () => process.exit(0));
}

ws.addEventListener("open", () => {
  const generationConfig = {
    responseModalities: ["AUDIO"],
    speechConfig: { voiceConfig: /^voice(key)?_/.test(req.voice) ? { voice: req.voice } : { prebuiltVoiceConfig: { voiceName: req.voice } } },
  };
  if (req.temperature != null) generationConfig.temperature = req.temperature;
  ws.send(JSON.stringify({ setup: {
    model: `models/${req.model}`, generationConfig,
    systemInstruction: { parts: [{ text: req.system }] }, outputAudioTranscription: {},
  } }));
});

ws.addEventListener("message", async (ev) => {
  const raw = typeof ev.data === "string" ? ev.data : Buffer.from(await ev.data.arrayBuffer()).toString("utf8");
  let m;
  try { m = JSON.parse(raw); } catch { return; }
  if (m.setupComplete) return send();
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
  if (sc.turnComplete) turnDone();
});
ws.addEventListener("close", (ev) => { if (!finished) fail(`socket closed (${ev.code}) ${ev.reason || ""}`); });
ws.addEventListener("error", () => fail("socket error"));
