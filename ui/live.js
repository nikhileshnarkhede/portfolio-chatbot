// The "Live interview" switch: talk with the clone like on a call, without clicks.
//
// While it is on, the microphone stays open. A pause after speech sends what was
// said. Speaking over an answer stops it at once. A sound that turns out to be
// nothing (a cough, "mm-hmm", the clone's own voice from the speakers) lets the
// answer go on from where it stopped.
//
// Python gets `said` {audio: a WAV as base64, over: whether it stopped an answer}
// and sends back two counts: `turns`, each time it has dealt with one, and
// `ignored`, when that one was nothing.
//
// What the visitor sees meanwhile is `screen`, in ui/live_screen.js. While something
// has to be typed (`hold`) it makes room for the page and the message box.

const QUIET_OFF_MS = 180000;  // nobody is there: close the microphone
const BEFORE_MS = 900;        // kept from before speech is noticed, so no word is cut
const START_MS = 200;         // speech this long is somebody talking
const START_OVER_MS = 300;    // a little longer to stop an answer
const SHORTEST_MS = 250;      // less voice than this was a knock or a cough
const ROOM_MS = 4000;         // room noise to compare with
const ABOVE_ROOM_DB = 7;
// Each false stop makes the next one harder. Where the browser can't take the
// clone's voice out of the microphone, this ends the stuttering after a few.
const STRICTER_DB = 10;
const STRICTEST_DB = 40;
const QUIET_DB = -58;         // never speech, however quiet the room
const RATE = 16000;
const NEXT_CLIP_MS = 700;     // for the player to go on with the rest of an answer
const SENDING_MS = 1000;      // until the app starts to work on what was said

// Runs beside the page, so a hidden tab does not slow it down.
const METER = `registerProcessor("live-meter", class extends AudioWorkletProcessor {
    constructor() { super(); this.raw = []; this.power = 0; }
    process([raw, voice]) {
        if (!raw[0] || !voice[0]) return true;
        this.raw.push(...raw[0]);
        for (const x of voice[0]) this.power += x * x;
        if (this.raw.length >= sampleRate / 50) {
            this.port.postMessage({ raw: Float32Array.from(this.raw),
                level: 10 * Math.log10(this.power / this.raw.length + 1e-10) });
            this.raw = []; this.power = 0;
        }
        return true;
    }
});`;

const root = document.documentElement;
let page = null;        // what Streamlit gave at the last run
let call = null;        // the open microphone
let held = null;        // the player that speech stopped
let turns = 0;
let ignored = 0;
let stricter = 0;
let note = "";

const playing = () => [...document.querySelectorAll("audio")].some((a) => !a.paused && !a.ended);
const working = () => document.querySelector(
    '[data-testid="stApp"][data-test-script-state="running"]') !== null;

// Between two clips of one answer nothing plays for a moment: still "speaking".
const phaseNow = () => call?.hearing ? "hearing"
    : playing() || call?.spoke && (working() || performance.now() - call.spoke < NEXT_CLIP_MS) ? "speaking"
    : call?.sent && (working() || performance.now() - call.sent < SENDING_MS) ? "thinking"
    : "turn";

function show() {
    if (!page) return;
    const button = page.parentElement.querySelector("[role=switch]");
    const status = page.parentElement.querySelector(".live [role=status]");
    button.setAttribute("aria-checked", String(call !== null));
    const text = !call ? note
        : page.data.hold ? "Type this one below. The microphone is paused."
        : { hearing: "Listening",
            speaking: stricter < 3 * STRICTER_DB ? "Speaking. Talk to interrupt me."
                : "Speaking. With headphones you can interrupt me.",
            thinking: "Thinking",
            turn: "Your turn. Just talk." }[phaseNow()];
    if (status.textContent !== text) status.textContent = text;
    screen.say(text);
    screen.open(call !== null && !page.data.hold);
}

// An answer that becomes ready while somebody is speaking waits. ui/voice.js pauses it.
document.addEventListener("play", (event) => {
    if (call?.hearing) held = event.target;
}, true);

function goOn() {
    if (held?.isConnected && !held.ended) held.play().catch(() => {});
    held = null;
}

async function start() {
    note = "";
    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: {
            // The first one takes the clone's own voice out of the recording.
            echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    } catch (error) {
        console.warn("Live interview:", error);
        note = "I need your microphone for this. Allow it in the browser and try again.";
        return show();
    }
    const audio = new AudioContext();
    try {
        audio.resume();
        const code = URL.createObjectURL(new Blob([METER], { type: "text/javascript" }));
        await audio.audioWorklet.addModule(code);
        URL.revokeObjectURL(code);
        const meter = new AudioWorkletNode(audio, "live-meter", { numberOfInputs: 2, numberOfOutputs: 0 });
        const source = audio.createMediaStreamSource(stream);
        source.connect(meter, 0, 0);
        source.connect(new BiquadFilterNode(audio, { type: "highpass", frequency: 150 }))
            .connect(new BiquadFilterNode(audio, { type: "lowpass", frequency: 4000 }))
            .connect(meter, 0, 1);
        call = { stream, audio, rate: audio.sampleRate, before: [], levels: [], loudFor: 0,
                 hearing: null, level: 0, quietFor: 0, sent: 0, spoke: 0 };
        meter.port.onmessage = ({ data }) => call?.audio === audio && hear(data);
    } catch (error) {
        console.warn("Live interview:", error);
        stream.getTracks().forEach((track) => track.stop());
        audio.close();
        note = "A live interview doesn't work in this browser. You can still type.";
        return show();
    }
    stream.getTracks()[0].addEventListener("ended", () => stop("The microphone was disconnected."));
    stricter = 0;
    root.dataset.live = "on";
    screen.fresh();
    page.setStateValue("live", true);
    show();
}

function stop(why = "") {
    if (!call) return;
    call.stream.getTracks().forEach((track) => track.stop());
    call.audio.close();
    call = held = null;
    // Nobody is in the conversation any more. The answer stays on the page.
    document.querySelectorAll("audio").forEach((a) => a.pause());
    note = why;
    delete root.dataset.live;
    page.setStateValue("live", false);
    show();
}

function hear({ raw, level }) {
    const step = raw.length / call.rate * 1000;
    const keep = (list, ms) => { while (list.length * step > ms) list.shift(); };

    call.levels.push(level);
    keep(call.levels, ROOM_MS);
    call.before.push(raw);
    keep(call.before, BEFORE_MS);

    const speaking = playing();
    if (speaking) call.spoke = performance.now();
    const room = [...call.levels].sort((a, b) => a - b)[Math.floor(call.levels.length / 10)];
    const loud = level > Math.max(room + ABOVE_ROOM_DB + (speaking ? stricter : 0), QUIET_DB);
    call.level = Math.min(1, Math.max(0, (level - room - 5) / 25));
    call.loudFor = loud ? call.loudFor + step : Math.max(0, call.loudFor - step / 2);

    const heard = call.hearing;
    if (page.data.hold) {
        call.hearing = null;
        root.dataset.live = "on";
    } else if (!heard) {
        call.quietFor = speaking || working() ? 0 : call.quietFor + step;
        if (call.loudFor >= (speaking ? START_OVER_MS : START_MS)) {
            call.hearing = { frames: [...call.before], voice: call.loudFor, silence: 0, length: 0 };
            call.quietFor = 0;
            root.dataset.live = "hearing";
            document.querySelectorAll("audio").forEach((a) => {
                if (a.paused || a.ended) return;
                held = a;
                a.pause();
            });
        } else if (call.quietFor >= QUIET_OFF_MS) {
            return stop("I turned the microphone off after 3 quiet minutes.");
        }
    } else {
        heard.frames.push(raw);
        heard.length += step;
        heard.silence = loud ? 0 : heard.silence + step;
        if (loud) heard.voice += step;
        if (heard.silence >= page.data.pause_ms || heard.length >= page.data.max_ms) {
            call.hearing = null;
            call.loudFor = 0;
            root.dataset.live = "on";
            if (heard.voice < SHORTEST_MS) goOn();
            else send(heard.frames, call.rate);
        }
    }
    show();
}

async function send(frames, rate) {
    call.sent = performance.now();
    call.spoke = 0;
    screen.sent();
    const length = frames.reduce((sum, frame) => sum + frame.length, 0);
    const offline = new OfflineAudioContext(1, Math.ceil(length * RATE / rate), RATE);
    const buffer = offline.createBuffer(1, length, rate);
    let at = 0;
    for (const frame of frames) { buffer.copyToChannel(frame, 0, at); at += frame.length; }
    const source = new AudioBufferSourceNode(offline, { buffer });
    source.connect(offline.destination);
    source.start();
    const samples = (await offline.startRendering()).getChannelData(0);
    const reader = new FileReader();
    reader.onload = () => page.setTriggerValue("said", {
        audio: reader.result.split(",")[1], over: held !== null });
    reader.readAsDataURL(new Blob([wav(samples)]));
}

function wav(samples) {
    const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
    const text = (at, letters) => [...letters].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
    text(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVEfmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    text(36, "data"); view.setUint32(40, samples.length * 2, true);
    samples.forEach((x, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 0x7fff, true));
    return view.buffer;
}

// Streamlit calls this at every run of the app.
export default function (component) {
    page = component;
    screen.attach(page.parentElement);
    page.parentElement.querySelector("[role=switch]").onclick = () => (call ? stop() : start());
    if (page.data.ignored > ignored) {
        if (held) stricter = Math.min(stricter + STRICTER_DB, STRICTEST_DB);
        if (!call?.hearing) goOn();
    } else if (page.data.turns > turns) {
        if (held) stricter = 0;
        held = null;
    }
    ({ turns, ignored } = page.data);
    show();
    return () => stop();
}
