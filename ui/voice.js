// 1. Hands-free speaking, on top of the microphone in Streamlit's message box.
//
// One click starts it. A pause after speech sends the recording by pressing
// Streamlit's own "Submit recording" button, which the visitor can still press
// first. Starting to speak stops an answer that is being read aloud.
//
// 2. Long answers. The app sends clips that all begin at the beginning, each
// longer than the last. When the player reaches the end of one, it goes on in the
// longest there is.
//
// The button labels are Streamlit's (1.62). If an update renames them, the
// microphone still works by hand; tests/test_voice.py says so.
(() => {
    if (window.cloneVoice) return;   // the script runs again on every rerun
    window.cloneVoice = true;

    const PAUSE_MS = __PAUSE_MS__;
    const MAX_MS = __MAX_MS__;
    const NOTHING_SAID_MS = 10000;
    const TICK_MS = 50;
    const SPEECH_MS = 250;      // shorter sounds are clicks and knocks
    const WINDOW = 80;          // ticks of room noise to compare with: 4 s
    const ABOVE_ROOM_DB = 7;
    const QUIET_DB = -58;       // never speech, however quiet the room

    let armed = false;
    let listening = false;

    // ui/live.js marks the page while it hears somebody.
    const spokenOver = () => listening || document.documentElement.dataset.live === "hearing";

    const button = (label) =>
        document.querySelector(`[data-testid="stChatInput"] button[aria-label="${label}"]`);
    const hush = () => document.querySelectorAll("audio").forEach((a) => a.pause());

    document.addEventListener("click", (event) => {
        if (!event.target.closest?.('[data-testid="stChatInput"] button[aria-label="Start recording"]')) return;
        armed = true;
        hush();
    }, true);

    // An answer that becomes ready while somebody is speaking stays silent.
    document.addEventListener("play", (event) => {
        if (spokenOver()) event.target.pause();
    }, true);

    const player = () => document.querySelector(".st-key-voice_player audio");
    function goOn() {
        const now = player();
        if (!now?.ended || spokenOver()) return;
        const longest = [...document.querySelectorAll(".st-key-voice_player audio")].at(-1);
        if (longest === now || longest.src === now.src) return;
        const at = now.duration;
        now.src = longest.src;   // the same player, because phones let only that one go on
        // Streamlit rewinds its player once the new clip's length is known, so wait for that.
        now.addEventListener("canplay", () => {
            now.currentTime = at;
            if (!spokenOver()) now.play().catch(() => {});
        }, { once: true });
    }
    document.addEventListener("ended", goOn, true);
    // The end can come before the next clip does.
    new MutationObserver(goOn).observe(document.body, { childList: true, subtree: true });

    // Listen in on the recorder's own stream. Opening the microphone a second
    // time mutes the first on some phones.
    const media = navigator.mediaDevices;
    if (!media?.getUserMedia) return;
    const open = media.getUserMedia.bind(media);
    media.getUserMedia = async (constraints) => {
        const stream = await open(constraints);
        if (armed && constraints?.audio) {
            armed = false;
            try { watch(stream); } catch (error) { console.warn("No pause detection:", error); }
        }
        return stream;
    };

    function watch(stream) {
        const audio = new AudioContext();
        audio.resume();
        const voiceBand = [["highpass", 150], ["lowpass", 4000]].map(([type, frequency]) =>
            new BiquadFilterNode(audio, { type, frequency }));
        const meter = new AnalyserNode(audio, { fftSize: 2048 });
        audio.createMediaStreamSource(stream).connect(voiceBand[0]).connect(voiceBand[1]).connect(meter);

        const samples = new Float32Array(meter.fftSize);
        const recent = [];
        const started = performance.now();
        let lastTick = started, lastSpeech = 0, loudFor = 0, spoke = false;

        listening = true;
        document.documentElement.dataset.voice = "listening";
        const timer = setInterval(tick, TICK_MS);

        function stop(press) {
            clearInterval(timer);
            listening = false;
            delete document.documentElement.dataset.voice;
            audio.close();
            if (press) button(press)?.click();
        }

        function tick() {
            // The visitor finished or cancelled by hand.
            if (!stream.getAudioTracks().some((t) => t.readyState === "live")) return stop();
            const now = performance.now();
            const step = Math.min(now - lastTick, 4 * TICK_MS);
            lastTick = now;
            if (audio.state !== "running") return;   // nothing measured, so nothing decided

            meter.getFloatTimeDomainData(samples);
            const power = samples.reduce((sum, x) => sum + x * x, 0) / samples.length;
            const level = 10 * Math.log10(power + 1e-10);
            recent.push(level);
            if (recent.length > WINDOW) recent.shift();
            const room = [...recent].sort((a, b) => a - b)[Math.floor(recent.length / 10)];

            if (level > Math.max(room + ABOVE_ROOM_DB, QUIET_DB)) {
                loudFor += step;
                if (loudFor >= SPEECH_MS) spoke = true;
                if (loudFor >= SPEECH_MS / 2) lastSpeech = now;
            } else {
                loudFor = Math.max(0, loudFor - step / 2);
            }

            if (spoke && now - lastSpeech >= PAUSE_MS) stop("Submit recording");
            else if (now - started >= MAX_MS) stop(spoke ? "Submit recording" : "Cancel recording");
            else if (!spoke && now - started >= NOTHING_SAID_MS) stop("Cancel recording");
        }
    }
})();
