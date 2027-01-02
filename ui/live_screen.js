// The live interview fills the screen: a sphere of dots that moves with whoever
// speaks, what is being said, and two buttons. White is the visitor's turn, blue
// the clone's. The conversation goes on being written in the page underneath.
//
// Added to the end of ui/live.js, which holds the microphone and calls `screen`.
// The words and the loudness of an answer come from Python (`_say` in
// ui/components/voice.py), so the player that speaks is left alone.

const WHITE = [245, 245, 247];
const BLUE = [41, 151, 255];
const DOTS = 1900;
const LEVELS_PER_SECOND = 20;   // the same in src/portfolio_chatbot/voice.py
const VOICED = 2;               // of 9: less is a pause between words
const LONGEST_CAPTION = 110;
const still = matchMedia("(prefers-reduced-motion: reduce)");

const screen = (() => {
    const chat = '[data-testid="stChatMessage"]';
    const questions = () => document.querySelectorAll(
        `${chat}:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]`);
    const latestQuestion = () => {
        const all = questions();
        return { count: all.length, text: all[all.length - 1]?.textContent.trim() ?? "" };
    };

    let ui = null, frame = 0, last = 0, clock = 0, loud = 0, blue = 0, twist = 0;
    let wordsShown = true, asked = null, answered = false, drawn = "", speech = { json: "", parts: [] };

    // ---- what the clone says ----

    // One sentence at a time. A long one in parts of about the same length.
    function split(text) {
        return text.split(/(?<=[.!?]) /).flatMap((sentence) => {
            const size = sentence.length / Math.ceil(sentence.length / LONGEST_CAPTION);
            const captions = [[]];
            let length = 0;
            for (const word of sentence.split(" ")) {
                if (length + word.length / 2 > size * captions.length) captions.push([]);
                captions[captions.length - 1].push(word);
                length += word.length + 1;
            }
            return captions;
        }).filter((words) => words.length);
    }

    function spoken() {
        const all = document.querySelectorAll(".spoken-words");
        const json = all[all.length - 1]?.textContent ?? "";
        if (json !== speech.json) {
            speech = { json, parts: [] };
            try {
                speech.parts = JSON.parse(json).map(([text, levels]) => ({
                    captions: split(text), letters: text.replaceAll(" ", "").length,
                    levels: [...levels].map(Number) }));
            } catch (error) { console.warn("No captions:", error); }
        }
        return speech.parts;
    }

    // Where the voice is: its loudness, and the caption with the words said so far.
    // Letters take the same time each, and pauses take none.
    function hearClone() {
        const player = [...document.querySelectorAll("audio")].find((a) => !a.paused && !a.ended);
        let at = player ? Math.floor(player.currentTime * LEVELS_PER_SECOND) : 0;
        for (const part of player ? spoken() : []) {
            if (at >= part.levels.length) { at -= part.levels.length; continue; }
            const voiced = (levels) => levels.filter((x) => x >= VOICED).length;
            let said = part.letters * voiced(part.levels.slice(0, at + 1)) / (voiced(part.levels) || 1);
            for (const words of part.captions) {
                const letters = words.join("").length;
                if (said > letters && words !== part.captions[part.captions.length - 1]) { said -= letters; continue; }
                let before = 0;
                const done = words.filter((word) => { before += word.length; return before - word.length < said; }).length;
                return { level: part.levels[at] / 9, words, done };
            }
        }
        return { level: 0, words: [], done: 0 };
    }

    // ---- the page ----

    function write(phase, voice) {
        const now = latestQuestion();
        if (phase === "speaking") {
            answered = true;
            if (!voice.words.length) return;   // between two clips
        }
        let words = [], done = Infinity, quiet = true;
        if (phase === "speaking") ({ words, done } = voice), quiet = false;
        else if (phase === "thinking") {
            const isNew = asked && (now.count !== asked.count || now.text !== asked.text);
            words = [isNew ? now.text.length > 160 ? `${now.text.slice(0, 160)}…` : now.text : ""];
        } else words = [answered ? "What else would you like to know?" : "Ask me anything you would ask in an interview."];

        const messages = document.querySelectorAll(chat);
        const links = phase === "thinking" || !answered ? []
            : [...messages[messages.length - 1]?.querySelectorAll(".proof a") ?? []]
                .filter((a) => a.protocol === "https:").slice(0, 2);

        const next = JSON.stringify([wordsShown, words, done, links.map((a) => a.href)]);
        if (next === drawn) return;
        drawn = next;
        ui.words.hidden = !wordsShown;
        ui.words.classList.toggle("quiet", quiet);
        ui.words.replaceChildren(...words.map((word, i) => {
            const span = document.createElement("span");
            span.textContent = `${word} `;
            if (i >= done) span.className = "ahead";
            return span;
        }));
        ui.links.replaceChildren(...links.map(({ href, textContent }) => {
            const a = document.createElement("a");
            Object.assign(a, { href, textContent, target: "_blank", rel: "noopener" });
            return a;
        }));
    }

    function paint() {
        const { canvas } = ui, w = canvas.clientWidth, h = canvas.clientHeight;
        const sharp = Math.min(2, devicePixelRatio || 1);
        if (!w || !h) return;
        if (canvas.width !== Math.round(w * sharp) || canvas.height !== Math.round(h * sharp)) {
            canvas.width = Math.round(w * sharp);
            canvas.height = Math.round(h * sharp);
        }
        const g = canvas.getContext("2d");
        g.setTransform(sharp, 0, 0, sharp, 0, 0);
        g.clearRect(0, 0, w, h);
        g.fillStyle = `rgb(${WHITE.map((x, i) => Math.round(x + (BLUE[i] - x) * blue))})`;
        const size = Math.min(w, h) * 0.43, tilt = 0.38;
        for (let i = 0; i < DOTS; i++) {
            const y = 1 - 2 * (i + 0.5) / DOTS, r = Math.sqrt(1 - y * y);
            // While the clone thinks, its bands turn at different speeds.
            const turn = i * 2.399963 + clock * 0.22 + twist * Math.sin(y * 7 + clock * 1.6) * 0.9;
            const x = Math.cos(turn) * r, z = Math.sin(turn) * r;
            const wave = Math.sin(x * 4.2 + clock * 3.1) * Math.sin(y * 3.6 - clock * 2.3)
                + 0.6 * Math.sin(z * 5.1 + clock * 4 + x * 2);
            const far = size * (0.94 + 0.018 * Math.sin(clock * 1.1) + wave * 0.2 * loud);
            const near = (y * Math.sin(tilt) + z * Math.cos(tilt) + 1) / 2;
            g.globalAlpha = 0.16 + 0.84 * near;
            g.beginPath();
            g.arc(w / 2 + x * far, h / 2 + (y * Math.cos(tilt) - z * Math.sin(tilt)) * far,
                0.6 + near * near * size / 85, 0, 6.3);
            g.fill();
        }
    }

    function step(now) {
        frame = requestAnimationFrame(step);
        const ms = Math.min(60, now - (last || now));
        last = now;
        const phase = phaseNow();
        const voice = phase === "speaking" ? hearClone() : null;
        write(phase, voice);
        const near = (from, to, speed) => from + (to - from) * (1 - Math.exp(-ms / speed));
        const wasBlue = blue;
        blue = near(blue, +(phase === "speaking" || phase === "thinking"), 260);
        if (still.matches) {
            loud = twist = 0;
            if (Math.abs(blue - wasBlue) > 0.001 || ui.canvas.width !== Math.round(
                ui.canvas.clientWidth * Math.min(2, devicePixelRatio || 1))) paint();
            return;
        }
        clock += ms / 1000;
        loud = near(loud, voice ? voice.level : phase === "hearing" ? call.level : 0.05, 70);
        twist = near(twist, +(phase === "thinking"), 260);
        paint();
    }

    return {
        // Called at every run of the app: Streamlit may have drawn the page anew.
        attach(root) {
            const dialog = root.querySelector("dialog");
            if (ui?.dialog === dialog) return;
            const wasOpen = ui?.dialog.open;
            ui = { dialog, canvas: root.querySelector("canvas"), words: root.querySelector(".words"),
                   links: root.querySelector(".links"), status: root.querySelector(".screen-status") };
            drawn = "";
            const toggle = root.querySelector(".toggle-words");
            toggle.onclick = () => {
                wordsShown = !wordsShown;
                toggle.textContent = wordsShown ? "Hide words" : "Show words";
            };
            root.querySelector(".end").onclick = () => stop();
            dialog.addEventListener("cancel", (event) => { event.preventDefault(); stop(); });
            if (wasOpen) this.open(true);
        },
        open(on) {
            if (!ui || on === ui.dialog.open) return;
            if (on) {
                ui.dialog.showModal();
                last = 0;
                frame = requestAnimationFrame(step);
            } else {
                cancelAnimationFrame(frame);
                ui.dialog.close();
            }
        },
        fresh() { asked = null; answered = false; drawn = ""; },
        sent() { asked = latestQuestion(); },
        say(text) { if (ui && ui.status.textContent !== text) ui.status.textContent = text; },
    };
})();
