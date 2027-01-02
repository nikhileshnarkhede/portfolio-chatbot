# Make your own resume chatbot

This guide turns this repository into a chatbot that answers recruiters'
questions about **you**, in your own voice, using only what is in your resume.
You don't need to write any Python.

You need three things:

1. A GitHub account (free).
2. A Groq API key (free tier available) from <https://console.groq.com/keys>.
   It starts with `gsk_`.
3. Your resume as text, in the format described in [Step 2](#step-2-add-your-resume).

There are three ways to run it. Pick one.

| Option | Install anything? | Best for |
|---|---|---|
| [A. Streamlit Cloud](#option-a-streamlit-cloud-no-install) | No | A public link you can put on your resume or portfolio |
| [B. Your own computer](#option-b-your-own-computer-one-command) | Python 3.12 | Trying it out and editing privately |
| [C. Docker](#option-c-docker) | Docker | People who already use Docker |

> **Your resume becomes public if your repository is public.** Anything in
> `data/raw/resume.txt` can be read by anyone who opens your fork. Only put in
> what you are happy to share (for example, leave out your phone number).
> Your API key is different: it never goes in the repository.

---

## Step 1: Get your own copy

Click **Fork** at the top right of this repository's GitHub page, then
**Create fork**. You now have your own copy under your account.

(Optional: click **⭐ Star** too. It helps other people find the project.)

## Step 2: Add your resume

The chatbot answers from `data/raw/resume.txt`. Replace that file with your own.

1. Open [`data/raw/resume.example.txt`](../data/raw/resume.example.txt). It is a
   complete template for a made-up person, "Alex Rivera", with the five rules
   that make answers good written at the top.
2. Rewrite it with your own details. Keep the tags such as `<entry ...>` and
   `</entry>`; delete sections you don't need.
3. Save the result as `data/raw/resume.txt`, replacing the file that is there.

On GitHub you can do this in the browser: open `data/raw/resume.txt`, click the
pencil icon, paste your text over everything, and click **Commit changes**.

**Tip:** you can ask any AI assistant: *"Convert my resume below into the exact
format of this template"*, and paste both the template and your resume.

## Step 3: Add your name and links

Open [`configs/experiments/my_profile.json`](../configs/experiments/my_profile.json)
and replace every value that says `YOUR...`:

| Field | What to put |
|---|---|
| `assistant_label` | Your first name |
| `url_allowlist.urls` | Every link the bot is allowed to show. Copy them exactly as they appear in your resume. Any other link the AI writes is removed, so the bot can never invent a fake URL. |
| `ui.page_title`, `ui.greeting` | Your name in the browser tab and in the clone's opening line |
| `ui.tagline` | Your headline |
| `ui.assistant_avatar` | Any image URL. `https://github.com/<your-username>.png` is your GitHub photo. |
| `ui.contact` | The panel beside the chat: your name, `facts` (what recruiters ask first), contact lines and links. Keep your email as the last line of `meta`. |
| `ui.quick_actions` | The questions offered on the first screen, grouped by `group`. Two per group fits best. |
| `ui.rate_limited_reply`, `ui.failure_reply` | What the bot says if the API is busy or fails. Put your own email in both. |

This is the only settings file you need. Everything else uses the defaults in
`configs/default.json`, which you can leave alone.

Then follow **one** of the options below.

---

## Option A: Streamlit Cloud (no install)

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app** and choose to deploy from a GitHub repository.
3. Fill in:
   - **Repository:** `<your-username>/portfolio-chatbot` (your fork)
   - **Branch:** `master` (this repository's default branch)
   - **Main file path:** `ui/app.py` (not `app.py`)
4. Open **Advanced settings**:
   - **Python version:** 3.12
   - **Secrets:** paste these two lines, with your real key:

     ```toml
     GROQ_API_KEY = "gsk_your_key_here"
     EXPERIMENT = "my_profile"
     ```

5. Click **Deploy**. The first start takes a few minutes while it installs and
   builds the search index from your resume. After that it opens instantly.

You get a public link like `https://<something>.streamlit.app` to share.

To change the key later: your app → **⋮** → **Settings** → **Secrets**.

## Option B: Your own computer (one command)

Install [Python 3.12](https://www.python.org/downloads/) first. On Windows,
tick **"Add python.exe to PATH"** in the installer.

Download your fork: on its GitHub page click **Code → Download ZIP** and unzip
it, or, if you use git:

```bash
git clone https://github.com/<your-username>/portfolio-chatbot.git
cd portfolio-chatbot
```

Then run the setup script:

| System | Do this |
|---|---|
| Windows | Double-click `setup.bat` |
| macOS / Linux | Open a terminal in the folder and run `./setup.sh` |

The script creates a virtual environment, installs everything, asks for your
Groq key **once** (saved in `.streamlit/secrets.toml`, which git ignores), and
opens the chatbot at <http://localhost:8501>.

Run the same script again any time to start it again. After you edit your
resume, just restart; the index rebuilds automatically.

## Option C: Docker

```bash
cp .env.example .env
# edit .env: set GROQ_API_KEY=gsk_... and uncomment EXPERIMENT=my_profile
docker compose up --build
```

Open <http://localhost:8501>. Your resume is mounted from
`data/raw/resume.txt`, and the key comes from `.env` at run time. Neither is
baked into the image. More detail is in the [README's Docker section](../README.md#docker).

Don't want to build at all? Use the ready-made image from GitHub Packages.
The README's [Run with Docker, no build](../README.md#run-with-docker-no-build)
section has the one `docker run` command.

---

## Put it on your portfolio site

Add your Streamlit link to your resume and LinkedIn. To embed the chat in a
web page, use an iframe and add `?embed=true` to the URL:

```html
<iframe src="https://<your-app>.streamlit.app/?embed=true"
        width="100%" height="700" style="border:0"></iframe>
```

## FAQ

**Which API do I need, and what does it cost?**
A Groq API key from <https://console.groq.com/keys>. Groq has a free tier that
is usually enough for a personal resume bot; check
<https://groq.com/pricing> for current limits and prices. If you hit the free
limit, the bot automatically tries the next model in its list, and shows a
"try again later" message if all of them are busy.

**Can a visitor run up my bill?**
`ui.limits` in `configs/default.json` allows 100 answers per visit, and $1 of
Claude a day for all visitors together. After that the Groq models answer until
midnight UTC. A restart of the app starts the count again, so also set a monthly
spend limit in the [Claude Console](https://platform.claude.com).

**The bot still talks about the original author.**
Either `data/raw/resume.txt` is still the original file, or `EXPERIMENT =
"my_profile"` is missing from your secrets. Check both, then restart the app.

**The bot says it has no API key.**
On Streamlit Cloud, check **Settings → Secrets**. Locally, check that
`.streamlit/secrets.toml` exists and the key is inside quotes.

**A link I expected is missing from an answer.**
The link must appear in your resume *and* in `url_allowlist.urls` in
`configs/experiments/my_profile.json`, written exactly the same way.

**"ingest failed" or "Could not build the index".**
Your resume probably has a broken tag (for example `<entry ...>` without a
matching `</entry>`). Compare it with `data/raw/resume.example.txt`.

**Do I need the `eval/`, `tests/` and `scripts/` folders?**
No. They are the evaluation harness used to measure and tune the bot. The
chatbot runs without you touching them.

**Can I change the bot's personality?**
Yes, without Python. Edit `prompts/system/generic_persona.md`. Keep the
`{chat_history}`, `{context}` and `{question}` placeholders exactly as they are.

**Can the bot email my resume to a visitor?**
Yes. It asks for an address, then sends a short message with your file attached.

1. Add your resume to the repository as `data/raw/resume.pdf`. If the
   repository is public, so is the file: leave out anything private.
2. In `my_profile.json`, replace `"resume_email": null` with your own version of
   the `resume_email` block in `configs/default.json`.
3. Create a [Gmail app password](https://myaccount.google.com/apppasswords)
   (needs 2-Step Verification) and add it to your secrets:

   ```toml
   SMTP_USER = "you@gmail.com"
   SMTP_PASSWORD = "your 16 character app password"
   ```

4. Restart the app. The offer stays hidden until the file and both secrets exist.

Sending is limited per visit, per address and per day. The counts reset when the
app restarts. Another mail provider works too: set `smtp_host` and `smtp_port`.

**What is the "Hiring?" button?**
The bot asks for the position or a pasted job description, then says where your
resume fits and what is missing. Its texts are the `job_match` block in
`configs/default.json`. To turn it off, put `"job_match": null` in the `ui`
block of `my_profile.json`.

**Can I keep the bot away from some questions?**
Yes. List them under `safety.private_topics` with a fixed reply. The AI never
sees those questions. `configs/default.json` has an example.

**Can visitors book a call with me?**
Yes. Make a booking page in Google Calendar (Create, then Appointment schedule)
or another scheduling service, and let it check your calendar so it only offers
free times. Then replace `"booking": null` in `my_profile.json` with your own
version of the `booking` block in `configs/default.json`, with your page's link
as `url`.

**Can the bot book the call itself, in the chat?**
Yes, in Google Calendar, for free. A small script in your own Google account
checks when you're free and adds the call. The chatbot never sees your events.

Before booking, the bot emails the visitor a 6-digit code to type back, so set up
`SMTP_USER` and `SMTP_PASSWORD` as above first. Every call is on Google Meet:
the guest is invited only once Google has made the link.

1. Go to [script.google.com](https://script.google.com) and make a new project.
   In Project Settings, turn on **Show "appsscript.json" manifest file**.
2. Replace both files with the ones in `integrations/google-calendar/`. Set your
   own `timeZone` in `appsscript.json`, and your title and hours in `Code.gs`.
3. Choose `setup` in the toolbar and click **Run**. Google asks you to allow
   access. It warns that the app isn't verified, because you just wrote it.
4. Click **Deploy**, **New deployment**, **Web app**, then **Deploy**. Copy the
   web app URL, and the key that `setup` printed, into your secrets:

   ```toml
   BOOKING_SCRIPT_URL = "https://script.google.com/macros/s/.../exec"
   BOOKING_SCRIPT_KEY = "the key that setup printed"
   ```

`setup` also makes a Google Sheet, "Chatbot learning log", for the questions below.
The script can open only files it made itself, not the rest of your Drive.

**Already have an older copy of the script?** Replace both files, run `setup` again
and allow the new access. Then choose **Deploy**, **Manage deployments**, the pencil,
**New version**, **Deploy**. The URL and the key stay the same.

Keep the key private: anyone with both values can see your free times, book
calls, and read the questions, the learning log and the notes about visitors, and delete a visitor's spreadsheet. To change it, delete `KEY` under
Script Properties and run `setup` again. Without these secrets, or without
the email account, the bot gives your booking link instead.

**Can I see what visitors ask?**
Yes, by email. Set up `SMTP_USER` and `SMTP_PASSWORD` as above, then replace
`"question_report": null` with your own version of the `question_report` block
in `configs/default.json`. You get one email a day at `send_at`, in your
`timezone`, with the questions the bot couldn't answer on top. A day without
questions sends a short email too. Visitors see the `notice` before they ask.

A restart loses the questions not sent yet, unless you set up the script above:
then each question is also saved in your own Google account until it is emailed.
On Streamlit Cloud, have something open the app at least every 12 hours, or it
is asleep when the report is due.

**Can I see which answers were weak?**
Yes. Set up the script and `question_report` above, then replace
`"learning_log": null` with your own version of the `learning_log` block in
`configs/default.json`. Each question, its answer and the visitor's vote become a row
in your sheet. Email addresses, phone numbers and "my name is ..." are taken out first;
a name mentioned any other way stays. Once a week, on `weekly_on`, an email lists the
weak answers and what several visitors asked.

The bot never learns from visitors by itself. You read the email and add what is
missing to `resume.txt`.

**Can visitors keep the conversation?**
Yes. Replace `"keep_chat": null` with your own version of the `keep_chat` block. After a
few questions the bot offers two things, each only after a code sent to the visitor's
address is typed back:

- **A copy by email.** Needs `SMTP_USER` and `SMTP_PASSWORD`.
- **Remember me.** Also needs the script. Each person gets a spreadsheet of their own in
  the folder "Chatbot visitors" in your Drive, named after their email address, with one
  row for each question and its reply. Later visits are added to it. The next time they
  say "I've been here before", and the bot knows their role, company, must-haves and topics.

"Forget me" deletes the whole spreadsheet for good. So does the script 180 days after their
last visit, the next time the bot runs, or when there are more than 200 people: the one
seen longest ago goes first. To forget somebody yourself, delete their spreadsheet.
`remember_note` tells visitors what is kept before they agree, so keep it true.

**Can visitors talk to the bot?**
Yes. The microphone works without setup on a 64-bit Intel or AMD machine with
Linux or Windows, Streamlit Cloud included. Put your own names in
`voice.vocabulary` so they are spelled right. To let the bot read answers aloud,
accept the terms of [NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1)
(free below $1M yearly revenue), make a
[token](https://huggingface.co/settings/tokens) with read access, and add
`HF_TOKEN = "hf_..."` to your secrets. `"voice": null` turns both off.

With both halves working, a **Live interview** switch sits above the message box. It keeps
the microphone open: a pause sends the question, and speaking over an answer stops it.
While it is on, the chat makes room for a full screen with a sphere that moves with the
voices and the words being said. Ending the interview goes back to the chat, where
everything is written down. Addresses and codes are typed, so the chat returns for those.
Headphones work best. `voice.live_pause_seconds` sets the pause, and `"live": null` in
`voice` removes the switch.

**Can it speak in my voice?**
Yes, from 5 to 8 seconds of you speaking in a quiet room, saved as WAV:

1. `python scripts/make_voice.py recording.wav "Every word you say in it."`
   It writes your voice, its text and a sample to listen to into `secrets/voice/`.
   Git ignores that folder.
2. Make a **private** model repository at https://huggingface.co/new and upload
   `my_voice.mtv` and `my_voice.txt` to it.
3. Add `VOICE_REPO = "your-name/my-voice"` to your secrets and restart the app.
   Your `HF_TOKEN` must be able to read that repository.

Keep these files out of your public repository: anybody who has them can make
your voice say anything. Visitors see `voice.own_voice_label` above the answer.

**What is "See the proof" under an answer?**
Links to the projects, papers and certificates the answer names. They come from
the `url` and `doi` in your `resume.txt`, and must be in your allowed links. Turn
it off with `"show_proof": false` in the `ui` block.

**Is my API key safe?**
It is only stored in Streamlit's Secrets or in `.streamlit/secrets.toml` /
`.env` on your machine. Those files are in `.gitignore`, so they are never
uploaded. Never paste your key into `resume.txt` or any `.json` file.

---

If this helped you, a ⭐ on the repository is the best thank-you.
