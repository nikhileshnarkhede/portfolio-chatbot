/**
 * Lets the chatbot book calls in your Google Calendar.
 *
 * Runs in your own Google account, for free. The chatbot can ask which times are
 * free and book one of them. It also keeps visitors' questions here until they
 * are emailed to you, so a restart doesn't lose them, and a log of questions and
 * answers in a Google Sheet. Each visitor who asked to be remembered gets a
 * spreadsheet of their own. It can open only files that it made itself.
 * It never sees what is in your calendar. The rules are enforced here, so they
 * hold whatever the chatbot sends. Setup: docs/MAKE_YOUR_OWN.md.
 *
 * Hours are in the project's time zone, `timeZone` in appsscript.json.
 */
const TITLE = 'Call with Nikhilesh Narkhede';
const START_HOUR = 9;
const END_HOUR = 21;
const MINUTES = 30;
const MIN_NOTICE_HOURS = 4;
const MAX_DAYS_AHEAD = 60;
const MAX_BOOKINGS_PER_DAY = 5;
const MAX_QUESTIONS_KEPT = 300; // Google allows a script 500 KB
const MAX_PEOPLE = 200;
const NOTE_DAYS = 180; // after their last visit
const FOLDER_TITLE = 'Chatbot visitors';
const PERSON_COLUMNS = ['Question', 'AI reply', 'Time'];
const MAX_ROWS_ADDED = 200;
const MAX_CELL = 40000; // Google allows 50,000 characters
const SHEET_TITLE = 'Chatbot learning log';
const TAB = 'Questions';
const COLUMNS = ['Time', 'Visit', 'Question', 'Answer', 'Topic', 'Outcome', 'Helpful', 'Id'];
const MAX_ROWS_READ = 1000;

/** Run this once by hand. It asks for access and prints the chatbot's key. */
function setup() {
  const store = PropertiesService.getScriptProperties();
  if (!store.getProperty('KEY')) {
    store.setProperty('KEY', (Utilities.getUuid() + Utilities.getUuid()).replace(/-/g, ''));
  }
  if (!store.getProperty('SHEET')) {
    const sheet = Sheets.Spreadsheets.create({
      properties: { title: SHEET_TITLE },
      sheets: [{ properties: { title: TAB, gridProperties: { frozenRowCount: 1 } } }],
    });
    Sheets.Spreadsheets.Values.append({ values: [COLUMNS] }, sheet.spreadsheetId, TAB + '!A1',
      { valueInputOption: 'RAW' });
    store.setProperty('SHEET', sheet.spreadsheetId);
  }
  console.log('Learning log: https://docs.google.com/spreadsheets/d/' + store.getProperty('SHEET'));
  console.log('Free times found: ' + freeTimes_().length);
  console.log('BOOKING_SCRIPT_KEY = "' + store.getProperty('KEY') + '"');
}

function doPost(e) {
  let answer;
  try {
    const request = JSON.parse(e.postData.contents);
    const key = PropertiesService.getScriptProperties().getProperty('KEY');
    if (!key || request.key !== key) answer = { error: 'key' };
    else if (request.action === 'free') answer = describe_();
    else if (request.action === 'book') answer = book_(request);
    else if (request.action === 'keep') answer = keep_(request);
    else if (request.action === 'kept') answer = kept_();
    else if (request.action === 'forget') answer = forget_(request);
    else if (request.action === 'about') answer = about_();
    else if (request.action === 'remember') answer = remember_(request);
    else if (request.action === 'recall') answer = recall_(request);
    else if (request.action === 'unremember') answer = unremember_(request);
    else if (request.action === 'log') answer = log_(request);
    else if (request.action === 'vote') answer = vote_(request);
    else if (request.action === 'logged') answer = logged_(request);
    else if (request.action === 'weekly_sent') answer = weeklySent_(request);
    else answer = { error: 'request' };
  } catch (problem) {
    console.error(problem);
    answer = { error: 'failed' };
  }
  return ContentService.createTextOutput(JSON.stringify(answer))
    .setMimeType(ContentService.MimeType.JSON);
}

function describe_() {
  return { free: freeTimes_(), minutes: MINUTES, timezone: Session.getScriptTimeZone() };
}

/** Start times that can be booked now, in seconds since 1970. */
function freeTimes_() {
  const length = MINUTES * 60000;
  const now = Date.now();
  const earliest = now + MIN_NOTICE_HOURS * 3600000;
  const latest = now + MAX_DAYS_AHEAD * 86400000;
  const found = Calendar.Freebusy.query({
    timeMin: new Date(now).toISOString(),
    timeMax: new Date(latest + length).toISOString(),
    items: [{ id: 'primary' }],
  }).calendars.primary;
  // Without this, a calendar that can't be read would look completely free.
  if (!found || (found.errors && found.errors.length)) throw new Error('Calendar not readable');
  const busy = (found.busy || []).map((b) => [Date.parse(b.start), Date.parse(b.end)]);

  const free = [];
  const today = new Date(now);
  for (let day = 0; day <= MAX_DAYS_AHEAD; day++) {
    for (let m = START_HOUR * 60; m + MINUTES <= END_HOUR * 60; m += MINUTES) {
      // Local time, so 9 AM stays 9 AM when the clocks change.
      const start = new Date(today.getFullYear(), today.getMonth(), today.getDate() + day, 0, m)
        .getTime();
      if (start < earliest || start > latest) continue;
      if (!busy.some((b) => start < b[1] && start + length > b[0])) free.push(start / 1000);
    }
  }
  return free;
}

function book_(request) {
  const start = Number(request.start);
  // The invitation carries this name, so it must not be able to carry a message.
  const name = String(request.name || '').replace(/[^\p{L}\p{M} .'-]/gu, '').trim().slice(0, 60);
  const email = String(request.email || '').trim().toLowerCase();
  if (!name || !/^[^\s@,;<>]+@[^\s@,;<>]+\.[^\s@,;<>]+$/.test(email)) return { error: 'request' };

  // One booking at a time, so two visitors can't both get the same slot.
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(15000)) return { error: 'failed' };
  try {
    const store = PropertiesService.getScriptProperties();
    const day = Utilities.formatDate(new Date(), Session.getScriptTimeZone(), 'yyyy-MM-dd');
    const saved = JSON.parse(store.getProperty('TODAY') || '{}');
    const booked = saved.day === day ? saved.booked : [];
    if (booked.indexOf(email) !== -1) return { error: 'address' };
    if (booked.length >= MAX_BOOKINGS_PER_DAY) return { error: 'limit' };
    if (freeTimes_().indexOf(start) === -1) return { error: 'taken' };

    // The guest is on the event from the start. Google often refuses a second change to
    // an event it has just made.
    const made = patiently_(() => Calendar.Events.insert({
      summary: TITLE + ' and ' + name,
      description: 'Booked through the portfolio chatbot.',
      start: { dateTime: new Date(start * 1000).toISOString() },
      end: { dateTime: new Date(start * 1000 + MINUTES * 60000).toISOString() },
      attendees: [{ email: email, displayName: name }],
      guestsCanInviteOthers: false,
      conferenceData: {
        createRequest: {
          requestId: Utilities.getUuid(),
          conferenceSolutionKey: { type: 'hangoutsMeet' },
        },
      },
    }, 'primary', { sendUpdates: 'all', conferenceDataVersion: 1 }));
    const meet = meetLink_(made);
    if (!meet) {
      // Google Meet only, so without a link there is no call. Google tells the guest.
      patiently_(() => Calendar.Events.remove('primary', made.id, { sendUpdates: 'all' }));
      return { error: 'meet' };
    }
    store.setProperty('TODAY', JSON.stringify({ day: day, booked: booked.concat(email) }));
    return { booked: start, meet: meet };
  } finally {
    lock.releaseLock();
  }
}

/** Google makes the link right away or a few seconds later. Empty if it doesn't. */
function meetLink_(event) {
  for (let i = 0; i < 5 && !event.hangoutLink; i++) {
    Utilities.sleep(1500);
    event = patiently_(() => Calendar.Events.get('primary', event.id));
  }
  return event.hangoutLink || '';
}

/** Tries again when Google says "Rate Limit Exceeded". Nothing was changed then. */
function patiently_(ask) {
  for (let wait = 1000; ; wait *= 2) {
    try {
      return ask();
    } catch (problem) {
      if (wait > 4000 || !/rate limit/i.test(String(problem))) throw problem;
      Utilities.sleep(wait);
    }
  }
}

/** Questions are kept as properties named Q and an id, beside KEY and TODAY. */
function keep_(request) {
  const id = String(request.id || '');
  const entry = JSON.stringify(request.entry || null);
  if (!/^[0-9a-f]{32}$/.test(id) || entry === 'null' || entry.length > 2000) {
    return { error: 'request' };
  }
  const store = PropertiesService.getScriptProperties();
  if (store.getKeys().filter(isQuestion_).length >= MAX_QUESTIONS_KEPT) return { error: 'full' };
  store.setProperty('Q' + id, entry);
  return { kept: id };
}

function kept_() {
  const all = PropertiesService.getScriptProperties().getProperties();
  const questions = {};
  Object.keys(all).filter(isQuestion_).forEach((name) => {
    questions[name.slice(1)] = JSON.parse(all[name]);
  });
  return { questions: questions, reported: Number(all.REPORTED || 0) };
}

function forget_(request) {
  const store = PropertiesService.getScriptProperties();
  (request.ids || []).map((id) => 'Q' + id).filter(isQuestion_)
    .forEach((name) => store.deleteProperty(name));
  store.setProperty('REPORTED', String(Number(request.reported) || 0));
  return { forgotten: true };
}

function isQuestion_(name) {
  return /^Q[0-9a-f]{32}$/.test(name);
}

/** What this version can do, so the chatbot offers nothing that would fail. */
function about_() {
  const store = PropertiesService.getScriptProperties();
  // The chatbot asks this again and again, so nobody stays longer than promised.
  forgetOld_(store, MAX_PEOPLE);
  return { can: ['people'].concat(store.getProperty('SHEET') ? ['log'] : []) };
}

/**
 * Each visitor who asked to be remembered has a spreadsheet of their own, named
 * after their address: one row for each question and its reply. What the chatbot
 * knows about them is a property named V and a scrambled address.
 *
 * With `email`, they just asked for it. Without, this adds to what is there, and
 * never brings back somebody who was deleted, here or in Drive.
 */
function remember_(request) {
  const name = 'V' + String(request.id || '');
  const note = request.note;
  const email = String(request.email || '').trim().toLowerCase();
  const rows = Array.isArray(request.rows) ? request.rows.slice(0, MAX_ROWS_ADDED) : [];
  if (!isNote_(name) || !note || JSON.stringify(note).length > 3000
      || (email && (email.length > 254 || !/^[^\s@,;<>]+@[^\s@,;<>]+\.[^\s@,;<>]+$/.test(email)))) {
    return { error: 'request' };
  }
  return alone_(() => {
    const store = PropertiesService.getScriptProperties();
    const kept = JSON.parse(store.getProperty(name) || '{}');
    let file = isThere_(kept.file) ? kept.file : '';
    if (!file && !email) {
      store.deleteProperty(name);
      return { remembered: false };
    }
    const person = { saved: Date.now() / 1000, note: note, file: file };
    if (!file) {
      forgetOld_(store, MAX_PEOPLE - 1);
      file = person.file = Drive.Files.create({
        name: email, mimeType: 'application/vnd.google-apps.spreadsheet', parents: [folder_(store)],
      }).id;
      // Before anything else can fail, so that "forget me" always finds it.
      store.setProperty(name, JSON.stringify(person));
      addRows_(file, [PERSON_COLUMNS]);
    }
    if (rows.length) {
      addRows_(file, rows.map((r) => [String(r[0] || '').slice(0, MAX_CELL),
        String(r[1] || '').slice(0, MAX_CELL), when_(Number(r[2]) || Date.now() / 1000)]));
    }
    store.setProperty(name, JSON.stringify(person));
    return { remembered: true };
  });
}

function recall_(request) {
  const name = 'V' + String(request.id || '');
  const store = PropertiesService.getScriptProperties();
  const kept = isNote_(name) && store.getProperty(name);
  const found = kept ? JSON.parse(kept) : null;
  if (!found || found.saved < Date.now() / 1000 - NOTE_DAYS * 86400 || !isThere_(found.file)) {
    return { note: null };
  }
  return { saved: found.saved, note: found.note };
}

function unremember_(request) {
  const name = 'V' + String(request.id || '');
  if (!isNote_(name)) return { error: 'request' };
  return alone_(() => {
    forgetPerson_(PropertiesService.getScriptProperties(), name);
    return { forgotten: true };
  });
}

/** The spreadsheet first: if that fails, it can still be found and deleted later. */
function forgetPerson_(store, name) {
  const file = JSON.parse(store.getProperty(name) || '{}').file;
  if (file) {
    try {
      Drive.Files.remove(file);   // for good, not to the trash
    } catch (problem) {
      if (!isMissing_(problem)) throw problem;
    }
  }
  store.deleteProperty(name);
}

/** Those not seen for too long go, and the oldest make room for new ones. */
function forgetOld_(store, most) {
  const all = store.getProperties();
  const oldest = Date.now() / 1000 - NOTE_DAYS * 86400;
  Object.keys(all).filter(isNote_)
    .map((name) => ({ name: name, saved: JSON.parse(all[name]).saved }))
    .sort((a, b) => b.saved - a.saved)
    .filter((person, i) => i >= most || person.saved < oldest)
    .forEach((person) => {
      try {
        forgetPerson_(store, person.name);
      } catch (problem) {
        console.error(problem);   // tried again next time
      }
    });
}

function addRows_(file, rows) {
  // RAW: a question that starts with "=" stays text and never runs as a formula.
  Sheets.Spreadsheets.Values.append({ values: rows }, file, 'A1',
    { valueInputOption: 'RAW', insertDataOption: 'INSERT_ROWS' });
}

/** The folder with everybody's spreadsheets. A new one if you deleted it. */
function folder_(store) {
  let folder = store.getProperty('FOLDER');
  if (!isThere_(folder)) {
    folder = Drive.Files.create({
      name: FOLDER_TITLE, mimeType: 'application/vnd.google-apps.folder',
    }).id;
    store.setProperty('FOLDER', folder);
  }
  return folder;
}

/** False for a file that you deleted in Drive, or put in the trash. */
function isThere_(file) {
  if (!file) return false;
  try {
    return !Drive.Files.get(file, { fields: 'trashed' }).trashed;
  } catch (problem) {
    if (isMissing_(problem)) return false;
    throw problem;
  }
}

function isMissing_(problem) {
  return /not found/i.test(String(problem));
}

/** One at a time, so that one person never gets two spreadsheets. */
function alone_(work) {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(15000)) return { error: 'failed' };
  try {
    return work();
  } finally {
    lock.releaseLock();
  }
}

function isNote_(name) {
  return /^V[0-9a-f]{32}$/.test(name);
}

function sheet_() {
  const id = PropertiesService.getScriptProperties().getProperty('SHEET');
  if (!id) throw new Error('Run setup first');
  return id;
}

function when_(seconds) {
  return Utilities.formatDate(new Date(seconds * 1000), Session.getScriptTimeZone(),
    'yyyy-MM-dd HH:mm:ss');
}

/** RAW: a question that starts with "=" stays text and never runs as a formula. */
function log_(request) {
  const e = request.entry || {};
  const id = String(request.id || '');
  if (!/^[0-9a-f]{32}$/.test(id)) return { error: 'request' };
  const text = (value, most) => String(value || '').slice(0, most);
  Sheets.Spreadsheets.Values.append({
    values: [[when_(Number(e.asked)), text(e.visit, 20), text(e.question, 500),
      text(e.answer, 4000), text(e.topic, 40), text(e.outcome, 20), '', id]],
  }, sheet_(), TAB + '!A1', { valueInputOption: 'RAW', insertDataOption: 'INSERT_ROWS' });
  return { logged: id };
}

function vote_(request) {
  if (['yes', 'no'].indexOf(request.vote) === -1) return { error: 'request' };
  const ids = Sheets.Spreadsheets.Values.get(sheet_(), TAB + '!H:H').values || [];
  const row = ids.map((r) => r[0]).lastIndexOf(String(request.id || '-'));
  if (row < 1) return { error: 'request' };
  Sheets.Spreadsheets.Values.update({ values: [[request.vote]] }, sheet_(), TAB + '!G' + (row + 1),
    { valueInputOption: 'RAW' });
  return { voted: true };
}

/** The questions since a moment, and when the last weekly email went out. */
function logged_(request) {
  const from = when_(Number(request.since) || 0);
  const rows = (Sheets.Spreadsheets.Values.get(sheet_(), TAB + '!A2:G').values || [])
    .filter((r) => String(r[0]) >= from);
  const sent = PropertiesService.getScriptProperties().getProperty('WEEKLY');
  return { rows: rows.slice(-MAX_ROWS_READ), weekly: Number(sent || 0) };
}

function weeklySent_(request) {
  PropertiesService.getScriptProperties().setProperty('WEEKLY', String(Number(request.at) || 0));
  return { noted: true };
}
