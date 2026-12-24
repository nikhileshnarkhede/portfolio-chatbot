/**
 * Lets the chatbot book calls in your Google Calendar.
 *
 * Runs in your own Google account, for free. The chatbot can do two things
 * through it and nothing else: ask which times are free, and book one of them.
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

/** Run this once by hand. It asks for access and prints the chatbot's key. */
function setup() {
  const store = PropertiesService.getScriptProperties();
  if (!store.getProperty('KEY')) {
    store.setProperty('KEY', (Utilities.getUuid() + Utilities.getUuid()).replace(/-/g, ''));
  }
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

    Calendar.Events.insert({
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
    }, 'primary', { sendUpdates: 'all', conferenceDataVersion: 1 });
    store.setProperty('TODAY', JSON.stringify({ day: day, booked: booked.concat(email) }));
    return { booked: start };
  } finally {
    lock.releaseLock();
  }
}
