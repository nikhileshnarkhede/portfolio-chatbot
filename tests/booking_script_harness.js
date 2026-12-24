// Runs integrations/google-calendar/Code.gs against a fake calendar.
// Reads {now, busy, requests, errors} on stdin and prints the answers.
const fs = require('fs');
const vm = require('vm');

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const store = { KEY: 'k' };
const busy = input.busy || [];
const inserted = [];
const live = {};   // what is left in the calendar, by id
let waits = input.meetAfter || 0;   // how often Google is asked before the link exists
class FakeDate extends Date {
  constructor(...args) { args.length ? super(...args) : super(input.now); }
  static now() { return input.now; }
}
function linked(id) {
  if (!input.noMeet && waits-- <= 0) live[id].hangoutLink = 'https://meet.google.com/abc-defg-hij';
  return { ...live[id] };
}
const context = {
  Date: FakeDate,
  console: { log() {}, error() {} },
  PropertiesService: { getScriptProperties: () => ({
    getProperty: (k) => store[k] || null, setProperty: (k, v) => { store[k] = v; },
    getKeys: () => Object.keys(store), getProperties: () => ({ ...store }),
    deleteProperty: (k) => { delete store[k]; } }) },
  LockService: { getScriptLock: () => ({ tryLock: () => true, releaseLock() {} }) },
  Session: { getScriptTimeZone: () => process.env.TZ },
  Utilities: { sleep() {}, getUuid: () => 'uuid', formatDate: (d) => d.toISOString().slice(0, 10) },
  ContentService: { MimeType: {}, createTextOutput: (t) => ({ setMimeType: () => t }) },
  Calendar: {
    Freebusy: { query: () => ({ calendars: { primary: { busy, errors: input.errors } } }) },
    Events: { insert: (event, _id, options) => {
      const id = `e${inserted.length}`;
      inserted.push({ event, options });
      live[id] = { ...event, id };
      busy.push({ start: event.start.dateTime, end: event.end.dateTime });
      return linked(id);
    },
    get: (_cal, id) => linked(id),
    patch: (change, _cal, id, options) => {
      if (input.patchFails) throw new Error('patch');
      Object.assign(live[id], change, { invited: options, linkFirst: Boolean(live[id].hangoutLink) });
    },
    remove: (_cal, id) => { delete live[id]; } },
  },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
const answers = input.requests.map((r) => JSON.parse(
  context.doPost({ postData: { contents: JSON.stringify({ key: 'k', ...r }) } })));
process.stdout.write(JSON.stringify({ answers, inserted, live, store }));
