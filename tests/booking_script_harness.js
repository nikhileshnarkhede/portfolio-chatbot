// Runs integrations/google-calendar/Code.gs against a fake calendar.
// Reads {now, busy, requests, errors} on stdin and prints the answers.
const fs = require('fs');
const vm = require('vm');

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const store = { KEY: 'k' };
const busy = input.busy || [];
const inserted = [];
class FakeDate extends Date {
  constructor(...args) { args.length ? super(...args) : super(input.now); }
  static now() { return input.now; }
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
  Utilities: { getUuid: () => 'uuid', formatDate: (d) => d.toISOString().slice(0, 10) },
  ContentService: { MimeType: {}, createTextOutput: (t) => ({ setMimeType: () => t }) },
  Calendar: {
    Freebusy: { query: () => ({ calendars: { primary: { busy, errors: input.errors } } }) },
    Events: { insert: (event, _id, options) => {
      inserted.push({ event, options });
      busy.push({ start: event.start.dateTime, end: event.end.dateTime });
    } },
  },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
const answers = input.requests.map((r) => JSON.parse(
  context.doPost({ postData: { contents: JSON.stringify({ key: 'k', ...r }) } })));
process.stdout.write(JSON.stringify({ answers, inserted, store }));
