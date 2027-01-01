// Runs integrations/google-calendar/Code.gs against a fake calendar.
// Reads {now, busy, requests, errors} on stdin and prints the answers.
const fs = require('fs');
const vm = require('vm');

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const store = { KEY: 'k', ...input.store };
const sheet = [];   // rows of the learning log
const files = input.files || {};   // in Drive, by id: {name, mimeType, parents, trashed, rows}
const busy = input.busy || [];
const inserted = [];
const live = {};   // what is left in the calendar, by id
let tooFast = input.tooFast || 0;   // how often Google refuses a change
let waits = input.meetAfter || 0;   // how often Google is asked before the link exists
class FakeDate extends Date {
  constructor(...args) { args.length ? super(...args) : super(input.now); }
  static now() { return input.now; }
}
function linked(id) {
  if (!input.noMeet && waits-- <= 0) live[id].hangoutLink = 'https://meet.google.com/abc-defg-hij';
  return { ...live[id] };
}
function limited() {
  if (tooFast-- > 0) throw new Error('calendar.events failed with error: Rate Limit Exceeded');
}
function file(id) {
  if (!files[id]) throw new Error(`API call to drive.files failed with error: File not found: ${id}.`);
  return files[id];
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
  Utilities: { sleep() {}, getUuid: () => 'uuid', formatDate: (d, _zone, as) => d.toISOString().replace('T', ' ').slice(0, as.length) },
  ContentService: { MimeType: {}, createTextOutput: (t) => ({ setMimeType: () => t }) },
  Sheets: { Spreadsheets: {
    create: () => ({ spreadsheetId: 's1' }),
    Values: {
      append: ({ values }, id, _range, { valueInputOption }) => {
        if (valueInputOption !== 'RAW') throw new Error('formulas would run');
        if (id !== 's1') { file(id).rows.push(...values); return; }
        sheet.push(...values);
      },
      // Google leaves out empty cells at the end of a row.
      get: (_id, range) => ({ values: range.endsWith('H:H') ? sheet.map((r) => [r[7]])
        : sheet.slice(1).map((r) => r[6] ? r.slice(0, 7) : r.slice(0, 6)) }),
      update: ({ values }, _id, range) => { sheet[Number(range.match(/G(\d+)$/)[1]) - 1][6] = values[0][0]; },
    },
  } },
  Drive: { Files: {
    create: (made) => {
      const id = `f${Object.keys(files).length + 1}`;
      files[id] = { ...made, rows: [] };
      return { id };
    },
    get: (id) => ({ trashed: !!file(id).trashed }),
    remove: (id) => { if (input.driveDown) throw new Error('Internal error'); file(id); delete files[id]; },
  } },
  Calendar: {
    Freebusy: { query: () => ({ calendars: { primary: { busy, errors: input.errors } } }) },
    Events: { insert: (event, _id, options) => {
      limited();
      const id = `e${inserted.length}`;
      inserted.push({ event, options });
      live[id] = { ...event, id };
      busy.push({ start: event.start.dateTime, end: event.end.dateTime });
      return linked(id);
    },
    get: (_cal, id) => linked(id),
    remove: (_cal, id) => { limited(); delete live[id]; } },
  },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
if (input.setup) context.setup();
const answers = input.requests.map((r) => JSON.parse(
  context.doPost({ postData: { contents: JSON.stringify({ key: 'k', ...r }) } })));
process.stdout.write(JSON.stringify({ answers, inserted, live, store, sheet, files }));
