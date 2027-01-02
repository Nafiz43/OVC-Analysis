// node test_save.js : runs save.gs with a fake Sheet. "node test_save.js serve" serves it for a browser test.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const props = { sheet: 's', Nafiz: 'n', Moushumi: 'm' }, tabs = {};
const tab = n => ({ getLastRow: () => tabs[n].length, getRange: () => ({ getValues: () => tabs[n], setValues: v => { tabs[n] = v; } }) });
const g = vm.createContext({ console,
  PropertiesService: { getScriptProperties: () => ({ getProperty: k => props[k] ?? null }) },
  SpreadsheetApp: { openById: () => ({ getSheetByName: n => tabs[n] ? tab(n) : null, insertSheet: n => (tabs[n] = [], tab(n)) }) },
  LockService: { getScriptLock: () => ({ waitLock() {}, releaseLock() {} }) },
  ContentService: { MimeType: {}, createTextOutput: t => ({ setMimeType: () => t }) } });
vm.runInContext(fs.readFileSync(__dirname + '/save.gs', 'utf8'), g);
const post = b => JSON.parse(g.doPost({ postData: { contents: typeof b === 'string' ? b : JSON.stringify(b) } }));
if (process.argv[2] === 'serve') {
  require('http').createServer((q, s) => { let b = ''; q.on('data', d => b += d).on('end', () => {
    if (q.method === 'POST') return s.end(JSON.stringify(post(b)));
    s.setHeader('content-type', 'text/html'); s.end(fs.readFileSync(__dirname + '/index.html', 'utf8').replace(/const API='[^']*'/, "const API='/save'")); }); }).listen(8123);
} else {
  const who = 'Moushumi', code = 'm';
  assert.equal(post({ who, code: 'n' }).error, 'bad code');
  assert.equal(post({ who: 'sheet', code: 's' }).error, 'bad code');
  post({ who, code, ans: { 1: { effect: 'no', note: '=1+1', updated: '2027-01-02' }, 101: { updated: '9' }, 2: { effect: 'yes' } } });
  const r = post({ who, code, ans: { 1: { effect: 'yes', updated: '2027-01-01' }, 3: { effect: 'unclear', x: 'y', updated: '2027-01-03' } } });
  assert.deepEqual(r.ans, { 1: { effect: 'no', note: '=1+1', updated: '2027-01-02' }, 3: { effect: 'unclear', updated: '2027-01-03' } });
  assert.deepEqual(post({ who: 'Nafiz', code: 'n' }).ans, {});
  console.log('ok');
}
