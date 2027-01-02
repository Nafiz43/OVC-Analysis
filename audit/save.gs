// Google Apps Script: keeps the audit answers in a private Google Sheet, one tab per reviewer.
// Run setup() one time; it logs the private links. Do not put the codes in this public repository.
const REVIEWERS = ['Nafiz', 'Moushumi'];
const FIELDS = ['effect', 'source', 'target', 'sign', 'evidence', 'note', 'updated'];

function setup() {
  const p = PropertiesService.getScriptProperties();
  if (!p.getProperty('sheet')) p.setProperty('sheet', SpreadsheetApp.create('OVC audit answers').getId());
  for (const r of REVIEWERS) {
    if (!p.getProperty(r)) p.setProperty(r, Utilities.getUuid());
    console.log(`https://nafiz43.github.io/OVC-Analysis/audit/?r=${r.toLowerCase()}#${p.getProperty(r)}`);
  }
}

// Body: {who, code, ans}. Merges ans into the sheet (the newest answer to each item wins) and returns all answers of this reviewer.
function doPost(e) {
  let out;
  const lock = LockService.getScriptLock();
  try {
    lock.waitLock(20000);
    out = { ans: sync(JSON.parse(e.postData.contents)) };
  } catch (x) {
    out = { error: String(x.message || x) };
  } finally {
    lock.releaseLock();
  }
  return ContentService.createTextOutput(JSON.stringify(out)).setMimeType(ContentService.MimeType.JSON);
}

function sync({ who, code, ans }) {
  const p = PropertiesService.getScriptProperties();
  if (!REVIEWERS.includes(who) || !code || p.getProperty(who) !== code) throw Error('bad code');
  const book = SpreadsheetApp.openById(p.getProperty('sheet'));
  const tab = book.getSheetByName(who) || book.insertSheet(who);
  const all = {};
  if (tab.getLastRow()) for (const [item, json] of tab.getRange(1, 1, tab.getLastRow(), 2).getValues()) all[item] = JSON.parse(json);
  let changed = false;
  for (let n = 1; n <= 100; n++) {
    const a = (ans || {})[n];
    if (!a || typeof a.updated !== 'string' || (all[n] && all[n].updated >= a.updated)) continue;
    all[n] = {};
    for (const f of FIELDS) if (typeof a[f] === 'string') all[n][f] = a[f].slice(0, 2000);
    changed = true;
  }
  // The answer is JSON text, so a note that starts with "=" cannot become a formula.
  const rows = Object.keys(all).map(n => [n, JSON.stringify(all[n])]);
  if (changed) tab.getRange(1, 1, rows.length, 2).setValues(rows);
  return all;
}
