// OVC paper methodology figure -> native Lucid shapes, same style as interp_framework.js.
// Prereqs in localStorage: __tpl_wrap, __tpl_text, __tpl_line, __icons2, __icons5, __icons6.
// A builds the co-mention network; B, C, D test it against later papers, tumour mRNA and H&E slides;
// E tests prognosis. Counts are design facts from survival/data/research_log.md, no results.
window.__buildOVC = (F = 'Bergamo Std') => {
const W = JSON.parse(localStorage.__tpl_wrap), TXT = JSON.parse(localStorage.__tpl_text).Objects[0];
const LINE = JSON.parse(localStorage.__tpl_line);
const ICON = Object.assign({}, JSON.parse(localStorage.__icons2), JSON.parse(localStorage.__icons5), JSON.parse(localStorage.__icons6));
let z = 1; const objs = [];
const rid = () => '.OV' + Math.random().toString(36).slice(2, 10);
const col = c => c === 'none' ? '#00000000' : c.toLowerCase() + 'ff';
const BLACK = '#1F1F1F', BLUE = '#1A4F8B', RED = '#B42318', RULE = '#C9D3DE', K = 2.8;
const SA = '#52606D', SB = '#3B6E99', SC = '#9B3D3D', SD = '#2F7D7A', SE = '#8A6416';
function txt(parts, align) {
  let t = '', m = [];
  parts.forEach(([s, size, bold, c], i) => {
    if (i) t += '\n';
    const a = t.length; t += s; const e = t.length;
    m.push({s: a, n: 's', v: size * K, e}, {s: a, n: 'c', v: col(c), e}, {s: a, n: 'f', v: F, e});
    if (bold) m.push({s: a, n: 'b', v: true, e});
  });
  m.push({s: 0, n: 'a', v: align || 'left'});
  return {t, m};
}
function block(x, y, w, h, parts, o = {}) {
  const b = JSON.parse(JSON.stringify(TXT)); b.id = rid(); const p = b.Action.Properties;
  Object.assign(p, {ZOrder: z++, BoundingBox: {x, y, w, h}, FillColor: col(o.fill || 'none'),
    LineColor: col(o.stroke || 'none'), LineWidth: o.sw ?? 0, Rounding: o.round ?? 0, StrokeStyle: 'solid',
    TextAlign: o.align || 'left', TextVAlign: o.valign || 'middle', Text: txt(parts, o.align)});
  objs.push(b);
}
function icon(name, x, y, s) {
  if (!ICON[name]) throw new Error('missing icon ' + name);
  const b = JSON.parse(JSON.stringify(ICON[name])); b.id = rid();
  Object.assign(b.Action.Properties, {ZOrder: z++, BoundingBox: {x, y, w: s, h: s}});
  objs.push(b);
}
function arrow(x1, y1, x2, y2, c, head = true, w = 10) {
  const l = JSON.parse(JSON.stringify(LINE)); l.id = rid(); const p = l.Action.Properties;
  Object.assign(p, {ZOrder: z++, LineColor: col(c), LineWidth: w, StrokeStyle: 'solid'});
  Object.assign(p.Endpoint1, {x: x1, y: y1, Style: 'None', Block: null});
  Object.assign(p.Endpoint2, {x: x2, y: y2, Style: head ? 'Arrow' : 'None', Block: null});
  objs.push(l);
}
function comp(x, cy, w, ic, stroke, lines, h = 330) {
  const y = cy - h / 2;
  block(x, y, w, h, [['', 10, false, BLACK]], {fill: '#FFFFFF', stroke, sw: 4, round: 16});
  icon(ic, x + 26, cy - 65, 130);
  block(x + 170, y + 10, w - 190, h - 20, lines.map((s, i) => [s, i ? 22 : 27, !i, i === 2 && s.includes(':') ? BLUE : BLACK]));
}
function panel(x, y, w, h, title, c) {
  block(x, y, w, h, [['', 10, false, BLACK]], {stroke: RULE, sw: 3, round: 18, fill: '#FBFCFE'});
  block(x + 24, y + 20, w - 48, 110, [[title, 26, true, c || BLUE]]);
}

// A: build the network (left column, top to bottom)
const AW = 1000, AH = 2100;
panel(0, 0, AW, AH, 'A   Build the network');
const AY = [330, 790, 1250, 1710];
comp(30, AY[0], 940, 'books', SA, ['Papers', '4,011 articles', 'PDF to text, no LLM']);
comp(30, AY[1], 940, 'funnel', SA, ['Remove duplicates', 'File hash, DOI and title', 'MinHash Jaccard ≥ 0.85']);
comp(30, AY[2], 940, 'file-text', SA, ['Find co-mentions', 'Two genes in one sentence', 'Link: 2 or more articles']);
comp(30, AY[3], 940, 'tree-structure', SA, ['Gene network', '900 genes, 4,613 links', '10 seeds, rings T1 to T3']);
for (let i = 0; i < 3; i++) arrow(500, AY[i] + 165, 500, AY[i + 1] - 169, SA);

// B, C, D: three tests of the network, one row each
const XR = 1060, RW = 3330, BW = 1000, GAP = 80, X0 = XR + 70;   // BW 820 wrapped "TCGA-OV mRNA" and "Predict gene mRNA"
const rows = [
  [0, 'B   Test against later papers', SB, [
    ['books', ['Split by year', 'Older papers: network', 'Later papers: new links']],
    ['scales', ['Compare models', 'Popularity only', 'Popularity + structure']],
    ['check-circle', ['Gene bootstrap', 'Splits 2019 to 2024', 'Tests: H1, H4, H2']]]],
  [590, 'C   Test against tumour mRNA (TCGA-OV)', SC, [
    ['stack', ['TCGA-OV mRNA', 'Tumour expression', '4 molecular subtypes']],
    ['arrows-clockwise', ['Rewire network', 'Keep each gene degree', 'Co-expression: H5, H6']],
    ['target', ['Genes near seeds', 'vs random, matched genes', 'Subtype: H7, H7c, H7d']]]],
  [1180, 'D   Test against H&E slides (290 patients)', SD, [
    ['microscope', ['Frozen H&E slide', 'Tiles 224 px, 0.5 µm/px', 'Phikon-v2 features']],
    ['cpu', ['Predict gene mRNA', 'Ridge, 5-fold CV × 5', 'Matched genes: S4 to S6']],
    ['robot', ['ABMIL for subtype', 'Modules as extra targets', 'vs random sets: S3']]]],
];
const BUS = XR - 30, cys = [];
rows.forEach(([top, title, c, boxes]) => {
  panel(XR, top, RW, 560, title);
  const cy = top + 330; cys.push(cy);
  boxes.forEach(([ic, lines], i) => {
    const x = X0 + i * (BW + GAP);
    comp(x, cy, BW, ic, c, lines);
    if (i) arrow(x - GAP + 4, cy, x - 4, cy, c);
  });
  arrow(BUS, cy, X0 - 4, cy, c);
});
// E: prognosis strip
const ET = 1770, EC = ET + 215;
panel(XR, ET, RW, 330, 'E   Test prognosis');
icon('chart-line-up', X0 + 26, EC - 65, 130);
block(X0 + 170, ET + 130, RW - 300, 180, [['OS, PFS, DSS, platinum response', 27, true, BLACK],
  ['Literature panels vs 500 random panels, clinical covariates kept. Test: H3', 22, false, BLACK]]);
arrow(BUS, EC, X0 + 16, EC, SE);
cys.push(EC);
// bus from the network box to the four tests
arrow(970, AY[3], BUS, AY[3], SA, false);
arrow(BUS, cys[0], BUS, cys[cys.length - 1], SA, false);
// footer: how the tests stay honest
block(0, AH + 40, XR + RW, 120, [['Before each run, we wrote the hypothesis and its decision rule. Each test has a random control. Holm correction inside each round.', 22, false, RED]], {align: 'center'});

const Pj = Object.assign({}, W, {Objects: objs, CopiedItemIds: objs.map(o => o.id)});
const esc = s => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const dt = new DataTransfer();
dt.setData('text/html', '<span data-lucid-type="application/vnd.lucid.chart.objects" data-lucid-content="' + esc(JSON.stringify(Pj)) + '"></span>');
dt.setData('text/plain', 'ovc methodology');
const ev = new ClipboardEvent('paste', {clipboardData: dt, bubbles: true, cancelable: true});
(document.activeElement || document.body).dispatchEvent(ev);
return 'pasted ' + ev.defaultPrevented + ' n=' + objs.length;
};
