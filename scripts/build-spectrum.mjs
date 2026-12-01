/**
 * Add a 14-field semantic spectrum to every word in public/data/graph.json.
 *
 * For each word vector x and cluster centroid c we compute a calibrated
 * affinity z = (cos(x,c) - mean_c) / std_c over all 5,500 words, then a
 * softmax over z with tau=0.8. This keeps strong single-field words sharp
 * while exposing words that genuinely bridge several semantic fields.
 *
 * The UI applies a gamma filter to the stored weights for its bar/orb widths,
 * so the dominant fields read more strongly without lying about percentages.
 *
 * Usage: node scripts/build-spectrum.mjs [path-to-glove100.gz]
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import zlib from 'node:zlib';

const ROOT = path.resolve(import.meta.dirname, '..');
const GRAPH = path.join(ROOT, 'public/data/graph.json');
const GLOVE = process.argv[2] || process.env.GLOVE_PATH || path.join(ROOT, 'data/raw/glove100.gz');
const DIMS = 100;
const TAU = 0.8;
const GAMMA = 1.45;
const SCALE = 1000;

if (!fs.existsSync(GLOVE)) {
  console.error(`Missing ${GLOVE}\nDownload GloVe first (see scripts/fetch-data.sh) or pass a path.`);
  process.exit(1);
}

const data = JSON.parse(fs.readFileSync(GRAPH, 'utf8'));
const words = data.words;
const n = words.length;
const K = data.meta.clusters.length;
const FALLBACK = { appal: 'appall', cigaret: 'cigarette' };
const log = (...args) => console.log('[spectrum]', ...args);

log(`Reading ${n} words × ${DIMS}d from GloVe…`);
const needed = new Set(words.map(w => w.w));
for (const f of Object.values(FALLBACK)) needed.add(f);
const vec = new Map();
const rl = readline.createInterface({
  input: fs.createReadStream(GLOVE).pipe(zlib.createGunzip()),
  crlfDelay: Infinity
});
let first = true;
for await (const line of rl) {
  if (first) { first = false; continue; }
  const sp = line.indexOf(' ');
  if (sp < 0) continue;
  const key = line.slice(0, sp);
  if (!needed.has(key)) continue;
  const parts = line.slice(sp + 1).split(' ');
  const v = new Float32Array(DIMS);
  for (let d = 0; d < DIMS; d++) v[d] = Number(parts[d]);
  vec.set(key, v);
}
for (const [w, f] of Object.entries(FALLBACK)) {
  if (!vec.has(w) && vec.has(f)) vec.set(w, vec.get(f).slice());
}
const missing = words.filter(w => !vec.has(w.w)).map(w => w.w);
if (missing.length) {
  console.error(`No vector for ${missing.length} words: ${missing.slice(0, 20).join(', ')}`);
  process.exit(1);
}

// Same preprocessing as scripts/build-data.mjs: centre, remove dominant PC,
// L2-normalise. The centroids must live in the same space as the vectors.
log('Preprocessing vectors (centre · remove PC1 · L2)…');
const X = new Float32Array(n * DIMS);
for (let i = 0; i < n; i++) {
  const v = vec.get(words[i].w);
  for (let d = 0; d < DIMS; d++) X[i * DIMS + d] = v[d];
}
const mean = new Float64Array(DIMS);
for (let i = 0; i < n; i++) for (let d = 0; d < DIMS; d++) mean[d] += X[i * DIMS + d];
for (let d = 0; d < DIMS; d++) mean[d] /= n;
for (let i = 0; i < n; i++) for (let d = 0; d < DIMS; d++) X[i * DIMS + d] -= mean[d];

const top = new Float64Array(DIMS);
for (let d = 0; d < DIMS; d++) top[d] = Math.sin(d * 12.9898 + 78.233);
for (let it = 0; it < 80; it++) {
  const next = new Float64Array(DIMS);
  for (let i = 0; i < n; i++) {
    let dot = 0;
    for (let d = 0; d < DIMS; d++) dot += X[i * DIMS + d] * top[d];
    for (let d = 0; d < DIMS; d++) next[d] += dot * X[i * DIMS + d];
  }
  let norm = 0;
  for (let d = 0; d < DIMS; d++) norm += next[d] * next[d];
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < DIMS; d++) top[d] = next[d] / norm;
}
for (let i = 0; i < n; i++) {
  let dot = 0;
  for (let d = 0; d < DIMS; d++) dot += X[i * DIMS + d] * top[d];
  let norm = 0;
  for (let d = 0; d < DIMS; d++) {
    X[i * DIMS + d] -= dot * top[d];
    norm += X[i * DIMS + d] * X[i * DIMS + d];
  }
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < DIMS; d++) X[i * DIMS + d] /= norm;
}

// Cluster centroids from the existing constellation assignment.
const centroids = Array.from({ length: K }, () => new Float64Array(DIMS));
const counts = new Int32Array(K);
for (let i = 0; i < n; i++) {
  const c = words[i].cl;
  counts[c]++;
  for (let d = 0; d < DIMS; d++) centroids[c][d] += X[i * DIMS + d];
}
for (let c = 0; c < K; c++) {
  let norm = 0;
  for (let d = 0; d < DIMS; d++) { centroids[c][d] /= counts[c]; norm += centroids[c][d] ** 2; }
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < DIMS; d++) centroids[c][d] /= norm;
}

// Cosine similarities, then per-field standardisation over the whole lexicon.
log('Scoring corpus-calibrated centroid affinity…');
const sims = new Float32Array(n * K);
for (let i = 0; i < n; i++) {
  for (let c = 0; c < K; c++) {
    let s = 0;
    for (let d = 0; d < DIMS; d++) s += X[i * DIMS + d] * centroids[c][d];
    sims[i * K + c] = s;
  }
}
const mu = new Float64Array(K);
const sigma = new Float64Array(K);
for (let c = 0; c < K; c++) {
  let s = 0;
  for (let i = 0; i < n; i++) s += sims[i * K + c];
  mu[c] = s / n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (sims[i * K + c] - mu[c]) ** 2;
  sigma[c] = Math.sqrt(ss / n) || 1;
}

function softmax(z) {
  const max = Math.max(...z);
  const out = new Array(K);
  let sum = 0;
  for (let c = 0; c < K; c++) {
    out[c] = Math.exp((z[c] - max) / TAU);
    sum += out[c];
  }
  for (let c = 0; c < K; c++) out[c] /= sum;
  return out;
}

log('Building spectra (tau 0.8, gamma 1.45)…');
for (let i = 0; i < n; i++) {
  const z = new Array(K);
  for (let c = 0; c < K; c++) z[c] = (sims[i * K + c] - mu[c]) / sigma[c];
  const weights = softmax(z);
  // Integer per-mille with largest-remainder rounding; always sums to 1000.
  const raw = weights.map(w => w * SCALE);
  const ints = raw.map(Math.floor);
  let left = SCALE - ints.reduce((a, b) => a + b, 0);
  const rank = raw.map((v, idx) => [v - Math.floor(v), idx]).sort((a, b) => b[0] - a[0]);
  for (let k = 0; k < left; k++) ints[rank[k % K][1]]++;
  words[i].sf = ints;
}

data.meta.spectrum = {
  fields: data.meta.clusters.length,
  method: 'corpus-calibrated centroid affinity · softmax(z)',
  tau: TAU,
  gamma: GAMMA,
  scale: SCALE,
  note: 'Each array sums to 1000 in cluster order. UI widths use w^gamma, labels show the raw share.'
};
data.meta.generated = new Date().toISOString();
fs.writeFileSync(GRAPH, JSON.stringify(data));

log('Samples:');
for (const q of ['abandon', 'government', 'love', 'disease', 'sustain']) {
  const w = words.find(x => x.w === q);
  if (!w) continue;
  const top = w.sf.map((v, c) => [v, c]).sort((a, b) => b[0] - a[0]).slice(0, 4);
  log(` ${q.padEnd(11)} ${top.map(([v, c]) => `${data.meta.clusters[c].name} ${(v / 10).toFixed(1)}%`).join(' · ')}`);
}
log(`Wrote ${(fs.statSync(GRAPH).size / 1e6).toFixed(2)} MB graph.json`);
