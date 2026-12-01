// Shared semantic-colour helpers used by both the 3D point cloud and the
// word-card spectrum. All colour mixing happens in sRGB for predictable,
// vivid results, then callers convert to linear when feeding WebGL.

export function hexToRgb(hex) {
  const h = String(hex).replace('#', '');
  const n = h.length === 3 ? h.split('').map(x => x + x).join('') : h;
  return {
    r: parseInt(n.slice(0, 2), 16),
    g: parseInt(n.slice(2, 4), 16),
    b: parseInt(n.slice(4, 6), 16)
  };
}

export function hueOf(hex) {
  const { r, g, b } = hexToRgb(hex);
  const rn = r / 255, gn = g / 255, bn = b / 255;
  const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn), d = max - min;
  let h = 0;
  if (d) {
    if (max === rn) h = ((gn - bn) / d) % 6;
    else if (max === gn) h = (bn - rn) / d + 2;
    else h = (rn - gn) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return h;
}

export function filteredSpectrum(sf, gamma = 1.45) {
  if (!Array.isArray(sf) || !sf.length) return null;
  const raw = sf.map(v => v / 1000);
  const filtered = raw.map(v => Math.pow(v, gamma));
  const sum = filtered.reduce((a, b) => a + b, 0) || 1;
  return { raw, filtered: filtered.map(v => v / sum) };
}

function rgbToHsl(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  const l = (max + min) / 2;
  let h = 0, sat = 0;
  const d = max - min;
  if (d) {
    sat = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return { h, s: sat, l };
}

function hslToRgb(h, s, l) {
  h = ((h % 360) + 360) % 360;
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) { r = c; g = x; }
  else if (h < 120) { r = x; g = c; }
  else if (h < 180) { g = c; b = x; }
  else if (h < 240) { g = x; b = c; }
  else if (h < 300) { r = x; b = c; }
  else { r = c; b = x; }
  return { r: (r + m) * 255, g: (g + m) * 255, b: (b + m) * 255 };
}

export function mixSpectrumColor(sf, fields, gamma = 1.45) {
  const spec = filteredSpectrum(sf, gamma);
  if (!spec) return null;
  let r = 0, g = 0, b = 0;
  for (let c = 0; c < fields.length; c++) {
    const w = spec.filtered[c];
    if (!w) continue;
    const rgb = hexToRgb(fields[c].color);
    r += rgb.r * w;
    g += rgb.g * w;
    b += rgb.b * w;
  }
  // Weighted RGB mixtures of complementary field colours can go grey. Keep the
  // mixture's hue, but enforce a chroma/lightness floor so every point remains
  // readable on the dark map and still reads as a blend rather than a label.
  const hsl = rgbToHsl(r, g, b);
  hsl.s = Math.min(0.86, Math.max(0.4, hsl.s * 1.18));
  hsl.l = Math.min(0.72, Math.max(0.56, hsl.l * 1.02));
  const mixed = hslToRgb(hsl.h, hsl.s, hsl.l);
  r = Math.max(0, Math.min(255, Math.round(mixed.r)));
  g = Math.max(0, Math.min(255, Math.round(mixed.g)));
  b = Math.max(0, Math.min(255, Math.round(mixed.b)));
  const hex = `#${[r, g, b].map(v => v.toString(16).padStart(2, '0')).join('')}`;
  return { r, g, b, hex };
}
