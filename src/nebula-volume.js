// Builds a 3D RGBA volume from the actual stars (word points). RGB is the
// average colour of the stars that contributed to a voxel; A is their density.
// The raymarch pass samples this volume, so the floodlight colour is literally
// derived from the stars rather than from cluster palette swatches.

import {
  ClampToEdgeWrapping,
  Data3DTexture,
  LinearFilter,
  RGBAFormat,
  UnsignedByteType
} from 'three';
import { hexToRgb } from './spectrum.js';

function hash3i(x, y, z, seed) {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 2147483647) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function smooth(t) { return t * t * (3 - 2 * t); }

function noise3(x, y, z, seed) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = x - xi, yf = y - yi, zf = z - zi;
  const u = smooth(xf), v = smooth(yf), w = smooth(zf);
  const c000 = hash3i(xi, yi, zi, seed);
  const c100 = hash3i(xi + 1, yi, zi, seed);
  const c010 = hash3i(xi, yi + 1, zi, seed);
  const c110 = hash3i(xi + 1, yi + 1, zi, seed);
  const c001 = hash3i(xi, yi, zi + 1, seed);
  const c101 = hash3i(xi + 1, yi, zi + 1, seed);
  const c011 = hash3i(xi, yi + 1, zi + 1, seed);
  const c111 = hash3i(xi + 1, yi + 1, zi + 1, seed);
  const x00 = c000 + (c100 - c000) * u;
  const x10 = c010 + (c110 - c010) * u;
  const x01 = c001 + (c101 - c001) * u;
  const x11 = c011 + (c111 - c011) * u;
  const y0 = x00 + (x10 - x00) * v;
  const y1 = x01 + (x11 - x01) * v;
  return y0 + (y1 - y0) * w;
}

function blurAxis(src, dst, N, axis, kernel) {
  const radius = (kernel.length - 1) >> 1;
  const stride = axis === 0 ? 1 : axis === 1 ? N : N * N;
  const N2 = N * N;
  for (let z = 0; z < N; z++) {
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        let sum = 0, wsum = 0;
        for (let k = -radius; k <= radius; k++) {
          let nx = x, ny = y, nz = z;
          if (axis === 0) nx = Math.min(N - 1, Math.max(0, x + k));
          else if (axis === 1) ny = Math.min(N - 1, Math.max(0, y + k));
          else nz = Math.min(N - 1, Math.max(0, z + k));
          const w = kernel[k + radius];
          sum += src[(nz * N + ny) * N + nx] * w;
          wsum += w;
        }
        dst[(z * N + y) * N + x] = sum / wsum;
      }
    }
  }
}

function blur3D(arrays, N) {
  const kernel = [1, 4, 6, 4, 1];
  const temp = arrays.map(a => new Float32Array(a.length));
  for (let axis = 0; axis < 3; axis++) {
    for (let c = 0; c < arrays.length; c++) {
      blurAxis(arrays[c], temp[c], N, axis, kernel);
      arrays[c].set(temp[c]);
    }
  }
}

export function computeNebulaRadius(positionSets) {
  let extent = 0;
  for (const positions of positionSets) {
    for (let i = 0; i < positions.length; i += 3) {
      extent = Math.max(extent, Math.abs(positions[i]), Math.abs(positions[i + 1]), Math.abs(positions[i + 2]));
    }
  }
  return extent * 1.09 + 6;
}

export function buildNebulaVolume({ positions, words, colors, radius, size = 64 }) {
  const N = size;
  const N2 = N * N;
  const count = N * N * N;
  const R = new Float32Array(count);
  const G = new Float32Array(count);
  const B = new Float32Array(count);
  const A = new Float32Array(count);
  const scale = (N - 1) / (2 * radius);

  for (let i = 0; i < words.length; i++) {
    const p = i * 3;
    const ux = (positions[p] + radius) * scale;
    const uy = (positions[p + 1] + radius) * scale;
    const uz = (positions[p + 2] + radius) * scale;
    if (ux < 0 || uy < 0 || uz < 0 || ux > N - 1 || uy > N - 1 || uz > N - 1) continue;
    const x0 = Math.floor(ux), y0 = Math.floor(uy), z0 = Math.floor(uz);
    const x1 = Math.min(N - 1, x0 + 1), y1 = Math.min(N - 1, y0 + 1), z1 = Math.min(N - 1, z0 + 1);
    const fx = ux - x0, fy = uy - y0, fz = uz - z0;
    const color = hexToRgb(colors[i] || '#ffffff');
    const weight = 0.28 + (words[i].imp || 0) * 0.85;
    for (let dz = 0; dz <= 1; dz++) {
      const wz = dz ? fz : 1 - fz;
      const z = dz ? z1 : z0;
      for (let dy = 0; dy <= 1; dy++) {
        const wy = dy ? fy : 1 - fy;
        const y = dy ? y1 : y0;
        for (let dx = 0; dx <= 1; dx++) {
          const wx = dx ? fx : 1 - fx;
          const x = dx ? x1 : x0;
          const w = weight * wx * wy * wz;
          if (w <= 0) continue;
          const idx = (z * N + y) * N + x;
          R[idx] += color.r * w;
          G[idx] += color.g * w;
          B[idx] += color.b * w;
          A[idx] += w;
        }
      }
    }
  }

  blur3D([R, G, B, A], N);

  let maxA = 0;
  for (let i = 0; i < count; i++) if (A[i] > maxA) maxA = A[i];
  maxA = Math.max(maxA, 1e-5);

  const data = new Uint8Array(count * 4);
  for (let z = 0; z < N; z++) {
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const idx = (z * N + y) * N + x;
        const a = A[idx];
        const inv = a > 1e-6 ? 1 / a : 0;
        const nx = x / N, ny = y / N, nz = z / N;
        const n = 0.55 * noise3(nx * 4.5, ny * 4.5, nz * 4.5, 17)
          + 0.3 * noise3(nx * 9, ny * 9, nz * 9, 23)
          + 0.15 * noise3(nx * 18, ny * 18, nz * 18, 31);
        const cloud = 0.38 + n * 0.9;
        let density = Math.pow(Math.min(1, a / maxA), 0.72) * cloud;
        density = Math.max(0, Math.min(1, density));
        const o = idx * 4;
        data[o] = Math.min(255, Math.round(R[idx] * inv));
        data[o + 1] = Math.min(255, Math.round(G[idx] * inv));
        data[o + 2] = Math.min(255, Math.round(B[idx] * inv));
        data[o + 3] = Math.round(density * 255);
      }
    }
  }

  const texture = new Data3DTexture(data, N, N, N);
  texture.format = RGBAFormat;
  texture.type = UnsignedByteType;
  texture.minFilter = LinearFilter;
  texture.magFilter = LinearFilter;
  texture.wrapS = ClampToEdgeWrapping;
  texture.wrapT = ClampToEdgeWrapping;
  texture.wrapR = ClampToEdgeWrapping;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}
