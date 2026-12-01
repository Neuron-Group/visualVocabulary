# 词穹 · Word Cosmos

**A navigable 3D semantic atlas of the 5,500-word Chinese postgraduate entrance exam (考研英语) vocabulary.**

Words float through a dark 3D space according to meaning: the closer two words are, the more related they are. Fly through the cloud, search in English or Chinese, open a word card, or jump between the 14 semantic constellations. Every word card now includes a **14-field semantic spectrum** — a calibrated affinity mix across all constellations, rendered as a filled spectral curve with a weighted colour bar beneath it. Point colours in the 3D cloud are blended from the same spectrum, so semantic boundaries appear as gradients rather than flat cluster colours. The nebula is no longer a set of sprite halos: it is a real raymarched volume whose colour and density are splatted from the star positions and star colours. A sliders panel in the header tunes its brightness and colour luminosity live; the values are stored locally.

![词穹 Word Cosmos](docs/preview.png)

![Semantic spectrum in a word card](docs/spectrum.png)

![Volume-light settings](docs/settings.png)

## Run it

```bash
npm install
npm run dev
# open the printed URL, usually http://localhost:5173
```

Production build:

```bash
npm run build
npm start          # serves dist/ at http://localhost:4173
```

The app is a static Vite + Three.js site. `public/data/graph.json` is the prebuilt 5,500-word atlas; no server or network is required at runtime.

## Explore

| Action | Control |
| --- | --- |
| Look around | Drag with mouse / one finger |
| Move forward / back | Scroll, or `W` / `S` |
| Strafe / rise / descend | `A` `D` / `E` `Q` |
| Boost | Hold `Shift` |
| Select a word | Click its dot or floating label |
| Search | `/` or the search field — accepts English, 中文释义, or IPA |
| Random word | `R` |
| Adjust nebula light | Sliders button in the header — Brightness and Luminosity are relative to the current baseline: **1.00× sits at the centre of each slider**; saved locally |
| Orbit the selected word | Press and drag while a word card is open; close the card or press `Esc` to return to free look |
| Close a panel | `Esc` |
| Help & method | `?` button, bottom-right “关于图谱” |

Up to 30 in-world labels are pre-rendered at once. Highly connected words win the label lottery by default; when a word is selected, its semantic neighbors are promoted ahead of everything else. Labels are clickable through the canvas without stealing hover from the dots.

Clicking a constellation focuses the camera, dims every other region, and opens a short description plus representative words. The UMAP ↔ PCA switch morphs all 5,500 points between two different 100D → 3D projections.

## How it is made

```
NPEE word list (5,388) ─┐
ECDICT 考研 supplements ┘→ 5,500 entries
                              │
                     GloVe 100d vectors
                              │
       center · remove top PC · L2 normalise
                              │
                 ┌────────────┴────────────┐
             UMAP → 3D                   PCA → 3D
        (topology-aware)              (linear baseline)
                 └────────────┬────────────┘
                        k-means (k=14)
                              │
                    graph.json + labels
```

- **Words.** 5,388 unique words from the NPEE exam word list, supplemented with 112 high-frequency ECDICT entries tagged `ky` to reach exactly 5,500. Each entry carries phonetic, Chinese senses, POS, BNC/COCA rank, English gloss, and exam tags.
- **Vectors.** Pretrained GloVe `wiki-gigaword-100` (100 dimensions), filtered down to the 5,500 words plus two spelling fallbacks (`appal → appall`, `cigaret → cigarette`). No model is trained locally.
- **Preprocessing.** Mean-centering, removal of the dominant principal component, and L2 normalization. This reduces the frequency bias that otherwise dominates word-vector geometry.
- **Projection.**
  - **UMAP** (nNeighbors=22, minDist=0.08, nEpochs=700, 3 components) preserves local neighborhoods and gives the explorable constellation layout.
  - **PCA** projects directly onto the three largest variance axes. It is included as an honest linear baseline (3-D variance explained: **13.58%**).
  - 10-nearest-neighbor recall against the 100D space: **UMAP 28.2%**, **PCA 3.8%** (random baseline ≈ 0.18%). The app surfaces these numbers so the tradeoff is visible rather than hidden.
- **Constellations.** k-means with k=14 in the 100D space. Cluster names and landmark words were curated after inspecting each centroid's nearest words. Full details are in `scripts/cluster-meta.json`.
- **Semantic spectrum.** For each word, cosine affinity to all 14 cluster centroids is calibrated per field (z-score over the full 5,500-word lexicon), then passed through a softmax (τ=0.8). We store per-mille weights that sum to 1,000. The card shows raw percentages in its legend, while a γ=1.45 filter drives the spectral curve, colour bar, point colour, and blended accent so the dominant fields read more strongly. Generated by `scripts/build-spectrum.mjs`.

### Rebuilding the data

Downloads approximately 195 MB and runs in about 2 minutes (UMAP is the slow part):

```bash
npm run fetch-data
```

Pipeline:

- `scripts/fetch-data.sh` downloads the NPEE word list, ECDICT CSV, and GloVe vectors into `data/raw/`.
- `scripts/build-data.mjs` parses and filters the data, projects to 3D, clusters, computes neighbors, and writes `public/data/graph.json`.
- `scripts/build-spectrum.mjs` adds the 14-field semantic spectrum to every word.
- `scripts/relabel.mjs` can re-apply names/landmarks from `scripts/cluster-meta.json` without recomputing projections.

## Performance notes

This is a continuous 3D scene, so the performance work focuses on doing less when nothing is changing:

- **Adaptive resolution.** The canvas is capped at 1.5× DPR on desktop and 1.4× on mobile; MSAA is disabled above 1.4×. If sustained FPS drops below 24, the app switches to low-power mode: no bloom, no post-processing composer, and a 0.6× render scale. Software WebGL starts in that mode automatically.
- **Idle-aware frame scheduling.** Rendering runs at up to 60 fps while interacting and drops to 30 fps after 2.5 s of inactivity. Camera projection and label layout are cached when the camera is still, so idle frames no longer re-project all 5,500 points.
- **Hover-only label updates.** Hovering a label now toggles a class instead of rebuilding the label set. Full label layout happens only while the camera moves or selection changes.
- **Cheaper labels.** Label widths are measured once per word and cached; label movement uses GPU transforms instead of `left`/`top`; ranking uses a 1,200-word candidate pool (all landmarks, local cluster reserves, and high-connection hubs) rather than all 5,500 words.
- **Fewer compositor layers.** The 7–26 px backdrop blurs behind panels and the 30 floating labels were removed in favour of opaque glass fills. The animated full-screen film grain is now static. The large background starfield was already removed.
- **Point overdraw cap.** Point sprites are capped at roughly 30 CSS pixels, which avoids enormous additive fill when flying right into a dense cluster.
- **Volumetric budget.** The star-derived nebula is raymarched at 0.38× resolution with 22 steps (0.28×/14 steps on mobile), composited before bloom. It is skipped entirely in the direct low-power path. Focusing a constellation dims the volume so the selected stars stay dominant.

In the headless software-WebGL test environment, label layout cost fell from about 12.5 ms to about 2.9 ms per rebuild, idle projection/label updates dropped to zero, and idle rendering improved from roughly 0.6 fps to 3–5 fps. On a hardware GPU the main gains are lower fill-rate pressure, fewer compositor layers, and much less idle CPU/GPU work; the full bloom path remains available.

## Project layout

```
index.html                 UI shell, help dialog, loader
src/main.js                search, word/cluster panels, familiarity, orchestration
src/atlas.js               Three.js scene, shaders, camera flight, labels, picking
src/nebula-volume.js       splats stars into a coloured 3D volume
src/nebula-pass.js         low-res raymarched volumetric light pass
src/spectrum.js            shared spectrum colour/mix helpers
src/style.css              visual system and responsive layout
public/data/graph.json     5,500 words + positions + neighbours + clusters
scripts/build-data.mjs     reproducible data pipeline
scripts/build-spectrum.mjs 14-field affinity spectra
scripts/cluster-meta.json  curated constellation names, colours, landmarks
docs/preview.png           screenshot
docs/spectrum.png          semantic spectrum detail
```

Familiarity marks (陌生 / 眼熟 / 掌握) are stored only in `localStorage`.

## Built with

- [Three.js](https://threejs.org/) — WebGL rendering, bloom, custom point shader
- [UMAP-js](https://github.com/PAIR-code/umap-js) — dimensionality reduction
- [Vite](https://vite.dev/) — dev/build tooling
- [Space Grotesk](https://github.com/floriankarsten/space-grotesk) via Fontsource — Latin display face; Chinese uses the system Noto Sans/Serif CJK stack

## Data credits

- **ECDICT** — English–Chinese dictionary by skywind3000, MIT licensed. https://github.com/skywind3000/ECDICT
- **NPEE word list** — from `mahavivo/english-wordlists`, assembled from the public postgraduate entrance exam syllabus. https://github.com/mahavivo/english-wordlists
- **GloVe** — Jeffrey Pennington, Richard Socher, Christopher Manning; public domain vectors. https://nlp.stanford.edu/projects/glove/
- **UMAP** — McInnes, Healy, Melville. UMAP-js is Apache-2.0.

The source code in this repository is MIT licensed. The dictionary and embedding data remain subject to their respective upstream terms.
