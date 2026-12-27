# Code guide — AI · ML · DL Lab

This guide walks the files in the order the browser reads them, so you can change a station or add
one without touching the rest.

## The whole idea in two lines

A station is a file that calls `LAB.define({...})` and registers itself. The engine (`core.js`)
builds the page and hands the station an `api` object for drawing, controls and metrics, then calls
`init(api)`. The model library (`ml.js`) holds every piece of maths the stations share. No framework,
no external library: plain JavaScript and Canvas 2D.

## File order

| File | Role |
|---|---|
| `template.html` | Page shell with four placeholders filled by the build |
| `styles.css` | All styling: dark theme, grid, cards, RTL/LTR |
| `core.js` | Language, routing, controls, canvas stage, metric tiles |
| `ml.js` | RNG, data, matrices, MLP, classical models, plots, sequence and generative helpers |
| `stations/station-NNN-*.js` | One station per file |
| `build.mjs` | Concatenates everything into `AI-ML-Lab.html` |

## 1) core.js — the engine

- **`LAB.define(s)`** pushes a station. On-screen order comes from `s.num`.
- **Language**: `LAB.lang` is read from `?lang=ar|en`, then `localStorage`, then Arabic.
  `LAB.pick({ar,en})` picks the text; `LAB.fmt` and `LAB.sci` format numbers.
- **`render()`** reads `#/s12` from the address, builds either the index or the station, sets
  `dir=rtl|ltr`, and wires the language and navigation buttons.
- **`stationHTML(num)`** is the fixed frame of every station: number, title, fact sentence, canvas,
  metric tiles, controls, takeaway, source line, prev/next.
- **`initStation(num)`** builds `api` and calls `s.init(api)`. An error inside a station shows in the
  stage only, never takes down the app.
- **`makeStage`** creates the canvas at `devicePixelRatio`, watches resizes, and calls the painter
  registered with `stage.paint(fn)` so a resize never leaves a blank canvas.
- **`api.anim(fn)`** runs `fn(dt, t)` on `requestAnimationFrame`, with `dt` capped at 0.05 s.

## 2) ml.js — the model library

- **Randomness**: `rng(seed)` is mulberry32, so a station gives the same result on every run.
- **Data**: `data.linear / wave / xor / circles / moons / blobs / spiral`.
- **`MLP(sizes, {act, out, seed})`**: `forward(x)`, `backward(x, target, lr, momentum, l2)`.
  The output layer is softmax or sigmoid, and the loss derivative is `p − y` for cross-entropy.
- **Classical models**: `tree`, `regTree`, `forest`, `boosting`, `knn`, `nb`, `svm`, `kmeans`, `pca`,
  `polyfit` + `solve` (Gaussian elimination).
- **Measurement**: `split`, `kfold`, `confusion`, `metrics`, `roc`, `calibration`.
- **Sequence and generative**: `attention`, `layernorm`, `posEnc`, `cosine`, `bpe`, `bigram`,
  `sample` (temperature, top-k, top-p), `beam`, `conv1d`, `conv2d`, `pool2`, `rnnStep`, `lstmStep`,
  `quantize`.
- **Plots**: `plot.bg`, `plot.frame` (returns x/y mappers), `line`, `dots`, `label`, `bars`.

## 3) A station file

```js
LAB.define({
  id: 'slug', num: 12, category: 'foundations',
  title: { ar: '…', en: '…' }, card: { ar: '…', en: '…' }, fact: { ar: '…', en: '…' },
  tryThis: { ar: '…', en: '…' },
  source: { label: 'Author, Paper (year)', url: 'https://…' },
  init: function (api) {
    var st = api.stage({ ratio: 0.56 });
    var m = api.metric({ label: { ar: '…', en: '…' } });
    api.ui.slider(api.panel, { label: {…}, min: 0, max: 1, step: 0.01, value: 0.5,
      oninput: function (v) { /* recompute */ } });
    api.anim(function (dt) { /* train, update metrics, draw */ });
    st.paint(draw);   // redraw after a resize
    draw();
  }
});
```

## 4) Build and check

```
node build.mjs                                   # → AI-ML-Lab.html
node tools/shot.mjs 12 en ./shots/s12.png   # screenshot one station
```

`tools/shot.mjs` opens the built file in headless Chrome at `?lang=en#/s12` and writes a PNG. Every
station in this lab was checked this way before delivery: if the canvas is blank, the screenshot says
so.

## 5) Rules the code follows

1. **No network.** No fonts, no CDN, no fetch. The file opens from a USB stick.
2. **Numbers are computed.** A displayed value comes from the model in the page; constants are
   labelled in the text and listed in `SOURCES.md`.
3. **Arabic comments, bilingual text.** Comments explain the maths in Arabic; every user-facing
   string exists in both languages.
4. **One station, one file.** Adding a station means adding one file; nothing else changes.

## 6) The finished lab: 100 stations in ten families

| Family | Stations | What the family covers |
|---|---|---|
| Foundations | 1–10 | regression, loss surface, learning rate, overfitting, bias–variance, splits, cross-validation, L1/L2, confusion matrix, ROC |
| Supervised | 11–20 | logistic regression, perceptron, imbalance, kNN, naive Bayes, trees, forests, boosting, SVM, kernels |
| Unsupervised and network basics | 21–30 | k-means, PCA, autoencoder, EM, curse of dimensionality, scaling, hidden layers, backprop, activations, init |
| Training dynamics | 31–40 | vanishing and exploding gradients, batch size, momentum, Adam, schedules, batch norm, dropout, early stopping, search |
| Vision and sequences | 41–50 | convolution, feature maps, pooling, RNN, LSTM, BPTT, attention, self-attention, multi-head, transformer block |
| Language models | 51–58, 89–98 | positional encoding, embeddings, BPE, softmax and temperature, sampling, top-p, beam search, perplexity, MoE, chunking, BLEU, seq2seq, attention over a sentence |
| Modern LLM work | 59–64 | fine-tuning against retrieval, LoRA, quantisation, abstention, calibration, adversarial examples |
| Reliability | 65–70, 92–95 | leakage, distribution shift, fairness, guardrails, in-context examples, retrieval, red-team filter, model cards, error slices, cost thresholds |
| Generative and reinforcement | 71–79 | diffusion, GAN, latent space, character generation, bandits, Q-learning, discount, exploration, policy gradient |
| Scale and delivery | 80–88, 96–100 | ensembles, bagging and boosting, pruning, distillation, federated averaging, differential privacy, active learning, recommender, DBSCAN, multi-label, scaling law, capstone |

## 7) The checklist a station had to pass

Every one of the 100 was checked against the same list before it counted as done:

1. **It runs.** `node /tmp/t2.js stations/<file>.js` loads the station against a stubbed canvas; any
   missing helper or bad property shows up as an error before a screenshot is taken.
2. **It renders.** `node tools/shot.mjs N en <png>` then the PNG is opened and looked at. A blank or
   clipped canvas is a failure, not a detail.
3. **Both languages.** The same screenshot in `?lang=ar`; the layout is RTL and nothing overflows.
4. **The numbers are live.** Moving a slider changes the quantity it claims to change. A demo that
   saturates (every model at 99%) teaches nothing and was rebuilt.
5. **The captions match the display.** The card, the try-this line and the metric tiles must name
   what the canvas actually shows. This was the most common defect across the lab.
6. **`stage.paint(draw)` is registered**, so a resize repaints instead of leaving an empty canvas.
7. **The source is in `SOURCES.md`** with what the station simplifies.
