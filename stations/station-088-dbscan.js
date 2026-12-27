LAB.define({
  // المحطة 88 — DBSCAN: عناقيد بالكثافة، وكل نقطة بتتصنّف جوهرية/حدّية/ضوضاء.
  id: 'dbscan', num: 88, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="7" cy="8" r="1.4"/><circle cx="10" cy="11" r="1.4"/><circle cx="6" cy="12" r="1.4"/><circle cx="17" cy="15" r="1.4"/><circle cx="20" cy="17" r="1.4"/><circle cx="19" cy="12" r="1.4"/><circle cx="13" cy="5" r="1.2" opacity=".4"/></svg>',
  title: { ar: 'DBSCAN: عناقيد بالكثافة', en: 'DBSCAN: clusters by density' },
  subtitle: { ar: 'شكل حر، وضوضاء صريحة', en: 'Any shape, explicit noise' },
  card: { ar: 'بنكوّن عنقود من النقاط المتزاحمة، والنقاط الشاردة بتفضل ضوضاء.', en: 'Grow a cluster from crowded points; outliers stay noise.' },
  fact: {
    ar: 'DBSCAN محتاج معاملين: ε (نصف قطر الجوار) وminPts (أقل عدد جيران). النقطة الجوهرية عندها minPts جيران داخل ε؛ النقطة الحدّية قريبة من جوهرية لكنها مش جوهرية؛ والباقي ضوضاء. العنقود = كل النقاط الموصولة بكثافة. الميزة إنه بيلاقي أشكالًا غير كروية، والعيب إن النتيجة حساسة لـε.',
    en: 'DBSCAN needs two parameters: ε (neighbourhood radius) and minPts (minimum neighbours). A core point has minPts neighbours within ε; a border point is near a core point but is not core; everything else is noise. A cluster is every density-connected point. The strength is finding non-spherical shapes; the weakness is sensitivity to ε.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ε صغيرة جدًا (كل حاجة ضوضاء) ثم كبيرة جدًا (عنقود واحد).',
    en: '<b>Try this:</b> ε very small (everything is noise), then very large (one cluster).'
  },
  source: { label: 'Ester et al., A Density-Based Algorithm for Discovering Clusters (KDD 1996)', url: 'https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var eps = 0.28, minPts = 4;
    var rnd = M.rng(137);
    var pts = [];
    // ثلاث كتل غير كروية + ضوضاء
    for (var i = 0; i < 60; i++) pts.push([-1.2 + M.gauss(rnd) * 0.35, 0.6 + M.gauss(rnd) * 0.12]);
    for (var j = 0; j < 50; j++) { var a = rnd() * Math.PI; pts.push([0.8 + Math.cos(a) * 0.6, -0.6 + Math.sin(a) * 0.6]); }
    for (var k = 0; k < 45; k++) pts.push([-0.4 + rnd() * 1.5, 1.3 + M.gauss(rnd) * 0.1]);
    for (var n = 0; n < 12; n++) pts.push([-2.2 + rnd() * 4.4, -2 + rnd() * 4]);

    var mClusters = api.metric({ label: { ar: 'عناقيد', en: 'Clusters' } });
    var mCore = api.metric({ label: { ar: 'نقاط جوهرية', en: 'Core points' } });
    var mBorder = api.metric({ label: { ar: 'نقاط حدّية', en: 'Border points' } });
    var mNoise = api.metric({ label: { ar: 'ضوضاء', en: 'Noise' } });

    api.ui.slider(api.panel, { label: { ar: 'ε (نصف القطر)', en: 'ε (radius)' }, min: 0.05, max: 0.8, step: 0.01, value: eps, digits: 2,
      oninput: function (v) { eps = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'minPts', en: 'minPts' }, min: 2, max: 10, step: 1, value: minPts,
      oninput: function (v) { minPts = v; run(); } });

    var res;
    function run() {
      var n = pts.length, label = new Array(n).fill(-1), isCore = new Array(n).fill(false);
      var neighbours = pts.map(function (p, a) {
        var out = [];
        for (var b = 0; b < n; b++) if (a !== b) { var dx = p[0] - pts[b][0], dy = p[1] - pts[b][1]; if (dx * dx + dy * dy <= eps * eps) out.push(b); }
        return out;
      });
      for (var i = 0; i < n; i++) isCore[i] = neighbours[i].length + 1 >= minPts;
      var c = 0;
      for (var s = 0; s < n; s++) {
        if (label[s] !== -1 || !isCore[s]) continue;
        // توسيع بالكثافة (BFS)
        var queue = [s]; label[s] = c;
        while (queue.length) {
          var q = queue.shift();
          neighbours[q].forEach(function (r) { if (label[r] === -1) { label[r] = c; if (isCore[r]) queue.push(r); } });
        }
        c++;
      }
      var core = 0, border = 0, noise = 0;
      for (var t = 0; t < n; t++) { if (isCore[t]) core++; else if (label[t] >= 0) border++; else noise++; }
      res = { label: label, core: isCore, clusters: c };
      mClusters.set(String(c)); mCore.set(String(core)); mBorder.set(String(border)); mNoise.set(String(noise));
      mClusters.tone(c >= 2 && c <= 5 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 30, r: 16, t: 26, b: 30 }, xmin: -2.6, xmax: 2.6, ymin: -2.4, ymax: 2.4 });
      var palette = ['#37d6c2', '#4aa8e0', '#f7b23f', '#a78bfa', '#5bd97a', '#ef6472'];
      pts.forEach(function (p, i) {
        var l = res.label[i];
        var col = l < 0 ? 'rgba(150,165,185,0.5)' : palette[l % palette.length];
        var r = res.core[i] ? 4 : 2.6;
        M.plot.dots(ctx, f, [p], col, r, res.core[i] ? 0.95 : 0.7);
      });
      M.plot.label(ctx, W - 16, 18, api.t('كبير: جوهري · صغير: حدّي · رمادي: ضوضاء', 'large: core · small: border · grey: noise'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> DBSCAN بيوصف العنقود بالكثافة مش بالمسافة عن مركز، فبيلاقي أشكالًا ملتوية وبيعلن الضوضاء صريحة. الثمن إن ε وminPts بيغيّروا النتيجة بشدة، وإن الكثافات المختلفة في نفس البيانات مشكلة حقيقية.',
      '<b>Takeaway:</b> DBSCAN defines a cluster by density rather than distance to a centre, so it finds curved shapes and names noise explicitly. The price is that ε and minPts change the answer sharply, and differing densities in one dataset remain a real problem.'));
  }
});
