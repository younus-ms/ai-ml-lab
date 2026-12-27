LAB.define({
  // المحطة 95 — حدّ قرار بتكلفة: مش كل خطأ بيكلّف نفس الحاجة.
  id: 'cost-threshold', num: 95, category: 'safety',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18L20 6"/><circle cx="7" cy="15" r="2"/><path d="M4 4v16h16" opacity=".5"/></svg>',
  title: { ar: 'حدّ القرار لما الأخطاء بتكلّف', en: 'A decision threshold when errors cost' },
  subtitle: { ar: 'تكلفة التفويت مقابل تكلفة الإنذار', en: 'Miss cost against alarm cost' },
  card: { ar: 'غيّر تكلفة التفويت وشوف الحدّ الأمثل بيتحرك.', en: 'Change the cost of a miss and watch the best threshold move.' },
  fact: {
    ar: 'بيانات غير متوازنة (5% حالات موجبة) ونموذج لوجستي متدرّب عليها. لكل حدّ نحسب عدد التفويت والإنذار الكاذب على مجموعة اختبار، والتكلفة = تكلفة التفويت × المفوَّت + تكلفة الإنذار × الإنذار الكاذب. الحدّ الأمثل مش 0.5 — بيعتمد على النسبة بين التكلفتين وعلى نسبة الحالات.',
    en: 'An imbalanced dataset (5% positives) and a logistic model trained on it. For each threshold the misses and false alarms on a test set are counted, and cost = miss cost × misses + alarm cost × false alarms. The best threshold is not 0.5; it depends on the cost ratio and the base rate.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي التفويت أغلى 50 مرة — الحدّ بينزل جامد.',
    en: '<b>Try this:</b> make a miss 50× costlier: the threshold drops sharply.'
  },
  source: { label: 'Provost & Fawcett, Robust Classification for Imprecise Environments (Machine Learning, 2001)', url: 'https://link.springer.com/article/10.1023/A:1007601015854' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var rnd = M.rng(95), ratio = 10;
    function make(n, prev) {
      var out = [];
      for (var i = 0; i < n; i++) {
        var y = rnd() < prev ? 1 : 0;
        out.push({ x: [y ? 1.1 : -1.1 + M.gauss(rnd) * 1.7, M.gauss(rnd) * 1.4], y: y });
      }
      return out;
    }
    var train = make(1200, 0.05), test = make(3000, 0.05);
    var w = [0, 0], b = 0;
    function sc(x) { return 1 / (1 + Math.exp(-(w[0] * x[0] + w[1] * x[1] + b))); }
    for (var ep = 0; ep < 1200; ep++) {
      var it = train[Math.floor(rnd() * train.length)], e = sc(it.x) - it.y;
      w[0] -= 0.3 * e * it.x[0]; w[1] -= 0.3 * e * it.x[1]; b -= 0.3 * e;
    }
    var scores = test.map(function (d) { return { s: sc(d.x), y: d.y }; });
    var grid = [];
    for (var t = 0.05; t <= 0.96; t += 0.01) {
      var miss = 0, fa = 0, pos = 0, neg = 0;
      scores.forEach(function (d) {
        var pred = d.s >= t ? 1 : 0;
        if (d.y === 1) { pos++; if (!pred) miss++; } else { neg++; if (pred) fa++; }
      });
      grid.push({ t: t, miss: miss, fa: fa, cost: ratio * miss + 1 * fa, pos: pos, neg: neg });
    }
    var best = grid[0], cur = grid[45];
    var mBest = api.metric({ label: { ar: 'الحدّ الأمثل', en: 'Best threshold' } });
    var mCost = api.metric({ label: { ar: 'تكلفة الحدّ الأمثل', en: 'Cost at best' } });
    var mHalf = api.metric({ label: { ar: 'تكلفة عند 0.5', en: 'Cost at 0.5' } });
    var mMiss = api.metric({ label: { ar: 'مفوَّت / إنذار كاذب', en: 'Misses / false alarms' } });

    api.ui.slider(api.panel, { label: { ar: 'تكلفة التفويت (الإنذار = 1)', en: 'Cost of a miss (alarm = 1)' }, min: 1, max: 60, step: 1, value: ratio,
      format: function (v) { return '×' + v; }, oninput: function (v) { ratio = v; run(); } });

    function run() {
      grid.forEach(function (g) { g.cost = ratio * g.miss + g.fa; });
      best = grid.reduce(function (a, g) { return g.cost < a.cost ? g : a; }, grid[0]);
      cur = grid.reduce(function (a, g) { return Math.abs(g.t - 0.5) < Math.abs(a.t - 0.5) ? g : a; }, grid[0]);
      mBest.set(best.t.toFixed(2)); mCost.set(String(best.cost));
      mHalf.set(String(cur.cost)); mMiss.set(best.miss + ' / ' + best.fa);
      mCost.tone(best.cost < cur.cost ? '#5bd97a' : '#f7b23f');
      draw();
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var maxC = Math.max.apply(null, grid.map(function (g) { return g.cost; }));
      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 20, t: 30, b: 40 }, xmin: 0, xmax: 1, ymin: 0, ymax: maxC * 1.05 });
      M.plot.line(ctx, f, grid.map(function (g) { return [g.t, g.cost]; }), '#4aa8e0', 2);
      // حدّ 0.5 للمقارنة
      ctx.strokeStyle = 'rgba(160,185,215,0.5)'; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(f.x(0.5), f.y(0)); ctx.lineTo(f.x(0.5), f.y(maxC * 1.05)); ctx.stroke(); ctx.setLineDash([]);
      M.plot.label(ctx, f.x(0.5) + 6, f.y(maxC * 1.02), '0.50', 'rgba(180,200,220,0.8)', 'left', 9);
      // الحدّ الأمثل
      ctx.strokeStyle = '#f7b23f'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(f.x(best.t), f.y(0)); ctx.lineTo(f.x(best.t), f.y(best.cost)); ctx.stroke();
      ctx.fillStyle = '#f7b23f'; ctx.beginPath(); ctx.arc(f.x(best.t), f.y(best.cost), 4.5, 0, 7); ctx.fill();
      M.plot.label(ctx, f.x(best.t), f.y(best.cost) - 12, api.t('أمثل ', 'best ') + best.t.toFixed(2), '#f7b23f', 'center', 10, 800);
      M.plot.label(ctx, W / 2, H - 12, api.t('حدّ القرار', 'decision threshold'), 'rgba(160,185,215,0.85)', 'center', 10);
      M.plot.label(ctx, 14, H / 2, api.t('التكلفة', 'cost'), 'rgba(160,185,215,0.85)', 'left', 10);
      M.plot.label(ctx, W - 20, 24, api.t('النسبة: ' + Math.round(100 * 0.05) + '% حالات موجبة', 'base rate 5% positives'), 'rgba(160,185,215,0.8)', 'right', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> حدّ 0.5 هو مجرد افتراض إن الخطأين متساويين. لما التفويت أغلى بكتير، الحدّ الأمثل بينزل عشان النموذج يغطي أكثر ولو زاد الإنذار الكاذب. التكلفة هي اللي بتحدد الحدّ، مش الافتراضي.',
      '<b>Takeaway:</b> A 0.5 threshold assumes the two errors cost the same. When a miss costs far more, the best threshold drops so the model covers more even at the price of false alarms. Cost decides the threshold, not the default.'));
  }
});
