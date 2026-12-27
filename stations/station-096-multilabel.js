LAB.define({
  // المحطة 96 — متعدد الملصقات مقابل متعدد الفئات: فرض الحصرية بيكلّف.
  id: 'multilabel', num: 96, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="5" width="8" height="6" rx="1"/><rect x="13" y="5" width="8" height="6" rx="1"/><rect x="3" y="14" width="8" height="6" rx="1"/><rect x="13" y="14" width="8" height="6" rx="1" stroke-dasharray="2 2"/></svg>',
  title: { ar: 'متعدد الملصقات أم متعدد الفئات؟', en: 'Multi-label or multi-class?' },
  subtitle: { ar: 'الحصرية اللي مش موجودة في البيانات', en: 'An exclusivity the data never had' },
  card: { ar: 'قارن F1 لكل ملصق في الطريقتين.', en: 'Compare per-label F1 in both setups.' },
  fact: {
    ar: 'ملصقان (A و B) ممكن يجتمعوا على نفس النقطة. الطريقة متعددة الملصقات بتدرّب سيجمود لكل ملصق مستقلًا؛ الطريقة متعددة الفئات بتدرّب softmax على أربع تركيبات، فبتفرض إن النقطة تنتمي لتركيبة واحدة بس. النتيجة إن متعددة الفئات بتفقد التركيبات النادرة، والتقييم لازم يكون لكل ملصق مش رقم واحد.',
    en: 'Two labels (A and B) can co-occur on the same point. The multi-label setup trains an independent sigmoid per label; the multi-class setup trains a softmax over four combinations, forcing each point into exactly one. The multi-class version loses rare combinations, which is why evaluation has to be per label rather than one number.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> نزّل نسبة الاجتماع — F1 متعدد الفئات بيسقط.',
    en: '<b>Try this:</b> lower the co-occurrence rate: multi-class F1 falls.'
  },
  source: { label: 'Tsoumakas & Katakis, Multi-Label Classification: An Overview (2007)', url: 'https://www.researchgate.net/publication/220073030_Multi-Label_Classification_An_Overview' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var rnd = M.rng(96), cooc = 0.6;
    var train = [], test = [];
    function gen(n) {
      var out = [];
      for (var i = 0; i < n; i++) {
        var x = [M.gauss(rnd) * 1.1, M.gauss(rnd) * 1.1];
        // احتمال إن الملصقين يجتمعوا بيتحكم فيه cooc
        var joint = rnd() < cooc;
        var a = joint ? 1 : (rnd() < 0.5 ? 1 : 0);
        var b = joint ? 1 : (rnd() < 0.5 ? 1 : 0);
        if (joint && rnd() < 0.25) b = a; // تنويع بسيط
        out.push({ x: x, a: a, b: b });
      }
      return out;
    }
    train = gen(800); test = gen(500);
    var wa = [0, 0], ba = 0, wb = [0, 0], bb = 0;
    var mc = [[0, 0], [0, 0], [0, 0], [0, 0]], mcb = [0, 0, 0, 0];
    function sa(x) { return 1 / (1 + Math.exp(-(wa[0] * x[0] + wa[1] * x[1] + ba))); }
    function sb(x) { return 1 / (1 + Math.exp(-(wb[0] * x[0] + wb[1] * x[1] + bb))); }
    function smc(x) {
      var z = mcb.slice();
      for (var k = 0; k < 4; k++) z[k] += mc[k][0] * x[0] + mc[k][1] * x[1];
      return M.softmax(z, 1);
    }
    function trainAll() {
      wa = [0, 0]; ba = 0; wb = [0, 0]; bb = 0;
      mc = [[0, 0], [0, 0], [0, 0], [0, 0]]; mcb = [0, 0, 0, 0];
      for (var ep = 0; ep < 1500; ep++) {
        var p = train[Math.floor(rnd() * train.length)];
        var ea = sa(p.x) - p.a, eb = sb(p.x) - p.b;
        wa[0] -= 0.3 * ea * p.x[0]; wa[1] -= 0.3 * ea * p.x[1]; ba -= 0.3 * ea;
        wb[0] -= 0.3 * eb * p.x[0]; wb[1] -= 0.3 * eb * p.x[1]; bb -= 0.3 * eb;
        var cls = p.a * 2 + p.b, probs = smc(p.x);
        for (var k = 0; k < 4; k++) {
          var e = probs[k] - (k === cls ? 1 : 0);
          mc[k][0] -= 0.35 * e * p.x[0]; mc[k][1] -= 0.35 * e * p.x[1]; mcb[k] -= 0.35 * e;
        }
      }
      measure();
    }
    var res = null;
    var mFA = api.metric({ label: { ar: 'F1 للملصق A', en: 'F1 for label A' } });
    var mFB = api.metric({ label: { ar: 'F1 للملصق B', en: 'F1 for label B' } });
    var mEx = api.metric({ label: { ar: 'تطابق كامل', en: 'Exact match' } });
    var mBoth = api.metric({ label: { ar: 'الملصقان معًا', en: 'Both labels' } });

    api.ui.slider(api.panel, { label: { ar: 'نسبة اجتماع الملصقين', en: 'Co-occurrence rate' }, min: 10, max: 90, step: 5, value: 60,
      format: function (v) { return v + '%'; }, oninput: function (v) { cooc = v / 100; train = gen(800); test = gen(500); trainAll(); } });

    function f1(tp, fp, fn) { var p = tp + fp ? tp / (tp + fp) : 0, r = tp + fn ? tp / (tp + fn) : 0; return p + r ? 2 * p * r / (p + r) : 0; }
    function measure() {
      var out = { ml: { A: [0, 0, 0], B: [0, 0, 0] }, mc: { A: [0, 0, 0], B: [0, 0, 0] }, exML: 0, exMC: 0, bothTrue: 0, bothMC: 0, bothML: 0 };
      test.forEach(function (p) {
        var pa = sa(p.x) >= 0.5 ? 1 : 0, pb = sb(p.x) >= 0.5 ? 1 : 0;
        [[p.a, pa, 'A'], [p.b, pb, 'B']].forEach(function (t) {
          if (t[0] === 1 && t[1] === 1) out.ml[t[2]][0]++;
          else if (t[0] === 0 && t[1] === 1) out.ml[t[2]][1]++;
          else if (t[0] === 1 && t[1] === 0) out.ml[t[2]][2]++;
        });
        if (pa === p.a && pb === p.b) out.exML++;
        var probs = smc(p.x), best = 0;
        for (var k = 1; k < 4; k++) if (probs[k] > probs[best]) best = k;
        var mca = best >= 2 ? 1 : 0, mcb = best % 2;
        [[p.a, mca, 'A'], [p.b, mcb, 'B']].forEach(function (t) {
          if (t[0] === 1 && t[1] === 1) out.mc[t[2]][0]++;
          else if (t[0] === 0 && t[1] === 1) out.mc[t[2]][1]++;
          else if (t[0] === 1 && t[1] === 0) out.mc[t[2]][2]++;
        });
        if (mca === p.a && mcb === p.b) out.exMC++;
        if (p.a === 1 && p.b === 1) { out.bothTrue++; if (mca === 1 && mcb === 1) out.bothMC++; if (pa === 1 && pb === 1) out.bothML++; }
      });
      out.f1ml = { A: f1.apply(null, out.ml.A), B: f1.apply(null, out.ml.B) };
      out.f1mc = { A: f1.apply(null, out.mc.A), B: f1.apply(null, out.mc.B) };
      out.n = test.length;
      res = out;
      mFA.set((out.f1ml.A * 100).toFixed(0) + '% → ' + (out.f1mc.A * 100).toFixed(0) + '%');
      mFB.set((out.f1ml.B * 100).toFixed(0) + '% → ' + (out.f1mc.B * 100).toFixed(0) + '%');
      mEx.set((100 * out.exML / out.n).toFixed(0) + '% → ' + (100 * out.exMC / out.n).toFixed(0) + '%');
      mBoth.set((100 * out.bothMC / Math.max(1, out.bothTrue)).toFixed(0) + '%');
      draw();
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var rows = [
        { name: api.t('F1 للملصق A', 'F1 label A'), ml: res.f1ml.A, mc: res.f1mc.A },
        { name: api.t('F1 للملصق B', 'F1 label B'), ml: res.f1ml.B, mc: res.f1mc.B },
        { name: api.t('تطابق كامل', 'exact match'), ml: res.exML / res.n, mc: res.exMC / res.n },
        { name: api.t('كشف «الاثنان معًا»', 'catches "both"'), ml: res.bothML / Math.max(1, res.bothTrue), mc: res.bothMC / Math.max(1, res.bothTrue) }
      ];
      var top = 56, rowH = 46, barW = W - 320;
      M.plot.label(ctx, 20, 24, api.t('أخضر: متعدد الملصقات · برتقالي: متعدد الفئات', 'green: multi-label · orange: multi-class'), 'rgba(160,185,215,0.85)', 'left', 9);
      rows.forEach(function (r, i) {
        var y = top + i * rowH;
        M.plot.label(ctx, 20, y + 14, r.name, '#cfdcec', 'left', 10, 600);
        ctx.fillStyle = 'rgba(55,214,194,0.75)'; ctx.fillRect(20, y + 20, barW * r.ml, 12);
        ctx.fillStyle = 'rgba(247,178,63,0.8)'; ctx.fillRect(20, y + 34, barW * r.mc, 12);
        M.plot.label(ctx, 26 + barW * r.ml, y + 27, (r.ml * 100).toFixed(0) + '%', '#37d6c2', 'left', 9, 700);
        M.plot.label(ctx, 26 + barW * r.mc, y + 41, (r.mc * 100).toFixed(0) + '%', '#f7b23f', 'left', 9, 700);
      });
      M.plot.label(ctx, 20, H - 20, api.t('الملصقات مش حصرية: نقطة واحدة ممكن تحمل A وB معًا.',
        'The labels are not exclusive: one point can carry A and B at once.'), 'rgba(170,190,215,0.85)', 'left', 9);
    }
    st.paint(draw); trainAll();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> لو البيانات بتسمح بأكثر من ملصق، softmax واحد بيغلط بنيويًا مهما درّبت. اختيار رأس النموذج لازم يطابق طبيعة الملصقات، والتقييم لكل ملصق على حدة.',
      '<b>Takeaway:</b> If the data allows more than one label, a single softmax is structurally wrong no matter how long you train. The output head must match the nature of the labels, and evaluation has to be per label.'));
  }
});
