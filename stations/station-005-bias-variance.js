LAB.define({
  // المحطة 5 — الانحياز والتباين: ندرّب نفس النموذج على عيّنات bootstrap كثيرة
  // ونقيس متوسط التوقّع (الانحياز) وتشتّته (التباين) عند نقطة اختبار ثابتة.
  id: 'bias-variance', num: 5, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3.4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/></svg>',
  title: { ar: 'الانحياز والتباين: غلطة من التبسيط وغلطة من التذبذب', en: 'Bias and variance: the error you get two ways' },
  subtitle: { ar: 'تفكيك الخطأ', en: 'Decomposing error' },
  card: { ar: 'خمسون نموذجًا على خمسين عيّنة — شوف التوقّع بيتشتت إزاي عند نفس النقطة.', en: 'Fifty models on fifty resamples. Watch the predictions scatter around one test point.' },
  fact: {
    ar: 'خطأ التوقّع عند نقطة = انحياز² + تباين + ضجيج لا يُزال. الانحياز هو بُعد متوسط التوقّعات عن الحقيقة، والتباين هو تشتّت التوقّعات بين النماذج. نموذج بسيط: انحياز عالي وتباين منخفض. نموذج معقّد: العكس. المجموع هو اللي بيحدّد الاختيار.',
    en: 'Prediction error at a point = bias² + variance + irreducible noise. Bias is how far the average prediction sits from truth; variance is how much predictions move between models. A simple model has high bias and low variance; a complex one the reverse. Their sum picks the model.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> درجة 1 ثم 9 — شوف عمود التباين بيطلع والانحياز بينزل، والمجموع بيلف حوالين قيمة صغرى.',
    en: '<b>Try this:</b> degree 1 then 9: variance climbs, bias falls, and the total turns around a minimum.'
  },
  source: { label: 'Geman, Bienenstock & Doursat, Neural Computation 4(1) 1992 — bias/variance decomposition', url: 'https://doi.org/10.1162/neco.1992.4.1.1' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var base = M.data.wave(40, 0.22, M.rng(21));
    var deg = 3, B = 40;
    var testX = 0.42;
    var truthY = Math.sin(testX * Math.PI * 1.6) * 0.7;
    var preds = [], fits = [];

    var mB = api.metric({ label: { ar: 'الانحياز²', en: 'Bias²' } });
    var mV = api.metric({ label: { ar: 'التباين', en: 'Variance' } });
    var mN = api.metric({ label: { ar: 'الضجيج', en: 'Noise' } });
    var mT = api.metric({ label: { ar: 'إجمالي الخطأ', en: 'Total error' } });

    api.ui.slider(api.panel, {
      label: { ar: 'درجة النموذج', en: 'Model degree' }, min: 1, max: 9, step: 1, value: deg,
      oninput: function (v) { deg = v; compute(); }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'عدد النماذج', en: 'Number of models' }, min: 5, max: 60, step: 5, value: B,
      oninput: function (v) { B = v; compute(); }
    });

    function compute() {
      preds = []; fits = [];
      for (var b = 0; b < B; b++) {
        var rnd = M.rng(300 + b);
        var sample = [];
        for (var i = 0; i < base.length; i++) sample.push(base[Math.floor(rnd() * base.length)]);
        var m = M.polyfit(sample, deg);
        preds.push(m.predict(testX));
        var c = [];
        for (var j = 0; j <= 80; j++) { var x = -1 + 2 * j / 80; var y = m.predict(x); if (isFinite(y) && Math.abs(y) < 4) c.push([x, y]); }
        fits.push(c);
      }
      var mean = preds.reduce(function (a, v) { return a + v; }, 0) / preds.length;
      var bias2 = (mean - truthY) * (mean - truthY);
      var va = preds.reduce(function (a, v) { return a + (v - mean) * (v - mean); }, 0) / preds.length;
      var noise = 0.22 * 0.22;
      mB.set(api.fmt(bias2, 4)); mV.set(api.fmt(va, 4)); mN.set(api.fmt(noise, 3));
      mT.set(api.fmt(bias2 + va + noise, 4));
      mT.tone(bias2 + va + noise < 0.14 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.05, xmax: 1.05, ymin: -1.4, ymax: 1.4, xlabel: 'x', ylabel: 'y' });
      fits.forEach(function (c) { M.plot.line(ctx, f, c, 'rgba(74,168,224,0.16)', 1); });
      M.plot.dots(ctx, f, base.map(function (p) { return [p.x, p.y]; }), 'rgba(140,165,195,0.55)', 2);
      // خط الحقيقة عند نقطة الاختبار
      M.plot.line(ctx, f, [[testX, -1.4], [testX, 1.4]], 'rgba(247,178,63,0.35)', 1, [4, 4]);
      M.plot.dots(ctx, f, [[testX, truthY]], '#f7b23f', 5);
      var mean = preds.reduce(function (a, v) { return a + v; }, 0) / preds.length;
      M.plot.dots(ctx, f, [[testX, mean]], '#37d6c2', 5);
      M.plot.label(ctx, f.x(testX) + 8, f.y(truthY) - 8, api.t('الحقيقة', 'truth'), '#f7b23f');
      M.plot.label(ctx, f.x(testX) + 8, f.y(mean) + 14, api.t('متوسط النماذج', 'model mean'), '#37d6c2');
      M.plot.label(ctx, 14, 18, api.t('كل خط أزرق = نموذج مدرّب على عيّنة مختلفة', 'each blue line = one model on one resample'), 'rgba(180,200,220,0.85)');
    }

    api.anim(function (dt, t) { if (Math.floor(t) % 2 === 0) compute(); });
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> مفيش نموذج «أحسن» مطلقًا: في مقايضة. تزويد السعة بينقل الغلط من الانحياز للتباين. اللي بيقلّل الاتنين مع بعض هو بيانات أكتر أو تنظيم أو تجميع نماذج — مش تعقيد زيادة.',
      '<b>Takeaway:</b> No model is simply “best”: there is a trade. More capacity moves error from bias to variance. What reduces both is more data, regularisation, or ensembling, not more complexity.'));
    st.paint(compute);
    compute();
  }
});
