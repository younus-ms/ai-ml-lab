LAB.define({
  // المحطة 18 — Gradient boosting: أشجار صغيرة بتتدرّب على بواقي النموذج السابق.
  // كل جولة تشوف البواقي الحقيقية وتضيف شجرة عليها.
  id: 'gradient-boosting', num: 18, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18h4v-4h4v-4h4V6h4"/><path d="M4 20h16"/></svg>',
  title: { ar: 'التعزيز المتدرّج: كل شجرة بتصلّح أخطاء اللي قبلها', en: 'Gradient boosting: each tree repairs the last one’s errors' },
  subtitle: { ar: 'تعلّم تسلسلي', en: 'Sequential learning' },
  card: { ar: 'مش تصويت — سلسلة: كل جولة بتتدرّب على الباقي من الخطأ.', en: 'Not a vote but a chain: each round trains on what is still wrong.' },
  fact: {
    ar: 'نبدأ بتوقّع ثابت (متوسط)، وبعدين كل جولة بتحسب البواقي r = y − F(x) وبتدرّب شجرة صغيرة عليها، وبتضيفها بخطوة تعلّم: F ← F + η·tree. الجولات بتقلّل الخطأ تدريجيًا، لكن الزيادة بتحفظ الضجيج لو مفيش تحقّق أو تنظيم.',
    en: 'Start from a constant prediction (the mean), then each round computes the residuals r = y − F(x), trains a small tree on them, and adds it with a learning rate: F ← F + η·tree. Rounds reduce the error steadily, but too many rounds memorise the noise without validation or regularisation.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي الجولات 1 ثم 40 — شوف الحد بيدخل جوه التفاصيل الصغيرة.',
    en: '<b>Try this:</b> one round, then forty: watch the boundary start following small details.'
  },
  source: { label: 'Friedman, Greedy function approximation: a gradient boosting machine (2001)', url: 'https://doi.org/10.1214/aos/1013203451' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.circles(200, 0.16, M.rng(71));
    var rounds = 6, lr = 0.5, model, errs = [];

    var mR = api.metric({ label: { ar: 'الجولات', en: 'Rounds' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mErr = api.metric({ label: { ar: 'متوسط البواقي', en: 'Mean residual' } });
    var mLr = api.metric({ label: { ar: 'خطوة التعلّم', en: 'Learning rate' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الجولات', en: 'Boosting rounds' }, min: 1, max: 40, step: 1, value: rounds,
      oninput: function (v) { rounds = v; rebuild(); } });
    api.ui.slider(api.panel, { label: { ar: 'خطوة التعلّم η', en: 'Shrinkage η' }, min: 0.05, max: 1, step: 0.05, value: lr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; rebuild(); } });

    function rebuild() {
      model = M.boosting(pts, rounds, lr, { maxDepth: 2 });
      var err = 0;
      pts.forEach(function (p) { err += Math.abs(model.score(p) - p.c); });
      mR.set(String(rounds)); mLr.set(lr.toFixed(2));
      mErr.set(api.fmt(err / pts.length, 4));
      mAcc.set(api.fmt(M.accuracy(pts, function (p) { return model.predict(p); }) * 100, 1), '%');
      // منحنى الخطأ عبر الجولات
      errs = [];
      for (var r = 1; r <= Math.max(rounds, 12); r++) {
        var mm = r <= rounds ? model : M.boosting(pts, r, lr, { maxDepth: 2 });
        var e = 0;
        pts.forEach(function (p) { e += Math.abs(mm.score(p) - p.c); });
        errs.push(e / pts.length);
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.62, H, { xmin: -1.2, xmax: 1.2, ymin: -1.2, ymax: 1.2, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 60, 50, function (x, y) {
        var t = Math.max(0, Math.min(1, model.score({ x: x, y: y })));
        return 'rgba(' + Math.round(74 + 165 * t) + ',' + Math.round(168 - 68 * t) + ',' + Math.round(224 - 110 * t) + ',0.30)';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.3);
      // منحنى الخطأ
      ctx.save(); ctx.translate(W * 0.64, 0);
      var f2 = M.plot.frame(ctx, W * 0.36, H, { pad: { l: 32, r: 12, t: 24, b: 26 }, xmin: 0, xmax: errs.length, ymin: 0, ymax: 0.6,
        xlabel: api.t('جولة', 'round'), ylabel: api.t('خطأ', 'error') });
      M.plot.line(ctx, f2, errs.map(function (v, i) { return [i + 1, v]; }), '#f7b23f', 2);
      M.plot.label(ctx, 32, 14, api.t('الخطأ عبر الجولات', 'error by round'), 'rgba(180,200,220,0.85)');
      ctx.restore();
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التعزيز بيبني نموذجًا قويًا من نماذج ضعيفة، بشرط أن كل واحد يشتغل على خطأ اللي قبله. ولهذا هو الأقوى في البيانات الجدولية، وأكتر واحد محتاج ضبط (جولات، خطوة، عمق) عشان ما يحفظش.',
      '<b>Takeaway:</b> Boosting builds a strong model from weak ones, provided each works on the previous one’s error. That makes it the strongest option on tabular data and the one that most needs tuning (rounds, step, depth) to avoid memorising.'));
  }
});
