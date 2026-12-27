LAB.define({
  // المحطة 8 — L1 و L2: نفس كثيرة الحدود عالية الدرجة مع عقوبة على الأوزان.
  // التدريب نزول تدرّج حقيقي على معاملات كثيرة الحدود + الحد الجزائي.
  id: 'regularization', num: 8, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20h16M4 20V4"/><path d="M6 17c2 0 3-6 6-6s4 5 6 4"/><path d="M6 7h4"/></svg>',
  title: { ar: 'التنظيم L1 و L2: عقوبة على الأوزان الكبيرة', en: 'L1 and L2 regularization: taxing big weights' },
  subtitle: { ar: 'منع الحفظ', en: 'Against memorising' },
  card: { ar: 'نفس الدرجة العالية، لكن العقوبة بتمنع المعاملات من الانفجار — و L1 بيصفّر بعضها.', en: 'Same high degree, but a penalty stops coefficients exploding. L1 zeroes some of them out.' },
  fact: {
    ar: 'التنظيم بيضيف للخسارة حدًّا على حجم الأوزان: L2 = λΣw² و L1 = λΣ|w|. النتيجة: النموذج بيفضّل أوزان صغيرة، فالمنحنى بيبقى أنعم. L1 عنده خاصية إضافية: بيقدر يخلّي وزن صفر بالظبط، فيعمل اختيار للميزات. λ هي قوة العقوبة، وزيادتها بتبسّط النموذج.',
    en: 'Regularisation adds a term to the loss on weight size: L2 = λΣw² and L1 = λΣ|w|. The model then prefers small weights, so the curve stays smooth. L1 has an extra property: it can drive a weight exactly to zero, which is feature selection. λ is the penalty strength; raising it simplifies the model.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اختار L1 وارفع λ لـ 0.1 — شوف أعمدة المعاملات بتختفي.',
    en: '<b>Try this:</b> pick L1 and raise λ to 0.1: watch coefficient bars vanish.'
  },
  source: { label: 'Tibshirani, Regression shrinkage and selection via the lasso (JRSS-B 1996)', url: 'https://doi.org/10.1111/j.2517-6161.1996.tb02080.x' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var all = M.data.wave(60, 0.2, M.rng(15));
    var sp = M.split(all, 0.7, 3);
    var train = sp.train, test = sp.test;
    var deg = 9, lambda = 0.01, kind = 'l2';
    var coef = null;

    var mTr = api.metric({ label: { ar: 'خطأ التدريب', en: 'Train MSE' } });
    var mTe = api.metric({ label: { ar: 'خطأ الاختبار', en: 'Test MSE' } });
    var mNz = api.metric({ label: { ar: 'أوزان غير صفرية', en: 'Non-zero weights' } });
    var mL1 = api.metric({ label: { ar: 'مجموع |w|', en: 'Σ|w|' } });

    api.ui.segmented(api.panel, {
      label: { ar: 'نوع العقوبة', en: 'Penalty type' }, value: 'l2',
      options: [{ value: 'none', label: { ar: 'بدون', en: 'None' } }, { value: 'l2', label: { ar: 'L2', en: 'L2' } }, { value: 'l1', label: { ar: 'L1', en: 'L1' } }],
      onchange: function (v) { kind = v; fit(); }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'قوة العقوبة λ', en: 'Penalty strength λ' }, min: 0, max: 0.5, step: 0.005, value: lambda,
      format: function (v) { return v.toFixed(3); }, oninput: function (v) { lambda = v; fit(); }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'درجة كثيرة الحدود', en: 'Polynomial degree' }, min: 3, max: 9, step: 1, value: deg,
      oninput: function (v) { deg = v; fit(); }
    });

    // نزول تدرّج على المعاملات: خطأ المربعات + حد العقوبة.
    //   L2: ∂/∂w = 2λw    L1: ∂/∂w = λ·sign(w)   (نستخدمه مع تقريب تحت-التدرّج)
    function fit() {
      var n = deg + 1, w = new Array(n).fill(0), lr = 0.08;
      for (var it = 0; it < 1500; it++) {
        var g = new Array(n).fill(0);
        for (var i = 0; i < train.length; i++) {
          var p = train[i], pw = 1, yh = 0, pows = [];
          for (var j = 0; j < n; j++) { pows.push(pw); yh += w[j] * pw; pw *= p.x; }
          var e = yh - p.y;
          for (var j2 = 0; j2 < n; j2++) g[j2] += 2 * e * pows[j2] / train.length;
        }
        for (var j3 = 0; j3 < n; j3++) {
          if (kind === 'l2') g[j3] += 2 * lambda * w[j3];
          else if (kind === 'l1') g[j3] += lambda * (w[j3] > 0 ? 1 : w[j3] < 0 ? -1 : 0);
          w[j3] -= lr * g[j3];
        }
      }
      coef = w;
      function mse(set) {
        var s = 0;
        set.forEach(function (p) { var yh = 0, pw = 1; for (var j = 0; j < coef.length; j++) { yh += coef[j] * pw; pw *= p.x; } var d = yh - p.y; s += d * d; });
        return s / Math.max(1, set.length);
      }
      var tr = mse(train), te = mse(test);
      mTr.set(api.fmt(tr, 4)); mTe.set(api.fmt(te, 4)); mTe.tone(te > 0.25 ? '#ef6472' : '#5bd97a');
      mNz.set(String(coef.filter(function (v) { return Math.abs(v) > 1e-3; }).length));
      mL1.set(api.fmt(coef.reduce(function (a, v) { return a + Math.abs(v); }, 0), 3));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.6, H, { xmin: -1.1, xmax: 1.1, ymin: -1.3, ymax: 1.3, xlabel: 'x', ylabel: 'y' });
      var truth = [], curve = [];
      for (var i = 0; i <= 120; i++) { var x = -1.1 + 2.2 * i / 120; truth.push([x, Math.sin(x * Math.PI * 1.6) * 0.7]); }
      for (var j = 0; j <= 220; j++) {
        var xx = -1.1 + 2.2 * j / 220, yh = 0, pw = 1;
        for (var k = 0; k < coef.length; k++) { yh += coef[k] * pw; pw *= xx; }
        if (isFinite(yh) && Math.abs(yh) < 2.6) curve.push([xx, yh]);
      }
      M.plot.line(ctx, f, truth, 'rgba(147,166,192,0.45)', 1.2, [5, 5]);
      M.plot.line(ctx, f, curve, '#37d6c2', 2.2);
      M.plot.dots(ctx, f, train.map(function (p) { return [p.x, p.y]; }), '#5bd97a', 2.6);
      M.plot.dots(ctx, f, test.map(function (p) { return [p.x, p.y]; }), '#f7b23f', 3);
      // أعمدة المعاملات: من الأس الأكبر للأصغر
      ctx.save(); ctx.translate(W * 0.62, 0);
      var f2 = M.plot.frame(ctx, W * 0.38, H, { pad: { l: 26, r: 12, t: 26, b: 26 }, xmin: 0, xmax: coef.length,
        ymin: -1.6, ymax: 1.6, xlabel: api.t('أس المعامل', 'coefficient power'), grid: false });
      coef.forEach(function (v, i) {
        var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.2) / coef.length;
        var x1 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.8) / coef.length;
        ctx.fillStyle = Math.abs(v) < 1e-3 ? 'rgba(120,140,165,0.25)' : v > 0 ? '#4aa8e0' : '#ef6472';
        var yTop = Math.min(f2.y(v), f2.y(0)), hgt = Math.abs(f2.y(v) - f2.y(0));
        ctx.fillRect(x0, yTop, x1 - x0, Math.max(1, hgt));
      });
      M.plot.label(ctx, 26, 16, api.t('الأوزان', 'weights'), 'rgba(180,200,220,0.85)');
      ctx.restore();
    }

    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> العقوبة مش بتمنع النموذج من التعلّم، هي بتخلّيه يفضّل الحل الأبسط لما البيانات مش كفاية. L2 بيصغّر كل الأوزان، و L1 بيقتل بعضها تمامًا — وده الفرق العملي بينهم.',
      '<b>Takeaway:</b> The penalty does not stop learning; it makes the model prefer the simpler answer when data is thin. L2 shrinks all weights, L1 kills some outright, and that is the practical difference.'));
    st.paint(fit);
    fit();
  }
});
