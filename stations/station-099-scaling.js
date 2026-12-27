LAB.define({
  // المحطة 99 — قانون القياس: الخطأ ينزل مع حجم بيانات التدريب بقوة سالبة.
  id: 'scaling-laws', num: 99, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 4v16h18"/><path d="M6 8c4 1 8 5 13 12" opacity=".8"/><circle cx="9" cy="10" r="1.6"/><circle cx="13" cy="13.5" r="1.6"/><circle cx="17" cy="17.5" r="1.6"/></svg>',
  title: { ar: 'قانون القياس: البيانات مقابل الخطأ', en: 'Scaling law: data against error' },
  subtitle: { ar: 'خط مستقيم على مقياس لوغاريتمي', en: 'A straight line on a log-log plot' },
  card: { ar: 'الخطأ الفعلي لكل حجم بيانات، والملاءمة اللي بتتوقّع الباقي.', en: 'Measured error per data size and the fit that predicts the rest.' },
  fact: {
    ar: 'دالة هدف sin(3x) مع ضجيج، ونموذج متعدد حدود من الدرجة 9 بيتلاءم بأصغر مربعات على عدد متغيّر من النقاط. الخطأ على مجموعة اختبار ثابتة بيتقاس فعليًا لكل حجم، وبعدين تُلاءم علاقة قوة E = a·D^(−b) بخط مستقيم على مقياس لوغاريتمي. مع 20 نقطة متعددة الحدود بتتذبذب والخطأ ضخم، ومع 1280 نقطة بينزل لتحت. المحور هنا البيانات؛ محور حجم النموذج محتاج تدريب أضخم من اللي ممكن في صفحة واحدة.',
    en: 'A target sin(3x) with noise, and a degree-9 polynomial fitted by least squares on a varying number of points. Error on a fixed test set is measured for each size, then a power relation E = a·D^(−b) is fitted as a straight line on a log-log plot. At 20 points the polynomial oscillates and error is huge; at 1280 it is far lower. The axis here is data; the model-size axis needs runs far larger than one page can hold.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ارفع الدرجة لـ13 — الخطأ عند البيانات القليلة بينفجر أكتر.',
    en: '<b>Try this:</b> raise the degree to 13: the error at small data explodes further.'
  },
  source: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (2020)؛ Hestness et al., Deep Learning Scaling is Predictable (2017)', url: 'https://arxiv.org/abs/1712.00409' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var rnd = M.rng(99), deg = 9;
    var sizes = [20, 40, 80, 160, 320, 640, 1280];
    function target(x) { return Math.sin(3 * x); }
    var pool = [], test = [];
    for (var i = 0; i < 3000; i++) { var x = -1.5 + 3 * rnd(); pool.push({ x: x, y: target(x) + M.gauss(rnd) * 0.15 }); }
    for (var j = 0; j < 800; j++) { var x2 = -1.5 + 3 * rnd(); test.push({ x: x2, y: target(x2) }); }
    var pts = [], fit = null;
    var mB = api.metric({ label: { ar: 'الأس b', en: 'Exponent b' } });
    var mBest = api.metric({ label: { ar: 'أقل خطأ', en: 'Lowest error' } });
    var mFirst = api.metric({ label: { ar: 'خطأ عند 20 نقطة', en: 'Error at 20 points' } });
    var mDeg = api.metric({ label: { ar: 'الدرجة', en: 'Degree' } });

    api.ui.segmented(api.panel, { label: { ar: 'درجة متعددة الحدود', en: 'Polynomial degree' }, value: 9,
      options: [{ label: { ar: '5', en: '5' }, value: 5 }, { label: { ar: '9', en: '9' }, value: 9 }, { label: { ar: '13', en: '13' }, value: 13 }],
      onchange: function (v) { deg = v; run(); } });

    function run() {
      pts = sizes.map(function (D) {
        var f = M.polyfit(pool.slice(0, D), deg);
        var s = 0;
        test.forEach(function (p) { var e = f.predict(p.x) - p.y; s += e * e; });
        return { D: D, err: s / test.length };
      });
      var xs = pts.map(function (p) { return Math.log10(p.D); }), ys = pts.map(function (p) { return Math.log10(Math.max(1e-9, p.err)); });
      var mx = xs.reduce(function (a, b) { return a + b; }, 0) / xs.length, my = ys.reduce(function (a, b) { return a + b; }, 0) / ys.length;
      var num = 0, den = 0;
      for (var k = 0; k < xs.length; k++) { num += (xs[k] - mx) * (ys[k] - my); den += (xs[k] - mx) * (xs[k] - mx); }
      var slope = den ? num / den : 0, inter = my - slope * mx;
      fit = { b: -slope, a: Math.pow(10, inter) };
      var best = pts[pts.length - 1];
      mB.set(fit.b.toFixed(3)); mBest.set(best.err.toExponential(1));
      mFirst.set(pts[0].err.toFixed(3)); mDeg.set(String(deg));
      mB.tone(fit.b > 0.2 ? '#5bd97a' : '#f7b23f');
      draw();
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!pts.length) return;
      var lx = pts.map(function (p) { return Math.log10(p.D); });
      var ly = pts.map(function (p) { return Math.log10(Math.max(1e-9, p.err)); });
      var xmin = Math.min.apply(null, lx) - 0.08, xmax = Math.max.apply(null, lx) + 0.12;
      var ymin = Math.min.apply(null, ly) - 0.3, ymax = Math.max.apply(null, ly) + 0.3;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 60, r: 26, t: 36, b: 46 }, xmin: xmin, xmax: xmax, ymin: ymin, ymax: ymax });
      var l0 = Math.log10(fit.a);
      M.plot.line(ctx, f, [[xmin, l0 - fit.b * xmin], [xmax, l0 - fit.b * xmax]], '#f7b23f', 2, [6, 5]);
      pts.forEach(function (p) {
        var px = f.x(Math.log10(p.D)), py = f.y(Math.log10(Math.max(1e-9, p.err)));
        ctx.fillStyle = '#37d6c2'; ctx.beginPath(); ctx.arc(px, py, 4.5, 0, 7); ctx.fill();
        M.plot.label(ctx, px, py - 11, p.D, 'rgba(200,220,240,0.9)', 'center', 9, 600);
      });
      M.plot.label(ctx, W / 2, H - 12, api.t('لوغاريتم عدد نقاط التدريب', 'log training points'), 'rgba(160,185,215,0.85)', 'center', 9);
      M.plot.label(ctx, 16, 24, api.t('لوغاريتم الخطأ', 'log error'), 'rgba(160,185,215,0.85)', 'left', 9);
      M.plot.label(ctx, W - 24, 24, api.t('E = ', 'E = ') + fit.a.toExponential(1) + ' · D^(−' + fit.b.toFixed(2) + ')', '#f7b23f', 'right', 10, 700);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الخطأ بينزل مع البيانات بقوة سالبة، والنزول ده بيتقاس مش بيتخمّن. القانون بيوصف الاتجاه في النطاق اللي قِسته، والتوقّع برّاه تخمين ممدود؛ والميل بيتغيّر مع النموذج والمهمة، مش ثابت لكل حاجة.',
      '<b>Takeaway:</b> Error falls with data along a negative power, and that fall is measured rather than assumed. The law describes the trend inside the range you measured, extrapolation beyond it is an extended guess, and the slope moves with the model and the task.'));
  }
});
