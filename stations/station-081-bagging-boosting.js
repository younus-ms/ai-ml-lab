LAB.define({
  // المحطة 81 — Bagging مقابل Boosting على انحدار أحادي البعد: تقليل التباين مقابل تقليل الانحياز.
  // الحساب حقيقي: أشجار انحدار، متوسطات bootstrap، وتصحيح متتالٍ للبواقي.
  id: 'bagging-boosting', num: 81, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18V8M8 18V5M12 18v-6"/><path d="M16 18l4-9" opacity=".7"/><path d="M20 9l-2 6" opacity=".3"/></svg>',
  title: { ar: 'Bagging و Boosting: مشكلتان مختلفتان', en: 'Bagging and boosting: two different problems' },
  subtitle: { ar: 'تباين مقابل انحياز', en: 'Variance against bias' },
  card: { ar: 'Bagging بيقلل التباين بالمتوسط، وBoosting بيقلل الانحياز بالتصحيح المتتالي.', en: 'Bagging averages away variance; boosting corrects bias in sequence.' },
  fact: {
    ar: 'الشجرة الواحدة على بيانات noisy بتتغيّر شكلها مع كل عيّنة — ده تباين. Bagging بيدرّب شجرات على عيّنات bootstrap ويأخذ متوسطها فيقل التباين. Boosting بيبدأ من نموذج ضعيف وبيضيف شجرات على البواقي، فبيقلل الانحياز. هنا الاتنين على نفس البيانات ونفس نقاط الاختبار، والخطأ محسوب.',
    en: 'One tree on noisy data changes shape with every sample: that is variance. Bagging trains trees on bootstrap samples and averages them, cutting variance. Boosting starts from a weak model and adds trees on the residuals, cutting bias. Both run on the same data and the same test points, and the error is computed.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد الضوضاء — Bagging بيتحسّن أسرع؛ قلّلها — Boosting بيوصل لخطأ أقل.',
    en: '<b>Try this:</b> raise the noise: bagging improves faster. Lower it: boosting reaches lower error.'
  },
  source: { label: 'Friedman, Greedy Function Approximation: A Gradient Boosting Machine (2001)', url: 'https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var noise = 0.3, rounds = 20;
    var rnd = M.rng(83);
    function f(x) { return Math.sin(1.5 * x); }
    function gen(n) { var a = []; for (var i = 0; i < n; i++) { var x = -3 + 6 * rnd(); a.push({ x: x, y: 0, c: f(x) + M.gauss(rnd) * noise }); } return a; }
    var train, test, curves, fits;

    var mOne = api.metric({ label: { ar: 'خطأ شجرة واحدة', en: 'Single-tree MSE' } });
    var mBag = api.metric({ label: { ar: 'خطأ Bagging', en: 'Bagging MSE' } });
    var mBoost = api.metric({ label: { ar: 'خطأ Boosting', en: 'Boosting MSE' } });
    var mRounds = api.metric({ label: { ar: 'عدد النماذج', en: 'Models' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد النماذج', en: 'Number of models' }, min: 2, max: 40, step: 1, value: rounds,
      oninput: function (v) { rounds = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'ضوضاء البيانات', en: 'Data noise' }, min: 0.05, max: 0.6, step: 0.01, value: noise, digits: 2,
      oninput: function (v) { noise = v; run(); } });

    function mse(model) {
      var s = 0;
      test.forEach(function (p) { var d = model(p.x) - f(p.x); s += d * d; });
      return s / test.length;
    }

    function run() {
      train = gen(120); test = gen(200);
      var single = M.regTree(train, { maxDepth: 3 });
      var bagTrees = [], boostModels = [], boostF = null, F0 = 0;
      // Bagging: شجرات على عيّنات bootstrap
      var bagCurve = [], boostCurve = [];
      var bModels = [];
      for (var t = 0; t < rounds; t++) {
        var boot = [];
        for (var i = 0; i < train.length; i++) boot.push(train[Math.floor(rnd() * train.length)]);
        bModels.push(M.regTree(boot, { maxDepth: 3 }));
        var mm = bModels.slice();
        bagCurve.push([t + 1, mse(function (x) { var s = 0; for (var j = 0; j < mm.length; j++) s += mm[j].predict({ x: x, y: 0 }); return s / mm.length; })]);
      }
      // Boosting: تصحيح متتالٍ للبواقي
      F0 = train.reduce(function (s, p) { return s + p.c; }, 0) / train.length;
      var fs = train.map(function () { return F0; });
      var bst = [];
      for (var r = 0; r < rounds; r++) {
        var res = train.map(function (p, i) { return { x: p.x, y: 0, c: p.c - fs[i] }; });
        var tr = M.regTree(res, { maxDepth: 2 });
        bst.push(tr);
        for (var i2 = 0; i2 < train.length; i2++) fs[i2] += 0.3 * tr.predict({ x: train[i2].x, y: 0 });
        var mm2 = bst.slice();
        boostCurve.push([r + 1, mse(function (x) { var s = F0; for (var j = 0; j < mm2.length; j++) s += 0.3 * mm2[j].predict({ x: x, y: 0 }); return s; })]);
      }
      curves = { bag: bagCurve, boost: boostCurve };
      fits = {
        single: function (x) { return single.predict({ x: x, y: 0 }); },
        bag: function (x) { var s = 0; for (var j = 0; j < bModels.length; j++) s += bModels[j].predict({ x: x, y: 0 }); return s / bModels.length; },
        boost: function (x) { var s = F0; for (var j = 0; j < bst.length; j++) s += 0.3 * bst[j].predict({ x: x, y: 0 }); return s; }
      };
      var m1 = mse(fits.single);
      mOne.set(m1.toFixed(3)); mBag.set(bagCurve[bagCurve.length - 1][1].toFixed(3)); mBoost.set(boostCurve[boostCurve.length - 1][1].toFixed(3));
      mRounds.set(String(rounds));
      mBag.tone(bagCurve[bagCurve.length - 1][1] < m1 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!curves) return;
      // التركيبات
      var topH = H * 0.5;
      var fr = M.plot.frame(ctx, W, topH, { pad: { l: 40, r: 16, t: 24, b: 24 }, xmin: -3, xmax: 3, ymin: -2, ymax: 2, grid: false });
      M.plot.dots(ctx, { x: fr.x, y: fr.y }, train, 'rgba(180,200,220,0.5)', 2.2);
      var truth = [], l1 = [], l2 = [], l3 = [];
      for (var i = 0; i <= 120; i++) {
        var x = -3 + 6 * i / 120;
        truth.push([x, f(x)]); l1.push([x, fits.single(x)]); l2.push([x, fits.bag(x)]); l3.push([x, fits.boost(x)]);
      }
      M.plot.line(ctx, fr, truth, 'rgba(160,185,215,0.5)', 1.5, [4, 4]);
      M.plot.line(ctx, fr, l1, 'rgba(239,100,114,0.85)', 1.6);
      M.plot.line(ctx, fr, l2, '#37d6c2', 2);
      M.plot.line(ctx, fr, l3, '#f7b23f', 2);
      M.plot.label(ctx, W - 16, 16, api.t('متقطع: الحقيقة · أحمر: شجرة · تركوازي: Bagging · برتقالي: Boosting',
        'dashed: truth · red: single tree · teal: bagging · amber: boosting'), 'rgba(160,185,215,0.85)', 'right', 9);

      // منحنيات الخطأ
      var f2 = M.plot.frame(ctx, W, H, { pad: { l: 48, r: 18, t: H * 0.62, b: 34 }, xmin: 1, xmax: rounds, ymin: 0,
        ymax: Math.max(curves.bag[0][1], curves.boost[0][1]) * 1.05, xlabel: api.t('عدد النماذج', 'number of models'), ylabel: api.t('خطأ الاختبار', 'test MSE') });
      M.plot.line(ctx, f2, curves.bag, '#37d6c2', 2);
      M.plot.line(ctx, f2, curves.boost, '#f7b23f', 2);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الطريقتان بتجمعان نماذج لأسباب مختلفة: Bagging بيقلل التباين (بيانات noisy، نماذج عميقة) وBoosting بيقلل الانحياز (نماذج ضعيفة متتالية). القرار بيبدأ من سؤال: المشكلة تباين أم انحياز؟',
      '<b>Takeaway:</b> Both combine models for different reasons: bagging cuts variance (noisy data, deep models) and boosting cuts bias (weak models in sequence). The choice starts from one question: is the problem variance or bias?'));
  }
});
