LAB.define({
  // المحطة 87 — توصيات بعوامل كامنة: تحليل مصفوفة بتدرّج حقيقي على التقييمات الموجودة.
  id: 'recommender', num: 87, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16" opacity=".5"/><path d="M13 13l2 4 2-4" opacity=".8"/></svg>',
  title: { ar: 'التوصيات: عوامل كامنة', en: 'Recommendations: latent factors' },
  subtitle: { ar: 'تحليل مصفوفة بالتقييمات', en: 'Matrix factorisation on ratings' },
  card: { ar: 'كل مستخدم وكل منتج بيتحوّل لمتجه صغير، والتقييم المتوقع = حاصل ضربهما.', en: 'Each user and item becomes a small vector; the predicted rating is their product.' },
  fact: {
    ar: 'المصفوفة فيها فراغات كثيرة (مستخدم لم يقيّم منتجًا). بنفترض إن كل مستخدم وكل منتج ليهم متجه بعوامل k، والتقييم المتوقع = μ + b_u + b_i + p_u·q_i. التدريب بيقلل الخطأ على التقييمات المعروفة فقط، والاختبار على تقييمات محجوزة. زيادة k بتقلل خطأ التدريب وبتزوّد خطر الحفظ.',
    en: 'The matrix is mostly empty. Each user and item gets a vector of k factors, and the predicted rating is μ + b_u + b_i + p_u·q_i. Training reduces error on known ratings only, and the held-out ratings are the test. Larger k lowers training error and raises the risk of memorising.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> k = 1 ثم 8 — خطأ الاختبار بيقل ثم يبدأ يثبت أو يسوء.',
    en: '<b>Try this:</b> k = 1 then 8: test error falls, then flattens or worsens.'
  },
  source: { label: 'Koren, Bell & Volinsky, Matrix Factorization Techniques for Recommender Systems (IEEE Computer, 2009)', url: 'https://ieeexplore.ieee.org/document/5197422' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var k = 3, epochs = 40, reg = 0.05, lr = 0.02;
    var rnd = M.rng(131);
    var nU = 8, nI = 10;
    // بيانات حقيقية: مستخدمون لهم أذواق كامنة، والتقييمات مولّدة منها
    var P = [], Q = [];
    for (var u = 0; u < nU; u++) P.push(M.randn(3, rnd, 0.7));
    for (var i = 0; i < nI; i++) Q.push(M.randn(3, rnd, 0.7));
    var obs = [], test = [];
    for (var u2 = 0; u2 < nU; u2++) for (var i2 = 0; i2 < nI; i2++) {
      var dot = 0; for (var f = 0; f < 3; f++) dot += P[u2][f] * Q[i2][f];
      var r = Math.max(1, Math.min(5, 3 + dot + M.gauss(rnd) * 0.4));
      if (rnd() < 0.65) obs.push({ u: u2, i: i2, r: r }); else test.push({ u: u2, i: i2, r: r });
    }
    var mu = obs.reduce(function (a, o) { return a + o.r; }, 0) / obs.length;

    var mTrain = api.metric({ label: { ar: 'RMSE تدريب', en: 'Train RMSE' } });
    var mTest = api.metric({ label: { ar: 'RMSE اختبار', en: 'Test RMSE' } });
    var mObs = api.metric({ label: { ar: 'تقييمات معروفة', en: 'Known ratings' } });
    var mK = api.metric({ label: { ar: 'العوامل k', en: 'Factors k' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد العوامل k', en: 'Factors k' }, min: 1, max: 8, step: 1, value: k,
      oninput: function (v) { k = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'التنظيم λ', en: 'Regularisation λ' }, min: 0, max: 0.3, step: 0.01, value: reg, digits: 2,
      oninput: function (v) { reg = v; run(); } });

    var res;
    function run() {
      var pu = [], qi = [], bu = M.zeros(nU), bi = M.zeros(nI);
      for (var u = 0; u < nU; u++) pu.push(M.randn(k, rnd, 0.2));
      for (var i = 0; i < nI; i++) qi.push(M.randn(k, rnd, 0.2));
      var curve = [];
      for (var e = 0; e < epochs; e++) {
        M.shuffle(obs.slice(), rnd).forEach(function (o) {
          var pred = mu + bu[o.u] + bi[o.i];
          for (var f = 0; f < k; f++) pred += pu[o.u][f] * qi[o.i][f];
          var err = o.r - pred;
          bu[o.u] += lr * (err - reg * bu[o.u]);
          bi[o.i] += lr * (err - reg * bi[o.i]);
          for (var f2 = 0; f2 < k; f2++) {
            var puf = pu[o.u][f2], qif = qi[o.i][f2];
            pu[o.u][f2] += lr * (err * qif - reg * puf);
            qi[o.i][f2] += lr * (err * puf - reg * qif);
          }
        });
        if (e % 4 === 0) {
          var se = 0;
          obs.forEach(function (o) { var p = mu + bu[o.u] + bi[o.i]; for (var f3 = 0; f3 < k; f3++) p += pu[o.u][f3] * qi[o.i][f3]; se += Math.pow(o.r - p, 2); });
          curve.push([e, Math.sqrt(se / obs.length)]);
        }
      }
      function predict(o) { var p = mu + bu[o.u] + bi[o.i]; for (var f = 0; f < k; f++) p += pu[o.u][f] * qi[o.i][f]; return Math.max(1, Math.min(5, p)); }
      var seT = 0;
      obs.forEach(function (o) { seT += Math.pow(o.r - predict(o), 2); });
      var seH = 0;
      test.forEach(function (o) { seH += Math.pow(o.r - predict(o), 2); });
      res = { curve: curve, pred: predict, rmseT: Math.sqrt(seT / obs.length), rmseH: Math.sqrt(seH / Math.max(1, test.length)) };
      mTrain.set(res.rmseT.toFixed(3)); mTest.set(res.rmseH.toFixed(3));
      mObs.set(String(obs.length)); mK.set(String(k));
      mTest.tone(res.rmseH < 0.7 ? '#5bd97a' : res.rmseH < 1 ? '#f7b23f' : '#ef6472');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      // مصفوفة التقييمات المتوقعة
      var cell = Math.min(30, (W - 90) / nI, (H - 90) / nU);
      var ox = 56, oy = 34;
      for (var u = 0; u < nU; u++) for (var i = 0; i < nI; i++) {
        var known = obs.some(function (o) { return o.u === u && o.i === i; });
        var v = res.pred({ u: u, i: i });
        var t = (v - 1) / 4;
        ctx.fillStyle = 'rgba(' + Math.round(40 + 30 * t) + ',' + Math.round(70 + 140 * t) + ',' + Math.round(110 + 70 * t) + ',' + (known ? 0.95 : 0.45) + ')';
        ctx.fillRect(ox + i * cell, oy + u * cell, cell - 2, cell - 2);
        M.plot.label(ctx, ox + i * cell + cell / 2, oy + u * cell + cell / 2 + 3, v.toFixed(1), known ? '#04070d' : 'rgba(230,240,255,0.75)', 'center', 8, known ? 800 : 500);
      }
      M.plot.label(ctx, ox, oy - 8, api.t('تقييمات متوقعة · الغامق = معروف', 'predicted ratings · bold = known'), 'rgba(160,185,215,0.85)', 'left', 9);
      // منحنى الخطأ
      var f = M.plot.frame(ctx, W, H, { pad: { l: 48, r: 18, t: H * 0.66, b: 32 }, xmin: 0, xmax: epochs, ymin: 0,
        ymax: Math.max(1.2, res.curve[0][1] * 1.05), xlabel: api.t('حقبة', 'epoch'), ylabel: api.t('RMSE', 'RMSE') });
      M.plot.line(ctx, f, res.curve, '#37d6c2', 2);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> العوامل الكامنة بتلخّص الأذواق في أبعاد قليلة، والتوصية بتبقى ضرب داخلي. زيادة k بتزوّد القدرة على تمثيل التفاصيل — وفي نفس الوقت القدرة على حفظ الضوضاء، ولهذا التنظيم ومجموعة اختبار محجوزة ضروريين.',
      '<b>Takeaway:</b> Latent factors summarise taste in a few dimensions and a recommendation is a dot product. More factors mean more capacity to represent detail, and more capacity to memorise noise, which is why regularisation and a held-out set are essential.'));
  }
});
