LAB.define({
  // المحطة 10 — ROC و AUC: نمرّر العتبة على كل الدرجات ونرسم مسار (FPR,TPR).
  // المنحنى والمساحة محسوبان من نفس درجات النموذج المدرّب.
  id: 'roc-auc', num: 10, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20V4M4 20h16"/><path d="M4 20c6 0 8-12 16-15"/></svg>',
  title: { ar: 'ROC و AUC: جودة الترتيب مش العتبة', en: 'ROC and AUC: ranking quality, not a threshold' },
  subtitle: { ar: 'منحنى ومقياس', en: 'One curve, one number' },
  card: { ar: 'المنحنى بيوضّح المقايضة بين الإنذار الكاذب والاستدعاء، والمساحة تحتيه رقم واحد ليها.', en: 'The curve shows the trade between false alarms and recall; the area under it is one number for that trade.' },
  fact: {
    ar: 'ROC بيرتّب كل الحالات حسب درجة النموذج وبيحسب عند كل عتبة: نسبة الموجب اللي اصطدناه (TPR) مقابل نسبة السالب اللي اتقال عليه موجب بالغلط (FPR). AUC = احتمال أن حالة موجبة عشوائية تاخد درجة أعلى من سالبة عشوائية. 0.5 تخمين، و1 ترتيب مثالي.',
    en: 'ROC sorts every case by the model’s score and, at each threshold, plots the share of positives caught (TPR) against the share of negatives wrongly flagged (FPR). AUC is the chance a random positive scores above a random negative: 0.5 is guessing, 1 is perfect ranking.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شوف المنحنى وهو بيقرب من القطر — ده نموذج بيخمّن. أرقام الـ AUC بتقول نفس الحكاية.',
    en: '<b>Try this:</b> watch the curve hug the diagonal: that model is guessing, and the AUC number says the same.'
  },
  source: { label: 'Fawcett, An introduction to ROC analysis (Pattern Recognition Letters 2006)', url: 'https://doi.org/10.1016/j.patrec.2005.10.010' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.62 });
    var rnd = M.rng(88);
    var data = [];
    for (var i = 0; i < 200; i++) {
      var pos = i % 2 === 0;
      data.push({ x: M.gauss(rnd) + (pos ? 0.9 : 0), y: M.gauss(rnd) + (pos ? 0.6 : -0.2), c: pos ? 1 : 0 });
    }
    var net = M.MLP([2, 8, 2], { act: 'tanh', seed: 3 });
    var sep = 1;
    function train(epochs) {
      net = M.MLP([2, 8, 2], { act: 'tanh', seed: 3 });
      for (var e = 0; e < epochs; e++) data.forEach(function (p) {
        var t = [p.c ? 0 : 1, p.c ? 1 : 0];
        net.backward([p.x * sep, p.y * sep], t, 0.07, 0.9);
      });
    }
    var roc = null, thr = 0.5;

    var mAuc = api.metric({ label: { ar: 'AUC', en: 'AUC' } });
    var mTpr = api.metric({ label: { ar: 'TPR عند العتبة', en: 'TPR at threshold' } });
    var mFpr = api.metric({ label: { ar: 'FPR عند العتبة', en: 'FPR at threshold' } });
    var mVerdict = api.metric({ label: { ar: 'التقييم', en: 'Reading' } });

    api.ui.slider(api.panel, {
      label: { ar: 'قوة الإشارة في البيانات', en: 'Signal strength in data' }, min: 0.2, max: 2, step: 0.05, value: 1,
      format: function (v) { return v.toFixed(2); },
      oninput: function (v) { sep = v; recompute(); }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'عتبة القرار', en: 'Decision threshold' }, min: 0.02, max: 0.98, step: 0.01, value: thr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { thr = v; refresh(); }
    });

    function score(p) { return net.forward([p.x * sep, p.y * sep])[1]; }
    function recompute() { train(60); roc = M.roc(data, score, 50); refresh(); }

    function refresh() {
      var cm = M.confusion(data, function (p) { return score(p) >= thr; });
      var met = M.metrics(cm);
      mAuc.set(roc.auc.toFixed(3));
      mTpr.set(api.fmt(met.tpr * 100, 1), '%'); mFpr.set(api.fmt(met.fpr * 100, 1), '%');
      var v = roc.auc > 0.9 ? api.t('ممتاز', 'excellent') : roc.auc > 0.75 ? api.t('جيد', 'good') : roc.auc > 0.6 ? api.t('ضعيف', 'weak') : api.t('تخمين', 'guessing');
      mVerdict.set(v);
      mVerdict.tone(roc.auc > 0.9 ? '#5bd97a' : roc.auc > 0.75 ? '#37d6c2' : roc.auc > 0.6 ? '#f7b23f' : '#ef6472');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { pad: { l: 44, r: 20, t: 24, b: 34 }, xmin: 0, xmax: 1, ymin: 0, ymax: 1,
        xlabel: api.t('FPR — إنذار كاذب', 'FPR — false alarm rate'), ylabel: api.t('TPR — استدعاء', 'TPR — recall') });
      // القطر = تخمين عشوائي
      M.plot.line(ctx, f, [[0, 0], [1, 1]], 'rgba(147,166,192,0.45)', 1.2, [5, 5]);
      // المساحة تحت المنحنى ملوّنة
      ctx.save(); ctx.beginPath();
      ctx.moveTo(f.x(0), f.y(0));
      roc.curve.forEach(function (p) { ctx.lineTo(f.x(p.fpr), f.y(p.tpr)); });
      ctx.lineTo(f.x(1), f.y(0)); ctx.closePath();
      ctx.fillStyle = 'rgba(55,214,194,0.16)'; ctx.fill();
      ctx.restore();
      M.plot.line(ctx, f, roc.curve.map(function (p) { return [p.fpr, p.tpr]; }), '#37d6c2', 2.4);
      // موضع العتبة الحالية
      var cm = M.confusion(data, function (p) { return score(p) >= thr; });
      var met = M.metrics(cm);
      M.plot.dots(ctx, f, [[met.fpr, met.tpr]], '#f7b23f', 5);
      M.plot.label(ctx, f.x(met.fpr) + 8, f.y(met.tpr) - 8, 'thr ' + thr.toFixed(2), '#f7b23f');
      M.plot.label(ctx, f.x(0.55), f.y(0.14), 'AUC ' + roc.auc.toFixed(3), '#37d6c2', 'center', 16, 800);
    }

    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> AUC بيقيس جودة الترتيب بغض النظر عن العتبة، ولهذا مناسب للمقارنة بين نماذج قبل ما تقرر العتبة. لكنه مش بيقول حاجة عن التكلفة: نموذج AUC عالي لسه ممكن يكون كارثة لو العتبة غلط في التطبيق.',
      '<b>Takeaway:</b> AUC measures ranking quality independent of any threshold, which makes it useful for comparing models before choosing one. It says nothing about cost: a high-AUC model can still be a disaster at the wrong threshold in production.'));
    st.paint(function () { refresh(); });
    recompute();
  }
});
