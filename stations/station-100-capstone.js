LAB.define({
  // المحطة 100 — خط الأنابيب الكامل: بيانات، تدريب، معايرة، حدّ، تقييم، تقرير.
  id: 'capstone', num: 100, category: 'safety',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 6h6M4 12h10M4 18h4"/><circle cx="17" cy="6" r="2"/><circle cx="19" cy="12" r="2"/><circle cx="15" cy="18" r="2"/><path d="M10 6h5M14 12h3M8 18h5" opacity=".6"/></svg>',
  title: { ar: 'خط الأنابيب الكامل: من البيانات للتقرير', en: 'The whole pipeline: data to report' },
  subtitle: { ar: 'ست مراحل، وكل رقم محسوب', en: 'Six stages, every number computed' },
  card: { ar: 'شغّل المراحل واحدة واحدة وشوف التقرير النهائي.', en: 'Run the stages one by one and read the final report.' },
  fact: {
    ar: 'خط أنابيب حقيقي على بيانات غير متوازنة (10% موجبة): تقسيم، تدريب لوجستي، معايرة بدرجة حرارة على مجموعة تحقق، اختيار حدّ القرار بتكلفة محددة، ثم تقييم نهائي على مجموعة اختبار مشوفتش قبل كده. التقرير بيجمع الدقة والاستدعاء وECE قبل وبعد المعايرة — وكل رقم محسوب في الصفحة من البداية للنهاية.',
    en: 'A real pipeline on imbalanced data (10% positives): split, logistic training, temperature calibration on a validation set, threshold chosen by a stated cost, then a final evaluation on a test set never seen before. The report gathers accuracy, recall and ECE before and after calibration, with every number computed in the page end to end.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> غيّر نسبة التكلفة قبل المرحلة الرابعة — الحدّ بيتغيّر والنتيجة معاه.',
    en: '<b>Try this:</b> change the cost ratio before stage four: the threshold and the result move with it.'
  },
  source: { label: 'Guo et al., On Calibration of Modern Neural Networks (ICML 2017)؛ Sculley et al., Hidden Technical Debt in ML Systems (NeurIPS 2015)', url: 'https://arxiv.org/abs/1706.04599' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.62 });
    var rnd = M.rng(100), cost = 10, stage = 0;
    function make(n, prev) {
      var out = [];
      for (var i = 0; i < n; i++) {
        var y = rnd() < prev ? 1 : 0;
        out.push({ x: [y ? 0.8 : -0.8 + M.gauss(rnd) * 1.4, M.gauss(rnd) * 1.2], y: y });
      }
      return out;
    }
    var all = make(2400, 0.10);
    var trainSet = all.slice(0, 1400), valSet = all.slice(1400, 1900), testSet = all.slice(1900);
    var w = [0, 0], b = 0, T = 1, thr = 0.5, report = null;

    var mStage = api.metric({ label: { ar: 'المرحلة', en: 'Stage' } });
    var mTrain = api.metric({ label: { ar: 'دقة التدريب', en: 'Train accuracy' } });
    var mT = api.metric({ label: { ar: 'درجة الحرارة', en: 'Temperature' } });
    var mThr = api.metric({ label: { ar: 'الحدّ', en: 'Threshold' } });

    api.ui.slider(api.panel, { label: { ar: 'تكلفة التفويت (إنذار = 1)', en: 'Cost of a miss (alarm = 1)' }, min: 1, max: 40, step: 1, value: cost,
      format: function (v) { return '×' + v; }, oninput: function (v) { cost = v; if (stage >= 4) { stage = 4; advance(); } else draw(); } });
    api.ui.button(api.panel, { label: { ar: 'المرحلة التالية', en: 'Next stage' }, onclick: function () { advance(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة من الأول', en: 'Start over' }, ghost: true, onclick: function () { reset(); } });

    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    function raw(p) { return sig(w[0] * p.x[0] + w[1] * p.x[1] + b); }
    function cal(p) { return sig((w[0] * p.x[0] + w[1] * p.x[1] + b) / T); }
    function ece(set, fn) {
      var bins = [];
      for (var i = 0; i < 10; i++) bins.push({ n: 0, conf: 0, hit: 0 });
      set.forEach(function (p) {
        var s = fn(p), pred = s >= 0.5 ? 1 : 0, conf = Math.max(s, 1 - s);
        var k = Math.min(9, Math.floor(conf * 10));
        bins[k].n++; bins[k].conf += conf; bins[k].hit += (pred === p.y ? 1 : 0);
      });
      var total = set.length, e = 0;
      bins.forEach(function (bn) { if (bn.n) e += (bn.n / total) * Math.abs(bn.conf / bn.n - bn.hit / bn.n); });
      return e;
    }
    function reset() {
      stage = 0; report = null; w = [0, 0]; b = 0; T = 1; thr = 0.5;
      mStage.set('0 / 6'); mTrain.set('-'); mT.set('-'); mThr.set('-');
      draw();
    }
    function advance() {
      stage++;
      if (stage === 2) {
        for (var ep = 0; ep < 1200; ep++) {
          var p = trainSet[Math.floor(rnd() * trainSet.length)], e = raw(p) - p.y;
          w[0] -= 0.4 * e * p.x[0]; w[1] -= 0.4 * e * p.x[1]; b -= 0.4 * e;
        }
        var ok = trainSet.filter(function (p) { return (raw(p) >= 0.5 ? 1 : 0) === p.y; }).length;
        mTrain.set(Math.round(100 * ok / trainSet.length) + '%');
      }
      if (stage === 3) {
        var best = 1e9;
        for (var t = 0.4; t <= 4; t += 0.05) {
          var s = 0;
          valSet.forEach(function (p) {
            var z = (w[0] * p.x[0] + w[1] * p.x[1] + b) / t, pr = sig(z);
            s -= Math.log(Math.max(1e-9, p.y ? pr : 1 - pr));
          });
          if (s < best) { best = s; T = t; }
        }
        mT.set(T.toFixed(2));
      }
      if (stage === 4) {
        var bestC = 1e9;
        for (var q = 0.02; q <= 0.98; q += 0.01) {
          var miss = 0, fa = 0;
          valSet.forEach(function (p) {
            var pred = cal(p) >= q ? 1 : 0;
            if (p.y === 1 && !pred) miss++; else if (p.y === 0 && pred) fa++;
          });
          var c = cost * miss + fa;
          if (c < bestC) { bestC = c; thr = q; }
        }
        mThr.set(thr.toFixed(2));
      }
      if (stage === 5) {
        var tp = 0, fp = 0, tn = 0, fn = 0;
        testSet.forEach(function (p) {
          var pred = cal(p) >= thr ? 1 : 0;
          if (p.y === 1 && pred) tp++; else if (p.y === 1) fn++; else if (pred) fp++; else tn++;
        });
        report = {
          acc: (tp + tn) / testSet.length, prec: tp + fp ? tp / (tp + fp) : 0, rec: tp + fn ? tp / (tp + fn) : 0,
          fpr: fp + tn ? fp / (fp + tn) : 0, eceRaw: ece(testSet, raw), eceCal: ece(testSet, cal),
          tp: tp, fp: fp, tn: tn, fn: fn, prev: testSet.filter(function (p) { return p.y === 1; }).length / testSet.length
        };
      }
      if (stage > 6) stage = 6;
      mStage.set(stage + ' / 6');
      draw();
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var stages = [
        { ar: 'بيانات وتقسيم', en: 'data and split', detail: api.t('2400 صف · تدريب 1400 · تحقق 500 · اختبار 500', '2400 rows · 1400 train · 500 val · 500 test') },
        { ar: 'تدريب النموذج', en: 'train the model', detail: api.t('لوجستي على ميزتين', 'logistic on two features') },
        { ar: 'معايرة', en: 'calibration', detail: api.t('درجة حرارة على التحقق', 'temperature on validation') },
        { ar: 'حدّ القرار', en: 'threshold', detail: api.t('تكلفة ×' + cost + ' للتفويت', 'miss costs ×' + cost) },
        { ar: 'تقييم على الاختبار', en: 'test evaluation', detail: api.t('مجموعة مشوفتش في التدريب', 'set never used in training') },
        { ar: 'تقرير', en: 'report', detail: api.t('الأرقام كلها محسوبة', 'every number computed') }
      ];
      var y0 = 26, rowH = 40;
      stages.forEach(function (s, i) {
        var done = stage > i, active = stage === i + 1;
        var y = y0 + i * rowH;
        ctx.fillStyle = active ? 'rgba(247,178,63,0.12)' : done ? 'rgba(55,214,194,0.08)' : 'rgba(255,255,255,0.02)';
        ctx.fillRect(16, y, W - 32, rowH - 6);
        M.plot.label(ctx, 28, y + 20, (i + 1) + '. ' + api.pick(s), done ? '#37d6c2' : active ? '#f7b23f' : 'rgba(170,190,215,0.8)', 'left', 11, done || active ? 700 : 500);
        M.plot.label(ctx, 250, y + 20, s.detail, 'rgba(160,185,215,0.8)', 'left', 9);
        M.plot.label(ctx, W - 28, y + 20, done ? '✓' : active ? '…' : '', done ? '#37d6c2' : '#f7b23f', 'right', 12, 800);
      });
      if (report) {
        var ry = y0 + 6 * rowH + 16;
        M.plot.label(ctx, 20, ry, api.t('التقرير النهائي', 'final report'), '#f7b23f', 'left', 11, 800);
        var rows = [
          [api.t('نسبة الحالات في الاختبار', 'test base rate'), Math.round(report.prev * 100) + '%'],
          [api.t('الدقة', 'accuracy'), (report.acc * 100).toFixed(1) + '%'],
          [api.t('الاستدعاء', 'recall'), (report.rec * 100).toFixed(1) + '%'],
          [api.t('الدقة الموجبة', 'precision'), (report.prec * 100).toFixed(1) + '%'],
          [api.t('إنذار كاذب', 'false-positive rate'), (report.fpr * 100).toFixed(1) + '%'],
          [api.t('ECE قبل المعايرة', 'ECE before'), report.eceRaw.toFixed(3)],
          [api.t('ECE بعد المعايرة', 'ECE after'), report.eceCal.toFixed(3)]
        ];
        rows.forEach(function (r, i) {
          var col = i % 2, row = Math.floor(i / 2);
          var x = 20 + col * (W / 2 - 10), y = ry + 22 + row * 20;
          M.plot.label(ctx, x, y, r[0], 'rgba(180,200,220,0.9)', 'left', 9);
          M.plot.label(ctx, x + W / 2 - 40, y, r[1], '#e8f2ff', 'right', 10, 700);
        });
      }
    }
    st.paint(draw); reset(); advance(); advance(); advance(); advance(); advance();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> القيمة كلها في الترتيب: التقسيم قبل أي اختيار، والمعايرة على التحقق مش على الاختبار، والحدّ من التكلفة المعلنة. الخطوة الأخيرة اللي بيفوتها كتير: تقرير بأرقام محسوبة وقابل للتكرار، مش شاشة أرقام بلا مصدر.',
      '<b>Takeaway:</b> The value is in the order: split before any choice, calibrate on validation rather than test, and take the threshold from a stated cost. The last step many skip is a report of computed, reproducible numbers instead of a screen of unsourced figures.'));
  }
});
