LAB.define({
  // المحطة 63 — المعايرة: هل «ثقة 80%» معناها فعلًا 80% صح؟
  // مصنّف لوجستيكي حقيقي على بيانات ثنائية، ثم معايرة حرارية على مجموعة منفصلة.
  id: 'calibration', num: 63, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20V4"/><path d="M4 20h16"/><path d="M4 20L20 4" stroke-dasharray="3 3" opacity=".5"/><path d="M4 16c4 0 5-2 8-6s4-6 8-6"/></svg>',
  title: { ar: 'المعايرة: هل الثقة بتقول الحقيقة؟', en: 'Calibration: does confidence tell the truth?' },
  subtitle: { ar: 'الثقة مقابل الدقة الفعلية', en: 'Stated confidence against actual accuracy' },
  card: { ar: 'لو النموذج بيقول 80% وهو صح 60% من الوقت، فهو غير معايَر — وده خطر في القرارات.', en: 'If the model says 80% and is right 60% of the time it is miscalibrated, which is dangerous for decisions.' },
  fact: {
    ar: 'المعايرة بتقيس الفرق بين الثقة والدقة: نجمع التنبؤات في صناديق بحسب الثقة، ونقارن متوسط الثقة في كل صندوق بنسبة الصح فيه. الفرق المتوسط الموزون هو ECE. المعايرة الحرارية بتقسم اللوغاريتمات على T>1 فتلطّف الثقة — بتغيّر الثقة من غير ما تغيّر الترتيب، فالدقة نفسها ما بتتغيّرش.',
    en: 'Calibration measures the gap between confidence and accuracy: bin predictions by confidence and compare each bin’s mean confidence with its actual hit rate. The weighted average gap is ECE. Temperature scaling divides the logits by T>1, softening confidence without changing the ranking, so accuracy stays the same.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شغّل/اقفل المعايرة الحرارية — الدقة ما بتتغيّرش لكن ECE بينزل.',
    en: '<b>Try this:</b> toggle temperature scaling: accuracy does not move, ECE drops.'
  },
  source: { label: 'Guo et al., On Calibration of Modern Neural Networks (ICML 2017)', url: 'https://arxiv.org/abs/1706.04599' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var useT = true, T = 1;
    var rnd = M.rng(5);
    function sig(z) { return 1 / (1 + Math.exp(-z)); }

    // بيانات: فئتان متداخلتان، ثم تقسيم ثلاثي: تدريب / معايرة / اختبار.
    var all = [];
    for (var i = 0; i < 700; i++) {
      var y = rnd() < 0.5 ? 1 : 0;
      var x1 = (y ? 0.9 : -0.9) + M.gauss(rnd) * 1.15;
      var x2 = (y ? 0.6 : -0.6) + M.gauss(rnd) * 1.15;
      all.push({ x: [x1, x2], y: y });
    }
    var tr = all.slice(0, 350), cal = all.slice(350, 500), te = all.slice(500);

    // انحدار لوجستيكي بتدرّج حقيقي.
    var w = [0, 0], b = 0, lr = 0.15;
    for (var ep = 0; ep < 500; ep++) {
      var gw = [0, 0], gb = 0;
      tr.forEach(function (p) {
        var z = w[0] * p.x[0] + w[1] * p.x[1] + b, pr = sig(z), e = pr - p.y;
        gw[0] += e * p.x[0]; gw[1] += e * p.x[1]; gb += e;
      });
      w[0] -= lr * gw[0] / tr.length; w[1] -= lr * gw[1] / tr.length; b -= lr * gb / tr.length;
    }
    function logit(p) { return w[0] * p.x[0] + w[1] * p.x[1] + b; }

    // اختيار T على مجموعة المعايرة (بحث شبكي حقيقي يقلّل سالب اللوغاريتم).
    var bestT = 1, bestNll = Infinity;
    for (var k = 5; k <= 60; k++) {
      var t = k / 10, nll = 0;
      cal.forEach(function (p) {
        var pr = Math.min(0.9999, Math.max(0.0001, sig(logit(p) / t)));
        nll += -(p.y * Math.log(pr) + (1 - p.y) * Math.log(1 - pr));
      });
      if (nll < bestNll) { bestNll = nll; bestT = t; }
    }
    T = bestT;

    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mECE = api.metric({ label: { ar: 'ECE على الاختبار', en: 'ECE on test' } });
    var mConf = api.metric({ label: { ar: 'متوسط الثقة', en: 'Mean confidence' } });
    var mT = api.metric({ label: { ar: 'الحرارة المختارة T', en: 'Fitted T' } });

    api.ui.toggle(api.panel, { label: { ar: 'المعايرة الحرارية', en: 'Temperature scaling' }, value: true,
      onchange: function (v) { useT = v; draw(); } });

    function pairs() {
      return te.map(function (p) {
        var z = logit(p), pr = sig(useT ? z / T : z);
        var conf = Math.max(pr, 1 - pr);
        var pred = pr >= 0.5 ? 1 : 0;
        return { conf: conf, correct: pred === p.y };
      });
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var ps = pairs();
      var acc = ps.filter(function (p) { return p.correct; }).length / ps.length;
      var bins = M.calibration(ps, 10);
      var ece = 0;
      bins.forEach(function (b) { if (b.n) ece += (b.n / ps.length) * Math.abs(b.acc - b.conf); });
      mAcc.set(Math.round(acc * 100) + '%');
      mECE.set(ece.toFixed(3)); mConf.set((ps.reduce(function (a, p) { return a + p.conf; }, 0) / ps.length).toFixed(3));
      mT.set(T.toFixed(1));
      mECE.tone(ece < 0.05 ? '#5bd97a' : ece < 0.1 ? '#f7b23f' : '#ef6472');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 18, t: 28, b: 36 }, xmin: 0.4, xmax: 1, ymin: 0.4, ymax: 1,
        xlabel: api.t('الثقة المعلنة', 'stated confidence'), ylabel: api.t('الدقة الفعلية', 'actual accuracy') });
      M.plot.line(ctx, f, [[0.4, 0.4], [1, 1]], 'rgba(160,185,215,0.45)', 1.5, [4, 4]);
      bins.forEach(function (b) {
        if (!b.n) return;
        var cx = f.x((b.lo + b.hi) / 2);
        ctx.fillStyle = 'rgba(55,214,194,0.75)';
        ctx.fillRect(cx - 8, f.y(b.acc), 16, f.y(0.4) - f.y(b.acc));
        ctx.fillStyle = 'rgba(247,178,63,0.9)';
        ctx.fillRect(cx - 8, f.y(b.conf) - 2, 16, 3);
      });
      M.plot.label(ctx, W - 18, 20, api.t('تركوازي: دقة الصندوق · برتقالي: ثقته · المتقطع: المثالي',
        'teal: bin accuracy · amber: bin confidence · dashed: perfect'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المعايرة بتفصل «كام واثق» عن «كام صح». المعايرة الحرارية ما بتحسّنش الدقة ولا رمز واحد، لكنها بتخلّي الثقة صالحة للاستخدام في حد الامتناع أو في ترتيب المراجعة البشرية.',
      '<b>Takeaway:</b> Calibration separates how confident from how correct. Temperature scaling improves accuracy by nothing at all, but it makes the confidence usable for an abstention threshold or for ordering human review.'));
  }
});
