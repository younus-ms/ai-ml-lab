LAB.define({
  // المحطة 13 — عدم توازن الفئات: 4% موجب فقط. الدقة الكلية بتكذب، والوزن بيعالج.
  // التدريب انحدار لوجستي حقيقي بأوزان للفئات (weighted cross-entropy).
  id: 'class-imbalance', num: 13, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 19h16"/><rect x="6" y="6" width="4" height="13" rx="1"/><rect x="14" y="15" width="4" height="4" rx="1"/></svg>',
  title: { ar: 'عدم توازن الفئات: لما 96% دقة تكون فاشلة', en: 'Class imbalance: when 96% accuracy is a failure' },
  subtitle: { ar: 'الفئة النادرة هي المهمة', en: 'The rare class is the point' },
  card: { ar: 'لو 4% بس من الحالات موجبة، نموذج بيقول «سالب» دايمًا بياخد 96% — وبيفوّت كل حالة مهمة.', en: 'With 4% positives, a model that always says “negative” scores 96% and misses every case that matters.' },
  fact: {
    ar: 'الدقة الكلية مش مقياس مناسب لو الفئات مش متوازنة: الفئة النادرة بتغرق في المتوسط. الحلول ثلاثة: إعادة وزن الخسارة (الفئة النادرة توزن أكتر)، إعادة العيّنات (تكرار النادرة أو حذف من الشائعة)، أو تحريك العتبة. كلها بتزوّد الاستدعاء على حساب الإنذارات الكاذبة.',
    en: 'Overall accuracy is the wrong measure when classes are unbalanced: the rare class drowns in the average. Three fixes exist: weight the loss so the rare class counts more, resample (duplicate the rare class or drop from the common one), or move the threshold. All of them raise recall at the cost of false alarms.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اختار «بدون معالجة» وبص على الدقة والاستدعاء مع بعض — واحد عالي والتاني صفر.',
    en: '<b>Try this:</b> pick “no treatment” and read accuracy beside recall: one is high, the other is zero.'
  },
  source: { label: 'He & Garcia, Learning from imbalanced data (IEEE TKDE 2009)', url: 'https://doi.org/10.1109/TKDE.2008.239' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.5 });
    var rnd = M.rng(101), pts = [];
    for (var i = 0; i < 400; i++) {
      var pos = rnd() < 0.04;
      pts.push({ x: pos ? 0.5 + M.gauss(rnd) * 0.3 : M.gauss(rnd) * 0.55, y: pos ? 0.45 + M.gauss(rnd) * 0.3 : M.gauss(rnd) * 0.55, c: pos ? 1 : 0 });
    }
    var mode = 'none', w1 = 0, w2 = 0, b = 0, thr = 0.5, stats = null;

    var mA = api.metric({ label: { ar: 'الدقة الكلية', en: 'Accuracy' } });
    var mP = api.metric({ label: { ar: 'الدقة الموجبة', en: 'Precision' } });
    var mR = api.metric({ label: { ar: 'الاستدعاء', en: 'Recall' } });
    var mF = api.metric({ label: { ar: 'F1', en: 'F1' } });

    api.ui.segmented(api.panel, {
      label: { ar: 'المعالجة', en: 'Treatment' }, value: 'none',
      options: [{ value: 'none', label: { ar: 'بدون', en: 'None' } }, { value: 'weight', label: { ar: 'وزن الفئة', en: 'Class weight' } }, { value: 'over', label: { ar: 'تكرار النادرة', en: 'Oversample' } }],
      onchange: function (v) { mode = v; train(); }
    });
    api.ui.slider(api.panel, { label: { ar: 'عتبة القرار', en: 'Threshold' }, min: 0.05, max: 0.95, step: 0.01, value: thr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { thr = v; refresh(); } });

    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    function prob(p) { return sig(w1 * p.x + w2 * p.y + b); }

    function train() {
      var set = pts.slice();
      // إعادة العيّنات: نكرّر الموجب حتى يقارب نصف البيانات.
      if (mode === 'over') {
        var pos = pts.filter(function (p) { return p.c; });
        while (set.length < pts.length * 2) set = set.concat(pos);
      }
      // وزن الفئة: الموجب ياخد وزن نسبة الشائعة/النادرة.
      var nPos = pts.filter(function (p) { return p.c; }).length;
      var wPos = mode === 'weight' ? (pts.length - nPos) / Math.max(1, nPos) : 1;
      w1 = 0; w2 = 0; b = 0;
      for (var e = 0; e < 400; e++) {
        var g1 = 0, g2 = 0, gb = 0, n = 0;
        set.forEach(function (p) {
          var wt = p.c ? wPos : 1, err = (prob(p) - p.c) * wt;
          g1 += err * p.x; g2 += err * p.y; gb += err; n += wt;
        });
        w1 -= 0.9 * g1 / n; w2 -= 0.9 * g2 / n; b -= 0.9 * gb / n;
      }
      refresh();
    }

    function refresh() {
      var cm = M.confusion(pts, function (p) { return prob(p) >= thr; });
      var met = M.metrics(cm);
      stats = met;
      mA.set(api.fmt(met.accuracy * 100, 1), '%'); mP.set(api.fmt(met.precision * 100, 1), '%');
      mR.set(api.fmt(met.recall * 100, 1), '%'); mF.set(api.fmt(met.f1 * 100, 1), '%');
      mR.tone(met.recall > 0.7 ? '#5bd97a' : '#ef6472');
      mF.tone(met.f1 > 0.6 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.62, H, { xmin: -1.6, xmax: 1.6, ymin: -1.6, ymax: 1.6, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 60, 48, function (x, y) {
        return sig(w1 * x + w2 * y + b) >= thr ? 'rgba(239,100,114,0.16)' : 'rgba(74,168,224,0.10)';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : 'rgba(74,168,224,0.65)'; }, 2.4);
      M.plot.label(ctx, 14, 18, api.t('أحمر = 4% الموجبة · أزرق = الشائعة', 'red = the 4% positives · blue = the common class'), 'rgba(180,200,220,0.85)');
      // أعمدة المقاييس الأربعة
      ctx.save(); ctx.translate(W * 0.64, 0);
      var f2 = M.plot.frame(ctx, W * 0.36, H, { pad: { l: 26, r: 14, t: 28, b: 28 }, xmin: 0, xmax: 4, ymin: 0, ymax: 1, grid: false });
      var vals = [stats.accuracy, stats.precision, stats.recall, stats.f1];
      var names = [api.t('دقة', 'acc'), api.t('د.موجبة', 'prec'), api.t('استدعاء', 'rec'), 'F1'];
      vals.forEach(function (v, i) {
        var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.18) / 4;
        var x1 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.82) / 4;
        ctx.fillStyle = i === 0 ? '#4aa8e0' : i === 2 ? '#ef6472' : '#37d6c2';
        ctx.fillRect(x0, f2.y(v), x1 - x0, f2.y(0) - f2.y(v));
        M.plot.label(ctx, (x0 + x1) / 2, f2.y(v) - 5, Math.round(v * 100) + '', '#eaf1fa', 'center', 10.5, 700);
        M.plot.label(ctx, (x0 + x1) / 2, f2.box.y1 + 15, names[i], 'rgba(180,200,220,0.9)', 'center', 9.5);
      });
      ctx.restore();
    }

    st.paint(draw);
    train();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> مع 4% موجب، «سالب دايمًا» بتدي 96% دقة وصفر استدعاء. الوزن أو التكرار بيخلّي النموذج يهتم بالفئة النادرة، والعتبة بتظبط المقايضة. القاعدة: اختار المقياس اللي بيعبّر عن تكلفة الغلط، مش أسهل رقم.',
      '<b>Takeaway:</b> With 4% positives, “always negative” gives 96% accuracy and zero recall. Class weights or resampling make the model care about the rare class; the threshold tunes the trade. The rule: pick the metric that reflects what an error costs, not the easiest number.'));
  }
});
