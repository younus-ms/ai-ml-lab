LAB.define({
  // المحطة 93 — بطاقة النموذج: نفس النموذج، رقم مختلف حسب تركيب البيانات.
  id: 'model-card', num: 93, category: 'safety',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h4"/></svg>',
  title: { ar: 'بطاقة النموذج: رقم واحد مش كفاية', en: 'The model card: one number is not enough' },
  subtitle: { ar: 'نفس النموذج على تركيبين مختلفين', en: 'Same model, two different populations' },
  card: { ar: 'حرّك نسبة الحالات وشوف الدقة بتتغيّر والنموذج ثابت.', en: 'Move the base rate: accuracy moves while the model stays the same.' },
  fact: {
    ar: 'النموذج هنا ثابت بعد التدريب، وكذلك الحدّ 0.5. اللي بيتغيّر هو نسبة الحالات الموجبة في البيانات اللي بيتقاس عليها. معدل الكشف TPR والإنذار الكاذب FPR شبه ثابتين، لكن الدقة الكلية والدقة الموجبة بيتغيّروا جامد: مع نسبة 10% الحالات، الـ21% إنذار كاذب بيسحب الدقة لتحت والـprecision لـ34% مع إن TPR لسه 100%. الرقم الكلي معناه بيتغيّر مع الجمهور اللي بيتقاس عليه.',
    en: 'The model is fixed after training, and so is the 0.5 threshold. What changes is the base rate of positives in the population it is measured on. The true-positive rate and false-positive rate stay almost constant, while overall accuracy and precision move sharply: at a 10% base rate a 21% false-positive rate drags accuracy down and precision to 34% even though TPR is still 100%. A headline number means different things on different populations.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> نزّل نسبة الحالات لـ5% — الدقة بتنزل وprecision بينهار، وTPR ثابت 100%.',
    en: '<b>Try this:</b> drop the base rate to 5%: accuracy falls and precision collapses while TPR stays at 100%.'
  },
  source: { label: 'Mitchell et al., Model Cards for Model Reporting (FAT* 2019)', url: 'https://arxiv.org/abs/1810.03993' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var rnd = M.rng(93), prev = 0.1;
    // بيانات تدريب: موجبة أعلى قليلًا، مع تداخل حقيقي
    var train = [];
    for (var i = 0; i < 600; i++) {
      var y = i % 2;
      train.push({ x: [y ? 0.9 : -0.9 + M.gauss(rnd) * 1.5, M.gauss(rnd) * 1.5], y: y });
    }
    var w = [0, 0], b = 0;
    function p(x) { return 1 / (1 + Math.exp(-(w[0] * x[0] + w[1] * x[1] + b))); }
    for (var ep = 0; ep < 900; ep++) {
      var it = train[Math.floor(rnd() * train.length)], e = p(it.x) - it.y;
      w[0] -= 0.2 * e * it.x[0]; w[1] -= 0.2 * e * it.x[1]; b -= 0.2 * e;
    }
    var pool = [];
    for (var j = 0; j < 4000; j++) {
      var yy = j % 2;
      pool.push({ x: [yy ? 0.9 : -0.9 + M.gauss(rnd) * 1.5, M.gauss(rnd) * 1.5], y: yy });
    }
    var mPrev = api.metric({ label: { ar: 'نسبة الحالات', en: 'Base rate' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mBal = api.metric({ label: { ar: 'الدقة المتوازنة', en: 'Balanced accuracy' } });
    var mPrec = api.metric({ label: { ar: 'الدقة الموجبة', en: 'Precision' } });

    api.ui.slider(api.panel, { label: { ar: 'نسبة الحالات الموجبة في الاختبار', en: 'Positive rate in the test set' }, min: 5, max: 50, step: 5, value: 10,
      format: function (v) { return v + '%'; }, oninput: function (v) { prev = v / 100; run(); } });

    function evalOn(pr) {
      var nPos = Math.round(400 * pr), nNeg = 400 - nPos, tp = 0, fp = 0, tn = 0, fn = 0;
      var pos = pool.filter(function (p) { return p.y === 1; }).slice(0, nPos);
      var neg = pool.filter(function (p) { return p.y === 0; }).slice(0, nNeg);
      pos.concat(neg).forEach(function (s) {
        var pred = p(s.x) >= 0.5 ? 1 : 0;
        if (s.y === 1 && pred === 1) tp++; else if (s.y === 1) fn++; else if (pred === 1) fp++; else tn++;
      });
      var acc = (tp + tn) / (tp + tn + fp + fn);
      var tpr = tp + fn ? tp / (tp + fn) : 0, fpr = fp + tn ? fp / (fp + tn) : 0;
      return { acc: acc, tpr: tpr, fpr: fpr, bal: (tpr + (1 - fpr)) / 2, prec: tp + fp ? tp / (tp + fp) : 0, tp: tp, fp: fp, tn: tn, fn: fn };
    }
    var cur;
    function run() {
      cur = evalOn(prev);
      mPrev.set(Math.round(prev * 100) + '%');
      mAcc.set((cur.acc * 100).toFixed(0) + '%'); mBal.set((cur.bal * 100).toFixed(0) + '%');
      mPrec.set((cur.prec * 100).toFixed(0) + '%');
      mAcc.tone(cur.acc > 0.85 ? '#5bd97a' : '#f7b23f');
      draw();
    }
    function card(ctx, x, y, wd, title, r, tone) {
      ctx.fillStyle = 'rgba(255,255,255,0.03)'; ctx.fillRect(x, y, wd, 168);
      ctx.strokeStyle = tone; ctx.lineWidth = 1.4; ctx.strokeRect(x, y, wd, 168);
      M.plot.label(ctx, x + 12, y + 22, title, tone, 'left', 11, 800);
      var rows = [
        [api.t('الدقة الكلية', 'overall accuracy'), (r.acc * 100).toFixed(1) + '%'],
        [api.t('معدل الكشف TPR', 'true-positive rate'), (r.tpr * 100).toFixed(1) + '%'],
        [api.t('إنذار كاذب FPR', 'false-positive rate'), (r.fpr * 100).toFixed(1) + '%'],
        [api.t('الدقة الموجبة', 'precision'), (r.prec * 100).toFixed(1) + '%'],
        [api.t('الدقة المتوازنة', 'balanced accuracy'), (r.bal * 100).toFixed(1) + '%']
      ];
      rows.forEach(function (row, i) {
        M.plot.label(ctx, x + 12, y + 48 + i * 22, row[0], 'rgba(185,205,225,0.9)', 'left', 10);
        M.plot.label(ctx, x + wd - 12, y + 48 + i * 22, row[1], '#e8f2ff', 'right', 10, 700);
      });
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!cur) return;
      var half = evalOn(0.5);
      var wd = Math.min(300, (W - 60) / 2);
      card(ctx, 20, 30, wd, api.t('بطاقة على مجموعة متوازنة 50/50', 'card on a balanced 50/50 set'), half, '#37d6c2');
      card(ctx, 20 + wd + 20, 30, wd, api.t('بطاقة على نسبة ' + Math.round(prev * 100) + '%', 'card at a ' + Math.round(prev * 100) + '% base rate'), cur, '#f7b23f');
      var msg = api.t('نفس الأوزان تمامًا: الفرق كله في تركيب البيانات اللي بيتقاس عليها.',
        'Exactly the same weights: the whole difference is the population it is measured on.');
      M.plot.label(ctx, 20, 230, msg, 'rgba(180,200,220,0.9)', 'left', 10);
      // مصفوفة الالتباس للنسبة الحالية
      var cells = [[cur.tn, cur.fp], [cur.fn, cur.tp]];
      var names = [[api.t('سليم/سليم', 'neg/neg'), api.t('سليم/موجب', 'neg/pos')], [api.t('موجب/سليم', 'pos/neg'), api.t('موجب/موجب', 'pos/pos')]];
      var gx = 20, gy = 254, cw = 92, ch = 34;
      for (var r = 0; r < 2; r++) for (var c = 0; c < 2; c++) {
        var good = (r === c);
        ctx.fillStyle = good ? 'rgba(55,214,194,0.18)' : 'rgba(239,100,114,0.18)';
        ctx.fillRect(gx + c * cw, gy + r * ch, cw - 4, ch - 4);
        M.plot.label(ctx, gx + c * cw + cw / 2 - 2, gy + r * ch + 13, names[r][c], 'rgba(190,210,230,0.85)', 'center', 8);
        M.plot.label(ctx, gx + c * cw + cw / 2 - 2, gy + r * ch + 27, String(cells[r][c]), good ? '#37d6c2' : '#ef6472', 'center', 11, 800);
      }
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> نفس الأوزان ونفس الحدّ بيعطوا أرقام مختلفة على جماهير مختلفة. البطاقة الجيدة بتذكر نسبة الحالات ومعدل الإنذار الكاذب والدقة الموجبة مع الرقم، مش رقم واحد كبير.',
      '<b>Takeaway:</b> The same weights at the same threshold give different numbers on different populations. A useful card reports the base rate, the false-positive rate and precision beside the headline, not one big number.'));
  }
});
