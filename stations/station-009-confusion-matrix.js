LAB.define({
  // المحطة 9 — مصفوفة الالتباس: انحدار لوجستي مدرّب على بيانات غير متوازنة،
  // والعتبة بتتغيّر فيتحرك كل رقم في المصفوفة.
  id: 'confusion-matrix', num: 9, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3.5" y="3.5" width="17" height="17" rx="2"/><path d="M12 3.5v17M3.5 12h17"/></svg>',
  title: { ar: 'مصفوفة الالتباس: مين اتقال عليه إيه', en: 'The confusion matrix: who was called what' },
  subtitle: { ar: 'أربع خانات ورا كل مقياس', en: 'Four cells behind every metric' },
  card: { ar: 'أربع خانات: صح موجب، خطأ موجب، صح سالب، خطأ سالب — وكل مقياس بيتحسب منهم.', en: 'Four cells: true positive, false positive, true negative, false negative. Every metric comes from them.' },
  fact: {
    ar: 'الدقة وحدها مضلّلة، خصوصًا لو الفئة النادرة هي المهمة. المصفوفة بتفصل نوعي الغلط: خطأ موجب (قلنا مريض وهو سليم) وخطأ سالب (قلنا سليم وهو مريض). التحويل بينهم هو العتبة: لما تنزّلها، بتصطاد حالات أكتر وتزود الإنذارات الكاذبة.',
    en: 'Accuracy alone misleads, especially when the rare class is the one that matters. The matrix separates the two errors: false positive (called sick, actually well) and false negative (called well, actually sick). The threshold moves you between them: lower it and you catch more cases while raising false alarms.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك العتبة من 0.9 لـ 0.1 وشوف الاستدعاء بيطلع والدقة الكلية بتقل.',
    en: '<b>Try this:</b> sweep the threshold from 0.9 to 0.1: recall climbs while overall accuracy drops.'
  },
  source: { label: 'Provost & Fawcett, Data Science for Business (2013), ch. 8', url: 'https://www.oreilly.com/library/view/data-science-for/9781449374273/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    // بيانات غير متوازنة: 12% فقط من الفئة الموجبة، ومفصولة بشكل بسيط.
    var rnd = M.rng(66), data = [];
    for (var i = 0; i < 300; i++) {
      var pos = rnd() < 0.12;
      var x = pos ? 0.45 + M.gauss(rnd) * 0.35 : -0.15 + M.gauss(rnd) * 0.55;
      var y = pos ? 0.4 + M.gauss(rnd) * 0.35 : -0.1 + M.gauss(rnd) * 0.55;
      data.push({ x: x, y: y, c: pos ? 1 : 0 });
    }
    var net = M.MLP([2, 6, 2], { act: 'tanh', seed: 5 });
    for (var e = 0; e < 120; e++) data.forEach(function (p) { net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], 0.06, 0.9); });
    var thr = 0.5;

    var mP = api.metric({ label: { ar: 'الدقة الموجبة', en: 'Precision' } });
    var mR = api.metric({ label: { ar: 'الاستدعاء', en: 'Recall' } });
    var mF = api.metric({ label: { ar: 'F1', en: 'F1' } });
    var mA = api.metric({ label: { ar: 'الدقة الكلية', en: 'Accuracy' } });

    api.ui.slider(api.panel, {
      label: { ar: 'عتبة القرار', en: 'Decision threshold' }, min: 0.05, max: 0.95, step: 0.01, value: thr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { thr = v; refresh(); }
    });

    function score(p) { return net.forward([p.x, p.y])[1]; }
    var cm = { tp: 0, fp: 0, tn: 0, fn: 0 }, met = null;

    function refresh() {
      cm = M.confusion(data, function (p) { return score(p) >= thr; });
      met = M.metrics(cm);
      mP.set(api.fmt(met.precision * 100, 1), '%'); mR.set(api.fmt(met.recall * 100, 1), '%');
      mF.set(api.fmt(met.f1 * 100, 1), '%'); mA.set(api.fmt(met.accuracy * 100, 1), '%');
      mR.tone(met.recall > 0.75 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // يسار: النقاط ومنطقة القرار
      var f = M.plot.frame(ctx, W * 0.52, H, { xmin: -1.8, xmax: 1.8, ymin: -1.8, ymax: 1.8, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 46, 38, function (xx, yy) {
        return net.forward([xx, yy])[1] >= thr ? 'rgba(239,100,114,0.16)' : null;
      });
      M.plot.dots(ctx, f, data.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.6);
      M.plot.label(ctx, 14, 16, api.t('أحمر = موجب (نادر) · أزرق = سالب', 'red = positive (rare) · blue = negative'), 'rgba(180,200,220,0.85)');
      // يمين: المصفوفة
      ctx.save(); ctx.translate(W * 0.54, 0);
      var bx = W * 0.05, by = H * 0.24, bw = W * 0.19, bh = H * 0.30;
      var cells = [
        { v: cm.tp, l: api.t('صح موجب', 'true pos'), c: 'rgba(91,217,122,0.30)' },
        { v: cm.fn, l: api.t('خطأ سالب', 'false neg'), c: 'rgba(239,100,114,0.34)' },
        { v: cm.fp, l: api.t('خطأ موجب', 'false pos'), c: 'rgba(247,178,63,0.30)' },
        { v: cm.tn, l: api.t('صح سالب', 'true neg'), c: 'rgba(74,168,224,0.26)' }
      ];
      cells.forEach(function (c, i) {
        var cx = bx + (i % 2) * bw, cy = by + Math.floor(i / 2) * bh;
        ctx.fillStyle = c.c; ctx.fillRect(cx, cy, bw - 6, bh - 6);
        ctx.strokeStyle = 'rgba(120,155,195,0.35)'; ctx.strokeRect(cx, cy, bw - 6, bh - 6);
        M.plot.label(ctx, cx + bw / 2 - 3, cy + bh / 2, String(c.v), '#eaf1fa', 'center', 22, 800);
        M.plot.label(ctx, cx + bw / 2 - 3, cy + bh / 2 + 16, c.l, 'rgba(200,215,235,0.85)', 'center', 10);
      });
      M.plot.label(ctx, bx, by - 10, api.t('الفعلي ← عمودي · المتوقّع ← أفقي', 'actual ↓ · predicted →'), 'rgba(180,200,220,0.85)', 'left', 10);
      ctx.restore();
    }

    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> العتبة مش تفصيلة، هي قرار. كل مقياس على الشاشة بيتحسب من الأربع خانات، وتغيير العتبة بيبدّل بين نوعي الغلط. اختيار العتبة بيعتمد على تكلفة كل نوع غلط، مش على الدقة الكلية.',
      '<b>Takeaway:</b> The threshold is not a detail, it is a decision. Every metric on screen comes from the four cells, and moving the threshold trades one error for the other. Which threshold is right depends on what each error costs, not on overall accuracy.'));
    st.paint(refresh);
    refresh();
  }
});
