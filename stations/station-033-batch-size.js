LAB.define({
  // المحطة 33 — حجم الدفعة: نفس البيانات، ثلاث دفعات مختلفة، ثلاث منحنيات خسارة.
  // كل تحديث حقيقي، وعدد التحديثات يُحسب لكل طريقة.
  id: 'batch-size', num: 33, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="5" width="6" height="6" rx="1"/><rect x="11" y="5" width="6" height="6" rx="1"/><rect x="19" y="5" width="2" height="6" rx="1"/><rect x="3" y="14" width="18" height="5" rx="1"/></svg>',
  title: { ar: 'حجم الدفعة: ضجيج مفيد أم تحديث دقيق', en: 'Batch size: useful noise or exact update' },
  subtitle: { ar: 'SGD مقابل mini-batch', en: 'SGD versus mini-batch' },
  card: { ar: 'دفعة صغيرة = تحديثات كثيرة وضجيج يساعد على الهروب؛ دفعة كبيرة = تحديث دقيق وقليل.', en: 'A small batch gives many noisy updates that help escape; a large batch gives few precise ones.' },
  fact: {
    ar: 'التدرّج المحسوب على دفعة هو تقدير من عيّنة: الدفعة الصغيرة تقدير مضطرب لكنه رخيص، والكبيرة تقدير أدقّ لكن التحديثات أقل في نفس عدد الأمثلة. الضجيج مش عيب دايمًا: بيساعد على تجنّب الحلول الضيقة. القاعدة العملية: أكبر دفعة تدخل الذاكرة، مع ضبط معدّل التعلّم بالتناسب.',
    en: 'A gradient from a batch is an estimate from a sample: small batches are noisy and cheap, large batches are accurate but give fewer updates per example seen. Noise is not always bad, it helps avoid narrow minima. The practical rule: the largest batch that fits memory, with the learning rate scaled to match.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> قارن منحنى الدفعة 1 ومنحنى الدفعة الكاملة في أول 30 ثانية تدريب.',
    en: '<b>Try this:</b> compare the batch-1 curve with the full-batch curve over the first 30 seconds of training.'
  },
  source: { label: 'Keskar et al., On large-batch training (ICLR 2017); Bottou, SGD tricks (2012)', url: 'https://arxiv.org/abs/1609.04836' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.circles(160, 0.12, M.rng(89));
    var sizes = [1, 16, 160];
    var cols = ['#ef6472', '#f7b23f', '#37d6c2'];
    var runs = sizes.map(function (bs, i) {
      return { bs: bs, net: M.MLP([2, 8, 2], { act: 'tanh', seed: 90 + i }), hist: [], updates: 0, idx: 0, order: [] };
    });
    var epoch = 0, lr = 0.05;

    var mE = api.metric({ label: { ar: 'أمثلة (دفعة 1)', en: 'Examples (batch 1)' } });
    var mU = api.metric({ label: { ar: 'التحديثات', en: 'Updates' } });
    var mBest = api.metric({ label: { ar: 'أفضل دقة', en: 'Best accuracy' } });
    var mS = api.metric({ label: { ar: 'الحجوم', en: 'Batch sizes' } });

    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.01, max: 0.3, step: 0.01, value: lr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true,
      onclick: function () {
        runs.forEach(function (r, i) { r.net = M.MLP([2, 8, 2], { act: 'tanh', seed: 90 + i }); r.hist = []; r.updates = 0; r.idx = 0; r.order = []; });
        epoch = 0;
      } });

    function trainRun(r) {
      if (!r.order.length) { r.order = M.shuffle(pts.slice(), M.rng(200 + r.bs)); r.idx = 0; }
      var batch = r.order.slice(r.idx, r.idx + r.bs);
      if (!batch.length) { r.order = []; return; }
      r.idx += r.bs;
      var loss = 0;
      batch.forEach(function (p) { loss += r.net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], lr, 0.9); });
      r.updates++;
      // نسجّل الخسارة كل عدد تحديثات مساوٍ لعدد الأمثلة، حتى تُقارن المنحنيات بعدالة.
      if (r.updates % Math.max(1, Math.floor(pts.length / r.bs)) === 0) {
        r.hist.push(loss / batch.length);
        if (r.hist.length > 300) r.hist.shift();
      }
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mx = 0.7;
      runs.forEach(function (r) { r.hist.forEach(function (v) { if (isFinite(v)) mx = Math.max(mx, v); }); });
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: 60, ymin: 0, ymax: Math.min(2, mx),
        xlabel: api.t('دورات مكافئة (نفس عدد الأمثلة)', 'equivalent epochs (same examples seen)'), ylabel: api.t('الخسارة', 'loss') });
      runs.forEach(function (r, i) {
        M.plot.line(ctx, f, r.hist.map(function (v, k) { return [k, Math.min(2, v)]; }), cols[i], 1.8);
      });
      sizes.forEach(function (bs, i) { M.plot.label(ctx, 20 + i * 120, 16, 'batch ' + bs, cols[i], 'left', 10.5, 700); });
      M.plot.label(ctx, 20, H - 10, api.t('الخطوط مقصوصة عند 2 لسهولة القراءة', 'lines clipped at 2 for readability'), 'rgba(150,170,195,0.7)', 'left', 9.5);
      var best = 0;
      runs.forEach(function (r) {
        var a = M.accuracy(pts, function (p) { var o = r.net.forward([p.x, p.y]); return o[1] > o[0] ? 1 : 0; });
        if (a > best) best = a;
      });
      mE.set(String(runs[0].updates)); mU.set(runs.map(function (r) { return r.updates; }).join(' / '));
      mBest.set(api.fmt(best * 100, 1), '%'); mS.set(sizes.join(' / '));
    }

    api.anim(function () {
      for (var k = 0; k < 2; k++) {
        runs.forEach(trainRun);
        // العدّاد يزيد دورة عند اكتمال مرور كامل على البيانات في أصغر دفعة.
        if (runs[0].updates % pts.length === 0) epoch++;
      }
      draw();
    });
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> حجم الدفعة مقايضة بين دقة التقدير وعدد التحديثات. الدفعة 1 بتتعلّم بسرعة في البداية بضجيج عالٍ، والكاملة بتتحرك بثبات وبطء. في الممارسة: mini-batch في المدى 32–512 مع معدّل تعلّم مناسب.',
      '<b>Takeaway:</b> Batch size trades estimate accuracy against number of updates. Batch 1 learns fast early with high noise; full batch moves steadily and slowly. In practice: mini-batches in the 32–512 range with a matching learning rate.'));
  }
});
