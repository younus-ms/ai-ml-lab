LAB.define({
  // المحطة 55 — top-k: نقصّ التوزيع على أفضل k رمز ثم نعيد التطبيع.
  // نولّد 30 عيّنة فعلية بالطريقة المختارة ونعرض تكرارها.
  id: 'top-k', num: 55, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 19h16"/><rect x="6" y="8" width="4" height="11" rx="1"/><rect x="12" y="5" width="4" height="14" rx="1" opacity=".5"/><rect x="18" y="12" width="3" height="7" rx="1" opacity=".3"/></svg>',
  title: { ar: 'top-k: نقطع الذيل ونختار من الرأس', en: 'Top-k: cut the tail, sample from the head' },
  subtitle: { ar: 'أخذ عيّنات', en: 'Sampling' },
  card: { ar: 'بدل ما تختار من كل المفردات، اختار من أفضل k بس — فالتوليد بيبقى معقول.', en: 'Instead of sampling from the whole vocabulary, sample from the best k only, and generation stays sane.' },
  fact: {
    ar: 'top-k بيحتفظ بأعلى k احتمالًا، ويصفّر الباقي، ويعيد التطبيع، ثم يأخذ عيّنة. k صغير = نص آمن ومتكرر، k كبير = حرية أكتر واحتمال أخطاء. الأرقام هنا من عيّنات حقيقية: كل ضغطة «ولّد» بتسحب 30 عيّنة من التوزيع المقطوع.',
    en: 'Top-k keeps the k highest probabilities, zeroes the rest, renormalises, then samples. Small k gives safe, repetitive text; large k gives freedom and more errors. The numbers here come from real draws: each “sample” button pulls 30 samples from the truncated distribution.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> k = 1 (حسم كامل) ثم k = 6 (كل المفردات) — شوف التنوّع في التكرار.',
    en: '<b>Try this:</b> k = 1 (fully decisive) then k = 6 (the whole vocabulary) and compare how the counts spread.'
  },
  source: { label: 'Fan, Lewis & Dauphin, Hierarchical neural story generation (ACL 2018), §5', url: 'https://arxiv.org/abs/1805.04833' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var words = ['the', 'cat', 'sat', 'on', 'mat', 'and', 'dog', 'ran'];
    var logits = [3.4, 2.6, 2.1, 1.7, 1.2, 0.6, 0.2, -0.4];
    var k = 3, counts = new Array(words.length).fill(0), samples = 0, rnd = M.rng(223);

    var mK = api.metric({ label: { ar: 'k', en: 'k' } });
    var mKept = api.metric({ label: { ar: 'الرموز المتاحة', en: 'Tokens kept' } });
    var mTop = api.metric({ label: { ar: 'نصيب الأول', en: 'Top share' } });
    var mUnique = api.metric({ label: { ar: 'رموز ظهرت', en: 'Distinct drawn' } });

    api.ui.slider(api.panel, { label: { ar: 'قيمة k', en: 'k' }, min: 1, max: 8, step: 1, value: k,
      oninput: function (v) { k = v; reset(); } });
    api.ui.button(api.panel, { label: { ar: 'ولّد 30 عيّنة', en: 'Draw 30 samples' },
      onclick: function () {
        var p = truncated();
        for (var i = 0; i < 30; i++) { var idx = M.sample(p, 1, 0, 1, rnd); counts[idx]++; samples++; }
        draw();
      } });
    api.ui.button(api.panel, { label: { ar: 'تصفير', en: 'Reset counts' }, ghost: true, onclick: reset });

    function reset() { counts = new Array(words.length).fill(0); samples = 0; draw(); }

    // التوزيع المقطوع: softmax ثم نصفّر ما بعد أفضل k ثم نعيد التطبيع.
    function truncated() {
      var p = M.softmax(logits, 1).slice();
      var order = p.map(function (v, i) { return { v: v, i: i }; }).sort(function (a, b) { return b.v - a.v; });
      for (var i = k; i < order.length; i++) p[order[i].i] = 0;
      var s = p.reduce(function (a, b) { return a + b; }, 0) || 1;
      return p.map(function (v) { return v / s; });
    }

    function draw() {
      var p = truncated();
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.55, H, { pad: { l: 34, r: 12, t: 26, b: 34 }, xmin: 0, xmax: words.length, ymin: 0, ymax: 1,
        xlabel: api.t('الرمز', 'token'), ylabel: api.t('الاحتمال بعد القص', 'probability after truncation') });
      p.forEach(function (v, i) {
        var x0 = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.18) / words.length;
        var x1 = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.82) / words.length;
        ctx.fillStyle = v > 0 ? '#37d6c2' : 'rgba(120,140,165,0.18)';
        ctx.fillRect(x0, f.y(v), x1 - x0, f.y(0) - f.y(v));
        M.plot.label(ctx, (x0 + x1) / 2, f.box.y1 + 16, words[i], 'rgba(180,200,220,0.9)', 'center', 9.5);
        if (v > 0) M.plot.label(ctx, (x0 + x1) / 2, f.y(v) - 5, (v * 100).toFixed(0) + '%', '#eaf1fa', 'center', 9.5, 700);
      });
      M.plot.label(ctx, 34, 16, api.t('التوزيع المقطوع عند k', 'the distribution truncated at k'), 'rgba(180,200,220,0.85)');
      // تكرار العيّنات
      ctx.save(); ctx.translate(W * 0.58, 0);
      var f2 = M.plot.frame(ctx, W * 0.4, H, { pad: { l: 28, r: 12, t: 26, b: 34 }, xmin: 0, xmax: words.length,
        ymin: 0, ymax: Math.max(5, Math.max.apply(null, counts)), xlabel: api.t('الرمز', 'token'), ylabel: api.t('مرات', 'count') });
      M.plot.bars(ctx, f2, counts, '#f7b23f', 0.3);
      words.forEach(function (w, i) {
        var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.5) / words.length;
        M.plot.label(ctx, x0, f2.box.y1 + 16, w, 'rgba(180,200,220,0.85)', 'center', 9);
      });
      M.plot.label(ctx, 28, 16, api.t('تكرار كل رمز في العيّنات', 'counts across the draws'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mK.set(String(k)); mKept.set(String(p.filter(function (v) { return v > 0; }).length));
      mTop.set((Math.max.apply(null, p) * 100).toFixed(1), '%');
      mUnique.set(String(counts.filter(function (c) { return c > 0; }).length));
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> top-k بيحمي من الرموز السيئة لكنه ثابت: لما التوزيع حادّ، k كبير بيضيف ضجيجًا؛ ولما يكون مسطّحًا، k صغير بيقطع خيارات معقولة. top-p بيحل ده بحدّ متكيّف.',
      '<b>Takeaway:</b> Top-k guards against bad tokens but is fixed: when the distribution is sharp, a large k adds noise, and when it is flat, a small k cuts reasonable options. Top-p fixes this with an adaptive cut.'));
  }
});
