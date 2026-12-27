LAB.define({
  // المحطة 36 — جدول معدّل التعلّم: ثابت، تناقص أسّي، وسلّم خطوات.
  // ثلاث نسخ بتتدرّب بنفس البيانات، والمنحنى بيوضّح فرق النهاية.
  id: 'lr-schedule', num: 36, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 6h18"/><path d="M3 6c6 0 9 12 18 12"/><path d="M3 12h4v6H3z" opacity=".4"/></svg>',
  title: { ar: 'جدول معدّل التعلّم: ابدأ كبيرًا وقلّل', en: 'The learning-rate schedule: start big, then decay' },
  subtitle: { ar: 'تناقص', en: 'Decay' },
  card: { ar: 'نفس النموذج: معدّل ثابت بيقف عند هضبة، والتناقص بيوصل أدق.', en: 'Same model: a fixed rate stalls on a plateau while decay reaches a lower loss.' },
  fact: {
    ar: 'في البداية محتاج خطوات كبيرة للاقتراب، وفي النهاية محتاج خطوات صغيرة للاستقرار في القاع. الجدول الأسّي بيضرب المعدّل في γ كل فترة، وسلّم الخطوات بينزّله عند نقاط محددة. النتيجة المعتادة: خسارة نهائية أقل بنفس عدد الدورات، وأقل حساسية للقيمة الابتدائية.',
    en: 'Early on you need long steps to approach; late you need short ones to settle in the basin. Exponential decay multiplies the rate by γ every period; step decay drops it at fixed points. The usual result: a lower final loss for the same epochs and less sensitivity to the initial value.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلي γ = 0.99 (تناقص بطيء) ثم 0.8 — شوف أين يستقر كل منحنى.',
    en: '<b>Try this:</b> set γ = 0.99 (slow) then 0.8 and watch where each curve settles.'
  },
  source: { label: 'Loshchilov & Hutter, SGDR: stochastic gradient descent with restarts (ICLR 2017)', url: 'https://arxiv.org/abs/1608.03983' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.moons(180, 0.14, M.rng(107));
    var lr0 = 0.04, gamma = 0.9, every = 20, epoch = 0;
    var modes = ['fixed', 'exp', 'step'];
    var cols = { fixed: 'rgba(147,166,192,0.95)', exp: '#37d6c2', step: '#f7b23f' };
    var runs = {};
    modes.forEach(function (m, i) { runs[m] = { net: M.MLP([2, 10, 2], { act: 'tanh', seed: 120 + i }), hist: [] }; });

    var mFixed = api.metric({ label: { ar: 'خسارة ثابت', en: 'Fixed loss' } });
    var mExp = api.metric({ label: { ar: 'خسارة أسّي', en: 'Exp decay loss' } });
    var mStep = api.metric({ label: { ar: 'خسارة سلّم', en: 'Step decay loss' } });
    var mRate = api.metric({ label: { ar: 'المعدّل الحالي (أسّي)', en: 'Current rate (exp)' } });

    api.ui.slider(api.panel, { label: { ar: 'المعدّل الابتدائي', en: 'Initial rate' }, min: 0.01, max: 0.2, step: 0.005, value: lr0,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr0 = v; reset(); } });
    api.ui.slider(api.panel, { label: { ar: 'معامل التناقص γ', en: 'Decay γ' }, min: 0.5, max: 0.99, step: 0.01, value: gamma,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { gamma = v; reset(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true, onclick: reset });

    function reset() {
      modes.forEach(function (m, i) { runs[m] = { net: M.MLP([2, 10, 2], { act: 'tanh', seed: 120 + i }), hist: [] }; });
      epoch = 0;
    }
    function rateFor(m) {
      if (m === 'fixed') return lr0;
      if (m === 'exp') return lr0 * Math.pow(gamma, epoch / every);
      return lr0 * Math.pow(gamma, Math.floor(epoch / every));
    }
    function train() {
      modes.forEach(function (m) {
        var lr = rateFor(m), loss = 0;
        pts.forEach(function (p) { loss += runs[m].net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], lr, 0.4); });
        runs[m].hist.push(loss / pts.length);
        if (runs[m].hist.length > 400) runs[m].hist.shift();
      });
      epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mx = 0.7;
      modes.forEach(function (m) { runs[m].hist.forEach(function (v) { if (isFinite(v)) mx = Math.max(mx, v); }); });
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: Math.max(60, epoch), ymin: 0, ymax: Math.min(1.6, mx),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('الخسارة', 'loss') });
      modes.forEach(function (m) { M.plot.line(ctx, f, runs[m].hist.map(function (v, i) { return [i, Math.min(1.6, v)]; }), cols[m], m === 'fixed' ? 1.6 : 2.1); });
      M.plot.label(ctx, 16, 18, api.t('رمادي = ثابت · أخضر = أسّي · أصفر = سلّم', 'grey = fixed · green = exponential · amber = step'), 'rgba(180,200,220,0.85)');
      mFixed.set(api.fmt(last(runs.fixed), 4)); mExp.set(api.fmt(last(runs.exp), 4)); mStep.set(api.fmt(last(runs.step), 4));
      mRate.set(rateFor('exp').toFixed(4));
      mExp.tone(last(runs.exp) <= Math.min(last(runs.fixed), last(runs.step)) ? '#5bd97a' : '#f7b23f');
    }
    function last(r) { return r.hist.length ? r.hist[r.hist.length - 1] : 0; }

    api.anim(function () { if (epoch < 300) { train(); train(); } draw(); });
    st.paint(draw); reset(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المعدّل الثابت مش خطأ، لكنه بيترك أداءً على الطاولة: الخطوة الكبيرة في النهاية بتمنع الاستقرار. التناقص بيسمح بالاقتراب السريع ثم الاستقرار الدقيق — ولهذا هو الافتراضي في كل تدريب جدّي.',
      '<b>Takeaway:</b> A fixed rate is not wrong, but it leaves performance on the table: large steps late prevent settling. Decay allows fast approach then precise settling, which is why it is the default in any serious training run.'));
  }
});
