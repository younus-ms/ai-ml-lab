LAB.define({
  // المحطة 39 — التوقّف المبكر: نوقف التدريب عند أقل خطأ تحقّق، لا عند أقل خطأ تدريب.
  // المنحنيان محسوبان كل دورة، وأفضل نقطة محددة فعليًا.
  id: 'early-stopping', num: 39, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20h16M4 20V4"/><path d="M5 7c4 2 5 9 8 9s4-3 6-2"/><path d="M15 5v14" opacity=".6"/></svg>',
  title: { ar: 'التوقّف المبكر: اعرف إمتى تقف', en: 'Early stopping: knowing when to stop' },
  subtitle: { ar: 'صبر محدود', en: 'Limited patience' },
  card: { ar: 'خطأ التدريب بينزل للأبد، وخطأ التحقّق بيطلع في الآخر. التوقّف عند الأخير.', en: 'Training error falls forever; validation error turns up at the end. Stop at the turn.' },
  fact: {
    ar: 'مع زيادة الدورات، النموذج بيحفظ تفاصيل بيانات التدريب، فخطأ التحقّق بيبدأ يطلع. التوقّف المبكر بيراقب التحقّق ويحفظ أفضل نسخة، ويوقف بعد «صبر» معيّن (عدد دورات بدون تحسّن). ده أبسط تنظيم وأرخصه: مش محتاج تعديل في النموذج نفسه.',
    en: 'As epochs grow the model memorises training detail and validation error starts to rise. Early stopping watches validation, keeps the best copy, and stops after a patience window with no improvement. It is the simplest and cheapest regulariser: it changes nothing inside the model.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي الصبر 1 بعدين 30 — الأول بيقف بدري، والتاني بيمرّ بأفضل نقطة ويكمّل.',
    en: '<b>Try this:</b> patience 1 then 30: the first stops early, the second passes the best point and keeps going.'
  },
  source: { label: 'Prechelt, Early stopping — but when? (Neural Networks: Tricks of the Trade, 1998)', url: 'https://doi.org/10.1007/3-540-49430-8_3' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var all = M.data.circles(220, 0.13, M.rng(151));
    var sp = M.split(all, 0.6, 13);
    var patience = 10, epoch = 0, best = { ep: 0, err: Infinity }, hist = { tr: [], va: [] }, stopped = false;
    var net = M.MLP([2, 16, 16, 2], { act: 'tanh', seed: 31 });

    var mBest = api.metric({ label: { ar: 'أفضل دورة', en: 'Best epoch' } });
    var mVal = api.metric({ label: { ar: 'أقل خطأ تحقّق', en: 'Best val error' } });
    var mNow = api.metric({ label: { ar: 'خطأ التحقّق الآن', en: 'Val error now' } });
    var mState = api.metric({ label: { ar: 'الحالة', en: 'State' } });

    api.ui.slider(api.panel, { label: { ar: 'الصبر (دورات)', en: 'Patience (epochs)' }, min: 1, max: 40, step: 1, value: patience,
      oninput: function (v) { patience = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true,
      onclick: function () {
        net = M.MLP([2, 16, 16, 2], { act: 'tanh', seed: 31 });
        epoch = 0; best = { ep: 0, err: Infinity }; hist = { tr: [], va: [] }; stopped = false;
      } });

    function err(set) {
      var e = 0;
      set.forEach(function (p) {
        var o = net.forward([p.x, p.y]);
        e -= Math.log(Math.max(1e-9, o[p.c ? 1 : 0]));
      });
      return e / Math.max(1, set.length);
    }

    function train() {
      sp.train.forEach(function (p) { net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], 0.02, 0.4); });
      epoch++;
      var tr = err(sp.train), va = err(sp.test);
      hist.tr.push(tr); hist.va.push(va);
      if (va < best.err) best = { ep: epoch, err: va };
      else if (epoch - best.ep > patience) stopped = true;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mx = 1.2;
      hist.tr.concat(hist.va).forEach(function (v) { if (isFinite(v)) mx = Math.max(mx, v); });
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: Math.max(60, epoch), ymin: 0, ymax: Math.min(2, mx),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('خطأ (log-loss)', 'error (log-loss)') });
      M.plot.line(ctx, f, hist.tr.map(function (v, i) { return [i + 1, Math.min(2, v)]; }), 'rgba(147,166,192,0.95)', 1.8);
      M.plot.line(ctx, f, hist.va.map(function (v, i) { return [i + 1, Math.min(2, v)]; }), '#f7b23f', 2.2);
      M.plot.line(ctx, f, [[best.ep, 0], [best.ep, Math.min(2, mx)]], 'rgba(91,217,122,0.8)', 1.4, [4, 4]);
      M.plot.dots(ctx, f, [[best.ep, Math.min(2, best.err)]], '#5bd97a', 5.5);
      M.plot.label(ctx, f.x(best.ep) + 6, 30, api.t('أفضل نقطة', 'best point'), '#5bd97a');
      M.plot.label(ctx, 16, 18, api.t('رمادي = تدريب · أصفر = تحقّق', 'grey = train · amber = validation'), 'rgba(180,200,220,0.85)');
      mBest.set(String(best.ep)); mVal.set(api.fmt(best.err, 3));
      mNow.set(api.fmt(hist.va.length ? hist.va[hist.va.length - 1] : 0, 3));
      mState.set(stopped ? api.t('اتوقف', 'stopped') : api.t('شغّال', 'running'));
      mState.tone(stopped ? '#ef6472' : '#5bd97a');
    }

    api.anim(function () { if (epoch < 250 && !stopped) { train(); } draw(); });
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التدريب الأطول مش أفضل تدريب. التوقّف المبكر بيحمي من الحفظ بتكلفة صفر، لكنه بيحتاج مجموعة تحقّق منفصلة وحقيقية — ولو التحقّق صغير أو مسرّب، التوقّف بيحصل في المكان الغلط.',
      '<b>Takeaway:</b> Longer training is not better training. Early stopping guards against memorising at zero cost, but it needs a separate, honest validation set: if validation is small or leaked, stopping happens at the wrong place.'));
  }
});
