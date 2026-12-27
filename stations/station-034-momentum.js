LAB.define({
  // المحطة 34 — الزخم: تحديث بيحتفظ بجزء من سرعته السابقة، فيعبر الوديان بسرعة.
  // نفس البيانات ونفس المعدّل: SGD عادي مقابل SGD بزخم 0.9.
  id: 'momentum', num: 34, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="8" cy="9" r="3"/><path d="M11 11l6 5"/><path d="M14 17h6M16 14l4 3-4 3"/></svg>',
  title: { ar: 'الزخم: الكرة بتكمل نازلة', en: 'Momentum: the ball keeps rolling' },
  subtitle: { ar: 'تسريع التدريب', en: 'Speeding up training' },
  card: { ar: 'بدل ما تتحرك بكل تدرّج من الصفر، بتحتفظ بجزء من حركتك السابقة — فتتجاوز التذبذب.', en: 'Instead of moving from rest at every gradient, keep part of the previous motion and ride over the zig-zag.' },
  fact: {
    ar: 'الزخم بيحفظ متجه سرعة: v ← β·v − lr·g، والوزن w ← w + v. في الاتجاهات المتسقة السرعة بتتراكم فالتقدّم أسرع، وفي الاتجاهات المتذبذبة التبادل يلغي بعضه. β = 0.9 معناها أن التحديث يشيل في المتوسط تدرّجات آخر ~10 خطوات.',
    en: 'Momentum keeps a velocity vector: v ← β·v − lr·g and w ← w + v. In consistent directions the velocity accumulates and progress speeds up; in alternating directions the terms cancel. β = 0.9 means the update averages roughly the last ten gradients.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شغّل الزخم وارفع β لـ 0.99 — بيمشي أسرع، وأحيانًا بيتجاوز ويتراجع.',
    en: '<b>Try this:</b> turn momentum on and push β to 0.99: it runs faster and sometimes overshoots.'
  },
  source: { label: 'Polyak, Some methods of speeding up the convergence of iteration methods (1964)', url: 'https://doi.org/10.1016/0041-5553(64)90137-5' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.circles(150, 0.12, M.rng(97));
    var beta = 0.9, lr = 0.06;
    var plain = { net: M.MLP([2, 8, 2], { act: 'tanh', seed: 11 }), hist: [], mom: 0 };
    var withMom = { net: M.MLP([2, 8, 2], { act: 'tanh', seed: 11 }), hist: [], mom: beta };
    var epoch = 0;

    var mL1 = api.metric({ label: { ar: 'خسارة بدون زخم', en: 'Loss, no momentum' } });
    var mL2 = api.metric({ label: { ar: 'خسارة بالزخم', en: 'Loss, with momentum' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mB = api.metric({ label: { ar: 'معامل الزخم β', en: 'Momentum β' } });

    api.ui.slider(api.panel, { label: { ar: 'معامل الزخم β', en: 'Momentum β' }, min: 0, max: 0.99, step: 0.01, value: beta,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { beta = v; withMom.mom = v; } });
    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.01, max: 0.2, step: 0.01, value: lr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true,
      onclick: function () {
        plain = { net: M.MLP([2, 8, 2], { act: 'tanh', seed: 11 }), hist: [], mom: 0 };
        withMom = { net: M.MLP([2, 8, 2], { act: 'tanh', seed: 11 }), hist: [], mom: beta };
        epoch = 0;
      } });

    function train(r) {
      var loss = 0;
      pts.forEach(function (p) { loss += r.net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], lr, r.mom); });
      r.hist.push(loss / pts.length);
      if (r.hist.length > 400) r.hist.shift();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mx = 0.8;
      plain.hist.concat(withMom.hist).forEach(function (v) { if (isFinite(v)) mx = Math.max(mx, v); });
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: Math.max(40, epoch), ymin: 0, ymax: Math.min(2, mx),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('الخسارة', 'loss') });
      M.plot.line(ctx, f, plain.hist.map(function (v, i) { return [i, Math.min(2, v)]; }), 'rgba(147,166,192,0.9)', 1.8);
      M.plot.line(ctx, f, withMom.hist.map(function (v, i) { return [i, Math.min(2, v)]; }), '#37d6c2', 2.2);
      M.plot.label(ctx, 16, 18, api.t('رمادي = SGD عادي · أخضر = مع الزخم', 'grey = plain SGD · green = with momentum'), 'rgba(180,200,220,0.85)');
      mL1.set(api.fmt(plain.hist.length ? plain.hist[plain.hist.length - 1] : 0, 4));
      mL2.set(api.fmt(withMom.hist.length ? withMom.hist[withMom.hist.length - 1] : 0, 4));
      mEp.set(String(epoch)); mB.set(beta.toFixed(2));
    }
    api.anim(function () { if (epoch < 200) { train(plain); train(withMom); epoch++; } draw(); });
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الزخم بيستخدم تاريخ التدرّجات، وده بيقلّل التذبذب ويسرّع الاتجاه الثابت. نفس الفكرة في Adam (مع تقدير ثاني للتباين) — وهي أساس كل المُحسّنات الحديثة.',
      '<b>Takeaway:</b> Momentum uses the history of gradients, which damps oscillation and accelerates consistent directions. Adam is the same idea with a second-moment estimate, and it is the basis of every modern optimiser.'));
  }
});
