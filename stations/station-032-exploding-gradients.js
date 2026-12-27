LAB.define({
  // المحطة 32 — انفجار التدرّج وقصّه: نفس الشبكة بتهيئة كبيرة، والخسارة بتطير.
  // نقصّ التدرّج عند حد أقصى (gradient clipping) ونقارن.
  id: 'exploding-gradients', num: 32, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 20V9"/><path d="M12 9l-3 4M12 9l3 4"/><path d="M5 4l3 2M19 4l-3 2"/></svg>',
  title: { ar: 'انفجار التدرّج: لما الأرقام تكبر بسرعة', en: 'Exploding gradients: when the numbers run away' },
  subtitle: { ar: 'قصّ التدرّج', en: 'Gradient clipping' },
  card: { ar: 'لو الأوزان كبيرة، التدرّج بيكبر أُسّيًا والخسارة بتبقى NaN. القصّ بيمنع الانفجار.', en: 'With large weights the gradient grows exponentially and the loss turns NaN. Clipping stops the explosion.' },
  fact: {
    ar: 'نفس الضرب المتسلسل، لكن بمشتقات أكبر من واحد: التدرّج بيتضاعف كل طبقة ويوصل لأرقام ضخمة، فتحديث الوزن بيقفز لمكان أسوأ. القصّ بيحدّ طول متجه التدرّج عند قيمة معيّنة (مثلًا 1.0) قبل التحديث، فيحافظ على الاتجاه ويقلّل الطول. مفيد بشكل خاص في RNN.',
    en: 'The same chain of multiplications, but with derivatives above one: the gradient doubles every layer until the update jumps somewhere worse. Clipping caps the gradient vector’s length (say at 1.0) before the update, keeping direction and cutting length. It matters most in RNNs.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اقفل القصّ وارفع معدّل التعلّم — الخسارة بتطلع فوق. بعدين شغّل القصّ.',
    en: '<b>Try this:</b> switch clipping off and raise the learning rate: the loss leaves the chart. Then switch clipping on.'
  },
  source: { label: 'Pascanu, Mikolov & Bengio, On the difficulty of training recurrent networks (ICML 2013)', url: 'https://arxiv.org/abs/1211.5063' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.xor(120, 0.12, M.rng(79));
    var clip = true, lr = 0.6, net, hist = [], gnorm = 0, epoch = 0, diverged = false;

    var mG = api.metric({ label: { ar: 'طول التدرّج', en: 'Gradient norm' } });
    var mL = api.metric({ label: { ar: 'الخسارة', en: 'Loss' } });
    var mS = api.metric({ label: { ar: 'الحالة', en: 'State' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });

    function build() {
      var rnd = M.rng(83);
      net = M.MLP([2, 6, 6, 6, 2], { act: 'tanh', seed: 83 });
      // تهيئة كبيرة عمدًا: هي سبب الانفجار في هذه المحطة.
      net.W.forEach(function (layer) { layer.forEach(function (row) { for (var j = 0; j < row.length; j++) row[j] = M.gauss(rnd) * 1.8; }); });
      hist = []; gnorm = 0; epoch = 0; diverged = false;
    }
    api.ui.toggle(api.panel, { label: { ar: 'قصّ التدرّج', en: 'Gradient clipping' }, value: true,
      onLabel: { ar: 'مفعّل', en: 'On' }, offLabel: { ar: 'متوقف', en: 'Off' }, onchange: function (v) { clip = v; } });
    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.05, max: 2, step: 0.05, value: lr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true, onclick: build });

    // خطوة واحدة مع حساب طول التدرّج من تحديث الأوزان (فرق الأوزان قبل/بعد).
    function step() {
      var before = net.W.map(function (l) { return l.map(function (r) { return r.slice(); }); });
      var loss = 0;
      pts.forEach(function (p) { loss += net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], lr, 0); });
      var sum = 0;
      net.W.forEach(function (layer, li) {
        layer.forEach(function (row, i) {
          row.forEach(function (w, j) { var d = (w - before[li][i][j]) / lr; sum += d * d; });
        });
      });
      gnorm = Math.sqrt(sum);
      // القصّ: نعيد ضبط الأوزان لو التحديث أطول من المسموح.
      if (clip && gnorm > 1) {
        var scale = 1 / gnorm;
        net.W.forEach(function (layer, li) {
          layer.forEach(function (row, i) {
            row.forEach(function (w, j) { net.W[li][i][j] = before[li][i][j] + (w - before[li][i][j]) * scale; });
          });
        });
      }
      loss /= pts.length;
      hist.push(loss);
      if (hist.length > 400) hist.shift();
      epoch++;
      if (!isFinite(loss) || loss > 50) diverged = true;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mx = 2;
      hist.forEach(function (v) { if (isFinite(v) && v < 1e3) mx = Math.max(mx, v); });
      var f = M.plot.frame(ctx, W * 0.62, H, { xmin: 0, xmax: Math.max(40, hist.length), ymin: 0, ymax: Math.min(60, mx),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('الخسارة', 'loss') });
      M.plot.line(ctx, f, hist.map(function (v, i) { return [i, Math.min(60, isFinite(v) ? v : 60)]; }), diverged ? '#ef6472' : '#37d6c2', 1.8);
      M.plot.label(ctx, 14, 18, api.t('الخسارة: خط أفقي عند السقف = انفجار', 'loss: a flat line at the ceiling means divergence'), 'rgba(180,200,220,0.85)');
      // مقياس طول التدرّج
      ctx.save(); ctx.translate(W * 0.64, 0);
      var iw = W * 0.34;
      M.plot.label(ctx, 10, 40, api.t('طول التدرّج', 'gradient norm'), 'rgba(180,200,220,0.85)', 'left', 11, 700);
      var ratio = Math.min(1, gnorm / 20);
      ctx.fillStyle = 'rgba(30,45,65,0.9)'; ctx.fillRect(10, 52, iw, 18);
      ctx.fillStyle = gnorm > 1 ? '#ef6472' : '#5bd97a'; ctx.fillRect(10, 52, iw * ratio, 18);
      M.plot.label(ctx, 10, 88, api.sci(gnorm, 2), gnorm > 1 ? '#ef6472' : '#5bd97a', 'left', 13, 800);
      M.plot.label(ctx, 10, 108, clip ? api.t('القصّ شغّال: الحد 1.0', 'clipping on: cap 1.0') : api.t('القصّ متوقف', 'clipping off'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mG.set(api.sci(gnorm, 2)); mL.set(api.sci(hist.length ? hist[hist.length - 1] : 0, 2)); mEp.set(String(epoch));
      var st2 = diverged ? api.t('انفجار', 'diverged') : gnorm > 1 ? api.t('كبير', 'large') : api.t('مستقر', 'stable');
      mS.set(st2); mS.tone(diverged ? '#ef6472' : gnorm > 1 ? '#f7b23f' : '#5bd97a');
    }
    api.anim(function () { if (epoch < 200 && !diverged) { step(); } draw(); });
    st.paint(draw); build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الانفجار مش مشكلة رياضية نادرة — هو نتيجة مباشرة لضرب أرقام كبيرة. القصّ أرخص حل وأكثره استخدامًا، ومعه تخفيض معدّل التعلّم والتهيئة الصحيحة. بدونهم التدريب بيتحول لـ NaN في ثوانٍ.',
      '<b>Takeaway:</b> Explosion is not a rare mathematical corner: it follows directly from multiplying large numbers. Clipping is the cheapest common fix, together with a lower learning rate and proper initialisation. Without them training turns to NaN in seconds.'));
  }
});
