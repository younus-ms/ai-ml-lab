LAB.define({
  // المحطة 26 — مقياس الميزات: ميزة بوحدات صغيرة جدًا وميزة بوحدات كبيرة.
  // نفس الانحدار اللوجستي، ونفس المعدّل: الفرق في التدريب فقط.
  id: 'feature-scaling', num: 26, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20h16"/><path d="M6 16v-3M10 16V9M14 16v-5M18 16v-7"/></svg>',
  title: { ar: 'مقياس الميزات: نفس النموذج، سرعة مختلفة', en: 'Feature scaling: same model, different speed' },
  subtitle: { ar: 'ليه نُوحّد الوحدات', en: 'Why we standardise' },
  card: { ar: 'ميزة بالمليمتر وميزة بالكيلومتر: التدرّج بيتحرّك في اتجاه الميزة الكبيرة ويهمل الصغيرة.', en: 'One feature in millimetres, one in kilometres: the gradient follows the big one and ignores the small one.' },
  fact: {
    ar: 'لو الميزات بمقاييس مختلفة، سطح الخسارة بيبقى ممدودًا في اتجاه واحد، فالتدرّج بيتذبذب ويحتاج خطوات كثيرة. التوحيد (x − μ)/σ بيخلّي الاتجاهات متقاربة، فالتدريب بيوصل أسرع بنفس المعدّل. الأوزان في النهاية بتختلف، لكن القرار نفسه.',
    en: 'With features on different scales the loss surface is stretched along one direction, so the gradient zig-zags and needs many steps. Standardising, (x − μ)/σ, evens the directions and training arrives faster at the same rate. The final weights differ, the decision does not.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اقفل التوحيد وشوف الخسارة بعد 200 دورة — لسه عالية.',
    en: '<b>Try this:</b> switch standardisation off and read the loss after 200 epochs: still high.'
  },
  source: { label: 'LeCun et al., Efficient BackProp (1998), §4.3 input normalisation', url: 'http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var rnd = M.rng(63), raw = [];
    for (var i = 0; i < 180; i++) {
      var c = i % 2;
      // الميزة الأولى بوحدات صغيرة (0.002) والثانية بوحدات كبيرة (200)
      raw.push({ x: (c ? 0.006 : -0.004) + M.gauss(rnd) * 0.003, y: (c ? 120 : -90) + M.gauss(rnd) * 55, c: c });
    }
    var scale = true, nets, hist = { raw: [], scaled: [] }, epoch = 0;

    var mLoss = api.metric({ label: { ar: 'الخسارة الآن', en: 'Loss now' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mState = api.metric({ label: { ar: 'الحالة', en: 'Mode' } });

    function stats() {
      var mx = 0, my = 0;
      raw.forEach(function (p) { mx += p.x; my += p.y; });
      mx /= raw.length; my /= raw.length;
      var sx = 0, sy = 0;
      raw.forEach(function (p) { sx += Math.pow(p.x - mx, 2); sy += Math.pow(p.y - my, 2); });
      return { mx: mx, my: my, sx: Math.sqrt(sx / raw.length) || 1, sy: Math.sqrt(sy / raw.length) || 1 };
    }
    var S = stats();
    function vec(p) {
      return scale ? [(p.x - S.mx) / S.sx, (p.y - S.my) / S.sy] : [p.x, p.y];
    }
    function build() {
      nets = M.MLP([2, 4, 2], { act: 'tanh', seed: 9 });
      hist = { raw: [], scaled: [] }; epoch = 0;
    }
    api.ui.toggle(api.panel, { label: { ar: 'توحيد الميزات', en: 'Standardise features' }, value: true,
      onLabel: { ar: 'مفعّل', en: 'On' }, offLabel: { ar: 'متوقف', en: 'Off' },
      onchange: function (v) { scale = v; build(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true, onclick: build });

    function train() {
      var loss = 0;
      raw.forEach(function (p) {
        var v = vec(p);
        loss += nets.backward(v, [p.c ? 0 : 1, p.c ? 1 : 0], scale ? 0.15 : 0.15, 0.9);
      });
      hist[scale ? 'scaled' : 'raw'].push(loss / raw.length);
      epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.56, H, { xmin: -0.012, xmax: 0.012, ymin: -220, ymax: 240,
        xlabel: api.t('ميزة 1 (وحدات صغيرة)', 'feature 1 (tiny units)'), ylabel: api.t('ميزة 2 (وحدات كبيرة)', 'feature 2 (large units)') });
      M.plot.dots(ctx, f, raw.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.4);
      M.plot.label(ctx, 14, 18, api.t('المحوران بمقياسين مختلفين تمامًا', 'the two axes are on wildly different scales'), 'rgba(180,200,220,0.85)');
      // منحنى الخسارة
      ctx.save(); ctx.translate(W * 0.58, 0);
      var h = hist[scale ? 'scaled' : 'raw'];
      var mx = Math.max(0.02, Math.min(3, Math.max.apply(null, h.concat([0.3]))));
      var f2 = M.plot.frame(ctx, W * 0.42, H, { pad: { l: 34, r: 14, t: 24, b: 28 }, xmin: 0, xmax: Math.max(50, epoch),
        ymin: 0, ymax: mx, xlabel: api.t('دورة', 'epoch'), ylabel: api.t('الخسارة', 'loss') });
      M.plot.line(ctx, f2, h.map(function (v, i) { return [i, Math.min(mx, v)]; }), scale ? '#37d6c2' : '#ef6472', 2);
      M.plot.label(ctx, 34, 14, scale ? api.t('موحَّد', 'standardised') : api.t('بدون توحيد', 'unscaled'), scale ? '#37d6c2' : '#ef6472');
      ctx.restore();
      var loss = h.length ? h[h.length - 1] : 0;
      mLoss.set(api.fmt(loss, 4)); mEp.set(String(epoch));
      var acc = raw.filter(function (p) { var o = nets.forward(vec(p)); return (o[1] > o[0] ? 1 : 0) === p.c; }).length / raw.length;
      mAcc.set(api.fmt(acc * 100, 1), '%');
      mState.set(api.t(scale ? 'موحَّد' : 'خام', scale ? 'standardised' : 'raw'));
    }

    api.anim(function () { if (epoch < 400) { train(); train(); } draw(); });
    st.paint(draw); build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التوحيد مش تحسين تجميلي: هو تغيير في شكل سطح الخسارة. نفس النموذج ونفس المعدّل، لكن بلا توحيد التدرّج بيتحرّك في اتجاه واحد ويحتاج وقتًا أطول بكتير. ولهذا هو أول خطوة في أي pipeline.',
      '<b>Takeaway:</b> Standardisation is not cosmetic: it reshapes the loss surface. Same model, same learning rate, but unscaled the gradient moves along one direction and needs far longer. That is why it is step one in any pipeline.'));
  }
});
