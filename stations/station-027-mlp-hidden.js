LAB.define({
  // المحطة 27 — الطبقة المخفية: الشبكة بتحوّل المساحة قبل ما تفصل.
  // نرسم تحوّل النقاط إلى إحداثيات الطبقة المخفية، والحد الفاصل في المساحة الأصلية.
  id: 'mlp-hidden', num: 27, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="5" cy="8" r="2"/><circle cx="5" cy="16" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="8" r="2"/><circle cx="19" cy="16" r="2"/><path d="M7 8.8l3 2M7 15.2l3-2M14 11.4l3-2M14 12.6l3 2"/></svg>',
  title: { ar: 'الطبقة المخفية: بتلف المساحة قبل الفصل', en: 'The hidden layer: it bends space before separating' },
  subtitle: { ar: 'قوة الشبكة', en: 'Where the power comes from' },
  card: { ar: 'الشبكة مش بترسم خط في المساحة الأصلية — بتحوّل النقاط لمساحة تانية وتفصل هناك.', en: 'A network does not draw a line in the original space: it moves the points to another space and separates them there.' },
  fact: {
    ar: 'كل وحدة مخفية بتحسب tanh(w·x + b)، أي بتطوي المساحة. الطبقة الأخيرة بترسم خطًّا في المساحة المطوية. زيادة الوحدات بتزيد عدد الطيّات، فتقدر تمثّل حدودًا أعقد — مع خطر الحفظ لو زادت عن الحاجة.',
    en: 'Each hidden unit computes tanh(w·x + b), which folds the space. The last layer draws a line in the folded space. More units mean more folds, so more complex boundaries become representable, at the risk of memorising when there are more than needed.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> وحدة واحدة بعدين 16 — الحد بيدور من خط لمنحنى مغلق.',
    en: '<b>Try this:</b> one unit, then sixteen: the boundary turns from a line into a closed curve.'
  },
  source: { label: 'Cybenko, Approximation by superpositions of a sigmoidal function (1989)', url: 'https://doi.org/10.1007/BF02551274' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.circles(160, 0.08, M.rng(47));
    var units = 8, net, epoch = 0;

    var mU = api.metric({ label: { ar: 'وحدات مخفية', en: 'Hidden units' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mW = api.metric({ label: { ar: 'عدد الأوزان', en: 'Parameters' } });

    function build() {
      net = M.MLP([2, units, 2], { act: 'tanh', seed: 21 });
      epoch = 0;
      mW.set(String(net.paramCount()));
    }
    api.ui.slider(api.panel, { label: { ar: 'وحدات مخفية', en: 'Hidden units' }, min: 1, max: 16, step: 1, value: units,
      oninput: function (v) { units = v; build(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة التدريب', en: 'Retrain' }, ghost: true, onclick: build });

    function train() {
      pts.forEach(function (p) { net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], 0.08, 0.9); });
      epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.5, H, { xmin: -1.1, xmax: 1.1, ymin: -1.1, ymax: 1.1, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 44, 38, function (x, y) {
        var o = net.forward([x, y]);
        return o[1] > o[0] ? 'rgba(239,100,114,0.14)' : 'rgba(74,168,224,0.14)';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.2);
      M.plot.label(ctx, 12, 16, api.t('المساحة الأصلية: الحد الفاصل', 'original space: the boundary'), 'rgba(180,200,220,0.85)');
      // يمين: إحداثيات الطبقة المخفية (أول وحدتين) — النقاط غالبًا بقت قابلة للفصل بخط
      ctx.save(); ctx.translate(W * 0.52, 0);
      var hs = pts.map(function (p) {
        net.forward([p.x, p.y]);
        var h = net.lastCaches[0].y;
        return { x: h[0], y: h[1] || 0, c: p.c };
      });
      var lo = -1.2, hi = 1.2;
      var f2 = M.plot.frame(ctx, W * 0.48, H, { xmin: lo, xmax: hi, ymin: lo, ymax: hi,
        xlabel: api.t('الوحدة المخفية 1', 'hidden unit 1'), ylabel: api.t('الوحدة المخفية 2', 'hidden unit 2') });
      M.plot.dots(ctx, f2, hs.map(function (h) { return [h.x, h.y]; }), function (h) { return h.c ? '#ef6472' : '#4aa8e0'; }, 2.6);
      M.plot.label(ctx, 10, 16, api.t('نفس النقاط بعد التحوّل', 'the same points after the transform'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mU.set(String(units)); mEp.set(String(epoch));
      mAcc.set(api.fmt(M.accuracy(pts, function (p) { var o = net.forward([p.x, p.y]); return o[1] > o[0] ? 1 : 0; }) * 100, 1), '%');
    }
    api.anim(function () { if (epoch < 700) { train(); train(); } draw(); });
    st.paint(draw); build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> العمق والقوة مش في عدد المعاملات، في التحويلات. الشبكة بتعيد تمثيل البيانات لحد ما تصبح قابلة للفصل بخط، وده اللي بيفسّر ليه الخط المستقيم في آخر طبقة كفاية.',
      '<b>Takeaway:</b> Depth is not about parameter count but about transformations. The network re-represents the data until a straight line suffices, which is why a linear last layer is enough.'));
  }
});
