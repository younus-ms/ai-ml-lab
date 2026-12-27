LAB.define({
  // المحطة 30 — التهيئة: أوزان البداية تحدّد إذا كانت الإشارة توصل ولا تختفي.
  // نقيس انحراف تنشيط الطبقات فعليًا عبر 8 طبقات، وندرّب فعليًا.
  id: 'initialisation', num: 30, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="6" cy="12" r="2"/><circle cx="12" cy="7" r="2"/><circle cx="12" cy="17" r="2"/><circle cx="18" cy="12" r="2"/><path d="M8 12l2-3M8 12l2 3M14 8l2 3M14 16l2-3"/></svg>',
  title: { ar: 'التهيئة: من أين تبدأ الأوزان', en: 'Initialisation: where the weights start' },
  subtitle: { ar: 'صفر أم عشوائي', en: 'Zero or random' },
  card: { ar: 'لو بدأت كل الأوزان صفر، كل الخلايا بتتعلم نفس الحاجة. لو كبيرة، الإشارة بتنفجر.', en: 'Start every weight at zero and every unit learns the same thing; start too large and the signal explodes.' },
  fact: {
    ar: 'الأوزان الصفرية بتخلّي كل الخلايا في الطبقة متطابقة، فالتدرّج متطابق، فتبقى متطابقة للأبد (تماثل). العشوائية بتكسر التماثل، لكن المقياس مهم: صغير جدًا = الإشارة بتتلاشى طبقة بعد طبقة، كبير جدًا = بتنفجر. He/Xavier بيختاروا المقياس من عدد المدخلات.',
    en: 'Zero weights make every unit in a layer identical, so their gradients are identical and they stay identical forever (symmetry). Randomness breaks the symmetry, but the scale matters: too small and the signal fades layer by layer, too large and it explodes. He and Xavier set the scale from the fan-in.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اختار «صفر» وشوف الدقة ثابتة عند 50% — كل الخلايا متطابقة.',
    en: '<b>Try this:</b> pick “zero” and watch accuracy sit at 50%: every unit is identical.'
  },
  source: { label: 'He, Zhang, Ren & Sun, Delving deep into rectifiers (ICCV 2015)', url: 'https://arxiv.org/abs/1502.01852' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.xor(200, 0.1, M.rng(59));
    var scheme = 'he', depth = 8, net, actStats = [], epoch = 0, acc = 0;

    var mStd = api.metric({ label: { ar: 'انحراف آخر طبقة', en: 'Last layer std' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mState = api.metric({ label: { ar: 'الحالة', en: 'Signal' } });

    function build() {
      var rnd = M.rng(71), sizes = [2];
      for (var i = 0; i < depth; i++) sizes.push(8);
      sizes.push(2);
      net = M.MLP(sizes, { act: 'relu', seed: 71 });
      // إعادة تهيئة الأوزان حسب الطريقة المختارة: صفر، صغير، كبير، أو He.
      net.W.forEach(function (layer) {
        layer.forEach(function (row, i) {
          for (var j = 0; j < row.length; j++) {
            var fanIn = row.length;
            row[j] = scheme === 'zero' ? 0
              : scheme === 'small' ? M.gauss(rnd) * 0.001
              : scheme === 'large' ? M.gauss(rnd) * 2.5
              : M.gauss(rnd) * Math.sqrt(2 / fanIn);
          }
        });
      });
      epoch = 0; acc = 0;
      measure();
    }
    api.ui.segmented(api.panel, { label: { ar: 'طريقة التهيئة', en: 'Initialisation' }, value: 'he',
      options: [{ value: 'zero', label: { ar: 'صفر', en: 'Zero' } }, { value: 'small', label: { ar: 'صغيرة', en: 'Small' } },
        { value: 'he', label: { ar: 'He', en: 'He' } }, { value: 'large', label: { ar: 'كبيرة', en: 'Large' } }],
      onchange: function (v) { scheme = v; build(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد الطبقات المخفية', en: 'Hidden layers' }, min: 2, max: 10, step: 1, value: depth,
      oninput: function (v) { depth = v; build(); } });

    // قياس انحراف التنشيط في كل طبقة على نفس المدخلات: يكشف التلاشي والانفجار.
    function measure() {
      var sample = pts.slice(0, 40);
      actStats = [];
      for (var l = 0; l < depth; l++) {
        var vals = [];
        sample.forEach(function (p) {
          net.forward([p.x, p.y]);
          var h = net.lastCaches[l].y;
          for (var i = 0; i < h.length; i++) vals.push(h[i]);
        });
        var mean = vals.reduce(function (a, b) { return a + b; }, 0) / vals.length;
        var sd = Math.sqrt(vals.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / vals.length);
        actStats.push(sd);
      }
    }

    function train() {
      pts.forEach(function (p) { net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], 0.05, 0.9); });
      epoch++;
      acc = M.accuracy(pts, function (p) { var o = net.forward([p.x, p.y]); return o[1] > o[0] ? 1 : 0; });
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var last = actStats[actStats.length - 1] || 0;
      var mx = Math.max(0.02, Math.min(6, Math.max.apply(null, actStats)));
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: depth, ymin: 0, ymax: mx,
        xlabel: api.t('الطبقة', 'layer'), ylabel: api.t('انحراف التنشيط', 'activation std') });
      M.plot.line(ctx, f, actStats.map(function (v, i) { return [i + 0.5, Math.min(mx, v)]; }), '#37d6c2', 2.4);
      M.plot.dots(ctx, f, actStats.map(function (v, i) { return [i + 0.5, Math.min(mx, v)]; }), '#37d6c2', 3.4);
      M.plot.label(ctx, 14, 18, api.t('انحراف التنشيط عبر الطبقات — لو نزل للصفر الإشارة ماتت', 'activation std across layers: reaching zero means a dead signal'), 'rgba(180,200,220,0.85)');
      mStd.set(api.fmt(last, 4)); mAcc.set(api.fmt(acc * 100, 1), '%'); mEp.set(String(epoch));
      var state = scheme === 'zero' ? api.t('تماثل', 'symmetry')
        : last < 1e-3 ? api.t('تلاشي', 'vanishing') : last > 3 ? api.t('انفجار', 'exploding') : api.t('سليم', 'healthy');
      mState.set(state);
      mState.tone(state === api.t('سليم', 'healthy') ? '#5bd97a' : '#ef6472');
    }
    api.anim(function () { if (epoch < 200) { train(); if (epoch % 10 === 0) measure(); } draw(); });
    st.paint(draw); build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> البداية مش تفصيلة: صفر بيمنع التعلّم تمامًا، والصغيرة بتقتل الإشارة قبل آخر طبقة، والكبيرة بتفجّرها. He/Xavier بيحافظوا على حجم الإشارة عبر الطبقات — وده شرط للتدريب العميق.',
      '<b>Takeaway:</b> The start is not a detail: zeros stop learning outright, small values kill the signal before the last layer, large ones blow it up. He/Xavier keep the signal’s size across layers, which is a condition for deep training.'));
  }
});
