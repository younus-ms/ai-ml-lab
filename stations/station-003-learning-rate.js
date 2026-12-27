LAB.define({
  // المحطة 3 — معدّل التعلّم: نفس الشبكة، نفس البيانات، ثلاثة معدّلات بتتدرّب
  // في نفس الوقت. كل منحنى خسارة محسوب من تدريب حقيقي منفصل.
  id: 'learning-rate', num: 3, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20V4"/><path d="M4 20h16"/><path d="M5 6c4 0 3 13 7 13"/><path d="M5 12c6 0 5 8 14 8"/></svg>',
  title: { ar: 'معدّل التعلّم: الخطوة الصغيرة والكبيرة', en: 'Learning rate: the step too small and the step too big' },
  subtitle: { ar: 'ثلاثة تدريبات في وقت واحد', en: 'Three trainings side by side' },
  card: { ar: 'ثلاث نسخ من نفس النموذج بمعدّلات مختلفة — شوف مين بيوصل ومين بيرتد.', en: 'Three copies of one model at three rates. Watch which one arrives and which one explodes.' },
  fact: {
    ar: 'معدّل التعلّم بيحدّد حجم الخطوة على سطح الخسارة. الصغير جدًا بيخلّي التدريب بطيء (والميزانية بتخلص قبل ما يوصل)، والكبير جدًا بيخلي الوزن يتخطى القاع ويرتد، وأحيانًا الخسارة تطلع للأبد (تباعد). القيمة المعقولة بتعتمد على حجم التدرّج، ولهذا الناس بتستخدم جداول تخفيض.',
    en: 'The learning rate sets the step size on the loss surface. Too small and training crawls, running out of budget before it arrives; too large and the weights overshoot the floor, sometimes diverging to infinity. What counts as reasonable depends on gradient size, which is why schedules exist.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك المعدّل الأوسط لحد 0.5 وشوف الخسارة بتطلع. بعدين رجّعه 0.03.',
    en: '<b>Try this:</b> push the middle rate to 0.5 and watch its loss climb. Then bring it back to 0.03.'
  },
  source: { label: 'Bengio, Practical recommendations for gradient-based training (2012), §2.3', url: 'https://arxiv.org/abs/1206.5533' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.circles(160, 0.08, M.rng(9));
    var rates = [0.002, 0.03, 0.35];
    var colors = ['#4aa8e0', '#37d6c2', '#ef6472'];
    var washes = ['rgba(74,168,224,0.12)', 'rgba(55,214,194,0.12)', 'rgba(239,100,114,0.12)'];
    var nets = rates.map(function (r, i) {
      return { r: r, net: M.MLP([2, 8, 8, 2], { act: 'tanh', seed: 100 + i }), hist: [], acc: 0 };
    });
    var epoch = 0;
    var mE = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mBest = api.metric({ label: { ar: 'أفضل دقة', en: 'Best accuracy' } });
    var mStatus = api.metric({ label: { ar: 'الحالة', en: 'Status' } });

    var rateSliders = rates.map(function (r, i) {
      return api.ui.slider(api.panel, {
        label: { ar: 'معدّل التعلّم ' + (i + 1), en: 'Learning rate ' + (i + 1) }, min: 0.001, max: 0.6, step: 0.001, value: r,
        format: function (v) { return v.toFixed(3); },
        oninput: function (v) { nets[i].r = v; nets[i].hist = []; nets[i].net = M.MLP([2, 8, 8, 2], { act: 'tanh', seed: 100 + i }); }
      });
    });
    api.ui.button(api.panel, {
      label: { ar: 'إعادة التدريب', en: 'Restart all' }, ghost: true,
      onclick: function () {
        nets.forEach(function (n, i) { n.net = M.MLP([2, 8, 8, 2], { act: 'tanh', seed: 100 + i }); n.hist = []; n.acc = 0; });
        epoch = 0;
      }
    });

    function trainEpoch(n) {
      var loss = 0;
      pts.forEach(function (p) {
        var t = [p.c === 1 ? 0 : 1, p.c === 1 ? 1 : 0];
        loss += n.net.backward([p.x, p.y], t, n.r, 0.9);
      });
      n.hist.push(loss / pts.length);
      if (n.hist.length > 300) n.hist.shift();
      n.acc = M.accuracy(pts, function (p) {
        var o = n.net.forward([p.x, p.y]); return o[1] > o[0] ? 1 : 0;
      });
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // مقياس لوغاريتمي: الخسارة بتنزل بأوامر كبيرة، والخطي بيخفي الفرق بين 0.7 و0.01.
      var maxL = 0.02;
      nets.forEach(function (n) { n.hist.forEach(function (v) { if (isFinite(v) && v > maxL) maxL = v; }); });
      var ly = function (v) { return Math.log10(Math.max(1e-4, v)); };
      var f = M.plot.frame(ctx, W * 0.56, H, { xmin: 0, xmax: Math.max(40, epoch), ymin: -4, ymax: Math.max(0, ly(maxL)),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('الخسارة (log)', 'loss (log)') });
      nets.forEach(function (n, i) {
        M.plot.line(ctx, f, n.hist.filter(function (v) { return isFinite(v); }).map(function (v, k) { return [k, ly(v)]; }), colors[i], 2);
      });
      ctx.save(); ctx.translate(W * 0.58, 0);
      var f2 = M.plot.frame(ctx, W * 0.42, H, { pad: { l: 10, r: 10, t: 22, b: 26 }, xmin: -1, xmax: 1, ymin: -1, ymax: 1, grid: false });
      // حدود القرار الثلاثة على نفس البيانات
      // مناطق القرار الثلاثة: كل شبكة تلوي منطقتها بلونها بشفافية، فترى الثلاثة متراكبة.
      for (var gx = 0; gx < 56; gx++) for (var gy = 0; gy < 44; gy++) {
        var x = -1 + 2 * gx / 55, y = -1 + 2 * gy / 43;
        nets.forEach(function (n, i) {
          var o = n.net.forward([x, y]);
          if (o[1] > o[0]) {
            ctx.fillStyle = washes[i];
            ctx.fillRect(f2.x(x) - 3, f2.y(y) - 3, (f2.box.x1 - f2.box.x0) / 55 + 1, (f2.box.y1 - f2.box.y0) / 43 + 1);
          }
        });
      }
      M.plot.dots(ctx, f2, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2);
      ctx.restore();
      // مفتاح الألوان
      nets.forEach(function (n, i) {
        M.plot.label(ctx, 20 + i * 108, 16, 'lr ' + n.r.toFixed(3), colors[i], 'left', 10.5, 700);
      });
    }

    api.anim(function () {
      if (epoch < 120) { nets.forEach(trainEpoch); epoch++; }
      var best = Math.max.apply(null, nets.map(function (n) { return n.acc; }));
      var worst = Math.min.apply(null, nets.map(function (n) { return n.acc; }));
      mE.set(String(epoch)); mBest.set(api.fmt(best * 100, 1), '%');
      mStatus.set(api.t(best > 0.9 ? 'اتعلّم' : 'لسه', best > 0.9 ? 'learned' : 'still learning'));
      mStatus.tone(best > 0.9 ? '#5bd97a' : '#f7b23f');
      draw();
    });
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> نفس البيانات ونفس الشبكة، والفرق كله في حجم الخطوة. الصغير بيوصل متأخر، والكبير بيرتد أو ينفجر. في التدريب الحقيقي بيبدأوا كبير وينزّلوه بالتدريج (warmup ثم decay).',
      '<b>Takeaway:</b> Same data, same network; the only difference is step size. Small arrives late, large bounces or diverges. Real training starts larger and decays on a schedule (warmup, then decay).'));
    for (var warm = 0; warm < 50; warm++) nets.forEach(trainEpoch);
    epoch = 50;
    st.paint(draw);
    draw();
  }
});
