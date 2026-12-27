LAB.define({
  // المحطة 15 — نايف بايز: نحسب احتمال كل فئة من متوسطات وتباينات الميزات،
  // ثم نضرب الافتراضات (استقلال) ونقارن. الأرقام من البيانات نفسها.
  id: 'naive-bayes', num: 15, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18c3 0 3-12 6-12s3 12 6 12"/><path d="M4 18c4 0 6-8 10-8"/><path d="M4 20h16"/></svg>',
  title: { ar: 'نايف بايز: احتمال مضروب بافتراض بسيط', en: 'Naive Bayes: probabilities multiplied under one assumption' },
  subtitle: { ar: 'مصنّف احتمالي', en: 'A probabilistic classifier' },
  card: { ar: 'بيحسب احتمال كل ميزة داخل كل فئة، ويضربهم — وده اللي بيخلّيه سريع وبسيط.', en: 'It measures each feature’s likelihood inside each class and multiplies them, which is what makes it fast and simple.' },
  fact: {
    ar: 'القاعدة: P(c|x) ∝ P(c)·Π P(x_i|c). الافتراض «النايف» أن الميزات مستقلة داخل الفئة، وده غالبًا غلط — ومع ذلك المصنّف بيشتغل كويس لأن الترتيب بين الفئات بيبقى صح. الشكل هنا: لكل فئة توزيع طبيعي بمتوسط وتباين محسوبين من نقاطها.',
    en: 'The rule: P(c|x) ∝ P(c)·Π P(x_i|c). The “naive” part is assuming features are independent within a class, which is usually false, yet the classifier often works because the ranking between classes stays right. Here each class gets a normal distribution whose mean and variance come from its own points.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد تداخل الفئتين — الحد الفاصل بيفضل خطًّا أو منحنى بسيط، والثقة بتقل.',
    en: '<b>Try this:</b> increase the overlap: the boundary stays simple while the confidence drops.'
  },
  source: { label: 'Zhang, The optimality of naive Bayes (FLAIRS 2004)', url: 'https://www.aaai.org/Papers/FLAIRS/2004/FLAIRS04-109.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var sep = 1, pts, nb;
    var mA = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mP0 = api.metric({ label: { ar: 'متوسط الفئة 0', en: 'Class 0 mean' } });
    var mP1 = api.metric({ label: { ar: 'متوسط الفئة 1', en: 'Class 1 mean' } });
    var mV = api.metric({ label: { ar: 'تباين الفئة 1', en: 'Class 1 variance' } });

    function rebuild() {
      var rnd = M.rng(41);
      pts = [];
      for (var i = 0; i < 180; i++) {
        var c = i % 2;
        pts.push({
          x: (c ? 0.55 : -0.45) * sep + M.gauss(rnd) * 0.32,
          y: (c ? 0.35 : -0.3) * sep + M.gauss(rnd) * 0.32, c: c
        });
      }
      nb = M.nb(pts);
      var acc = M.accuracy(pts, function (p) { return nb.predict(p); });
      mA.set(api.fmt(acc * 100, 1), '%'); mA.tone(acc > 0.85 ? '#5bd97a' : '#f7b23f');
      mP0.set(nb.stats[0].mx.toFixed(2) + ', ' + nb.stats[0].my.toFixed(2));
      mP1.set(nb.stats[1].mx.toFixed(2) + ', ' + nb.stats[1].my.toFixed(2));
      mV.set(nb.stats[1].vx.toFixed(3));
      draw();
    }
    api.ui.slider(api.panel, { label: { ar: 'تباعد الفئتين', en: 'Class separation' }, min: 0.3, max: 2, step: 0.05, value: sep,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { sep = v; rebuild(); } });
    api.ui.button(api.panel, { label: { ar: 'بيانات جديدة', en: 'New data' }, ghost: true,
      onclick: function () { sep = 0.3 + Math.random() * 1.7; rebuild(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -2, xmax: 2, ymin: -2, ymax: 2, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 64, 52, function (x, y) {
        return nb.predict({ x: x, y: y }) ? 'rgba(239,100,114,0.10)' : 'rgba(74,168,224,0.10)';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.4);
      // منحنيات الكثافة لكل فئة على المحور الأفقي
      [0, 1].forEach(function (k) {
        var s = nb.stats[k], curve = [];
        for (var i = 0; i <= 120; i++) {
          var xx = -2 + 4 * i / 120;
          var d = Math.exp(-(xx - s.mx) * (xx - s.mx) / (2 * s.vx)) / Math.sqrt(2 * Math.PI * s.vx);
          curve.push([xx, s.my + d * (k ? 0.9 : -0.9)]);
        }
        M.plot.line(ctx, f, curve, k ? 'rgba(239,100,114,0.85)' : 'rgba(74,168,224,0.85)', 2);
      });
      M.plot.label(ctx, 14, 18, api.t('المنحنيات = كثافة كل فئة على المحور الأفقي', 'curves = each class’s density along x'), 'rgba(180,200,220,0.85)');
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> افتراض خاطئ (الاستقلال) لسه بيعطي مصنّفًا مفيدًا، لأن القرار بيعتمد على ترتيب الاحتمالات لا على دقتها. ولهذا نايف بايز ممتاز كنموذج أولي سريع، وضعيف لما تحتاج ثقة معايرة.',
      '<b>Takeaway:</b> A false assumption (independence) still yields a useful classifier, because the decision needs the ranking of probabilities, not their exact value. That makes naive Bayes a strong quick baseline and a poor source of calibrated confidence.'));
  }
});
