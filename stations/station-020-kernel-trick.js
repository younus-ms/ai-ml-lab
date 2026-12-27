LAB.define({
  // المحطة 20 — حيلة الـ kernel: حد دائري في 2D = خط مستقيم في 3D.
  // نضيف بُعدًا z = x²+y²، وندرّب مصنّفًا خطيًا هناك، ثم نرجّع الحد للأرض.
  id: 'kernel-trick', num: 20, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><ellipse cx="12" cy="16" rx="8" ry="3.4"/><path d="M12 3v7"/><circle cx="12" cy="6" r="2"/></svg>',
  title: { ar: 'حيلة الـ kernel: المنحنى بقى خطًّا في بُعد تاني', en: 'The kernel trick: the curve becomes a line one dimension up' },
  subtitle: { ar: 'رفع الأبعاد', en: 'Lifting dimensions' },
  card: { ar: 'دائرة صغيرة جوه حلقة: مفيش خط يفصلهم في 2D، لكن فيه مستوى يفصلهم في 3D.', en: 'A small disc inside a ring: no line separates them in 2D, but a plane does in 3D.' },
  fact: {
    ar: 'لو أضفنا للميزة z = x² + y²، كل نقطة بقت (x, y, z). النقاط القريبة من المركز بتبقى z صغير، والحلقة z كبير — فمستوى z = ثابت بيفصلهم. الـ kernel هو حساب الضرب النقطي في الفضاء الأعلى بدون ما نبني الإحداثيات صراحة؛ ولهذا يقدر SVM يتعامل مع حدود منحنية.',
    en: 'Add the feature z = x² + y² and each point becomes (x, y, z). Points near the centre have small z, the ring has large z, so a plane z = constant separates them. A kernel computes the dot product in that higher space without building the coordinates, which is how an SVM handles curved boundaries.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اقفل الـ kernel وشوف الدقة بتنزل — نفس النموذج، مساحة مختلفة.',
    en: '<b>Try this:</b> turn the kernel off and watch accuracy fall: same model, different space.'
  },
  source: { label: 'Boser, Guyon & Vapnik, A training algorithm for optimal margin classifiers (COLT 1992)', url: 'https://doi.org/10.1145/130385.130401' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var pts = [], rnd = M.rng(93);
    for (var i = 0; i < 200; i++) {
      var inner = i % 2 === 0, a = rnd() * Math.PI * 2;
      var r = (inner ? 0.3 : 0.78) + M.gauss(rnd) * 0.05;
      pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r, c: inner ? 0 : 1, r: r });
    }
    var useKernel = true, acc2d = 0, acc3d = 0, thr = 0;

    var mA2 = api.metric({ label: { ar: 'دقة بدون kernel', en: 'Accuracy, no kernel' } });
    var mA3 = api.metric({ label: { ar: 'دقة مع kernel', en: 'Accuracy, with kernel' } });
    var mT = api.metric({ label: { ar: 'عتبة الفصل z', en: 'Separating z' } });
    var mGain = api.metric({ label: { ar: 'الفرق', en: 'Gain' } });

    api.ui.segmented(api.panel, { label: { ar: 'المساحة', en: 'Feature space' }, value: 'k',
      options: [{ value: 'k', label: { ar: 'مع kernel (3D)', en: 'With kernel (3D)' } }, { value: 'n', label: { ar: 'بدون (2D)', en: 'Without (2D)' } }],
      onchange: function (v) { useKernel = v === 'k'; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'عتبة الفصل z', en: 'Separating z' }, min: 0.05, max: 0.85, step: 0.01, value: 0.3,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { thr = v * v; draw(); } });

    // مصنّف خطي في 2D: نستخدم متوسط الفئتين وفرق المتوسطات كاتجاه (بسيط وشفاف).
    function fit2d() {
      var m0 = [0, 0, 0], m1 = [0, 0, 0];
      pts.forEach(function (p) { var m = p.c ? m1 : m0; m[0] += p.x; m[1] += p.y; m[2]++; });
      m0 = [m0[0] / m0[2], m0[1] / m0[2]]; m1 = [m1[0] / m1[2], m1[1] / m1[2]];
      var w = [m1[0] - m0[0], m1[1] - m0[1]];
      var mid = [(m0[0] + m1[0]) / 2, (m0[1] + m1[1]) / 2];
      var b = -(w[0] * mid[0] + w[1] * mid[1]);
      return { w: w, b: b, score: function (p) { return w[0] * p.x + w[1] * p.y + b; } };
    }
    var lin = fit2d();
    thr = 0.09;

    function refresh() {
      acc2d = M.accuracy(pts, function (p) { return lin.score(p) > 0 ? 1 : 0; });
      acc3d = M.accuracy(pts, function (p) { return (p.x * p.x + p.y * p.y) > thr ? 1 : 0; });
      mA2.set(api.fmt(acc2d * 100, 1), '%'); mA3.set(api.fmt(acc3d * 100, 1), '%');
      mT.set(api.fmt(Math.sqrt(thr), 2));
      mGain.set(api.fmt((acc3d - acc2d) * 100, 1), 'pt');
      mGain.tone(acc3d > acc2d ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // يسار: المساحة الأصلية
      var f = M.plot.frame(ctx, W * 0.48, H, { xmin: -1.15, xmax: 1.15, ymin: -1.15, ymax: 1.15, xlabel: 'x', ylabel: 'y' });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.3);
      if (useKernel) {
        ctx.beginPath();
        for (var a = 0; a <= 64; a++) {
          var t = a / 64 * Math.PI * 2, rr = Math.sqrt(thr);
          var px = f.x(Math.cos(t) * rr), py = f.y(Math.sin(t) * rr);
          if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = '#37d6c2'; ctx.lineWidth = 2; ctx.stroke();
      } else {
        var l = [];
        for (var i = 0; i <= 40; i++) {
          var x = -1.15 + 2.3 * i / 40;
          if (Math.abs(lin.w[1]) > 1e-6) l.push([x, -(lin.w[0] * x + lin.b) / lin.w[1]]);
        }
        M.plot.line(ctx, f, l, '#f7b23f', 2);
      }
      M.plot.label(ctx, 14, 18, useKernel ? api.t('الحد في 2D = دائرة (منحنى)', 'in 2D the boundary is a circle') : api.t('الحد في 2D = خط (يفشل)', 'in 2D the boundary is a line (it fails)'), 'rgba(180,200,220,0.85)');
      // يمين: المساحة المرفوعة (r² على المحور الأفقي)
      ctx.save(); ctx.translate(W * 0.50, 0);
      var f2 = M.plot.frame(ctx, W * 0.5, H, { pad: { l: 40, r: 14, t: 24, b: 28 }, xmin: 0, xmax: 0.8, ymin: -0.2, ymax: 1.2,
        xlabel: api.t('z = x² + y²', 'z = x² + y²'), ylabel: api.t('الفئة', 'class') });
      M.plot.dots(ctx, f2, pts.map(function (p) { return [p.r * p.r, p.c + (p.c ? 0.06 : -0.06)]; }),
        function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.6);
      M.plot.line(ctx, f2, [[thr, -0.2], [thr, 1.2]], '#37d6c2', 2);
      M.plot.label(ctx, f2.x(thr) + 6, 34, api.t('مستوى الفصل', 'the separating plane'), '#37d6c2');
      M.plot.label(ctx, 40, 16, api.t('في البُعد z الفئتان بقتا مفصولتين بخط', 'in z the two classes are linearly separable'), 'rgba(180,200,220,0.85)');
      ctx.restore();
    }
    st.paint(draw); refresh();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الـ kernel مش سحر: هو إضافة إحداثيات (هنا z = x²+y²) بحيث الحد يبقى خطًّا. الفرق إن الحساب بيتم بدون بناء الإحداثيات صراحة، وده اللي بيخلّي الحدود المنحنية ممكنة بتكلفة معقولة.',
      '<b>Takeaway:</b> A kernel is not magic: it adds coordinates (here z = x²+y²) so the boundary becomes a line. The point is that the computation happens without building those coordinates explicitly, which makes curved boundaries affordable.'));
  }
});
