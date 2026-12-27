LAB.define({
  // المحطة 22 — PCA: نجد اتجاه أكبر تباين في البيانات ونعرض البيانات عليه.
  // المتجهات الذاتية محسوبة بطريقة القوة على مصفوفة التغاير الفعلية.
  id: 'pca', num: 22, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18L18 6"/><path d="M7 20l10-6" opacity=".5"/><circle cx="9" cy="14" r="1.6"/><circle cx="13" cy="11" r="1.6"/><circle cx="16" cy="8" r="1.6"/></svg>',
  title: { ar: 'PCA: الاتجاه اللي فيه أكبر معلومة', en: 'PCA: the direction that carries the most information' },
  subtitle: { ar: 'تقليل الأبعاد', en: 'Dimensionality reduction' },
  card: { ar: 'المكوّن الأول هو الاتجاه اللي البيانات بتتشتت فيه أكتر — والباقي ضجيج.', en: 'The first component is the direction the data spreads along most; the rest is mostly noise.' },
  fact: {
    ar: 'PCA بيحسب مصفوفة التغاير، وبيطلع متجهاتها الذاتية. المتجه الأول هو اتجاه أكبر تباين، وقيمته الذاتية هي مقدار هذا التباين. لو عرضنا البيانات على المكوّن الأول بس، بنحوّل بُعدين لبُعد واحد بأقل خسارة ممكنة (بمعنى المربعات الصغرى). النسبة المعروضة هي مقدار التباين المحفوظ.',
    en: 'PCA builds the covariance matrix and takes its eigenvectors. The first eigenvector is the direction of greatest variance and its eigenvalue is how much. Projecting onto the first component alone turns two dimensions into one with the least squared loss. The ratio shown is the share of variance kept.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد الضجيج في البُعد التاني — نسبة التباين المحفوظة بتنزل، أي إن البُعد التاني بقى فيه معلومة.',
    en: '<b>Try this:</b> raise the noise along the second axis: the variance kept drops, meaning the second dimension now carries information.'
  },
  source: { label: 'Jolliffe, Principal Component Analysis (2nd ed., 2002)', url: 'https://doi.org/10.1007/b98835' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var stretch = 0.75, noise = 0.18, pts, pca;

    var mR1 = api.metric({ label: { ar: 'تباين المكوّن 1', en: 'PC1 variance' } });
    var mR2 = api.metric({ label: { ar: 'تباين المكوّن 2', en: 'PC2 variance' } });
    var mKeep = api.metric({ label: { ar: 'المحفوظ', en: 'Variance kept' } });
    var mAng = api.metric({ label: { ar: 'زاوية المكوّن 1', en: 'PC1 angle' } });

    function rebuild() {
      var rnd = M.rng(37), out = [];
      for (var i = 0; i < 140; i++) {
        var a = M.gauss(rnd) * stretch, b = M.gauss(rnd) * noise;
        // تدوير 35 درجة: يجعل الاتجاه الحقيقي مائلًا وليس على المحور
        var th = 35 * Math.PI / 180;
        out.push({ x: a * Math.cos(th) - b * Math.sin(th), y: a * Math.sin(th) + b * Math.cos(th), c: 0 });
      }
      pts = out;
      pca = M.pca(pts, 2);
      var l1 = Math.max(0, pca.comps[0].lambda), l2 = Math.max(0, pca.comps[1].lambda);
      mR1.set(api.fmt(l1, 4)); mR2.set(api.fmt(l2, 4));
      mKeep.set(api.fmt(l1 / (l1 + l2) * 100, 1), '%');
      mAng.set(api.fmt(Math.atan2(pca.comps[0].v[1], pca.comps[0].v[0]) * 180 / Math.PI, 1), '°');
      draw();
    }
    api.ui.slider(api.panel, { label: { ar: 'الانتشار على المحور الطويل', en: 'Spread along the long axis' }, min: 0.2, max: 1.4, step: 0.02, value: stretch,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { stretch = v; rebuild(); } });
    api.ui.slider(api.panel, { label: { ar: 'ضجيج المحور القصير', en: 'Noise on the short axis' }, min: 0.02, max: 0.6, step: 0.01, value: noise,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { noise = v; rebuild(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.58, H, { xmin: -1.6, xmax: 1.6, ymin: -1.6, ymax: 1.6, xlabel: 'x', ylabel: 'y' });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), 'rgba(120,200,230,0.8)', 2.4);
      // المكوّنان مرسومان بطول جذر القيمة الذاتية
      pca.comps.forEach(function (c, i) {
        var len = Math.sqrt(Math.max(0, c.lambda)) * 2.2;
        var x0 = pca.mean[0], y0 = pca.mean[1];
        M.plot.line(ctx, f, [[x0, y0], [x0 + c.v[0] * len, y0 + c.v[1] * len]], i === 0 ? '#37d6c2' : 'rgba(247,178,63,0.75)', i === 0 ? 2.6 : 1.8);
      });
      // المسقط على المكوّن الأول: خطوط رأسية من كل نقطة إلى المحور
      pts.slice(0, 60).forEach(function (p) {
        var d = pca.project(p);
        var px = pca.mean[0] + pca.comps[0].v[0] * d[0], py = pca.mean[1] + pca.comps[0].v[1] * d[0];
        ctx.strokeStyle = 'rgba(55,214,194,0.18)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(f.x(p.x), f.y(p.y)); ctx.lineTo(f.x(px), f.y(py)); ctx.stroke();
      });
      M.plot.label(ctx, 14, 18, api.t('الأخضر = المكوّن 1 · الأصفر = المكوّن 2', 'green = PC1 · amber = PC2'), 'rgba(180,200,220,0.85)');
      // شريط نسبة التباين
      ctx.save(); ctx.translate(W * 0.60, 0);
      var iw = W * 0.36, bh = 26;
      var l1 = Math.max(0, pca.comps[0].lambda), l2 = Math.max(0, pca.comps[1].lambda), tot = l1 + l2 || 1;
      ctx.fillStyle = '#37d6c2'; ctx.fillRect(10, 60, iw * (l1 / tot), bh);
      ctx.fillStyle = '#f7b23f'; ctx.fillRect(10 + iw * (l1 / tot), 60, iw * (l2 / tot), bh);
      M.plot.label(ctx, 10, 50, api.t('توزيع التباين بين المكوّنين', 'variance split between components'), 'rgba(180,200,220,0.85)');
      M.plot.label(ctx, 10, 108, 'PC1 ' + Math.round(l1 / tot * 100) + '%', '#37d6c2', 'left', 12, 700);
      M.plot.label(ctx, 10, 128, 'PC2 ' + Math.round(l2 / tot * 100) + '%', '#f7b23f', 'left', 12, 700);
      // توزيع المسقط على المحور الأول
      var proj = pts.map(function (p) { return pca.project(p)[0]; });
      var mn = Math.min.apply(null, proj), mx = Math.max.apply(null, proj);
      for (var i = 0; i < proj.length; i++) {
        var px2 = 10 + (proj[i] - mn) / (mx - mn + 1e-9) * iw;
        ctx.fillStyle = 'rgba(120,200,230,0.5)'; ctx.fillRect(px2, 170 + (i % 8) * 7, 2, 3);
      }
      M.plot.label(ctx, 10, 160, api.t('البيانات بعد المسقط على بُعد واحد', 'the data projected onto one dimension'), 'rgba(180,200,220,0.85)');
      ctx.restore();
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> PCA بيلاقي الاتجاهات اللي فيها تباين، مش اللي فيها «معنى». لو المعلومة المهمة في اتجاه ضعيف التباين، PCA بيرميها. ولهذا بنستخدمه للضغط والتصوير، بحذر في القرارات.',
      '<b>Takeaway:</b> PCA finds directions of variance, not directions of meaning. If the important signal sits in a low-variance direction, PCA discards it. That is why it is used for compression and visualisation, and cautiously for decisions.'));
  }
});
