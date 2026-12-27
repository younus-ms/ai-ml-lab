LAB.define({
  // المحطة 17 — الغابة العشوائية: أشجار كثيرة على عيّنات bootstrap، والقرار بالتصويت.
  // كل شجرة مبنية فعليًا، والدقة محسوبة من تصويت الغابة كله.
  id: 'random-forest', num: 17, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 3l4 6h-8z"/><path d="M12 9l5 7H7z"/><path d="M12 16v5"/><path d="M6 20l3-4M18 20l-3-4"/></svg>',
  title: { ar: 'الغابة العشوائية: تصويت أشجار كثيرة', en: 'Random forest: many trees voting' },
  subtitle: { ar: 'تجميع نماذج', en: 'Ensembling' },
  card: { ar: 'شجرة واحدة بتغلط بثبات؛ عشرون شجرة مختلفة بتغطي أخطاء بعضها.', en: 'One tree errs steadily; twenty different trees cover each other’s errors.' },
  fact: {
    ar: 'كل شجرة بتتدرّب على عيّنة عشوائية بالإرجاع (bootstrap) وبتشوف مجموعة جزئية من الميزات. التصويت بيقلّل التباين من غير ما يزوّد الانحياز كتير، لأن أخطاء الأشجار مش مترابطة. زيادة عدد الأشجار بتحسّن النتيجة لحد تشبّع، وبعدها مكسب ضئيل بتكلفة حساب.',
    en: 'Each tree trains on a bootstrap resample and sees a random subset of features. Voting cuts variance without adding much bias, because the trees’ errors are not correlated. More trees improve the result until saturation, after which gains are small against the cost.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شجرة واحدة (n=1) بعدين 30 — الدقة بترتفع والحد بيبقى أنعم.',
    en: '<b>Try this:</b> one tree, then thirty: accuracy rises and the boundary smooths.'
  },
  source: { label: 'Breiman, Random Forests (Machine Learning 2001)', url: 'https://doi.org/10.1023/A:1010933404324' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.moons(200, 0.18, M.rng(61));
    var nTrees = 7, forest;

    var mN = api.metric({ label: { ar: 'عدد الأشجار', en: 'Trees' } });
    var mAcc = api.metric({ label: { ar: 'دقة الغابة', en: 'Forest accuracy' } });
    var mOne = api.metric({ label: { ar: 'دقة شجرة واحدة', en: 'Single tree' } });
    var mV = api.metric({ label: { ar: 'أصوات الاستعلام', en: 'Probe votes' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الأشجار', en: 'Number of trees' }, min: 1, max: 31, step: 1, value: nTrees,
      oninput: function (v) { nTrees = v; rebuild(); } });
    api.ui.button(api.panel, { label: { ar: 'بيانات جديدة', en: 'New data' }, ghost: true,
      onclick: function () { pts = M.data.moons(200, 0.18, M.rng(Math.floor(Math.random() * 999))); rebuild(); } });

    var single = null;
    function rebuild() {
      forest = M.forest(pts, nTrees, { maxDepth: 5, rnd: M.rng(77) });
      single = M.tree(pts, { maxDepth: 5, minLeaf: 1 });
      mN.set(String(nTrees));
      mAcc.set(api.fmt(M.accuracy(pts, function (p) { return forest.predict(p); }) * 100, 1), '%');
      mOne.set(api.fmt(M.accuracy(pts, function (p) { return single.predict(p); }) * 100, 1), '%');
      var v = forest.votes({ x: 0.2, y: -0.1 });
      mV.set((v[1] || 0) + ' / ' + (v[0] || 0));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.2, xmax: 1.2, ymin: -1.2, ymax: 1.2, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 60, 50, function (x, y) {
        var v = forest.votes({ x: x, y: y });
        var frac = (v[1] || 0) / Math.max(1, (v[0] || 0) + (v[1] || 0));
        return 'rgba(' + Math.round(74 + 165 * frac) + ',' + Math.round(168 - 68 * frac) + ',' + Math.round(224 - 110 * frac) + ',' + (0.12 + 0.22 * Math.abs(frac - 0.5) * 2).toFixed(2) + ')';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.3);
      M.plot.label(ctx, 14, 18, api.t('كل خلية = نسبة أصوات الأشجار، مش قرار شجرة واحدة', 'each cell = the share of tree votes, not one tree’s answer'), 'rgba(180,200,220,0.85)');
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التجميع بيشتغل لما النماذج تغلط في أماكن مختلفة. الغابة بتقلّل التباين من غير ما تكسب انحياز كبير — ولهذا هي الخيار الأول في البيانات الجدولية.',
      '<b>Takeaway:</b> Ensembling works when the models err in different places. A forest cuts variance without buying much bias, which is why it is the default first choice on tabular data.'));
  }
});
