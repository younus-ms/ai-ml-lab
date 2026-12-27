LAB.define({
  // المحطة 25 — لعنة الأبعاد: كل ما الأبعاد تزيد، أقرب جار وأبعد جار بيبقوا متساويين.
  // الأرقام من عيّنات حقيقية في كل بُعد، مش من صيغة محفوظة.
  id: 'curse-dimensionality', num: 25, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20h16M4 20V4"/><path d="M5 8h14M5 13h14M8 5v14M14 5v14" opacity=".5"/><circle cx="12" cy="12" r="1.6"/></svg>',
  title: { ar: 'لعنة الأبعاد: المسافة بتفقد معناها', en: 'The curse of dimensionality: distance loses meaning' },
  subtitle: { ar: 'ليه الأبعاد الكتيرة صعبة', en: 'Why many dimensions hurt' },
  card: { ar: 'في 30 بُعدًا، أقرب نقطة وأبعد نقطة بيبقوا بنفس المسافة تقريبًا — فـ«الجار» مش جار.', en: 'In thirty dimensions the nearest and farthest points sit at almost the same distance, so a “neighbour” is not one.' },
  fact: {
    ar: 'حجم الفضاء بيكبر أُسّيًا مع عدد الأبعاد، والنقاط بتتباعد. النتيجة: (أبعد مسافة ÷ أقرب مسافة) بتقرب من 1. عشان كده طرق المسافة (kNN، k-means) بتضعف في الأبعاد العالية، ولازم تقليل أبعاد أو مقياس أفضل. العيّنة نفسها (200 نقطة) بتغطي الفضاء أقل وأقل.',
    en: 'Volume grows exponentially with dimension and points spread out, so the ratio of farthest to nearest distance approaches 1. Distance-based methods (kNN, k-means) degrade in high dimensions and need dimension reduction or a better metric. The same 200 points cover less and less of the space.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك البُعد من 2 لـ 30 وشوف النسبة وهي بتقرب من 1.',
    en: '<b>Try this:</b> sweep the dimension from 2 to 30 and watch the ratio close in on 1.'
  },
  source: { label: 'Beyer, Goldstein, Ramakrishnan & Shaft, When is “nearest neighbor” meaningful? (ICDT 1999)', url: 'https://doi.org/10.1007/3-540-49257-7_15' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var dim = 10, n = 200, curve = [], stats = null;

    var mRatio = api.metric({ label: { ar: 'أبعد ÷ أقرب', en: 'Farthest ÷ nearest' } });
    var mMin = api.metric({ label: { ar: 'أقرب مسافة', en: 'Nearest distance' } });
    var mMax = api.metric({ label: { ar: 'أبعد مسافة', en: 'Farthest distance' } });
    var mCov = api.metric({ label: { ar: 'تغطية العيّنة', en: 'Sample coverage' } });

    function measure(d) {
      var rnd = M.rng(400 + d);
      var pts = [];
      for (var i = 0; i < n; i++) {
        var p = [];
        for (var j = 0; j < d; j++) p.push(rnd() * 2 - 1);
        pts.push(p);
      }
      // الاستعلام في المركز، ونقيس المسافات الحقيقية في d بُعدًا.
      var q = new Array(d).fill(0), ds = [];
      pts.forEach(function (p) {
        var s = 0;
        for (var j = 0; j < d; j++) s += (p[j] - q[j]) * (p[j] - q[j]);
        ds.push(Math.sqrt(s));
      });
      ds.sort(function (a, b) { return a - b; });
      return { min: ds[1], max: ds[ds.length - 1], ratio: ds[ds.length - 1] / ds[1] };
    }

    function rebuild() {
      curve = [];
      for (var d = 1; d <= 30; d++) { var s = measure(d); curve.push({ d: d, ratio: s.ratio }); }
      stats = measure(dim);
      mRatio.set(api.fmt(stats.ratio, 2)); mRatio.tone(stats.ratio < 1.5 ? '#ef6472' : '#5bd97a');
      mMin.set(api.fmt(stats.min, 2)); mMax.set(api.fmt(stats.max, 2));
      mCov.set(api.fmt(100 / Math.pow(3, dim), 4) + '%');
      draw();
    }
    api.ui.slider(api.panel, { label: { ar: 'عدد الأبعاد', en: 'Dimensions' }, min: 1, max: 30, step: 1, value: dim,
      oninput: function (v) { dim = v; rebuild(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد النقاط', en: 'Number of points' }, min: 50, max: 400, step: 25, value: n,
      oninput: function (v) { n = v; rebuild(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: 1, xmax: 30, ymin: 1, ymax: 3.2, xlabel: api.t('عدد الأبعاد', 'dimensions'),
        ylabel: api.t('أبعد ÷ أقرب', 'farthest ÷ nearest') });
      M.plot.line(ctx, f, [[1, 1], [30, 1]], 'rgba(147,166,192,0.4)', 1, [5, 5]);
      M.plot.line(ctx, f, curve.map(function (c) { return [c.d, Math.min(3.2, c.ratio)]; }), '#37d6c2', 2.4);
      M.plot.dots(ctx, f, [[dim, Math.min(3.2, stats.ratio)]], '#f7b23f', 6);
      M.plot.label(ctx, f.x(dim) + 8, f.y(Math.min(3.2, stats.ratio)) - 8, api.t('الحالي', 'now'), '#f7b23f');
      M.plot.label(ctx, 14, 18, api.t('الخط المتقطّع = 1، أي كل النقاط بنفس المسافة', 'dashed line = 1, all points equally distant'), 'rgba(180,200,220,0.85)');
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> في الأبعاد العالية المسافة بتفقد التمييز، وكل نقطة بتبقى «بعيدة» بنفس القدر. عشان كده بنقلّل الأبعاد، أو بنستخدم تمثيلات متعلّمة (embeddings) بدل الإحداثيات الخام.',
      '<b>Takeaway:</b> In high dimensions distance stops discriminating and every point is equally “far”. That is why we reduce dimensions or use learned representations (embeddings) instead of raw coordinates.'));
  }
});
