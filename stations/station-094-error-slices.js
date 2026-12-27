LAB.define({
  // المحطة 94 — تحليل الأخطاء بالشرائح: الرقم الكلي بيخفي أسوأ شريحة.
  id: 'error-slices', num: 94, category: 'safety',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20V9M10 20V4M16 20v-7M22 20H2"/></svg>',
  title: { ar: 'تحليل الأخطاء: الشرائح اللي الرقم الكلي بيخفيها', en: 'Error analysis: the slices a total hides' },
  subtitle: { ar: 'أربع مجموعات، صعوبة مختلفة', en: 'Four groups, different difficulty' },
  card: { ar: 'قارن الخطأ لكل شريحة قبل وبعد إعادة موازنة التدريب.', en: 'Compare error per slice before and after rebalancing training.' },
  fact: {
    ar: 'بيانات بأربع شرائح، كل واحدة فيها تداخل مختلف بين الفئتين. النموذج خطي واحد بيتدرّب على التوزيع الطبيعي، فبيخدم الشريحة الكبيرة على حساب الصغيرة. زر الموازنة بيعيد أخذ العينات بالتساوي بين الشرائح، فبيقلل خطأ أسوأ شريحة بثمن بسيط على الإجمالي.',
    en: 'Four slices, each with a different overlap between the two classes. One linear model trains on the natural distribution, so it serves the large slice at the expense of the small one. The balance button resamples slices equally, cutting the worst slice error for a small cost to the total.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شوف أسوأ شريحة قبل الموازنة، وبعدها.',
    en: '<b>Try this:</b> read the worst slice before balancing, then after.'
  },
  source: { label: 'Chung et al., Automated Data Slicing (2020); Sagawa et al., Group DRO (ICLR 2020)', url: 'https://arxiv.org/abs/2010.07249' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var rnd = M.rng(94), balanced = false;
    // شرائح: n، تداخل، وإزاحة
    var slices = [
      { name: { ar: 'شريحة A (كبيرة، سهلة)', en: 'slice A (large, easy)' }, n: 600, sep: 2.2 },
      { name: { ar: 'شريحة B (متوسطة)', en: 'slice B (medium)' }, n: 300, sep: 1.3 },
      { name: { ar: 'شريحة C (صغيرة، صعبة)', en: 'slice C (small, hard)' }, n: 120, sep: 0.7 },
      { name: { ar: 'شريحة D (صغيرة جدًا)', en: 'slice D (tiny)' }, n: 60, sep: 0.4 }
    ];
    var data = [];
    slices.forEach(function (s, k) {
      for (var i = 0; i < s.n; i++) {
        var y = i % 2;
        data.push({ x: [y ? s.sep : -s.sep + M.gauss(rnd) * 1.6, M.gauss(rnd) * 1.6], y: y, g: k });
      }
    });
    var w = [0, 0], b = 0;
    function pr(x) { return 1 / (1 + Math.exp(-(w[0] * x[0] + w[1] * x[1] + b))); }
    function train() {
      w = [0, 0]; b = 0;
      for (var ep = 0; ep < 1400; ep++) {
        var pick;
        if (balanced) {
          var g = Math.floor(rnd() * slices.length);
          var sub = data.filter(function (d) { return d.g === g; });
          pick = sub[Math.floor(rnd() * sub.length)];
        } else pick = data[Math.floor(rnd() * data.length)];
        var e = pr(pick.x) - pick.y;
        w[0] -= 0.25 * e * pick.x[0]; w[1] -= 0.25 * e * pick.x[1]; b -= 0.25 * e;
      }
      measure();
    }
    var errs = [], total = 0;
    var mTotal = api.metric({ label: { ar: 'الخطأ الكلي', en: 'Total error' } });
    var mWorst = api.metric({ label: { ar: 'أسوأ شريحة', en: 'Worst slice' } });
    var mGap = api.metric({ label: { ar: 'الفجوة', en: 'Gap (worst − best)' } });
    var mMode = api.metric({ label: { ar: 'وضع التدريب', en: 'Training' } });

    api.ui.toggle(api.panel, { label: { ar: 'موازنة الشرائح', en: 'Balance the slices' }, value: false,
      onLabel: { ar: 'موازنة', en: 'Balanced' }, offLabel: { ar: 'طبيعي', en: 'Natural' },
      onchange: function (v) { balanced = v; train(); } });

    function measure() {
      errs = slices.map(function (s, k) {
        var sub = data.filter(function (d) { return d.g === k; });
        var bad = sub.filter(function (d) { return (pr(d.x) >= 0.5 ? 1 : 0) !== d.y; }).length;
        return bad / sub.length;
      });
      var bad = data.filter(function (d) { return (pr(d.x) >= 0.5 ? 1 : 0) !== d.y; }).length;
      total = bad / data.length;
      mTotal.set((total * 100).toFixed(1) + '%');
      mWorst.set((Math.max.apply(null, errs) * 100).toFixed(1) + '%');
      mGap.set(((Math.max.apply(null, errs) - Math.min.apply(null, errs)) * 100).toFixed(1) + '%');
      mMode.set(balanced ? api.t('موازنة', 'balanced') : api.t('طبيعي', 'natural'));
      mWorst.tone(Math.max.apply(null, errs) > 0.25 ? '#ef6472' : '#5bd97a');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var top = 44, rowH = Math.min(48, (H - top - 40) / slices.length);
      var barW = W - 320;
      M.plot.label(ctx, 20, 24, api.t('نسبة الخطأ لكل شريحة', 'error rate per slice'), 'rgba(160,185,215,0.85)', 'left', 9);
      slices.forEach(function (s, k) {
        var y = top + k * rowH;
        M.plot.label(ctx, 20, y + 16, api.t('شريحة ' + 'ABCD'[k], 'slice ' + 'ABCD'[k]), '#cfdcec', 'left', 11, 700);
        M.plot.label(ctx, 20, y + 30, api.t('n=' + s.n, 'n=' + s.n), 'rgba(160,185,215,0.7)', 'left', 8);
        ctx.fillStyle = 'rgba(255,255,255,0.05)'; ctx.fillRect(110, y + 8, barW, 22);
        var v = errs[k] || 0;
        ctx.fillStyle = v > 0.25 ? 'rgba(239,100,114,0.8)' : v > 0.12 ? 'rgba(247,178,63,0.8)' : 'rgba(55,214,194,0.75)';
        ctx.fillRect(110, y + 8, Math.max(2, barW * Math.min(1, v * 2)), 22);
        M.plot.label(ctx, 110 + barW + 12, y + 19, (v * 100).toFixed(1) + '%', '#e8f2ff', 'left', 11, 700);
      });
      var yb = top + slices.length * rowH + 22;
      M.plot.label(ctx, 20, yb, api.t('الخطأ الكلي ', 'total error ') + (total * 100).toFixed(1) + '%',
        'rgba(200,220,240,0.95)', 'left', 11, 700);
      M.plot.label(ctx, 20, yb + 20, api.t('نفس الميزتين: لو بصيت على الرقم الكلي بس، الشريحة D مش هتبان.',
        'Same two features: look only at the total and slice D stays invisible.'), 'rgba(170,190,215,0.85)', 'left', 9);
    }
    st.paint(draw); train();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الرقم الكلي متوسط بيغطي على الشريحة اللي النموذج فاشل فيها. تحليل الأخطاء بالشرائح بيكشفها، والموازنة بتشتري عدالة الشرائح بثمن صغير في المتوسط — والقرار ده قرار منتج مش قرار رياضة.',
      '<b>Takeaway:</b> A total average hides the slice the model fails on. Slice-level error analysis surfaces it, and balancing buys slice fairness for a small cost in the average. That trade is a product decision, not a mathematical one.'));
  }
});
