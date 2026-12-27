LAB.define({
  // المحطة 85 — الخصوصية التفاضلية: ضوضاء مضبوطة مقابل دقة الاستعلام.
  id: 'differential-privacy', num: 85, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="5" y="10" width="14" height="10" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/><circle cx="12" cy="15" r="1.4"/></svg>',
  title: { ar: 'الخصوصية التفاضلية: ضوضاء محسوبة', en: 'Differential privacy: measured noise' },
  subtitle: { ar: 'آلية لابلاس وميزانية ε', en: 'The Laplace mechanism and a budget ε' },
  card: { ar: 'بنضيف ضوضاء بحجم معروف، فالناتج ما بيكشفش فردًا واحدًا.', en: 'Add noise of a known size and the output cannot reveal one individual.' },
  fact: {
    ar: 'آلية لابلاس: الجواب = القيمة الحقيقية + ضوضاء لابلاس بمقياس Δ/ε، حيث Δ حساسية الاستعلام (أقصى تغيير من فرد واحد). ε صغيرة = خصوصية أقوى وخطأ أكبر. الميزانية بتتجمع: كل استعلام بيصرف ε، فـk استعلامات بتصرف تقريبًا k·ε. الرسم بيوضّح التوزيع اللي بيتنشر فعلًا مقابل القيمة الحقيقية.',
    en: 'The Laplace mechanism answers with the true value plus Laplace noise of scale Δ/ε, where Δ is the query sensitivity (the largest change from one individual). Small ε means stronger privacy and more error. The budget composes: each query spends ε, so k queries spend about k·ε. The plot shows the distribution actually released against the true value.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ε = 0.1 ثم 5 — شوف انتشار الضوضاء وحجم الخطأ.',
    en: '<b>Try this:</b> ε = 0.1 then 5: watch the noise spread and the error.'
  },
  source: { label: 'Dwork & Roth, The Algorithmic Foundations of Differential Privacy (2014)', url: 'https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var eps = 1.0, queries = 1, sensitivity = 1 / 60;
    var rnd = M.rng(113);
    // 60 سجلًا: هل عندهم حالة معيّنة؟ الاستعلام = المتوسط (حساسية = 1/n)
    var records = [];
    for (var i = 0; i < 60; i++) records.push(rnd() < 0.42 ? 1 : 0);
    var truth = records.reduce(function (a, b) { return a + b; }, 0) / records.length;

    var mTrue = api.metric({ label: { ar: 'القيمة الحقيقية', en: 'True value' } });
    var mRel = api.metric({ label: { ar: 'المُفرَج عنه', en: 'Released' } });
    var mErr = api.metric({ label: { ar: 'الخطأ', en: 'Error' } });
    var mBudget = api.metric({ label: { ar: 'الميزانية المصروفة', en: 'Budget spent' } });

    api.ui.slider(api.panel, { label: { ar: 'ε لكل استعلام', en: 'ε per query' }, min: 0.05, max: 5, step: 0.05, value: eps, digits: 2,
      oninput: function (v) { eps = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد الاستعلامات', en: 'Queries' }, min: 1, max: 20, step: 1, value: queries,
      oninput: function (v) { queries = v; run(); } });

    var res;
    function laplace(scale) { var u = rnd() - 0.5; return -scale * Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); }
    function run() {
      var scale = sensitivity / eps, outs = [];
      for (var i = 0; i < 400; i++) outs.push(truth + laplace(scale));
      var released = truth + laplace(scale);
      res = { outs: outs, released: released, scale: scale };
      mTrue.set(truth.toFixed(3)); mRel.set(released.toFixed(3));
      mErr.set(Math.abs(released - truth).toFixed(3)); mBudget.set((eps * queries).toFixed(2));
      mErr.tone(Math.abs(released - truth) < 0.05 ? '#5bd97a' : Math.abs(released - truth) < 0.15 ? '#f7b23f' : '#ef6472');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var lo = truth - 12 * res.scale, hi = truth + 12 * res.scale;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 30, r: 16, t: 26, b: 34 }, xmin: lo, xmax: hi, ymin: 0, ymax: 1,
        xlabel: api.t('القيمة المُفرَج عنها', 'released value'), ylabel: api.t('كثافة', 'density') });
      var bins = 70, counts = M.zeros(bins);
      res.outs.forEach(function (v) { var k = Math.floor((v - lo) / (hi - lo) * bins); if (k >= 0 && k < bins) counts[k]++; });
      var mx = Math.max.apply(null, counts) || 1, bw = (f.box.x1 - f.box.x0) / bins;
      for (var k = 0; k < bins; k++) {
        var h = (f.box.y1 - f.box.y0) * counts[k] / mx * 0.9;
        ctx.fillStyle = 'rgba(55,214,194,0.6)';
        ctx.fillRect(f.box.x0 + k * bw, f.box.y1 - h, bw - 0.5, h);
      }
      // القيمة الحقيقية والمُفرَج عنها
      ctx.strokeStyle = '#f7b23f'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(f.x(truth), f.box.y0); ctx.lineTo(f.x(truth), f.box.y1); ctx.stroke();
      M.plot.label(ctx, f.x(truth) + 6, f.box.y0 + 12, api.t('الحقيقة', 'truth'), '#f7b23f', 'left', 9, 700);
      ctx.fillStyle = '#eaf1fa';
      ctx.beginPath(); ctx.arc(f.x(res.released), f.box.y1 - 6, 4, 0, Math.PI * 2); ctx.fill();
      M.plot.label(ctx, W - 16, 18, api.t('مقياس الضوضاء = Δ/ε = ', 'noise scale = Δ/ε = ') + res.scale.toFixed(3), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الخصوصية التفاضلية وعد قابل للقياس: مقدار ما يمكن أن يتغيّر في الناتج بسبب فرد واحد. الميزانية ε بتتجمع مع كل استعلام، فالتطبيق العملي لازم يوزّعها بعناية — وضوضاء أقل بمعنى دقة أعلى بمعنى خصوصية أضعف.',
      '<b>Takeaway:</b> Differential privacy is a measurable promise: how much one individual can change the output. The ε budget composes with every query, so a practical system allocates it carefully, and less noise means more accuracy and weaker privacy.'));
  }
});
