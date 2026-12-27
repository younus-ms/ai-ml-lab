LAB.define({
  // المحطة 62 — الامتناع: متى تسكت بدل ما تخمّن؟ منحنى المخاطرة/التغطية محسوب من بيانات حقيقية.
  id: 'abstention', num: 62, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="12" r="8.5"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.2 2.4c-.6.2-.7.7-.7 1.3"/><circle cx="12" cy="16.6" r=".9" fill="currentColor" stroke="none"/></svg>',
  title: { ar: 'الهَلْوَسة والامتناع', en: 'Hallucination and abstention' },
  subtitle: { ar: 'إجابة أقل بثقة أعلى', en: 'Fewer answers, better ones' },
  card: { ar: 'بدل ما النموذج يجاوب على كل حاجة، بنخليه يسكت لو ثقته أقل من حد.', en: 'Instead of answering everything, the model stays quiet below a confidence threshold.' },
  fact: {
    ar: 'النموذج بيغلط أكتر لما يكون غير واثق. لو حطّينا حدًا للثقة، الإجابات اللي بنسلّمها بتزيد دقتها، بس عددها بيقل (التغطية). المنحنى اللي بيوصف المقايضة ده هو منحنى المخاطرة–التغطية. الهدف مش دقة 100%، الهدف إننا نعرف بالظبط إيه اللي بنخسره لما نطلب دقة أعلى.',
    en: 'A model is more often wrong when it is unsure. A confidence threshold raises the accuracy of what we hand over while lowering how much we answer (coverage). That trade-off is the risk–coverage curve. The goal is not 100% accuracy but knowing exactly what each accuracy target costs in coverage.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ارفع الحد لـ0.8 — التغطية بتنزل والدقة بتطلع. دوّر على النقطة اللي تناسب استخدامك.',
    en: '<b>Try this:</b> raise the threshold to 0.8: coverage falls and accuracy rises. Find the point that fits your use.'
  },
  source: { label: 'Geifman & El-Yaniv, Selective Classification for Deep Neural Networks (NeurIPS 2017)', url: 'https://arxiv.org/abs/1705.08500' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var N = 240, thr = 0.55;
    var rnd = M.rng(11);
    // ثقة حقيقية p، والإجابة صحيحة باحتمال p: بيانات مولّدة بالاحتمال نفسه، مش جدول.
    var items = [];
    for (var i = 0; i < N; i++) {
      var ev = rnd();                        // قوة الدليل
      var p = 1 / (1 + Math.exp(-(ev * 6 - 3)));   // ثقة من لوجستيك حقيقي
      items.push({ p: p, correct: rnd() < p });
    }
    var mCov = api.metric({ label: { ar: 'التغطية (نسبة الإجابات)', en: 'Coverage (answered)' } });
    var mAcc = api.metric({ label: { ar: 'الدقة على المجاب', en: 'Accuracy on answered' } });
    var mWrong = api.metric({ label: { ar: 'إجابات خاطئة سلّمناها', en: 'Wrong answers shipped' } });
    var mSilent = api.metric({ label: { ar: 'امتنع', en: 'Abstained' } });

    api.ui.slider(api.panel, { label: { ar: 'حد الثقة للامتناع', en: 'Abstain threshold' }, min: 0.05, max: 0.95, step: 0.01, value: thr, digits: 2,
      oninput: function (v) { thr = v; draw(); } });

    // منحنى المخاطرة–التغطية: نفحص 60 حدًا ونحسب عند كل حد.
    function curve() {
      var out = [];
      for (var k = 1; k <= 60; k++) {
        var t = k / 61, ans = items.filter(function (it) { return it.p >= t; });
        if (!ans.length) { out.push([0, 0]); continue; }
        var right = ans.filter(function (it) { return it.correct; }).length;
        out.push([ans.length / N, 1 - right / ans.length]);
      }
      return out;
    }
    var cur = curve();

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var ans = items.filter(function (it) { return it.p >= thr; });
      var right = ans.filter(function (it) { return it.correct; }).length;
      mCov.set(Math.round(100 * ans.length / N) + '%');
      mAcc.set(ans.length ? Math.round(100 * right / ans.length) + '%' : '-');
      mWrong.set(String(ans.length - right));
      mSilent.set(String(N - ans.length));
      mAcc.tone(ans.length && right / ans.length > 0.85 ? '#5bd97a' : '#f7b23f');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 18, t: 28, b: 36 }, xmin: 0, xmax: 1, ymin: 0, ymax: 0.6,
        xlabel: api.t('التغطية (كم جاوب)', 'coverage (share answered)'), ylabel: api.t('مخاطرة (نسبة الخطأ)', 'risk (error rate)') });
      M.plot.line(ctx, f, cur, '#37d6c2', 2);
      // نقطة الحد الحالي
      var px = ans.length / N, py = ans.length ? 1 - right / ans.length : 0;
      ctx.beginPath(); ctx.arc(f.x(px), f.y(py), 5, 0, Math.PI * 2); ctx.fillStyle = '#f7b23f'; ctx.fill();
      ctx.strokeStyle = '#04070d'; ctx.lineWidth = 1.5; ctx.stroke();
      M.plot.label(ctx, f.x(px) + 8, f.y(py) - 6, api.t('الحد الحالي', 'current threshold'), '#f7b23f', 'left', 10, 700);
      M.plot.label(ctx, W - 18, 20, api.t('المنحنى محسوب لكل حدود الامتناع الممكنة', 'the curve is computed over every possible threshold'), 'rgba(150,175,205,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الامتناع أرخص من إجابة خاطئة في الاستخدامات الحسّاسة، لكنه مش مجاني: كل نقطة تغطية بتخسرها مقابل دقة أعلى. والأهم إن الثقة لازم تكون معايَرة، وإلا الحد بيمنع الإجابات الصحيحة بدل الخاطئة.',
      '<b>Takeaway:</b> Abstaining is cheaper than a wrong answer in sensitive uses, but it is not free: each point of coverage buys accuracy. Above all, the confidence must be calibrated, otherwise the threshold blocks correct answers instead of wrong ones.'));
  }
});
