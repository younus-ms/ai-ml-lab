LAB.define({
  // المحطة 60 — LoRA: تدريب مصفوفة منخفضة الرتبة فوق أوزان مجمّدة.
  // الحساب حقيقي: تدرّج تحليلي على B وA، ومقارنة مع ضبط كامل لنفس المهمة.
  id: 'lora', num: 60, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="7" width="8" height="10" rx="1.5"/><rect x="15" y="4" width="6" height="16" rx="1.5" opacity=".5"/><path d="M11 12h4"/></svg>',
  title: { ar: 'LoRA: تعديل صغير على أوزان مجمّدة', en: 'LoRA: a small change to frozen weights' },
  subtitle: { ar: 'تدريب منخفض الرتبة', en: 'Low-rank training' },
  card: { ar: 'بنسيب الأوزان الأصلية زي ما هي، وبنضيف BA صغيرة — وبنحسب المعاملات بس.', en: 'Keep the original weights and add a small BA: only those get trained.' },
  fact: {
    ar: 'LoRA بتجمّد W وبتدرّب ΔW = B·A برتبة r صغيرة. عدد المعاملات بيبقى 2·d·r بدل d². لما r أصغر من d بكتير، المساحة اللي بنتعلّم فيها أصغر — وده بيوفّر ذاكرة وحساب وبيقلل الحفظ الزايد، وأحيانًا بيقلل القدرة على التعلّم لو r صغيرة جدًا.',
    en: 'LoRA freezes W and trains ΔW = B·A at small rank r. Parameter count becomes 2·d·r instead of d². When r is much smaller than d the space being learned is smaller, which saves memory and compute and limits overfitting, but can also limit what the adapter can learn if r is too small.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> r = 1 بعدين 6 — شوف منحنى الخسارة والفرق عن الضبط الكامل.',
    en: '<b>Try this:</b> r = 1 then 6: watch the loss curve against full fine-tuning.'
  },
  source: { label: 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (ICLR 2022)', url: 'https://arxiv.org/abs/2106.09685' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var d = 8, nS = 60, r = 2, lr = 0.08, steps = 240;
    var rnd = M.rng(7);
    var W0 = M.mat(d, d, rnd, 0.6);                       // الأوزان المجمّدة
    // التعديل المطلوب في المهمة منخفض الرتبة (رتبة 3) — وده الافتراض اللي بيخلّي LoRA تنفع.
    var rTrue = 3, U = M.mat(d, rTrue, rnd, 0.55), V = M.mat(rTrue, d, rnd, 0.55);
    var Wt = [];                                          // الهدف = W0 + تعديل منخفض الرتبة
    for (var a0 = 0; a0 < d; a0++) { var row0 = []; for (var b0 = 0; b0 < d; b0++) { var s0 = W0[a0][b0]; for (var k0 = 0; k0 < rTrue; k0++) s0 += U[a0][k0] * V[k0][b0]; row0.push(s0); } Wt.push(row0); }
    var X = [], Y = [];
    for (var i = 0; i < nS; i++) { var x = M.randn(d, rnd, 1); X.push(x); Y.push(M.mv(Wt, x)); }
    var B, A, Wf, histLo, histFt;
    // مصفوفة أصفار — M.mat بيولّد أرقامًا عشوائية وبيحتاج مولّد، فبنبني الأصفار يدويًا.
    function zm(a, b) { var m = []; for (var i = 0; i < a; i++) { var row = []; for (var j = 0; j < b; j++) row.push(0); m.push(row); } return m; }

    function loss(W) { var s = 0; for (var i = 0; i < nS; i++) { var p = M.mv(W, X[i]); for (var j = 0; j < d; j++) { var e = p[j] - Y[i][j]; s += e * e; } } return s / nS / d; }

    function train() {
      // A عشوائية و B أصفار: كده ΔW يبدأ صفرًا والتدرّج يبدأ من غير ما نلغي الإشارة.
      A = M.mat(r, d, rnd, 0.35); B = zm(d, r);
      Wf = W0.map(function (row) { return row.slice(); });
      histLo = []; histFt = [];
      for (var t = 0; t < steps; t++) {
        // LoRA: تدرّج على B وA فقط
        var gB = zm(d, r), gA = zm(r, d);
        for (var i = 0; i < nS; i++) {
          var x = X[i], y = Y[i];
          var delta = M.mv(A, x);          // r
          var lora = M.mv(B, delta);       // d
          var base = M.mv(W0, x);
          var err = [];
          for (var j = 0; j < d; j++) err.push(base[j] + lora[j] - y[j]);
          // dL/dB = err ⊗ delta
          for (var p = 0; p < d; p++) for (var q = 0; q < r; q++) gB[p][q] += err[p] * delta[q];
          // dL/dA = Bᵀ err ⊗ x
          var bte = M.zeros(r);
          for (var q2 = 0; q2 < r; q2++) { var s = 0; for (var p2 = 0; p2 < d; p2++) s += B[p2][q2] * err[p2]; bte[q2] = s; }
          for (var q3 = 0; q3 < r; q3++) for (var k = 0; k < d; k++) gA[q3][k] += bte[q3] * x[k];
        }
        for (var p3 = 0; p3 < d; p3++) for (var q4 = 0; q4 < r; q4++) B[p3][q4] -= lr * 2.5 * gB[p3][q4] / nS;
        for (var q5 = 0; q5 < r; q5++) for (var k2 = 0; k2 < d; k2++) gA[q5][k2] && (A[q5][k2] -= lr * gA[q5][k2] / nS);
        // ضبط كامل موازٍ
        var gW = zm(d, d);
        for (var i2 = 0; i2 < nS; i2++) {
          var xx = X[i2], yy = Y[i2], pred = M.mv(Wf, xx);
          for (var a = 0; a < d; a++) { var e2 = pred[a] - yy[a]; for (var b = 0; b < d; b++) gW[a][b] += e2 * xx[b]; }
        }
        for (var a2 = 0; a2 < d; a2++) for (var b2 = 0; b2 < d; b2++) Wf[a2][b2] -= lr * gW[a2][b2] / nS;
        if (t % 4 === 0) {
          var Wl = zm(d, d);
          for (var a3 = 0; a3 < d; a3++) for (var b3 = 0; b3 < d; b3++) {
            var s2 = W0[a3][b3]; for (var q6 = 0; q6 < r; q6++) s2 += B[a3][q6] * A[q6][b3]; Wl[a3][b3] = s2;
          }
          histLo.push([t, Math.log(loss(Wl) + 1e-9)]);
          histFt.push([t, Math.log(loss(Wf) + 1e-9)]);
        }
      }
      var Wl2 = zm(d, d);
      for (var a4 = 0; a4 < d; a4++) for (var b4 = 0; b4 < d; b4++) {
        var s3 = W0[a4][b4]; for (var q7 = 0; q7 < r; q7++) s3 += B[a4][q7] * A[q7][b4]; Wl2[a4][b4] = s3;
      }
      res = { lo: loss(Wl2), ft: loss(Wf) };
      mParm.set(String(2 * d * r) + ' / ' + (d * d));
      mRank.set(String(rTrue) + (r >= rTrue ? api.t(' · كافية', ' · enough') : api.t(' · غير كافية', ' · too small')));
      mLo.set(api.fmt(res.lo, 4)); mFt.set(api.fmt(res.ft, 4));
      draw();
    }
    var res;
    var mParm = api.metric({ label: { ar: 'معاملات LoRA / الكامل', en: 'LoRA params / full' } });
    var mRank = api.metric({ label: { ar: 'رتبة التعديل الحقيقي', en: 'True change rank' } });
    var mLo = api.metric({ label: { ar: 'خسارة LoRA', en: 'LoRA loss' } });
    var mFt = api.metric({ label: { ar: 'خسارة الضبط الكامل', en: 'Full FT loss' } });

    api.ui.slider(api.panel, { label: { ar: 'الرتبة r', en: 'Rank r' }, min: 1, max: 8, step: 1, value: r, oninput: function (v) { r = v; train(); } });
    api.ui.slider(api.panel, { label: { ar: 'معدل التعلّم', en: 'Learning rate' }, min: 0.01, max: 0.25, step: 0.01, value: lr, digits: 2, oninput: function (v) { lr = v; train(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!histLo) return;
      var all = histLo.concat(histFt).map(function (p) { return p[1]; });
      var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 16, t: 28, b: 34 }, xmin: 0, xmax: steps, ymin: lo - 0.3, ymax: hi + 0.3,
        xlabel: api.t('خطوة', 'step'), ylabel: api.t('log الخسارة', 'log loss') });
      M.plot.line(ctx, f, histFt, '#4aa8e0', 2);
      M.plot.line(ctx, f, histLo, '#37d6c2', 2);
      M.plot.label(ctx, W - 20, 22, api.t('أزرق: ضبط كامل · تركوازي: LoRA', 'blue: full fine-tune · teal: LoRA'), 'rgba(170,195,220,0.9)', 'right', 10);
    }
    st.paint(draw); train();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> LoRA بتوصل لخسارة الضبط الكامل بجزء صغير من المعاملات — بشرط إن التعديل المطلوب منخفض الرتبة فعلًا (هنا رتبة 3). خلّي r أقل من كده وشوف الخسارة بتفضل عالية: ده حدّ قدرة، مش خطأ.',
      '<b>Takeaway:</b> LoRA matches full fine-tuning with a fraction of the parameters, provided the needed change really is low-rank (rank 3 here). Set r below that and the loss stays high: a capacity limit, not a bug.'));
  }
});
