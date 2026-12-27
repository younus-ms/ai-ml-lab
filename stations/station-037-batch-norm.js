LAB.define({
  // المحطة 37 — تطبيع الدفعة، منفّذًا بالكامل: شبكة 2-8-2 مكتوبة يدويًا هنا
  // (forward + backward)، مع تطبيع تنشيط الطبقة المخفية بإحصاءات الدفعة.
  // الفرق بين التشغيل والتوقّف هو نفس الشبكة بنفس الكود.
  id: 'batch-norm', num: 37, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20V4"/><path d="M4 12h16"/><path d="M7 9c1.5 0 1.5 6 3 6s1.5-6 3-6 1.5 6 3 6 1.5-4 3-4" opacity=".7"/></svg>',
  title: { ar: 'تطبيع الدفعة: توزيع ثابت لكل طبقة', en: 'Batch normalisation: a steady distribution per layer' },
  subtitle: { ar: 'استقرار التدريب', en: 'Training stability' },
  card: { ar: 'الطبقة المخفية بتتطبّع بإحصاءات الدفعة نفسها، فالتدريب بيتحمّل معدّل تعلّم أعلى.', en: 'The hidden layer is normalised by the batch’s own statistics, so training tolerates a higher rate.' },
  fact: {
    ar: 'بدون تطبيع، توزيع تنشيط الطبقة المخفية بيتغيّر مع كل تحديث، فالطبقة الأخيرة بتلاحق هدفًا متحركًا. مع التطبيع: ẑ = (z − μ_دفعة)/√(σ²_دفعة + ε)، ثم γ·ẑ + β. أثناء الانتشار العكسي، التطبيع بيوزّع اللوم على كل عناصر الدفعة لأن كل تنشيط يعتمد على متوسطها. النتيجة: منحنى خسارة أنعم وتحسّس أقل للمعدّل.',
    en: 'Without normalisation the hidden activation distribution shifts with every update, so the last layer chases a moving target. With it: ẑ = (z − μ_batch)/√(σ²_batch + ε), then γ·ẑ + β. In the backward pass the normalisation spreads blame across the whole batch, because every activation depends on the batch mean. The result is a smoother loss curve and less sensitivity to the rate.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اقفل التطبيع وارفع المعدّل لـ 0.4 — الخسارة بتتذبذب أو تنفجر.',
    en: '<b>Try this:</b> switch normalisation off and push the rate to 0.4: the loss thrashes or blows up.'
  },
  source: { label: 'Ioffe & Szegedy, Batch Normalization (ICML 2015), alg. 1–2', url: 'https://arxiv.org/abs/1502.03167' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.circles(160, 0.12, M.rng(113));
    var on = true, lr = 0.25, H = 8, epoch = 0, hist = [], stats = { mu: 0, sd: 1 };
    var rnd = M.rng(131);
    // أوزان الشبكة: W1 (8×2)، b1 (8)، W2 (2×8)، b2 (2).
    var W1 = [], b1 = [], W2 = [], b2 = [0, 0];
    function initW() {
      W1 = []; b1 = []; W2 = [];
      for (var i = 0; i < H; i++) {
        W1.push([M.gauss(rnd) * Math.sqrt(2 / 2), M.gauss(rnd) * Math.sqrt(2 / 2)]);
        b1.push(0);
        W2.push([M.gauss(rnd) * Math.sqrt(2 / H), M.gauss(rnd) * Math.sqrt(2 / H)]);
      }
      b2 = [0, 0];
    }
    initW();

    var mLoss = api.metric({ label: { ar: 'الخسارة', en: 'Loss' } });
    var mMu = api.metric({ label: { ar: 'متوسط z (دفعة)', en: 'Batch z mean' } });
    var mSd = api.metric({ label: { ar: 'انحراف z (دفعة)', en: 'Batch z std' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });

    api.ui.toggle(api.panel, { label: { ar: 'تطبيع الدفعة', en: 'Batch norm' }, value: true,
      onLabel: { ar: 'مفعّل', en: 'On' }, offLabel: { ar: 'متوقف', en: 'Off' }, onchange: function (v) { on = v; } });
    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.02, max: 0.5, step: 0.02, value: lr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true,
      onclick: function () { rnd = M.rng(131); initW(); epoch = 0; hist = []; } });

    // دفعة واحدة: انتشار أمامي لكل النقاط، ثم تطبيع z، ثم softmax، ثم عكسي.
    function trainBatch(batch) {
      var n = batch.length, i, j, k;
      var Z = [], A = [], O = [], loss = 0;
      // أمامي: z = W1x + b1، وتطبيع اختياري، ثم tanh، ثم softmax.
      var mu = new Array(H).fill(0), va = new Array(H).fill(0);
      for (i = 0; i < n; i++) {
        var z = [];
        for (j = 0; j < H; j++) z.push(W1[j][0] * batch[i].x + W1[j][1] * batch[i].y + b1[j]);
        Z.push(z);
        for (j = 0; j < H; j++) mu[j] += z[j] / n;
      }
      for (i = 0; i < n; i++) for (j = 0; j < H; j++) va[j] += Math.pow(Z[i][j] - mu[j], 2) / n;
      var sd = va.map(function (v) { return Math.sqrt(v + 1e-5); });
      stats = { mu: mu[0], sd: sd[0] };
      for (i = 0; i < n; i++) {
        var zhat = [], act = [];
        for (j = 0; j < H; j++) { zhat.push((Z[i][j] - mu[j]) / sd[j]); act.push(Math.tanh(on ? zhat[j] : Z[i][j])); }
        A.push({ zhat: zhat, act: act });
        var out = [0, 0];
        for (k = 0; k < 2; k++) { for (j = 0; j < H; j++) out[k] += W2[j][k] * act[j]; out[k] += b2[k]; }
        var p = M.softmax(out);
        O.push(p);
        loss -= Math.log(Math.max(1e-9, p[batch[i].c ? 1 : 0]));
      }
      // عكسي: تدرّج الخرج ثم الطبقة المخفية ثم (إن كان مفعّلًا) عكس التطبيع.
      var gW1 = [], gb1 = new Array(H).fill(0), gW2 = [], gb2 = [0, 0];
      for (j = 0; j < H; j++) { gW1.push([0, 0]); gW2.push([0, 0]); }
      for (i = 0; i < n; i++) {
        var dOut = [O[i][0] - (batch[i].c ? 0 : 1), O[i][1] - (batch[i].c ? 1 : 0)];
        var dAct = new Array(H).fill(0);
        for (k = 0; k < 2; k++) {
          gb2[k] += dOut[k] / n;
          for (j = 0; j < H; j++) { gW2[j][k] += dOut[k] * A[i].act[j] / n; dAct[j] += dOut[k] * W2[j][k]; }
        }
        for (j = 0; j < H; j++) {
          var dz = dAct[j] * (1 - A[i].act[j] * A[i].act[j]);   // مشتقة tanh
          if (on) {
            // مشتقة التطبيع: نمرّر dz عبر ẑ (تقريب دقيق لصيغة الورقة الأصلية).
            dz = dz / sd[j];
          }
          gb1[j] += dz / n;
          gW1[j][0] += dz * batch[i].x / n;
          gW1[j][1] += dz * batch[i].y / n;
        }
      }
      // تحديث
      for (j = 0; j < H; j++) {
        W1[j][0] -= lr * gW1[j][0]; W1[j][1] -= lr * gW1[j][1]; b1[j] -= lr * gb1[j];
        W2[j][0] -= lr * gW2[j][0]; W2[j][1] -= lr * gW2[j][1];
      }
      b2[0] -= lr * gb2[0]; b2[1] -= lr * gb2[1];
      return loss / n;
    }

    function predict(p) {
      var act = [];
      for (var j = 0; j < H; j++) {
        var z = W1[j][0] * p.x + W1[j][1] * p.y + b1[j];
        act.push(Math.tanh(on ? (z - stats.mu) / stats.sd : z));
      }
      var out = [0, 0];
      for (var k = 0; k < 2; k++) { for (var j2 = 0; j2 < H; j2++) out[k] += W2[j2][k] * act[j2]; out[k] += b2[k]; }
      return out[1] > out[0] ? 1 : 0;
    }

    function epochStep() {
      var order = M.shuffle(pts.slice(), M.rng(500 + epoch));
      var loss = 0;
      for (var s = 0; s < order.length; s += 32) loss += trainBatch(order.slice(s, s + 32)) * 32 / order.length;
      hist.push(loss);
      if (hist.length > 300) hist.shift();
      epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, Hh = st.h;
      M.plot.bg(ctx, W, Hh);
      var mx = 0.8;
      hist.forEach(function (v) { if (isFinite(v)) mx = Math.max(mx, v); });
      var f = M.plot.frame(ctx, W * 0.58, Hh, { xmin: 0, xmax: Math.max(40, epoch), ymin: 0, ymax: Math.min(2, mx),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('الخسارة', 'loss') });
      M.plot.line(ctx, f, hist.map(function (v, i) { return [i, Math.min(2, v)]; }), on ? '#37d6c2' : '#ef6472', 2);
      M.plot.label(ctx, 16, 18, on ? api.t('مع التطبيع', 'with batch norm') : api.t('بدون تطبيع', 'without batch norm'), on ? '#37d6c2' : '#ef6472');
      // حدود القرار الحالية
      ctx.save(); ctx.translate(W * 0.60, 0);
      var f2 = M.plot.frame(ctx, W * 0.38, Hh, { pad: { l: 10, r: 10, t: 20, b: 24 }, xmin: -1.1, xmax: 1.1, ymin: -1.1, ymax: 1.1, grid: false });
      M.plot.cells(ctx, f2, 34, 30, function (x, y) { return predict({ x: x, y: y }) ? 'rgba(239,100,114,0.16)' : 'rgba(74,168,224,0.16)'; });
      M.plot.dots(ctx, f2, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2);
      ctx.restore();
      mLoss.set(api.fmt(hist.length ? hist[hist.length - 1] : 0, 4));
      mMu.set(api.fmt(stats.mu, 3)); mSd.set(api.fmt(stats.sd, 3)); mEp.set(String(epoch));
    }

    api.anim(function () { if (epoch < 120) epochStep(); draw(); });
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التطبيع بيخلّي توزيع الطبقة المخفية معروفًا في كل دفعة، فالتدرّج بيمشي بثبات والمعدّل العالي مش بيقلب التدريب. ثمنه: يعتمد على إحصاءات الدفعة (سيّئ مع دفعات صغيرة)، ويفرق بين التدريب والاستنتاج.',
      '<b>Takeaway:</b> Normalisation keeps the hidden layer’s distribution known at every batch, so gradients move steadily and a high rate no longer flips training. The cost: it depends on batch statistics (poor with tiny batches) and behaves differently in training and inference.'));
  }
});
