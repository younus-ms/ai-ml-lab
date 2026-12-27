LAB.define({
  // المحطة 41 — الالتفاف أحادي البعد: نواة صغيرة بتتحرك على الإشارة.
  // النواة قابلة للتعديل، وفيها تدريب حقيقي بالنزول على التدرّج لمطابقة هدف.
  id: 'conv1d', num: 41, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 15l3-8 3 8 3-8 3 8 3-8 3 8"/><rect x="8" y="4" width="6" height="4" rx="1" opacity=".5"/></svg>',
  title: { ar: 'الالتفاف: نواة صغيرة بتقرأ الإشارة', en: 'Convolution: a small kernel reads the signal' },
  subtitle: { ar: 'أساس الشبكات التلافيفية', en: 'The base of a CNN' },
  card: { ar: 'ثلاثة أوزان بتتحرك على الإشارة كلها — وده اللي بيخلّي الشبكة تشوف النمط في أي مكان.', en: 'Three weights slide across the whole signal, which lets the network find a pattern anywhere.' },
  fact: {
    ar: 'الالتفاف بيحسب لكل موضع: مجموع (النواة × المقطع). نفس النواة بتُستخدم في كل المواضع، فعدد الأوزان صغير جدًا والكشف مستقل عن المكان — وده معنى «مشاركة الأوزان». النواة [−1, 2, −1] مثلًا بتبرز التغيّرات الحادة (حافة). هنا النواة بتتدرّب فعليًا على إشارة هدف.',
    en: 'Convolution computes, at every position, the sum of kernel × slice. The same kernel is reused everywhere, so the parameter count is tiny and detection is location-independent: that is weight sharing. The kernel [−1, 2, −1] highlights sharp changes (an edge). Here the kernel is trained by gradient descent against a target signal.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> غيّر النواة يدويًا، بعدين اضغط «درّب النواة» وشوفها بتوصل للشكل اللي يفسّر الهدف.',
    en: '<b>Try this:</b> edit the kernel by hand, then press “train the kernel” and watch it move toward the shape that explains the target.'
  },
  source: { label: 'LeCun et al., Gradient-based learning applied to document recognition (Proc. IEEE 1998)', url: 'http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.62 });
    var N = 48, rnd = M.rng(181);
    var sig = [], target = [], k = [-1, 2, -1], lr = 0.02, loss = 0;
    // إشارة: نبضات حادة في مواضع مختلفة + ضجيج خفيف. الهدف = إشارة حافة مثالية.
    for (var i = 0; i < N; i++) sig.push(M.gauss(rnd) * 0.15);
    [8, 22, 35].forEach(function (p) { sig[p] = 1; sig[p + 1] = -0.8; });
    for (var j = 0; j < N; j++) target.push(j > 0 && Math.abs(sig[j] - sig[j - 1]) > 0.9 ? 1 : 0);

    var mLoss = api.metric({ label: { ar: 'خطأ المطابقة', en: 'Fit error' } });
    var mK = api.metric({ label: { ar: 'النواة', en: 'Kernel' } });
    var mOut = api.metric({ label: { ar: 'أقصى خرج', en: 'Peak output' } });
    var mPar = api.metric({ label: { ar: 'عدد الأوزان', en: 'Parameters' } });

    ['k₀', 'k₁', 'k₂'].forEach(function (lab, idx) {
      api.ui.slider(api.panel, { label: { ar: 'الوزن ' + lab, en: 'Weight ' + lab }, min: -3, max: 3, step: 0.05, value: k[idx],
        format: function (v) { return v.toFixed(2); }, oninput: function (v) { k[idx] = v; draw(); } });
    });
    api.ui.button(api.panel, { label: { ar: 'درّب النواة', en: 'Train the kernel' },
      onclick: function () {
        // نزول تدرّج على الأوزان الثلاثة فقط: الخسارة = متوسط (خرج − هدف)².
        for (var it = 0; it < 300; it++) {
          var g = [0, 0, 0], L = 0, n = 0;
          for (var p = 0; p + 3 <= N; p++) {
            var o = k[0] * sig[p] + k[1] * sig[p + 1] + k[2] * sig[p + 2];
            var e = o - target[p + 1];
            L += e * e; n++;
            g[0] += 2 * e * sig[p]; g[1] += 2 * e * sig[p + 1]; g[2] += 2 * e * sig[p + 2];
          }
          for (var q = 0; q < 3; q++) k[q] -= lr * g[q] / n;
        }
        draw();
      } });

    function conv() {
      var out = [];
      for (var p = 0; p + 3 <= N; p++) out.push(k[0] * sig[p] + k[1] * sig[p + 1] + k[2] * sig[p + 2]);
      return out;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var out = conv();
      var f1 = M.plot.frame(ctx, W, H * 0.34, { pad: { l: 30, r: 14, t: 16, b: 18 }, xmin: 0, xmax: N, ymin: -1.2, ymax: 1.2 });
      M.plot.line(ctx, f1, sig.map(function (v, i) { return [i, v]; }), '#4aa8e0', 1.8);
      M.plot.label(ctx, 30, 12, api.t('الإشارة الداخلة', 'input signal'), 'rgba(180,200,220,0.85)');
      ctx.save(); ctx.translate(0, H * 0.34);
      var f2 = M.plot.frame(ctx, W, H * 0.3, { pad: { l: 30, r: 14, t: 16, b: 18 }, xmin: 0, xmax: out.length, ymin: -1.5, ymax: 2.5 });
      M.plot.line(ctx, f2, out.map(function (v, i) { return [i, v]; }), '#37d6c2', 1.8);
      M.plot.label(ctx, 30, 12, api.t('خرج الالتفاف', 'convolution output'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      ctx.save(); ctx.translate(0, H * 0.64);
      var f3 = M.plot.frame(ctx, W, H * 0.3, { pad: { l: 30, r: 14, t: 16, b: 18 }, xmin: 0, xmax: N, ymin: -0.3, ymax: 1.3 });
      M.plot.dots(ctx, f3, target.map(function (v, i) { return [i, v]; }), 'rgba(247,178,63,0.7)', 2.4);
      M.plot.label(ctx, 30, 12, api.t('الهدف (مواضع الحواف)', 'target (edge positions)'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      // خطأ المطابقة الحالي
      var L = 0;
      for (var p = 0; p + 3 <= N; p++) { var e = (k[0] * sig[p] + k[1] * sig[p + 1] + k[2] * sig[p + 2]) - target[p + 1]; L += e * e; }
      loss = L / (N - 2);
      mLoss.set(api.fmt(loss, 4)); mK.set(k.map(function (v) { return v.toFixed(2); }).join(', '));
      mOut.set(api.fmt(Math.max.apply(null, out), 2)); mPar.set('3');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> نواة بثلاثة أوزان تقدر تلاقي نمطًا في أي موضع من الإشارة، لأنها بتتشارك عبر المواضع. ده سبب قلة معاملات الشبكات التلافيفية وقدرتها على التعميم عبر المواضع.',
      '<b>Takeaway:</b> A three-weight kernel can find a pattern anywhere in the signal because it is shared across positions. That is why convolutional networks have few parameters and generalise across positions.'));
  }
});
