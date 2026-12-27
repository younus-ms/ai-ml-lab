LAB.define({
  // المحطة 72 — GAN أحادي البعد: مولّد ومميّز بيتدرّبوا ضد بعض بتدرّج حقيقي.
  id: 'gan', num: 72, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="8" cy="12" r="4.5"/><circle cx="16" cy="12" r="4.5"/><path d="M12 4v3M12 17v3" opacity=".4"/></svg>',
  title: { ar: 'الشبكة الخصومية: مولّد ضد مميّز', en: 'GAN: generator against discriminator' },
  subtitle: { ar: 'تعلّم بلا دالة خسارة مباشرة', en: 'Learning without a direct loss' },
  card: { ar: 'المولّد بيحاول يخدع المميّز، والمميّز بيتعلّم يفرّق — والاتنين بيتحسّنوا.', en: 'The generator tries to fool the discriminator, which learns to tell them apart, and both improve.' },
  fact: {
    ar: 'المولّد G(z) بياخد ضوضاء ويطلع عيّنة، والمميّز D(x) بيطلع احتمال إن العيّنة حقيقية. المميّز بيتدرّب على تصنيف الحقيقي من المولّد، والمولّد بيتدرّب على رفع D(G(z)). لما المميّز يوصل 0.5 على الاتنين، التوزيعان بقوا متطابقين. الكلام ده على بيانات أحادية البعد بسيطة — تدرّج حقيقي، بلا شبكات عميقة.',
    en: 'The generator G(z) maps noise to a sample; the discriminator D(x) outputs the probability a sample is real. D trains to separate real from generated, G trains to raise D(G(z)). When D sits at 0.5 on both, the two distributions match. This is a simple one-dimensional setup: real gradients, no deep networks.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> «درّب خطوات» وشوف الهيستوجرامات بتتقارب ومنحنيات الخسارة بتتوازن.',
    en: '<b>Try this:</b> press “train steps” and watch the histograms converge and the losses balance.'
  },
  source: { label: 'Goodfellow et al., Generative Adversarial Nets (NeurIPS 2014)', url: 'https://arxiv.org/abs/1406.2661' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var rnd = M.rng(37);
    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    // بيانات حقيقية: خليط غاوسيين
    var real = [];
    for (var i = 0; i < 500; i++) real.push((i % 2 ? 1.6 : -1.4) + M.gauss(rnd) * 0.5);
    // المولّد: z ~ N(0,1) → x = a·z + b
    var ga = 0.6, gb = 0.2;
    // المميّز: logistic على ميزتين (x, x²) باش يفرّق الخليط
    var dw1 = 0, dw2 = 0, db = 0, lr = 0.08;
    function dScore(x) { return sig(dw1 * x + dw2 * x * x + db); }
    function gen(n) { var a = []; for (var i = 0; i < n; i++) a.push(ga * M.gauss(rnd) + gb); return a; }

    var mD = api.metric({ label: { ar: 'خسارة المميّز', en: 'Discriminator loss' } });
    var mG = api.metric({ label: { ar: 'خسارة المولّد', en: 'Generator loss' } });
    var mReal = api.metric({ label: { ar: 'D على الحقيقي', en: 'D on real' } });
    var mFake = api.metric({ label: { ar: 'D على المولّد', en: 'D on fake' } });

    var steps = 0;
    function train(iters) {
      for (var it = 0; it < iters; it++) {
        // خطوة المميّز
        var g1 = 0, g2 = 0, gb2 = 0;
        real.forEach(function (x) { var p = dScore(x); g1 += (p - 1) * x; g2 += (p - 1) * x * x; gb2 += (p - 1); });
        gen(250).forEach(function (x) { var p = dScore(x); g1 += p * x; g2 += p * x * x; gb2 += p; });
        var n = real.length + 250;
        dw1 -= lr * g1 / n; dw2 -= lr * g2 / n; db -= lr * gb2 / n;
        // خطوة المولّد: نرفع D(G(z)) ⇒ ننزل خسارة log(1−D) ⇒ تدرّج على a و b
        var gaG = 0, gbG = 0, zs = [];
        for (var i = 0; i < 250; i++) {
          var z = M.gauss(rnd), x = ga * z + gb, p = dScore(x);
          var dLdx = (p - 1) * (dw1 + 2 * dw2 * x);   // مشتقة log(1−D) بالنسبة لـx
          gaG += dLdx * z; gbG += dLdx;
        }
        ga -= 0.02 * gaG / 250; gb -= 0.02 * gbG / 250;
        steps++;
      }
      draw();
    }

    api.ui.button(api.panel, { label: { ar: 'درّب 200 خطوة', en: 'Train 200 steps' }, onclick: function () { train(200); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة الضبط', en: 'Reset' }, ghost: true, onclick: function () {
      ga = 0.6; gb = 0.2; dw1 = 0; dw2 = 0; db = 0; steps = 0; draw();
    } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var fake = gen(500);
      var dReal = real.reduce(function (a, x) { return a + dScore(x); }, 0) / real.length;
      var dFake = fake.reduce(function (a, x) { return a + dScore(x); }, 0) / fake.length;
      var lD = -(Math.log(Math.max(1e-6, dReal)) + Math.log(Math.max(1e-6, 1 - dFake))) / 2;
      var lG = -Math.log(Math.max(1e-6, 1 - dFake));
      mD.set(lD.toFixed(3)); mG.set(lG.toFixed(3));
      mReal.set(dReal.toFixed(2)); mFake.set(dFake.toFixed(2));
      mD.tone(Math.abs(dReal - dFake) < 0.15 ? '#5bd97a' : '#f7b23f');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 30, r: 16, t: 26, b: 34 }, xmin: -4, xmax: 4, ymin: 0, ymax: 1,
        xlabel: api.t('القيمة', 'value'), ylabel: api.t('كثافة', 'density') });
      var bins = 50, cr = M.zeros(bins), cf = M.zeros(bins);
      real.forEach(function (x) { var k = Math.floor((x + 4) / 8 * bins); if (k >= 0 && k < bins) cr[k]++; });
      fake.forEach(function (x) { var k = Math.floor((x + 4) / 8 * bins); if (k >= 0 && k < bins) cf[k]++; });
      var mx = 1; cr.forEach(function (c) { mx = Math.max(mx, c); }); cf.forEach(function (c) { mx = Math.max(mx, c); });
      var bw = (f.box.x1 - f.box.x0) / bins;
      for (var k = 0; k < bins; k++) {
        var hr = (f.box.y1 - f.box.y0) * cr[k] / mx * 0.9, hf = (f.box.y1 - f.box.y0) * cf[k] / mx * 0.9;
        ctx.fillStyle = 'rgba(74,168,224,0.45)';
        ctx.fillRect(f.box.x0 + k * bw, f.box.y1 - hr, bw - 0.5, hr);
        ctx.fillStyle = 'rgba(55,214,194,0.55)';
        ctx.fillRect(f.box.x0 + k * bw, f.box.y1 - hf, bw - 0.5, hf);
      }
      M.plot.label(ctx, W - 16, 18, api.t('أزرق: حقيقي · تركوازي: مولّد · خطوات: ', 'blue: real · teal: generated · steps: ') + steps, 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الـGAN بيتعلّم من الإشارة اللي بيدّيها المميّز، مش من مسافة للبيانات. وده قوته وضعفه: ممكن يولّد تفاصيل واقعية، لكن التدريب ممكن ينهار (المولّد يكرّر نمطًا واحدًا) — ولهذا بيتابع بـD ثابت وبمقاييس تنوّع.',
      '<b>Takeaway:</b> A GAN learns from the discriminator’s signal, not from a distance to the data. That is its strength and its weakness: it can produce realistic detail, but training can collapse to one pattern, which is why D is monitored and diversity measured.'));
  }
});
