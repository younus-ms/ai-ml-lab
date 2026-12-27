LAB.define({
  // المحطة 1 — الانحدار الخطي: النموذج بيتعلّم ميل الخط من البيانات.
  // التدريب حقيقي: نزول تدرّج على w و b مع كل دفعة، والخسارة MSE تُحسب فعليًا.
  id: 'linear-regression', num: 1, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 19h16M4 19V5"/><path d="M5 16l14-9"/><circle cx="8" cy="13" r="1.4"/><circle cx="12" cy="11" r="1.4"/><circle cx="16" cy="8" r="1.4"/></svg>',
  title: { ar: 'الانحدار الخطي: إزاي الخط بيتظبط', en: 'Linear regression: how the line settles' },
  subtitle: { ar: 'أبسط نموذج تعلّم', en: 'The simplest learned model' },
  card: { ar: 'الخط بيبدأ عشوائي وبيتعلّم من البيانات بنزول تدرّج — شوف الخسارة بتنزل قدامك.', en: 'The line starts random and learns by gradient descent. Watch the loss fall as it fits.' },
  fact: {
    ar: 'الانحدار الخطي بيفترض أن y = w·x + b. الخسارة هي متوسط مربع الفرق بين التوقّع والحقيقة، ومشتقتها بسيطة: خطأ كل نقطة يحدّد اتجاه تعديل w و b. كل خطوة: w ← w − lr·∂L/∂w. مفيش شبكة ولا تعقيد — نفس الفكرة اللي كل الشبكات الكبيرة مبنية عليها.',
    en: 'Linear regression assumes y = w·x + b. The loss is the mean squared error, and its derivative is simple: each point’s error sets the direction to adjust w and b. Every step: w ← w − lr·∂L/∂w. No network, no complexity: the same idea every large model is built on.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي معدّل التعلّم 0.001 واتفرّج على البطء، بعدين 0.9 واتفرّج على التذبذب. البيانات نفسها، النتيجة مختلفة.',
    en: '<b>Try this:</b> set the learning rate to 0.001 and watch it crawl, then 0.9 and watch it overshoot. Same data, different fate.'
  },
  source: { label: 'Bishop, Pattern Recognition and Machine Learning (2006), §3.1 least squares', url: 'https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var rnd = M.rng(7);
    var pts = M.data.linear(60, 0.25, rnd, 0.7);
    var w = 0.05, b = -0.4, lr = 0.12, epoch = 0, running = true;
    var hist = [];

    var mLoss = api.metric({ label: { ar: 'الخسارة (MSE)', en: 'Loss (MSE)' } });
    var mW = api.metric({ label: { ar: 'الميل w', en: 'Slope w' } });
    var mB = api.metric({ label: { ar: 'التقاطع b', en: 'Intercept b' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });

    api.ui.slider(api.panel, {
      label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.001, max: 0.9, step: 0.001, value: lr,
      format: function (v) { return v.toFixed(3); },
      oninput: function (v) { lr = v; }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'ضجيج البيانات', en: 'Data noise' }, min: 0, max: 0.6, step: 0.01, value: 0.25,
      format: function (v) { return v.toFixed(2); },
      oninput: function (v) { pts = M.data.linear(60, v, M.rng(7), 0.7); hist = []; epoch = 0; draw(); }
    });
    var btn = api.ui.button(api.panel, {
      label: { ar: 'إيقاف التدريب', en: 'Pause training' },
      onclick: function (el) { running = !running; el.innerHTML = api.t(running ? 'إيقاف التدريب' : 'استكمال التدريب', running ? 'Pause training' : 'Resume training'); }
    });
    api.ui.button(api.panel, {
      label: { ar: 'إعادة من الصفر', en: 'Reset weights' }, ghost: true,
      onclick: function () { w = 0.05; b = -0.4; epoch = 0; hist = []; draw(); }
    });

    // خطوة تدريب واحدة: نحسب التدرّج من كل النقاط (دفعة كاملة).
    //   ∂L/∂w = mean(2·(ŷ−y)·x)،  ∂L/∂b = mean(2·(ŷ−y))
    function step() {
      var gw = 0, gb = 0, loss = 0;
      for (var i = 0; i < pts.length; i++) {
        var yh = w * pts[i].x + b, e = yh - pts[i].y;
        gw += 2 * e * pts[i].x; gb += 2 * e; loss += e * e;
      }
      gw /= pts.length; gb /= pts.length; loss /= pts.length;
      w -= lr * gw; b -= lr * gb; epoch++;
      hist.push(loss);
      if (hist.length > 400) hist.shift();
      return loss;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.62, H, { xmin: -1, xmax: 1, ymin: -1.4, ymax: 1.4,
        xlabel: 'x', ylabel: api.t('y', 'y') });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), 'rgba(120,200,230,0.75)', 2.8);
      // الخط الحالي
      M.plot.line(ctx, f, [[-1, w * -1 + b], [1, w * 1 + b]], '#37d6c2', 2.4);
      // الخط الحقيقي المخفي (البيانات اتولدت منه)
      M.plot.line(ctx, f, [[-1, -0.7 + 0.2], [1, 0.7 + 0.2]], 'rgba(247,178,63,0.45)', 1.4, [4, 4]);
      // منحنى الخسارة: نرسم محاوره بعد إزاحة اللوحة لليمين حتى لا تتراكب مع الانتشار.
      ctx.save();
      ctx.translate(W * 0.64, 0);
      var fx2 = M.plot.frame(ctx, W * 0.36, H, { pad: { l: 34, r: 12, t: 22, b: 26 }, xmin: 0, xmax: Math.max(30, hist.length),
        ymin: 0, ymax: Math.max(0.05, Math.max.apply(null, hist.concat([0.2]))), xlabel: api.t('دورة', 'epoch'), ylabel: 'MSE' });
      M.plot.line(ctx, fx2, hist.map(function (v, i) { return [i, v]; }), '#f7b23f', 1.8);
      M.plot.label(ctx, 34, 14, api.t('الخسارة عبر الدورات', 'loss over epochs'), 'rgba(180,200,220,0.85)');
      ctx.restore();
    }

    api.anim(function (dt) {
      if (running) { for (var k = 0; k < 3; k++) step(); }
      var loss = 0;
      for (var i = 0; i < pts.length; i++) { var e = (w * pts[i].x + b) - pts[i].y; loss += e * e; }
      loss /= pts.length;
      mLoss.set(api.fmt(loss, 4));
      mW.set(w.toFixed(3)); mB.set(b.toFixed(3)); mEp.set(String(epoch));
      draw();
    });

    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> النموذج مش «بيفهم» البيانات، هو بيقلّل رقم واحد (الخسارة) بخطوات صغيرة. الميل الحقيقي 0.7 والتقاطع 0.2 — والنموذج بيقرّب منهم بنفسه. لو معدّل التعلّم كبير، الخط بيقفز فوق الحل ومش بيستقر.',
      '<b>Takeaway:</b> The model does not “understand” the data; it reduces one number (the loss) in small steps. The true slope is 0.7 and the intercept 0.2, and the model walks to them on its own. A large learning rate makes the line jump over the answer instead of settling.'));
    st.paint(draw);
    draw();
  }
});
