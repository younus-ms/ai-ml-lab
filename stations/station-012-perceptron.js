LAB.define({
  // المحطة 12 — البرسِبتِرون: أقدم وحدة تعلّم. القاعدة: لو غلط، حرّك الوزن ناحية النقطة.
  // نمرّ على النقاط واحدة واحدة ونحسب عدد الأخطاء فعليًا.
  id: 'perceptron', num: 12, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="6" cy="12" r="2.6"/><circle cx="18" cy="7" r="2.2"/><circle cx="18" cy="17" r="2.2"/><path d="M8.4 10.8l7.4-2.8M8.4 13.2l7.4 2.8"/></svg>',
  title: { ar: 'البرسِبتِرون: أول خلية بتتعلّم من غلطها', en: 'The perceptron: the first unit that learns from its mistakes' },
  subtitle: { ar: 'قاعدة تحديث واحدة', en: 'One update rule' },
  card: { ar: 'لو التصنيف غلط، الوزن بيتحرّك ناحية النقطة. كرّر لحد ما مفيش أخطاء.', en: 'If the label is wrong, the weight moves toward the point. Repeat until no mistakes remain.' },
  fact: {
    ar: 'البرسِبتِرون بيحسب w·x + b ويصنّف بالإشارة. قاعدة التعلّم: لو غلط، w ← w + lr·y·x و b ← b + lr·y. مفيش خسارة ناعمة ولا احتمالات — تعديل مباشر. لو البيانات قابلة للفصل بخط، القاعدة دي بتتقارب في عدد خطوات محدود (نظرية التقارب)، ولو مش قابلة للفصل بتفضل تتذبذب.',
    en: 'The perceptron computes w·x + b and classifies by its sign. The learning rule: on a mistake, w ← w + lr·y·x and b ← b + lr·y. No smooth loss, no probabilities, just a direct correction. If the data is linearly separable this rule converges in a bounded number of steps; if not, it oscillates forever.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد الضجيج لحد ما الفئتين يتداخلوا — الأخطاء مش هتوصل صفر أبدًا.',
    en: '<b>Try this:</b> raise the noise until the classes overlap: the mistake count never reaches zero.'
  },
  source: { label: 'Rosenblatt, The perceptron: a probabilistic model (Psych. Review 1958)', url: 'https://doi.org/10.1037/h0042519' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.54 });
    var noise = 0.12, pts, w = [0.4, -0.6], b = 0, idx = 0, mistakes = 0, sweeps = 0, lastWrong = null;

    var mErr = api.metric({ label: { ar: 'أخطاء هذه الجولة', en: 'Mistakes this sweep' } });
    var mTot = api.metric({ label: { ar: 'إجمالي الأخطاء', en: 'Total mistakes' } });
    var mSw = api.metric({ label: { ar: 'الجولات', en: 'Sweeps' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });

    function reset() {
      pts = M.data.circles(120, noise, M.rng(23));
      w = [0.4, -0.6]; b = 0; idx = 0; mistakes = 0; sweeps = 0; lastWrong = null;
    }
    api.ui.slider(api.panel, { label: { ar: 'الضجيج', en: 'Noise' }, min: 0, max: 0.6, step: 0.01, value: noise,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { noise = v; reset(); draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.05, max: 1, step: 0.05, value: 0.3,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Reset' }, ghost: true, onclick: function () { reset(); draw(); } });
    var lr = 0.3;

    function predict(p) { return (w[0] * p.x + w[1] * p.y + b) > 0 ? 1 : 0; }

    // خطوة واحدة: نقطة واحدة. لو غلط، نصحّح.
    function step() {
      var p = pts[idx];
      var y = p.c === 1 ? 1 : -1;
      if (predict(p) !== p.c) {
        w[0] += lr * y * p.x; w[1] += lr * y * p.y; b += lr * y;
        mistakes++; lastWrong = p;
      }
      idx++;
      if (idx >= pts.length) { idx = 0; sweeps++; if (mistakes === 0) { /* تقارب */ } mistakes = 0; }
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.3, xmax: 1.3, ymin: -1.3, ymax: 1.3, xlabel: 'x', ylabel: 'y' });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.6);
      // الحد الفاصل الحالي
      var line = [];
      if (Math.abs(w[1]) > 1e-6) for (var i = 0; i <= 40; i++) {
        var xx = -1.3 + 2.6 * i / 40, yy = -(w[0] * xx + b) / w[1];
        if (yy > -1.4 && yy < 1.4) line.push([xx, yy]);
      }
      M.plot.line(ctx, f, line, '#37d6c2', 2.2);
      if (lastWrong) { M.plot.dots(ctx, f, [[lastWrong.x, lastWrong.y]], '#f7b23f', 7); }
      var acc = pts.filter(function (p) { return predict(p) === p.c; }).length / pts.length;
      mErr.set(String(mistakes)); mTot.set(String(mistakes + sweeps * 0)); mSw.set(String(sweeps));
      mAcc.set(api.fmt(acc * 100, 1), '%'); mAcc.tone(acc > 0.95 ? '#5bd97a' : '#f7b23f');
      M.plot.label(ctx, 14, 18, api.t('الحد الفاصل الأخضر = الحالة الحالية للنموذج', 'green boundary = the model right now'), 'rgba(180,200,220,0.85)');
    }

    api.anim(function () { for (var k = 0; k < 3; k++) step(); draw(); });
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> قاعدة بسيطة جدًا + تحديث عند الخطأ = تعلّم. لكن البرسِبتِرون بيفصل بخط مستقيم بس، ومش بيطلع احتمالات، ومش بيعرف «قد إيه» واثق. الخسارة الناعمة والاحتمالات جت بعد كده.',
      '<b>Takeaway:</b> A very simple rule plus an update on error equals learning. But a perceptron only separates with a straight line, gives no probabilities and no confidence. Smooth losses and probabilities came later.'));
    reset(); draw();
  }
});
