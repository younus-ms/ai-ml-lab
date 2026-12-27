LAB.define({
  // المحطة 11 — الانحدار اللوجستي: نفس فكرة الخط، لكن الخرج احتمال.
  // التدريب نزول تدرّج على خسارة الإنتروبيا المتقاطعة (مشتقتها p − y).
  id: 'logistic-regression', num: 11, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 17c4 0 6-11 9-11s4 11 9 11"/><path d="M3 20h18"/></svg>',
  title: { ar: 'الانحدار اللوجستي: الخط اللي بيرجّع احتمال', en: 'Logistic regression: the line that returns a probability' },
  subtitle: { ar: 'تصنيف ثنائي', en: 'Binary classification' },
  card: { ar: 'نفس الخط المستقيم، لكن مضغوط بدالة سيجمويد عشان يطلع رقم بين 0 و1.', en: 'The same straight line, squeezed by a sigmoid so it outputs a number between 0 and 1.' },
  fact: {
    ar: 'الانحدار اللوجستي بيحسب z = w·x + b، بعدين p = 1/(1+e^−z). الخسارة هي إنتروبيا متقاطعة: −[y log p + (1−y) log(1−p)]، ومشتقتها بالنسبة لـ z بتبقى ببساطة p − y. عشان كده التدريب هنا خطوة صغيرة في اتجاه الخطأ، والعتبة 0.5 بتحدد الحد الفاصل.',
    en: 'Logistic regression computes z = w·x + b, then p = 1/(1+e^−z). The loss is cross-entropy, −[y log p + (1−y) log(1−p)], whose derivative with respect to z is simply p − y. Training is a small step along that error, and the 0.5 threshold sets the decision boundary.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك العتبة بعيد عن 0.5 وشوف الحد الفاصل بيتحرّك — النموذج نفسه ما اتغيّرش.',
    en: '<b>Try this:</b> move the threshold away from 0.5 and watch the boundary slide: the model itself did not change.'
  },
  source: { label: 'Bishop, PRML (2006), §4.3 logistic regression', url: 'https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.circles(170, 0.1, M.rng(17));
    var w1 = 0.2, w2 = -0.3, b = 0, lr = 0.3, thr = 0.5, epoch = 0;
    var loss = 0;

    var mL = api.metric({ label: { ar: 'الخسارة', en: 'Log-loss' } });
    var mA = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mE = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mB = api.metric({ label: { ar: 'الحد الفاصل', en: 'Boundary' } });

    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.01, max: 1, step: 0.01, value: lr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { lr = v; } });
    api.ui.slider(api.panel, { label: { ar: 'عتبة القرار', en: 'Decision threshold' }, min: 0.1, max: 0.9, step: 0.01, value: thr,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { thr = v; draw(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Reset' }, ghost: true,
      onclick: function () { w1 = 0.2; w2 = -0.3; b = 0; epoch = 0; } });

    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    function prob(p) { return sig(w1 * p.x + w2 * p.y + b); }

    // خطوة تدريب: gw = mean((p−y)·x)، gb = mean(p−y).
    function step() {
      var g1 = 0, g2 = 0, gb = 0, L = 0;
      pts.forEach(function (p) {
        var ph = prob(p), e = ph - p.c;
        g1 += e * p.x; g2 += e * p.y; gb += e;
        L -= p.c * Math.log(Math.max(1e-9, ph)) + (1 - p.c) * Math.log(Math.max(1e-9, 1 - ph));
      });
      w1 -= lr * g1 / pts.length; w2 -= lr * g2 / pts.length; b -= lr * gb / pts.length;
      loss = L / pts.length; epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.6, xmax: 1.6, ymin: -1.6, ymax: 1.6, xlabel: 'x', ylabel: 'y' });
      // خلفية احتمال: كل خلية لونها حسب p المحسوبة
      M.plot.cells(ctx, f, 64, 50, function (x, y) {
        var p = sig(w1 * x + w2 * y + b);
        return p > thr ? 'rgba(239,100,114,' + (0.04 + 0.20 * p).toFixed(3) + ')' : 'rgba(74,168,224,' + (0.04 + 0.20 * (1 - p)).toFixed(3) + ')';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.6);
      // خط العتبة: w1·x + w2·y + b = log(thr/(1−thr))
      var zt = Math.log(thr / (1 - thr)), line = [];
      if (Math.abs(w2) > 1e-6) for (var i = 0; i <= 40; i++) {
        var xx = -1.6 + 3.2 * i / 40, yy = (zt - b - w1 * xx) / w2;
        if (yy > -1.7 && yy < 1.7) line.push([xx, yy]);
      }
      M.plot.line(ctx, f, line, '#eaf1fa', 2);
      M.plot.label(ctx, 14, 18, api.t('أحمر = موجب · أزرق = سالب · الخط = العتبة', 'red = positive · blue = negative · line = threshold'), 'rgba(180,200,220,0.85)');
      mL.set(api.fmt(loss, 4)); mE.set(String(epoch));
      var acc = pts.filter(function (p) { return (prob(p) >= thr ? 1 : 0) === p.c; }).length / pts.length;
      mA.set(api.fmt(acc * 100, 1), '%');
      mB.set(Math.abs(w2) > 1e-6 ? 'y = ' + (-w1 / w2).toFixed(2) + 'x + ' + ((zt - b) / w2).toFixed(2) : '—');
    }

    api.anim(function () { if (epoch < 400) { for (var k = 0; k < 2; k++) step(); } draw(); });
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> النموذج بيتعلّم خطًّا واحدًا، والاحتمال اللي بيطلعه هو ضغط لهذا الخط. لو الحد الحقيقي منحنى (زي القمرين)، الخط مش هيكفي — وده بالظبط اللي بيدفعنا للشبكات في المحطات الجاية.',
      '<b>Takeaway:</b> The model learns one straight line and the probability it returns is that line squeezed. If the true boundary is curved (as with two moons), one line cannot do it, which is exactly what pushes us to networks later.'));
    draw();
  }
});
