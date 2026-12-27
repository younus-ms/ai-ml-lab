LAB.define({
  // المحطة 35 — Adam: مسارَان على نفس سطح الخسارة، SGD و Adam، بنفس المعدّل.
  // الدالة تربيعية بمحورين مختلفي الانحناء، والتدرّج مشتق تحليلي (لا تقريب).
  id: 'adam', num: 35, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 17c3 0 4-9 8-9s4 7 8 7"/><circle cx="9" cy="12" r="1.6"/><circle cx="16" cy="10" r="1.6"/></svg>',
  title: { ar: 'Adam: خطوة خاصة لكل اتجاه', en: 'Adam: a private step for every direction' },
  subtitle: { ar: 'محسّن تكيّفي', en: 'An adaptive optimiser' },
  card: { ar: 'على سطح ممدود، SGD بيتذبذب وAdam بيمشي — نفس المعدّل، نفس السطح.', en: 'On a stretched surface SGD zig-zags while Adam walks: same rate, same surface.' },
  fact: {
    ar: 'خد سطح خسارة L = ½(a·w₁² + b·w₂²) بانحناءين مختلفين. SGD بيتحرّك بمعدّل واحد، فالمحور الحادّ بيتذبذب والمحور المسطّح بيتحرّك ببطء. Adam بيحفظ متوسط التدرّج (m) ومتوسط مربعه (v) لكل إحداثي، فبيقسم الخطوة على جذر v: المحور الحادّ خطوته تصغر تلقائيًا، والمسطّح تكبر. نفس فكرة «معدّل تعلّم لكل وزن» في الشبكات.',
    en: 'Take L = ½(a·w₁² + b·w₂²) with two different curvatures. SGD uses one rate, so the steep axis zig-zags while the flat one crawls. Adam keeps a running mean (m) and mean square (v) of the gradient per coordinate and divides the step by √v: the steep axis shrinks automatically, the flat one grows. The same idea as “a learning rate per weight” in a network.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد نسبة الانحناء (a/b) لـ 100 — الفرق بين المسارين بيبقى صارخ.',
    en: '<b>Try this:</b> push the curvature ratio (a/b) to 100 and the difference becomes stark.'
  },
  source: { label: 'Kingma & Ba, Adam (ICLR 2015); Goodfellow et al., Deep Learning §8.5', url: 'https://arxiv.org/abs/1412.6980' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var a = 20, b = 1, lr = 0.045;
    var sgd = { p: [-1, -0.9], path: [] }, adam = { p: [-1, -0.9], path: [], m: [0, 0], v: [0, 0], t: 0 };
    var step = 0, MAX = 80;

    var mL1 = api.metric({ label: { ar: 'خسارة SGD', en: 'SGD loss' } });
    var mL2 = api.metric({ label: { ar: 'خسارة Adam', en: 'Adam loss' } });
    var mStep = api.metric({ label: { ar: 'الخطوة', en: 'Step' } });
    var mCond = api.metric({ label: { ar: 'نسبة الانحناء', en: 'Curvature ratio' } });

    function L(p) { return 0.5 * (a * p[0] * p[0] + b * p[1] * p[1]); }
    function grad(p) { return [a * p[0], b * p[1]]; }

    api.ui.slider(api.panel, { label: { ar: 'نسبة الانحناء a/b', en: 'Curvature ratio a/b' }, min: 2, max: 100, step: 1, value: a / b,
      oninput: function (v) { a = v; b = 1; reset(); } });
    api.ui.slider(api.panel, { label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.01, max: 0.09, step: 0.005, value: lr,
      format: function (v) { return v.toFixed(3); }, oninput: function (v) { lr = v; reset(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Restart' }, ghost: true, onclick: reset });

    function reset() {
      sgd = { p: [-1, -0.9], path: [] }; adam = { p: [-1, -0.9], path: [], m: [0, 0], v: [0, 0], t: 0 };
      step = 0; draw();
    }

    function tick() {
      // SGD: خطوة واحدة بمعدّل واحد.
      var g1 = grad(sgd.p);
      sgd.p = [sgd.p[0] - lr * g1[0], sgd.p[1] - lr * g1[1]];
      sgd.path.push(sgd.p.slice());
      // Adam: متوسط ومتوسط مربع لكل إحداثي، مع تصحيح الانحياز.
      var g2 = grad(adam.p);
      adam.t++;
      for (var i = 0; i < 2; i++) {
        adam.m[i] = 0.9 * adam.m[i] + 0.1 * g2[i];
        adam.v[i] = 0.999 * adam.v[i] + 0.001 * g2[i] * g2[i];
        var mh = adam.m[i] / (1 - Math.pow(0.9, adam.t));
        var vh = adam.v[i] / (1 - Math.pow(0.999, adam.t));
        adam.p[i] = adam.p[i] - lr * mh / (Math.sqrt(vh) + 1e-8);
      }
      adam.path.push(adam.p.slice());
      step++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.2, xmax: 1.2, ymin: -1.2, ymax: 1.2, xlabel: 'w₁', ylabel: 'w₂' });
      // خطوط كنتورية حقيقية للدالة
      var maxL = L([1.2, 1.2]);
      for (var k = 1; k <= 8; k++) {
        var level = maxL * k / 8;
        ctx.beginPath();
        var started = false;
        for (var t = 0; t <= 128; t++) {
          var th = t / 128 * Math.PI * 2;
          // القطع الناقص ½(a x² + b y²) = level
          var x = Math.sqrt(2 * level / a) * Math.cos(th), y = Math.sqrt(2 * level / b) * Math.sin(th);
          if (Math.abs(x) > 1.2 || Math.abs(y) > 1.2) { started = false; continue; }
          if (!started) { ctx.moveTo(f.x(x), f.y(y)); started = true; } else ctx.lineTo(f.x(x), f.y(y));
        }
        ctx.strokeStyle = 'rgba(90,125,165,0.28)'; ctx.lineWidth = 1; ctx.stroke();
      }
      M.plot.line(ctx, f, sgd.path, 'rgba(147,166,192,0.95)', 1.6);
      M.plot.line(ctx, f, adam.path, '#37d6c2', 2);
      M.plot.dots(ctx, f, [sgd.p], 'rgba(200,215,235,0.95)', 4.5);
      M.plot.dots(ctx, f, [adam.p], '#37d6c2', 4.5);
      M.plot.dots(ctx, f, [[0, 0]], '#f7b23f', 5);
      M.plot.label(ctx, 16, 18, api.t('رمادي = SGD · أخضر = Adam · الأصفر = القاع', 'grey = SGD · green = Adam · amber = the floor'), 'rgba(180,200,220,0.85)');
      mL1.set(api.fmt(L(sgd.p), 4)); mL2.set(api.fmt(L(adam.p), 4));
      mStep.set(String(step)); mCond.set(api.fmt(a / b, 0) + ' : 1');
      mL2.tone(L(adam.p) < L(sgd.p) ? '#5bd97a' : '#f7b23f');
    }

    api.anim(function () { if (step < MAX) tick(); draw(); });
    st.paint(draw); reset();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المشكلة مش «معدّل تعلّم غلط»، المشكلة أن الاتجاهات مختلفة الحساسية. Adam بيحل ده بتطبيع كل إحداثي بمقياسه. ثمنه ذاكرة مضاعفة وسلوك أقل قابلية للتنبؤ في النهاية — ولهذا بعض المشاريع بتنهي التدريب بـ SGD بزخم.',
      '<b>Takeaway:</b> The problem is not “a wrong learning rate” but directions of unequal sensitivity. Adam fixes it by rescaling each coordinate by its own magnitude. The price is double memory and less predictable late behaviour, which is why some projects finish training with SGD plus momentum.'));
  }
});
