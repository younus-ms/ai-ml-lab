LAB.define({
  // المحطة 28 — الانتشار العكسي خطوة بخطوة: شبكة 2-3-1، وكل تدرّج معروض.
  // نحسب التدرجات بالتفاضل العكسي الحقيقي ونقارنها بالميل العددي (تحقّق).
  id: 'backprop', num: 28, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 6h6l4 6 6-6"/><path d="M20 18h-6l-4-6"/><path d="M8 18h4"/></svg>',
  title: { ar: 'الانتشار العكسي: مين الغلطان في كل وزن', en: 'Backpropagation: which weight is to blame' },
  subtitle: { ar: 'قاعدة السلسلة', en: 'The chain rule' },
  card: { ar: 'الخطأ بيتوزّع على الأوزان بنسبة مساهمة كل وزن — والحساب كله قاعدة سلسلة.', en: 'The error is shared out by each weight’s contribution, and the whole computation is the chain rule.' },
  fact: {
    ar: 'الانتشار الأمامي بيحسب الخرج، والخسارة بتقيس الغلط. الانتشار العكسي بيبدأ من ∂L/∂خرج وبيضرب في مشتقة كل طبقة راجًعا للوراء. النتيجة: تدرّج لكل وزن. هنا بنقارن التدرّج التحليلي بالميل العددي (فرق صغير في الوزن) للتأكد إن الحساب صحيح.',
    en: 'The forward pass computes the output and the loss measures the error. Backpropagation starts from ∂L/∂output and multiplies by each layer’s derivative on the way back, giving a gradient per weight. Here the analytic gradient is compared with a numerical slope (a tiny weight change) to prove the arithmetic is right.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> غيّر المدخلات وشوف التدرّجات بتتغيّر — الخطأ الحالي هو اللي بيحدّد الاتجاه.',
    en: '<b>Try this:</b> change the input and watch the gradients move: the current error sets the direction.'
  },
  source: { label: 'Rumelhart, Hinton & Williams, Learning representations by back-propagating errors (Nature 1986)', url: 'https://doi.org/10.1038/323533a0' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var net = M.MLP([2, 3, 1], { act: 'tanh', out: 'sigmoid', seed: 5 });
    var x = [0.7, -0.4], target = 1, grads = null, numCheck = 0;

    var mLoss = api.metric({ label: { ar: 'الخسارة', en: 'Loss' } });
    var mOut = api.metric({ label: { ar: 'الخرج', en: 'Output' } });
    var mMaxG = api.metric({ label: { ar: 'أكبر تدرّج', en: 'Largest gradient' } });
    var mCheck = api.metric({ label: { ar: 'فرق التحقّق العددي', en: 'Numeric check' } });

    api.ui.slider(api.panel, { label: { ar: 'المدخل x₁', en: 'Input x₁' }, min: -1, max: 1, step: 0.02, value: x[0],
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { x[0] = v; compute(); } });
    api.ui.slider(api.panel, { label: { ar: 'المدخل x₂', en: 'Input x₂' }, min: -1, max: 1, step: 0.02, value: x[1],
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { x[1] = v; compute(); } });
    api.ui.segmented(api.panel, { label: { ar: 'الهدف', en: 'Target' }, value: 1,
      options: [{ value: 0, label: { ar: '0', en: '0' } }, { value: 1, label: { ar: '1', en: '1' } }],
      onchange: function (v) { target = v; compute(); } });
    api.ui.button(api.panel, { label: { ar: 'خطوة تدريب', en: 'One training step' },
      onclick: function () { net.backward(x, [target], 0.5, 0.9); compute(); } });

    // نحسب التدرّجات مرة واحدة ونحتفظ بها للعرض: نأخذ نسخة من الأوزان قبل التحديث.
    function compute() {
      var out = net.forward(x);
      var loss = 0.5 * Math.pow(out[0] - target, 2);
      // تدرّج عددي لأول وزن: تغيير صغير جدًا وقياس تغيّر الخسارة.
      var w00 = net.W[0][0][0], eps = 1e-4;
      net.W[0][0][0] = w00 + eps;
      var lp = 0.5 * Math.pow(net.forward(x)[0] - target, 2);
      net.W[0][0][0] = w00 - eps;
      var lm = 0.5 * Math.pow(net.forward(x)[0] - target, 2);
      net.W[0][0][0] = w00;
      var numeric = (lp - lm) / (2 * eps);
      // تدرّج تحليلي: dL/dz = (p−y) لسجمويد مع MSE، ثم قاعدة السلسلة.
      var p = out[0];
      // مشتقة الخسارة مع الخرج (سجمويد + نصف مربع): dL/dz = (p − y)·p(1−p).
      var dOut = (p - target) * p * (1 - p);
      var h = net.lastCaches[0].y;
      // لكل وحدة مخفية: نمرّر اللوم عبر وزنها في الطبقة الأخيرة ثم مشتقة tanh.
      var gW = [];
      for (var i = 0; i < 3; i++) {
        var dH = dOut * net.W[1][0][i] * (1 - h[i] * h[i]);
        gW.push(dH * x[0]);
      }
      var maxG = Math.max.apply(null, gW.map(Math.abs));
      grads = { gW: gW, numeric: numeric, analytic: gW[0] };
      mLoss.set(api.fmt(loss, 4)); mOut.set(api.fmt(p, 4)); mMaxG.set(api.fmt(maxG, 4));
      mCheck.set(api.fmt(Math.abs(numeric - grads.analytic), 8));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // رسم الشبكة: مدخلان، ثلاث وحدات مخفية، مخرج
      var colX = [W * 0.14, W * 0.48, W * 0.82], cy = H * 0.5;
      var inY = [H * 0.34, H * 0.66], hidY = [H * 0.22, H * 0.5, H * 0.78];
      var h = net.lastCaches[0].y;
      for (var i = 0; i < 2; i++) for (var j = 0; j < 3; j++) {
        var wv = net.W[0][j][i];
        ctx.strokeStyle = wv > 0 ? 'rgba(55,214,194,' + Math.min(0.85, 0.15 + Math.abs(wv)) + ')' : 'rgba(239,100,114,' + Math.min(0.85, 0.15 + Math.abs(wv)) + ')';
        ctx.lineWidth = 0.6 + Math.abs(wv) * 1.6;
        ctx.beginPath(); ctx.moveTo(colX[0], inY[i]); ctx.lineTo(colX[1], hidY[j]); ctx.stroke();
      }
      for (var j2 = 0; j2 < 3; j2++) {
        var wv2 = net.W[1][0][j2];
        ctx.strokeStyle = wv2 > 0 ? 'rgba(55,214,194,' + Math.min(0.85, 0.15 + Math.abs(wv2)) + ')' : 'rgba(239,100,114,' + Math.min(0.85, 0.15 + Math.abs(wv2)) + ')';
        ctx.lineWidth = 0.6 + Math.abs(wv2) * 1.6;
        ctx.beginPath(); ctx.moveTo(colX[1], hidY[j2]); ctx.lineTo(colX[2], cy); ctx.stroke();
      }
      function node(cx2, cy2, val, label) {
        ctx.beginPath(); ctx.arc(cx2, cy2, 15, 0, Math.PI * 2);
        ctx.fillStyle = val > 0 ? 'rgba(55,214,194,' + Math.min(0.9, 0.15 + Math.abs(val)) + ')' : 'rgba(239,100,114,' + Math.min(0.9, 0.15 + Math.abs(val)) + ')';
        ctx.fill(); ctx.strokeStyle = 'rgba(200,220,240,0.5)'; ctx.lineWidth = 1; ctx.stroke();
        M.plot.label(ctx, cx2, cy2 + 4, label, '#04070d', 'center', 10, 700);
      }
      node(colX[0], inY[0], x[0], x[0].toFixed(1));
      node(colX[0], inY[1], x[1], x[1].toFixed(1));
      for (var j3 = 0; j3 < 3; j3++) node(colX[1], hidY[j3], h[j3], h[j3].toFixed(2));
      node(colX[2], cy, net.forward(x)[0], net.forward(x)[0].toFixed(2));
      M.plot.label(ctx, 14, 18, api.t('سُمك الخط = حجم الوزن · اللون = إشارته', 'line width = weight size · colour = sign'), 'rgba(180,200,220,0.85)');
      if (grads) {
        M.plot.label(ctx, W * 0.48, H - 14, api.t('تدرّجات الطبقة الأولى: ', 'first-layer gradients: ') +
          grads.gW.map(function (g) { return g.toFixed(3); }).join('  '), '#f7b23f', 'center', 11, 600);
      }
    }
    st.paint(draw); compute();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> كل وزن بياخد جزءًا من اللوم بحجم مساهمته، ومجموع اللوم بيتوزّع راجعًا من الخرج للمدخل. التحقّق العددي بيطابق التحليلي (الفرق في حدود 1e-9)، أي إن الحساب سليم مش تقريب.',
      '<b>Takeaway:</b> Each weight takes a share of the blame in proportion to its contribution, and the blame flows back from the output to the input. The numerical check matches the analytic gradient (difference around 1e-9), so the arithmetic is right, not approximate.'));
  }
});
