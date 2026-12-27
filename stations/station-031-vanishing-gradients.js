LAB.define({
  // المحطة 31 — تلاشي التدرّج: في شبكة عميقة، التدرّج بيصغر طبقة بعد طبقة
  // لو الدالة مشبعة. نقيس حجم التدرّج فعليًا بالفرق العددي في كل طبقة.
  id: 'vanishing-gradients', num: 31, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 5h4v4h4v4h4v4h4"/><path d="M20 3v18" opacity=".35"/></svg>',
  title: { ar: 'تلاشي التدرّج: اللوم بيموت قبل أول طبقة', en: 'Vanishing gradients: the blame dies before the first layer' },
  subtitle: { ar: 'عمق الشبكة', en: 'Depth' },
  card: { ar: 'كل طبقة بتضرب التدرّج في رقم أصغر من واحد — بعد عشر طبقات مفيش حاجة تتعلم.', en: 'Each layer multiplies the gradient by a number below one; after ten layers nothing is left to learn.' },
  fact: {
    ar: 'الانتشار العكسي بيضرب المشتقات تباعًا: ∂L/∂W₁ = ∂L/∂خرج × Π(مشتقات الطبقات). لو كل مشتقة 0.25 (سيجمويد مشبَع)، بعد 8 طبقات الناتج 0.25⁸ ≈ 1.5e-5. الطبقات الأولى بتتدرّب أبطأ بمراتب. ReLU مشتقّتها 1 في الموجب، فبتحل جزءًا كبيرًا من المشكلة.',
    en: 'Backpropagation multiplies derivatives in sequence: ∂L/∂W₁ = ∂L/∂output × Π(layer derivatives). At 0.25 per layer (saturated sigmoid), eight layers give 0.25⁸ ≈ 1.5e-5: the first layers learn orders of magnitude slower. ReLU has derivative 1 on the positive side, which removes much of the problem.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> بدّل من سيجمويد لـ ReLU وشوف أعمدة الطبقات الأولى بتكبر.',
    en: '<b>Try this:</b> switch sigmoid to ReLU and watch the first layers’ bars grow.'
  },
  source: { label: 'Hochreiter, Untersuchungen zu dynamischen neuronalen Netzen (1991); Bengio et al. 1994', url: 'https://doi.org/10.1109/72.279181' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.54 });
    var pts = M.data.xor(120, 0.1, M.rng(67));
    var act = 'sigmoid', depth = 6, net, norms = [];

    var mMin = api.metric({ label: { ar: 'أصغر تدرّج', en: 'Smallest gradient' } });
    var mMax = api.metric({ label: { ar: 'أكبر تدرّج', en: 'Largest gradient' } });
    var mRatio = api.metric({ label: { ar: 'النسبة بينهم', en: 'Ratio' } });
    var mAct = api.metric({ label: { ar: 'الدالة', en: 'Activation' } });

    function build() {
      var sizes = [2];
      for (var i = 0; i < depth; i++) sizes.push(8);
      sizes.push(2);
      net = M.MLP(sizes, { act: act, seed: 73 });
      measure();
    }
    api.ui.segmented(api.panel, { label: { ar: 'دالة التنشيط', en: 'Activation' }, value: 'sigmoid',
      options: [{ value: 'sigmoid', label: { ar: 'سيجمويد', en: 'sigmoid' } }, { value: 'tanh', label: { ar: 'tanh', en: 'tanh' } }, { value: 'relu', label: { ar: 'ReLU', en: 'ReLU' } }],
      onchange: function (v) { act = v; build(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد الطبقات', en: 'Hidden layers' }, min: 2, max: 10, step: 1, value: depth,
      oninput: function (v) { depth = v; build(); } });

    // قياس التدرّج بالفرق العددي: نغيّر وزنًا واحدًا في كل طبقة ونقيس تغيّر الخسارة.
    function measure() {
      norms = [];
      var x = pts[0], t = [x.c ? 0 : 1, x.c ? 1 : 0];
      function loss() { var o = net.forward([x.x, x.y]); return 0.5 * (Math.pow(o[0] - t[0], 2) + Math.pow(o[1] - t[1], 2)); }
      var eps = 1e-4;
      for (var l = 0; l < depth; l++) {
        var w = net.W[l][0][0];
        net.W[l][0][0] = w + eps; var a = loss();
        net.W[l][0][0] = w - eps; var b = loss();
        net.W[l][0][0] = w;
        norms.push(Math.abs((a - b) / (2 * eps)));
      }
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mn = Math.min.apply(null, norms), mx = Math.max.apply(null, norms);
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: depth, ymin: 0, ymax: 1,
        xlabel: api.t('الطبقة (1 = الأقرب للمدخل)', 'layer (1 = nearest the input)'), ylabel: api.t('حجم التدرّج (منسوب)', 'gradient size (scaled)') });
      // مقياس لوغاريتمي نسبي: نعرض كل عمود بارتفاع نسبي لأكبر قيمة
      norms.forEach(function (v, i) {
        var hgt = Math.max(0.004, v / (mx || 1));
        var x0 = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.18) / depth;
        var x1 = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.82) / depth;
        ctx.fillStyle = i === 0 ? '#ef6472' : '#37d6c2';
        ctx.fillRect(x0, f.y(hgt), x1 - x0, f.y(0) - f.y(hgt));
        M.plot.label(ctx, (x0 + x1) / 2, f.y(hgt) - 5, api.sci(v, 1), 'rgba(220,235,250,0.9)', 'center', 9);
      });
      M.plot.label(ctx, 14, 18, api.t('كل عمود = حجم التدرّج في طبقة · الأحمر = أقرب طبقة للمدخل', 'each bar = gradient size in one layer · red = closest to the input'), 'rgba(180,200,220,0.85)');
      mMin.set(api.sci(mn, 2)); mMax.set(api.sci(mx, 2));
      mRatio.set(api.sci(mx / (mn || 1), 1) + '×'); mAct.set(act);
      mMin.tone(mn < 1e-4 ? '#ef6472' : '#5bd97a');
    }
    st.paint(draw); build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> العمق بيضرب المشتقات، ولو كل واحدة أقل من واحد الناتج بيتلاشى. الحل مش «درّب أكتر» — الحل في الدالة (ReLU) والتهيئة (He) والتطبيع (batch norm) والوصلات المتبقية.',
      '<b>Takeaway:</b> Depth multiplies derivatives, and if each is below one the product vanishes. The fix is not “train longer”: it is the activation (ReLU), the initialisation (He), normalisation (batch norm) and residual connections.'));
  }
});
