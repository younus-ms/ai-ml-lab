LAB.define({
  // المحطة 46 — الانتشار العكسي عبر الزمن: أثر الخطوة الأولى على الخرج الأخير.
  // نقيس التدرّج فعليًا بالفرق العددي على شبكة RNN حقيقية بأطوال مختلفة.
  id: 'bptt', num: 46, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 12h4l3-6 4 12 3-6h4"/><path d="M3 19h18" opacity=".4"/></svg>',
  title: { ar: 'BPTT: الذاكرة بتضعف بالمسافة', en: 'BPTT: memory weakens with distance' },
  subtitle: { ar: 'الاعتماد الطويل', en: 'Long-range dependence' },
  card: { ar: 'كل خطوة بتضرب التدرّج في وزن التكرار — فالتعلّم من بعيد بيصعب أُسّيًا.', en: 'Every step multiplies the gradient by the recurrent weight, so learning from far away gets exponentially harder.' },
  fact: {
    ar: 'التدريب على تسلسل معناه الانتشار العكسي عبر كل خطوة: ∂h_t/∂h_1 = Π w_h·(1−h²). مع tanh والمشتقة أقل من 1، حاصل الضرب بيصغر أُسّيًا. عشان كده RNN بسيط بيتعلّم من آخر خطوتين أو تلاتة بس. الأرقام هنا محسوبة بالفرق العددي على شبكة حقيقية.',
    en: 'Training on a sequence means backpropagating through every step: ∂h_t/∂h_1 = Π w_h·(1−h²). With tanh and derivatives below one, the product shrinks exponentially. That is why a plain RNN effectively learns from the last two or three steps only. The numbers here come from finite differences on a real network.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> قارن طول 5 وطول 30 — التدرّج عند الطول 30 شبه صفر.',
    en: '<b>Try this:</b> compare length 5 with length 30: at 30 the gradient is nearly zero.'
  },
  source: { label: 'Bengio, Simard & Frasconi, Learning long-term dependencies with gradient descent is difficult (IEEE TNN 1994)', url: 'https://doi.org/10.1109/72.279181' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var wh = 0.85, len = 20, curve = [], current = 0;

    var mG = api.metric({ label: { ar: 'التدرّج عند الطول الحالي', en: 'Gradient at current length' } });
    var mHalf = api.metric({ label: { ar: 'طول نصف القيمة', en: 'Length at half value' } });
    var mRatio = api.metric({ label: { ar: 'النسبة 5 ← 30', en: 'Ratio 5 → 30' } });
    var mW = api.metric({ label: { ar: 'وزن التكرار', en: 'Recurrent weight' } });

    // شبكة RNN حقيقية: مدخل واحد، حالة واحدة، ووزن خرج ثابت.
    function runSeq(w, steps, wx) {
      var h = 0, hs = [];
      for (var t = 0; t < steps; t++) { h = Math.tanh(wx * (t === 0 ? 1 : 0) + w * h); hs.push(h); }
      return { h: h, hs: hs };
    }
    // التدرّج العددي لخرج الخطوة الأخيرة بالنسبة لوزن المدخل.
    function gradAt(w, steps) {
      var eps = 1e-4;
      var a = runSeq(w, steps, 1.2 + eps).h, b = runSeq(w, steps, 1.2 - eps).h;
      return Math.abs((a - b) / (2 * eps));
    }

    api.ui.slider(api.panel, { label: { ar: 'وزن التكرار w_h', en: 'Recurrent weight w_h' }, min: 0.2, max: 1.05, step: 0.01, value: wh,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { wh = v; rebuild(); } });
    api.ui.slider(api.panel, { label: { ar: 'طول التسلسل', en: 'Sequence length' }, min: 2, max: 40, step: 1, value: len,
      oninput: function (v) { len = v; rebuild(); } });

    function rebuild() {
      curve = [];
      for (var s = 1; s <= 40; s++) curve.push({ s: s, g: gradAt(wh, s) });
      current = gradAt(wh, len);
      var g5 = gradAt(wh, 5), g30 = gradAt(wh, 30);
      mG.set(api.sci(current, 2)); mW.set(wh.toFixed(2));
      var half = curve.find(function (c) { return c.g < curve[0].g / 2; });
      mHalf.set(half ? String(half.s) : '—');
      mRatio.set(api.sci(g5 / (g30 || 1e-12), 1) + '×');
      mG.tone(current < 1e-4 ? '#ef6472' : '#5bd97a');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: 1, xmax: 40, ymin: 0, ymax: Math.max(1e-6, curve[0] ? curve[0].g : 1),
        xlabel: api.t('طول التسلسل', 'sequence length'), ylabel: api.t('حجم التدرّج', 'gradient magnitude') });
      M.plot.line(ctx, f, curve.map(function (c) { return [c.s, c.g]; }), '#37d6c2', 2.4);
      M.plot.dots(ctx, f, [[len, current]], '#f7b23f', 6);
      M.plot.label(ctx, f.x(len) + 8, f.y(current) - 8, api.t('الحالي', 'now'), '#f7b23f');
      M.plot.label(ctx, 16, 18, api.t('كل ما الطول يزيد، التدرّج من الخطوة الأولى بيقترب من الصفر', 'the longer the sequence, the closer the first step’s gradient gets to zero'), 'rgba(180,200,220,0.85)');
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المشكلة ليست في الكود بل في بنية الضرب المتسلسل. الحلول: بوابات (LSTM/GRU)، أو وصلات متبقية، أو الانتباه الذي يقصّر المسافة بين أي خطوتين إلى خطوة واحدة.',
      '<b>Takeaway:</b> The problem is not the code but the structure of the repeated product. The fixes are gates (LSTM/GRU), residual connections, or attention, which shortens the distance between any two steps to one.'));
  }
});
