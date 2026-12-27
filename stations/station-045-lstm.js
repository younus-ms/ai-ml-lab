LAB.define({
  // المحطة 45 — بوابات LSTM: نسيان وإدخال وخرج تتحكم في الحالة الخلوية.
  // الخلية منفّذة كاملة (M.lstmStep) ونقارنها بخلية RNN بسيطة على نفس النبضة.
  id: 'lstm', num: 45, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="4" y="6" width="16" height="12" rx="3"/><path d="M8 12h8"/><path d="M12 8v8" opacity=".5"/><path d="M2 12h2M20 12h2"/></svg>',
  title: { ar: 'LSTM: بوابة بتقرر تنسى ولا تفتكر', en: 'LSTM: a gate decides what to forget' },
  subtitle: { ar: 'ذاكرة طويلة', en: 'Long memory' },
  card: { ar: 'الحالة الخلوية خط طويل، والبوابات بتتحكم في اللي بيدخل واللي بيتنسى.', en: 'The cell state is a long line, and gates control what enters and what is forgotten.' },
  fact: {
    ar: 'الخلية فيها ثلاث بوابات (نسيان، إدخال، خرج) كلها سيجمويد بين 0 و1. الحالة: c_t = f·c_(t−1) + i·g، والخرج h_t = o·tanh(c_t). لو بوابة النسيان f قريبة من 1، المعلومة بتفضل خطوات طويلة بدون أن تتضاعف في نفسها كـRNN. ده يحل مشكلة التلاشي، لكن ما يمنعش الانفجار تمامًا.',
    en: 'The cell has three sigmoid gates (forget, input, output). State: c_t = f·c_(t−1) + i·g and h_t = o·tanh(c_t). With the forget gate near 1, information survives many steps without multiplying itself as in an RNN. That fixes vanishing, though not fully exploding.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلي بوابة النسيان 0.99 بعدين 0.5 — شوف الحالة الخلوية بتفضل ولا بتتبدّل.',
    en: '<b>Try this:</b> set the forget gate to 0.99 then 0.5: watch whether the cell state persists or is overwritten.'
  },
  source: { label: 'Hochreiter & Schmidhuber, Long short-term memory (Neural Computation 1997)', url: 'https://doi.org/10.1162/neco.1997.9.8.1735' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.54 });
    var fBias = 3, steps = 24, lstmH = [], lstmC = [], rnnH = [];
    var rnd = M.rng(191);
    // أوزان ثابتة عشوائية صغيرة: الهدف فهم البوابات، لا تدريب خلية واحدة.
    // كل مصفوفة بعرض 2·n: الجزء الأول للمدخل والثاني للحالة السابقة (كما في lstmStep).
    var P = {
      Wf: [[0.4, 0.1, 0.6, 0.1], [0.2, 0.3, 0.1, 0.5]], bf: [fBias, 0],
      Wi: [[0.6, 0.1, 0.4, 0.2], [0.1, 0.5, 0.2, 0.3]], bi: [0, 0],
      Wo: [[0.5, 0.2, 0.3, 0.2], [0.2, 0.4, 0.1, 0.4]], bo: [0, 0],
      Wg: [[0.9, 0.2, 0.3, 0.2], [0.2, 0.7, 0.2, 0.3]], bg: [0, 0]
    };
    var mC = api.metric({ label: { ar: 'الحالة الخلوية النهائية', en: 'Final cell state' } });
    var mH = api.metric({ label: { ar: 'خرج LSTM النهائي', en: 'Final LSTM output' } });
    var mR = api.metric({ label: { ar: 'خرج RNN النهائي', en: 'Final RNN output' } });
    var mF = api.metric({ label: { ar: 'بوابة النسيان', en: 'Forget gate' } });

    api.ui.slider(api.panel, { label: { ar: 'انحياز بوابة النسيان', en: 'Forget-gate bias' }, min: -2, max: 4, step: 0.1, value: fBias,
      format: function (v) { return v.toFixed(1); }, oninput: function (v) { fBias = v; P.bf = [v, 0]; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد الخطوات', en: 'Steps' }, min: 8, max: 40, step: 1, value: steps,
      oninput: function (v) { steps = v; run(); } });

    function run() {
      lstmH = []; lstmC = []; rnnH = [];
      var h = [0, 0], c = [0, 0], hr = 0;
      for (var t = 0; t < steps; t++) {
        var x = [t === 0 ? 1 : 0, 0];           // نبضة واحدة في البداية
        var o = M.lstmStep(x, h, c, P);
        h = o.h; c = o.c;
        lstmH.push(h[0]); lstmC.push(c[0]);
        // RNN بسيط للمقارنة: نفس فكرة الخلية بدون بوابات.
        hr = Math.tanh(1.2 * x[0] + 0.9 * hr);
        rnnH.push(hr);
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: steps, ymin: -1.1, ymax: 1.1,
        xlabel: api.t('الخطوة الزمنية', 'time step'), ylabel: api.t('القيمة', 'value') });
      M.plot.line(ctx, f, lstmC.map(function (v, i) { return [i + 0.5, v]; }), '#37d6c2', 2.4);
      M.plot.line(ctx, f, lstmH.map(function (v, i) { return [i + 0.5, v]; }), 'rgba(55,214,194,0.45)', 1.6, [4, 3]);
      M.plot.line(ctx, f, rnnH.map(function (v, i) { return [i + 0.5, v]; }), '#ef6472', 1.8);
      M.plot.label(ctx, 16, 18, api.t('أخضر صريح = الحالة الخلوية c · أخضر متقطّع = h · أحمر = RNN عادي', 'solid green = cell state c · dashed green = h · red = plain RNN'), 'rgba(180,200,220,0.85)');
      var fgate = 1 / (1 + Math.exp(-(P.bf[0])));
      mC.set(api.fmt(lstmC[lstmC.length - 1] || 0, 3)); mH.set(api.fmt(lstmH[lstmH.length - 1] || 0, 3));
      mR.set(api.fmt(rnnH[rnnH.length - 1] || 0, 4)); mF.set(fgate.toFixed(3));
      mC.tone(Math.abs(lstmC[lstmC.length - 1] || 0) > 0.2 ? '#5bd97a' : '#f7b23f');
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الفرق مش في عدد الأوزان، في وجود خط حالة محمي ببوابة. البوابة بتتحكم في معدل النسيان، فالمعلومة تقدر تعيش خطوات طويلة. ومع ذلك، LSTM مش سحر: لو البوابة اتقفلت أو البيانات مش كفاية، الذاكرة بتضيع برضه.',
      '<b>Takeaway:</b> The difference is not parameter count but a protected state line with a gate. The gate sets the forgetting rate, so information can live many steps. Even so, an LSTM is not magic: if the gate closes or the data is thin, the memory is lost anyway.'));
  }
});
