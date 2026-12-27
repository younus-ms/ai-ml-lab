LAB.define({
  // المحطة 44 — ذاكرة RNN: الحالة المخفية بتحمل أثر المدخل السابق.
  // الخلية مكتوبة صريحة: h' = tanh(w_x·x + w_h·h + b)، ونقيس كم خطوة يبقى الأثر.
  id: 'rnn-memory', num: 44, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 12h4M16 12h4"/><circle cx="12" cy="12" r="3"/><path d="M12 6c3 0 4 2 4 4" opacity=".5"/></svg>',
  title: { ar: 'ذاكرة RNN: أثر المدخل بيفضل شوية', en: 'RNN memory: the trace fades' },
  subtitle: { ar: 'حالة مخفية', en: 'A hidden state' },
  card: { ar: 'الخلية بتقرأ المدخل والحالة السابقة، فالمعلومة بتفضل تلف جواها — لكن بتضعف.', en: 'The cell reads the input and its own previous state, so information circulates, but it decays.' },
  fact: {
    ar: 'خلية RNN بسيطة: h_t = tanh(w_x·x_t + w_h·h_(t−1) + b). لو w_h قريب من 1، الأثر بيفضل خطوات كتيرة؛ ولو أقل، بيموت بسرعة. المشكلة أن نفس الوزن بيتضرب في نفسه كل خطوة: 0.9^20 ≈ 0.12، و0.5^20 ≈ 1e-6. ده أصل مشكلة الاعتماد الطويل، واللي LSTM بيحلها.',
    en: 'A simple RNN cell: h_t = tanh(w_x·x_t + w_h·h_(t−1) + b). With w_h near 1 the trace survives many steps; below it, it dies quickly. The catch is that the same weight multiplies itself every step: 0.9^20 ≈ 0.12 and 0.5^20 ≈ 1e-6. That is the origin of the long-dependency problem the LSTM addresses.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلي w_h = 0.95 بعدين 0.3 — شوف عدد الخطوات اللي الأثر بيفضل فيها محسوس.',
    en: '<b>Try this:</b> set w_h to 0.95 then 0.3 and compare how many steps the trace stays noticeable.'
  },
  source: { label: 'Elman, Finding structure in time (Cognitive Science 1990)', url: 'https://doi.org/10.1207/s15516709cog1402_1' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.54 });
    var wh = 0.9, wx = 1.2, steps = 20, H = [];
    var mH = api.metric({ label: { ar: 'الحالة عند الخطوة 1', en: 'State at step 1' } });
    var mH5 = api.metric({ label: { ar: 'الحالة عند الخطوة 5', en: 'State at step 5' } });
    var mLast = api.metric({ label: { ar: 'الحالة في النهاية', en: 'Final state' } });
    var mSteps = api.metric({ label: { ar: 'خطوات فوق 0.1', en: 'Steps above 0.1' } });

    api.ui.slider(api.panel, { label: { ar: 'وزن التكرار w_h', en: 'Recurrent weight w_h' }, min: 0.1, max: 1.2, step: 0.01, value: wh,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { wh = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'وزن المدخل w_x', en: 'Input weight w_x' }, min: 0.2, max: 2, step: 0.05, value: wx,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { wx = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد الخطوات', en: 'Steps' }, min: 5, max: 40, step: 1, value: steps,
      oninput: function (v) { steps = v; run(); } });

    function run() {
      // نبضة واحدة عند الخطوة 0، وبعدها صفر: نشوف الأثر لوحده.
      H = [];
      var h = 0;
      for (var t = 0; t < steps; t++) {
        var x = t === 0 ? 1 : 0;
        h = Math.tanh(wx * x + wh * h);
        H.push(h);
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, Hh = st.h;
      M.plot.bg(ctx, W, Hh);
      var f = M.plot.frame(ctx, W, Hh, { xmin: 0, xmax: steps, ymin: 0, ymax: 1,
        xlabel: api.t('الخطوة الزمنية', 'time step'), ylabel: api.t('الحالة المخفية h', 'hidden state h') });
      // الخلية كرسم صغير في الركن
      M.plot.line(ctx, f, H.map(function (v, i) { return [i + 0.5, v]; }), '#37d6c2', 2.4);
      M.plot.dots(ctx, f, H.map(function (v, i) { return [i + 0.5, v]; }), function (v, i) { return i === 0 ? '#f7b23f' : '#37d6c2'; }, 3.2);
      M.plot.line(ctx, f, [[0, 0.1], [steps, 0.1]], 'rgba(239,100,114,0.5)', 1, [4, 4]);
      M.plot.label(ctx, f.x(0) + 6, f.y(0.1) - 6, api.t('حد السمع 0.1', 'audible threshold 0.1'), 'rgba(239,100,114,0.8)');
      M.plot.label(ctx, 16, 18, api.t('نبضة عند الخطوة 0 ثم صفر — الباقي هو الذاكرة', 'one pulse at step 0, then zero: what remains is memory'), 'rgba(180,200,220,0.85)');
      var above = H.filter(function (v) { return v > 0.1; }).length;
      mH.set(api.fmt(H[0] || 0, 3)); mH5.set(api.fmt(H[4] || 0, 3));
      mLast.set(api.fmt(H[H.length - 1] || 0, 4)); mSteps.set(String(above));
      mSteps.tone(above > steps * 0.6 ? '#5bd97a' : '#f7b23f');
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> RNN عنده ذاكرة، لكنها ذاكرة بتبهت بنسبة ثابتة كل خطوة. زيادة w_h بتطوّل الأثر وتقرّب من الانفجار، وتقليلها بيموّته. ده بالظبط اللي دفع لبوابات LSTM اللي بتتحكم في النسيان.',
      '<b>Takeaway:</b> An RNN has memory, but it fades by a fixed ratio each step. A larger w_h extends the trace toward explosion, a smaller one kills it. That is precisely what pushed the LSTM’s gates, which control forgetting.'));
  }
});
