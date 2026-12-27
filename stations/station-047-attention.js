LAB.define({
  // المحطة 47 — الانتباه: كل رمز بياخد مجموعًا موزونًا من بقية الرموز.
  // الأوزان محسوبة فعليًا: softmax(QKᵀ/√d)، والخرج مجموع أوزان × V.
  id: 'attention', num: 47, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="5" cy="7" r="1.8"/><circle cx="5" cy="17" r="1.8"/><circle cx="19" cy="12" r="1.8"/><path d="M7 8l10 3M7 16l10-3"/></svg>',
  title: { ar: 'الانتباه: مين بيلفت نظر مين', en: 'Attention: who looks at whom' },
  subtitle: { ar: 'Q و K و V', en: 'Q, K and V' },
  card: { ar: 'كل رمز بيبعت سؤالًا (Q) ويقارنه بمفاتيح (K)، وبياخد معلومات (V) بنسبة التوافق.', en: 'Each token sends a query, compares it with keys, and takes information by how well they match.' },
  fact: {
    ar: 'الانتباه: softmax(Q·Kᵀ/√d) بيدي وزنًا لكل زوج، والخرج مجموع (الوزن × V). القسمة على √d بتمنع الأرقام الكبيرة من قتل التوزيع (softmax حادّ جدًا). في المحطة دي بتغيّر متجهات Q و K و V بنفسك وتشوف المصفوفة والخرج بيتغيّروا.',
    en: 'Attention is softmax(Q·Kᵀ/√d) giving a weight per pair, and the output is the weighted sum of V. Dividing by √d stops large scores from killing the distribution (an over-sharp softmax). Here you change the Q, K and V vectors yourself and watch the matrix and the output move.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي متجه Q للرمز الأول مطابقًا لمفتاح الرمز الثالث — الوزن بيتحوّل نحوه.',
    en: '<b>Try this:</b> make token 1’s query match token 3’s key: the weight shifts toward it.'
  },
  source: { label: 'Vaswani et al., Attention is all you need (NIPS 2017), §3.2', url: 'https://arxiv.org/abs/1706.03762' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.62 });
    var toks = ['The', 'cat', 'sat', 'down'];
    var Q = [[1, 0], [0.2, 0.9], [0.8, 0.1], [0.1, 0.4]];
    var K = [[0.9, 0.1], [0.3, 0.8], [0.7, 0.2], [0.2, 0.5]];
    var V = [[1, 0], [0, 1], [0.5, 0.5], [0.2, 0.8]];
    var scale = 1, sel = 0, att = null;

    var mSel = api.metric({ label: { ar: 'الرمز المختار', en: 'Selected token' } });
    var mMax = api.metric({ label: { ar: 'أقوى وزن', en: 'Strongest weight' } });
    var mOut = api.metric({ label: { ar: 'متجه الخرج', en: 'Output vector' } });
    var mEnt = api.metric({ label: { ar: 'إنتروبيا التوزيع', en: 'Weight entropy' } });

    api.ui.slider(api.panel, { label: { ar: 'قوة المطابقة (1/√d)', en: 'Match sharpness (1/√d)' }, min: 0.2, max: 3, step: 0.1, value: scale,
      format: function (v) { return v.toFixed(1); }, oninput: function (v) { scale = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'الرمز المختار', en: 'Selected token' }, min: 0, max: 3, step: 1, value: sel,
      format: function (v) { return toks[v]; }, oninput: function (v) { sel = v; draw(); } });
    ['Q', 'K', 'V'].forEach(function (name) {
      api.ui.slider(api.panel, { label: { ar: 'المكوّن الأول لـ ' + name + ' للرمز المختار', en: name + ' first component, selected token' },
        min: -1, max: 1, step: 0.05, value: { Q: Q[0][0], K: K[0][0], V: V[0][0] }[name],
        format: function (v) { return v.toFixed(2); },
        oninput: function (v) { ({ Q: Q, K: K, V: V })[name][sel][0] = v; draw(); } });
    });

    function compute() {
      // نضرب كل Q في كل K، نقسم على √d (هنا نستخدم scale كمكافئ)، ثم softmax لكل صف.
      var scores = Q.map(function (q) { return K.map(function (k) { return (q[0] * k[0] + q[1] * k[1]) * scale; }); });
      att = scores.map(function (row) { return M.softmax(row); });
      var out = att.map(function (w) {
        var v = [0, 0];
        w.forEach(function (wt, j) { v[0] += wt * V[j][0]; v[1] += wt * V[j][1]; });
        return v;
      });
      return out;
    }

    function draw() {
      var out = compute();
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // مصفوفة الأوزان 4×4
      var cell = Math.min((W * 0.4) / 4, (H - 90) / 4);
      var ox = W * 0.30, oy = 50;
      for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) {
        var a = att[i][j];
        ctx.fillStyle = 'rgba(55,214,194,' + (0.08 + 0.85 * a) + ')';
        ctx.fillRect(ox + j * cell, oy + i * cell, cell - 2, cell - 2);
        M.plot.label(ctx, ox + j * cell + cell / 2 - 1, oy + i * cell + cell / 2 + 4, a.toFixed(2), a > 0.5 ? '#04070d' : '#dbe7f5', 'center', 10, 700);
      }
      for (var k = 0; k < 4; k++) {
        M.plot.label(ctx, ox + k * cell + cell / 2 - 1, oy - 8, toks[k], 'rgba(180,200,220,0.9)', 'center', 10);
        M.plot.label(ctx, ox - 8, oy + k * cell + cell / 2 + 3, toks[k], 'rgba(180,200,220,0.9)', 'right', 10);
      }
      M.plot.label(ctx, ox - 8, oy - 22, api.t('المفتاح ← · الاستعلام ↓', 'key → · query ↓'), 'rgba(150,170,195,0.8)', 'left', 9.5);
      // خرج كل رمز
      ctx.save(); ctx.translate(W * 0.74, 0);
      var f = M.plot.frame(ctx, W * 0.24, H, { pad: { l: 10, r: 10, t: 40, b: 26 }, xmin: -0.2, xmax: 1.2, ymin: -0.2, ymax: 1.2, grid: false });
      V.forEach(function (v, i) { M.plot.dots(ctx, f, [v], 'rgba(247,178,63,0.35)', 4); });
      out.forEach(function (v, i) { M.plot.dots(ctx, f, [v], i === sel ? '#37d6c2' : 'rgba(55,214,194,0.6)', i === sel ? 6 : 4); });
      M.plot.label(ctx, 10, 26, api.t('بني = V · أخضر = الخرج', 'brown = V · green = output'), 'rgba(180,200,220,0.85)', 'left', 9.5);
      ctx.restore();
      var maxw = Math.max.apply(null, att[sel]);
      var ent = -att[sel].reduce(function (a, p) { return a + (p > 0 ? p * Math.log(p) : 0); }, 0);
      mSel.set(toks[sel]); mMax.set(maxw.toFixed(3));
      mOut.set(out[sel][0].toFixed(2) + ', ' + out[sel][1].toFixed(2));
      mEnt.set(ent.toFixed(2));
      mEnt.tone(ent < 0.6 ? '#f7b23f' : '#5bd97a');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الانتباه آلية وزن، لا أكثر: كل رمز يبني تمثيله من الرموز الأخرى حسب توافق السؤال بالمفتاح. ولهذا يقدر يربط كلمة بفاعلها مهما بعدت المسافة — وهذا ما لم يستطع RNN فعله.',
      '<b>Takeaway:</b> Attention is a weighting mechanism, no more: each token builds its representation from other tokens by query–key match. That is why it can link a word to its subject at any distance, which the RNN could not do.'));
  }
});
