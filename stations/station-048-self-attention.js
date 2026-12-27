LAB.define({
  // المحطة 48 — الانتباه الذاتي: كل رمز يبني تمثيله من كل الرموز (بما فيها نفسه).
  // التمثيلات هنا متجهات ثنائية الأبعاد محسوبة، ومصفوفة الانتباه كاملة.
  id: 'self-attention', num: 48, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="5" r="1.8"/><circle cx="5" cy="18" r="1.8"/><circle cx="12" cy="18" r="1.8"/><circle cx="19" cy="18" r="1.8"/><path d="M12 7l-6 9M12 7v9M12 7l6 9"/></svg>',
  title: { ar: 'الانتباه الذاتي: الجملة بتعيد قراءة نفسها', en: 'Self-attention: the sentence rereads itself' },
  subtitle: { ar: 'تمثيلات سياقية', en: 'Contextual representations' },
  card: { ar: 'كل كلمة بتتغيّر بناءً على الكلمات اللي حواليها — فالمعنى بقى سياقيًا.', en: 'Each word changes according to its neighbours, so the meaning becomes contextual.' },
  fact: {
    ar: 'في الانتباه الذاتي، Q و K و V كلهم من نفس التمثيلات: Q = X·W_Q وهكذا. الخرج تمثيل جديد لكل رمز، فيه معلومة من الرموز اللي بيشوفها. لما تكرّر الطبقة، التمثيل بيتراكم فيه السياق. الأرقام هنا من ضرب مصفوفات فعلي، والتمثيل الجديد معروض جنب القديم.',
    en: 'In self-attention, Q, K and V all come from the same representations: Q = X·W_Q and so on. The output is a new representation per token carrying information from the tokens it attends to. Stacked layers accumulate context. The numbers here come from real matrix products, and the new representation is shown beside the old one.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> غيّر متجه كلمة واحدة — كل التمثيلات بتتحرك، مش هي بس.',
    en: '<b>Try this:</b> change one word’s vector: every representation moves, not just that one.'
  },
  source: { label: 'Vaswani et al. (2017); Devlin et al., BERT (NAACL 2019)', url: 'https://arxiv.org/abs/1706.03762' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var toks = ['bank', 'river', 'money', 'flow'];
    var X = [[0.8, 0.2], [0.7, 0.5], [0.2, 0.9], [0.3, 0.6]];
    var WQ = [[0.9, 0.1], [0.2, 0.8]], WK = [[0.7, 0.3], [0.3, 0.7]], WV = [[0.5, 0.4], [0.4, 0.6]];
    var boost = 0;

    var mShift = api.metric({ label: { ar: 'أكبر تغيّر', en: 'Largest change' } });
    var mTok = api.metric({ label: { ar: 'الكلمة المتغيّرة', en: 'Changed token' } });
    var mFocus = api.metric({ label: { ar: 'أقوى انتباه للكلمة 1', en: 'Strongest attention from token 1' } });
    var mCtx = api.metric({ label: { ar: 'معامل السياق', en: 'Context factor' } });

    function proj(Mx, Xm) {
      return Xm.map(function (row) {
        return [row[0] * Mx[0][0] + row[1] * Mx[1][0], row[0] * Mx[0][1] + row[1] * Mx[1][1]];
      });
    }
    api.ui.slider(api.panel, { label: { ar: 'تقوية كلمة «money»', en: 'Boost the word “money”' }, min: 0, max: 1.5, step: 0.05, value: 0,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { boost = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'حِدّة الانتباه', en: 'Attention sharpness' }, min: 0.3, max: 3, step: 0.1, value: 1.6,
      format: function (v) { return v.toFixed(1); }, oninput: function (v) { sharp = v; draw(); } });
    var sharp = 1.6;

    function draw() {
      // نعدّل متجه الكلمة الثالثة (money) بمقدار التقوية قبل الحساب.
      var Xm = X.map(function (r) { return r.slice(); });
      Xm[2][0] += boost; Xm[2][1] += boost * 0.4;
      var Q = proj(WQ, Xm), K = proj(WK, Xm), V = proj(WV, Xm);
      var att = M.attention(Q.map(function (q) { return q.map(function (v) { return v * sharp; }); }), K, V);
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // يسار: التمثيلات القديمة والجديدة
      var f = M.plot.frame(ctx, W * 0.44, H, { xmin: -0.2, xmax: 1.6, ymin: -0.2, ymax: 1.6, xlabel: 'dim 1', ylabel: 'dim 2' });
      Xm.forEach(function (v, i) { M.plot.dots(ctx, f, [v], 'rgba(147,166,192,0.8)', 4); });
      att.out.forEach(function (v, i) { M.plot.dots(ctx, f, [v], '#37d6c2', 5); });
      Xm.forEach(function (v, i) {
        ctx.strokeStyle = 'rgba(55,214,194,0.35)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(f.x(v[0]), f.y(v[1])); ctx.lineTo(f.x(att.out[i][0]), f.y(att.out[i][1])); ctx.stroke();
        M.plot.label(ctx, f.x(v[0]) + 6, f.y(v[1]) - 6, toks[i], 'rgba(200,215,235,0.9)');
      });
      M.plot.label(ctx, 12, 16, api.t('رمادي = قبل · أخضر = بعد الانتباه', 'grey = before · green = after attention'), 'rgba(180,200,220,0.85)');
      // يمين: مصفوفة الانتباه
      ctx.save(); ctx.translate(W * 0.50, 0);
      var cell = Math.min((W * 0.42) / 4, (H - 80) / 4), ox = 20, oy = 50;
      for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) {
        var a = att.weights[i][j];
        ctx.fillStyle = 'rgba(55,214,194,' + (0.06 + 0.9 * a) + ')';
        ctx.fillRect(ox + j * cell, oy + i * cell, cell - 2, cell - 2);
        M.plot.label(ctx, ox + j * cell + cell / 2 - 1, oy + i * cell + cell / 2 + 4, a.toFixed(2), a > 0.5 ? '#04070d' : '#dbe7f5', 'center', 9.5, 700);
      }
      for (var k = 0; k < 4; k++) {
        M.plot.label(ctx, ox + k * cell + cell / 2 - 1, oy - 8, toks[k], 'rgba(180,200,220,0.9)', 'center', 9);
        M.plot.label(ctx, ox - 6, oy + k * cell + cell / 2 + 3, toks[k], 'rgba(180,200,220,0.9)', 'right', 9);
      }
      ctx.restore();
      var maxShift = 0, which = 0;
      Xm.forEach(function (v, i) {
        var d = Math.hypot(att.out[i][0] - v[0], att.out[i][1] - v[1]);
        if (d > maxShift) { maxShift = d; which = i; }
      });
      mShift.set(api.fmt(maxShift, 3)); mTok.set(toks[which]);
      mFocus.set(toks[Math.max(0, att.weights[0].indexOf(Math.max.apply(null, att.weights[0])))]);
      mCtx.set(api.fmt(maxShift / (Math.hypot(Xm[which][0], Xm[which][1]) || 1), 2) + '×');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الانتباه الذاتي بيخلّي تمثيل الكلمة يعتمد على الجملة كلها، فالكلمة نفسها ليها تمثيلين مختلفين في سياقين مختلفين. ده أساس النماذج اللي بتفهم السياق بدل ما تحفظ معاني ثابتة.',
      '<b>Takeaway:</b> Self-attention makes a word’s representation depend on the whole sentence, so the same word carries different representations in different contexts. That is the base of models that read context instead of storing fixed meanings.'));
  }
});
