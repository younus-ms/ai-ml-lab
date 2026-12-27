LAB.define({
  // المحطة 51 — الترميز الموضعي: من غير ترتيب، الجملة كيس كلمات.
  // المصفوفة محسوبة بالمعادلة الجيبية، والتشابه بين المواضع محسوب بالضرب النقطي.
  id: 'positional-encoding', num: 51, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 12c2 0 2-5 4-5s2 10 4 10 2-8 4-8 2 6 4 6"/><path d="M3 19h18" opacity=".4"/></svg>',
  title: { ar: 'الترميز الموضعي: الترتيب بيتحوّل لأرقام', en: 'Positional encoding: order becomes numbers' },
  subtitle: { ar: 'مين قبل مين', en: 'What comes before what' },
  card: { ar: 'الانتباه مش شايف الترتيب، فبنديله موجة لكل موضع — والمواضع القريبة بتتشابه.', en: 'Attention cannot see order, so each position gets a wave, and nearby positions end up similar.' },
  fact: {
    ar: 'المعادلة: PE(pos, 2i) = sin(pos / 10000^(2i/d))، وPE(pos, 2i+1) = cos(...). كل بُعد موجة بتردد مختلف، فالموضع له «بصمة» فريدة. ميزة الجيوب أن الاختلاف بين موضعين يعتمد على المسافة بينهما، فالنموذج يقدر يستنتج المسافة من الفرق. هنا المصفوفة والتشابه محسوبان فعليًا.',
    en: 'The formula: PE(pos, 2i) = sin(pos / 10000^(2i/d)) and PE(pos, 2i+1) = cos(…). Each dimension is a wave of a different frequency, so every position gets a unique fingerprint. The sinusoid’s advantage is that the difference between two positions depends on their distance, so the model can infer distance from the difference. The matrix and similarities here are computed.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد عدد الأبعاد — التشابه بين مواضع متباعدة بيقل بشكل أوضح.',
    en: '<b>Try this:</b> raise the dimension count and the similarity between distant positions drops more clearly.'
  },
  source: { label: 'Vaswani et al., Attention is all you need (NIPS 2017), §3.5', url: 'https://arxiv.org/abs/1706.03762' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var d = 16, len = 24, base = 10000, enc = [];

    var mDot = api.metric({ label: { ar: 'تشابه موضع 0 و1', en: 'Similarity 0–1' } });
    var mFar = api.metric({ label: { ar: 'تشابه 0 و12', en: 'Similarity 0–12' } });
    var mNorm = api.metric({ label: { ar: 'طول المتجه', en: 'Vector length' } });
    var mDim = api.metric({ label: { ar: 'الأبعاد', en: 'Dimensions' } });

    function build() { enc = M.posEnc(len, d); }

    api.ui.slider(api.panel, { label: { ar: 'عدد الأبعاد d', en: 'Dimensions d' }, min: 4, max: 32, step: 2, value: d,
      oninput: function (v) { d = v; build(); draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد المواضع', en: 'Positions' }, min: 8, max: 40, step: 1, value: len,
      oninput: function (v) { len = v; build(); draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'قاعدة التردد', en: 'Frequency base' }, min: 10, max: 20000, step: 10, value: base,
      format: function (v) { return String(Math.round(v)); }, oninput: function (v) { base = v; build(); draw(); } });

    function draw() {
      // نعيد الحساب بالقاعدة المختارة (نفس الصيغة مع base بدل 10000).
      enc = [];
      for (var p = 0; p < len; p++) {
        var row = [];
        for (var i = 0; i < d; i++) {
          var ang = p / Math.pow(base, (2 * Math.floor(i / 2)) / d);
          row.push(i % 2 === 0 ? Math.sin(ang) : Math.cos(ang));
        }
        enc.push(row);
      }
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // خريطة حرارية: المواضع (صفوف) × الأبعاد (أعمدة)
      var cw = (W * 0.62) / d, ch = (H - 70) / Math.min(len, 32);
      for (var p2 = 0; p2 < Math.min(len, 32); p2++) for (var i2 = 0; i2 < d; i2++) {
        var v = enc[p2][i2];
        var t = (v + 1) / 2;
        ctx.fillStyle = 'rgba(' + Math.round(30 + 210 * t) + ',' + Math.round(90 + 90 * (1 - Math.abs(t - 0.5) * 2)) + ',' + Math.round(230 - 150 * t) + ',1)';
        ctx.fillRect(30 + i2 * cw, 40 + p2 * ch, cw - 0.4, ch - 0.4);
      }
      M.plot.label(ctx, 30, 28, api.t('الموضع (صف) × البُعد (عمود)', 'position (row) × dimension (column)'), 'rgba(180,200,220,0.85)');
      // منحنى التشابه مع المسافة
      ctx.save(); ctx.translate(W * 0.64, 0);
      var sims = [];
      for (var q = 1; q < Math.min(len, 32); q++) sims.push([q, M.cosine(enc[0], enc[q])]);
      var f = M.plot.frame(ctx, W * 0.34, H, { pad: { l: 34, r: 12, t: 24, b: 26 }, xmin: 1, xmax: Math.max(2, sims.length),
        ymin: -0.2, ymax: 1, xlabel: api.t('المسافة بين الموضعين', 'distance'), ylabel: api.t('التشابه', 'similarity') });
      M.plot.line(ctx, f, sims, '#37d6c2', 2);
      M.plot.label(ctx, 34, 14, api.t('تشابه الموضع 0 مع الباقي', 'similarity of position 0 with the rest'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mDot.set(M.cosine(enc[0], enc[1] || enc[0]).toFixed(3));
      mFar.set(M.cosine(enc[0], enc[Math.min(12, enc.length - 1)]).toFixed(3));
      mNorm.set(Math.hypot.apply(null, enc[0]).toFixed(2)); mDim.set(String(d));
    }
    st.paint(draw); build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الانتباه بلا ترتيب = حقيبة كلمات. الترميز الموضعي بيدّي كل موضع بصمة، والترددات المختلفة بتخلّي الفروق بين المواضع قابلة للقياس. بدائل حديثة بتتعلّم الترميز (learned أو RoPE)، لكن الفكرة نفسها.',
      '<b>Takeaway:</b> Attention without order is a bag of words. Positional encoding gives each position a fingerprint, and the spread of frequencies makes differences between positions measurable. Modern variants learn the encoding (learned or RoPE), but the idea is the same.'));
  }
});
