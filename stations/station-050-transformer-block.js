LAB.define({
  // المحطة 50 — بلوك المحوّل: انتباه + وصل متبقي + تطبيع + شبكة أمامية.
  // نحسب البلوك كامل على 4 رموز ونقيس أثر كل جزء على حجم التمثيل.
  id: 'transformer-block', num: 50, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="4" width="18" height="6" rx="1.5"/><rect x="3" y="14" width="18" height="6" rx="1.5"/><path d="M7 10v4M17 10v4"/></svg>',
  title: { ar: 'بلوك المحوّل: الأجزاء الأربعة', en: 'The transformer block: four parts' },
  subtitle: { ar: 'انتباه + متبقي + تطبيع + أمامية', en: 'Attention + residual + norm + FFN' },
  card: { ar: 'البلوك مش انتباه بس: وصل متبقي بيحمي المعلومة، وتطبيع بيثبّت، وشبكة أمامية بتحوّل.', en: 'The block is not just attention: a residual carries information, a norm stabilises, and a feed-forward layer transforms.' },
  fact: {
    ar: 'البلوك القياسي: x ← x + Attention(LN(x))، ثم x ← x + FFN(LN(x)). الوصل المتبقي بيضمن أن التمثيل القديم يوصل حتى لو الانتباه ما أفادش، وده اللي بيسمح بتكديس عشرات الطبقات. التطبيع بيحافظ على حجم الأرقام. الشبكة الأمامية (طبقتان بعرض أكبر) بتعمل التحويل غير الخطي لكل رمز على حدة.',
    en: 'The standard block: x ← x + Attention(LN(x)), then x ← x + FFN(LN(x)). The residual guarantees the old representation survives even if attention adds nothing, which is what allows stacking dozens of layers. The norm keeps magnitudes sane. The feed-forward network (two layers, wider) does the non-linear transform per token.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اقفل الوصل المتبقي — حجم التمثيل بيتغيّر بقوة في كل خطوة، وده أصل مشاكل التدريب العميق.',
    en: '<b>Try this:</b> switch the residual off: the representation’s size swings at every step, the root of deep-training problems.'
  },
  source: { label: 'Vaswani et al. (2017); Xiong et al., On layer normalization in the transformer (ICML 2020)', url: 'https://arxiv.org/abs/1706.03762' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var toks = ['A', 'B', 'C', 'D'];
    var X = [[1.6, 0.4], [0.3, 1.2], [1.1, 1.4], [0.5, 0.2]];
    var useResidual = true, useNorm = true, blocks = 3;
    var rnd = M.rng(211);
    // أوزان ثابتة للانتباه والشبكة الأمامية (2→4→2).
    var WQ = [[0.9, 0.2], [0.3, 0.8]], WK = [[0.7, 0.3], [0.2, 0.9]];
    var W1 = [[0.8, 0.3], [0.2, 0.9], [0.5, 0.5], [0.1, 0.7]], W2 = [[0.6, 0.2, 0.4, 0.1], [0.2, 0.7, 0.1, 0.5]];

    var mNorm = api.metric({ label: { ar: 'حجم التمثيل النهائي', en: 'Final magnitude' } });
    var mDrift = api.metric({ label: { ar: 'أقصى تغيّر بين البلوكات', en: 'Largest drift' } });
    var mSim = api.metric({ label: { ar: 'تشابه الرمزين 1 و2', en: 'Similarity A–B' } });
    var mBlocks = api.metric({ label: { ar: 'عدد البلوكات', en: 'Blocks' } });

    api.ui.toggle(api.panel, { label: { ar: 'وصل متبقي', en: 'Residual' }, value: true, onLabel: { ar: 'مفعّل', en: 'On' }, offLabel: { ar: 'متوقف', en: 'Off' },
      onchange: function (v) { useResidual = v; draw(); } });
    api.ui.toggle(api.panel, { label: { ar: 'تطبيع الطبقة', en: 'Layer norm' }, value: true, onLabel: { ar: 'مفعّل', en: 'On' }, offLabel: { ar: 'متوقف', en: 'Off' },
      onchange: function (v) { useNorm = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد البلوكات', en: 'Blocks' }, min: 1, max: 6, step: 1, value: blocks,
      oninput: function (v) { blocks = v; draw(); } });

    function proj(Mx, Xm) { return Xm.map(function (r) { return [r[0] * Mx[0][0] + r[1] * Mx[1][0], r[0] * Mx[0][1] + r[1] * Mx[1][1]]; }); }
    function ffn(v) {
      var h = W1.map(function (row) { return Math.max(0, row[0] * v[0] + row[1] * v[1]); });
      return [W2[0][0] * h[0] + W2[0][1] * h[1] + W2[0][2] * h[2] + W2[0][3] * h[3],
              W2[1][0] * h[0] + W2[1][1] * h[1] + W2[1][2] * h[2] + W2[1][3] * h[3]];
    }

    function block(Xm) {
      var inp = useNorm ? Xm.map(function (r) { return M.layernorm(r); }) : Xm;
      var Q = proj(WQ, inp), K = proj(WK, inp);
      var att = M.attention(Q, K, inp).out;
      var afterAtt = inp.map(function (r, i) { return useResidual ? [r[0] + att[i][0], r[1] + att[i][1]] : att[i]; });
      var pre = useNorm ? afterAtt.map(function (r) { return M.layernorm(r); }) : afterAtt;
      var ff = pre.map(ffn);
      return pre.map(function (r, i) { return useResidual ? [r[0] + ff[i][0], r[1] + ff[i][1]] : ff[i]; });
    }

    function draw() {
      var cur = X.map(function (r) { return r.slice(); });
      var drift = 0;
      for (var b = 0; b < blocks; b++) {
        var nxt = block(cur);
        for (var i = 0; i < cur.length; i++) {
          var d = Math.hypot(nxt[i][0] - cur[i][0], nxt[i][1] - cur[i][1]);
          if (d > drift) drift = d;
        }
        cur = nxt;
      }
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mag = Math.max.apply(null, cur.map(function (r) { return Math.hypot(r[0], r[1]); }));
      var f = M.plot.frame(ctx, W * 0.56, H, { xmin: -4, xmax: 4, ymin: -4, ymax: 4, xlabel: 'dim 1', ylabel: 'dim 2' });
      X.forEach(function (v, i) { M.plot.dots(ctx, f, [v], 'rgba(147,166,192,0.75)', 4); M.plot.label(ctx, f.x(v[0]) + 5, f.y(v[1]) - 5, toks[i] + '₀', 'rgba(180,200,220,0.8)', 'left', 9.5); });
      cur.forEach(function (v, i) {
        M.plot.dots(ctx, f, [v], '#37d6c2', 5);
        M.plot.label(ctx, f.x(v[0]) + 5, f.y(v[1]) - 5, toks[i], '#37d6c2', 'left', 9.5);
        ctx.strokeStyle = 'rgba(55,214,194,0.3)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(f.x(X[i][0]), f.y(X[i][1])); ctx.lineTo(f.x(v[0]), f.y(v[1])); ctx.stroke();
      });
      M.plot.label(ctx, 12, 16, api.t('رمادي = قبل البلوكات · أخضر = بعدها', 'grey = before · green = after the blocks'), 'rgba(180,200,220,0.85)');
      // أعمدة حجم كل رمز
      ctx.save(); ctx.translate(W * 0.58, 0);
      var f2 = M.plot.frame(ctx, W * 0.40, H, { pad: { l: 26, r: 12, t: 26, b: 26 }, xmin: 0, xmax: 4, ymin: 0, ymax: 8, grid: false });
      cur.forEach(function (v, i) {
        var m = Math.hypot(v[0], v[1]);
        var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.2) / 4;
        var x1 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.8) / 4;
        ctx.fillStyle = '#37d6c2';
        ctx.fillRect(x0, f2.y(Math.min(8, m)), x1 - x0, f2.y(0) - f2.y(Math.min(8, m)));
        M.plot.label(ctx, (x0 + x1) / 2, f2.y(Math.min(8, m)) - 5, m.toFixed(2), '#eaf1fa', 'center', 9.5, 700);
        M.plot.label(ctx, (x0 + x1) / 2, f2.box.y1 + 15, toks[i], 'rgba(180,200,220,0.85)', 'center', 9.5);
      });
      M.plot.label(ctx, 26, 16, api.t('حجم التمثيل بعد البلوكات', 'representation magnitude after the blocks'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mNorm.set(api.fmt(mag, 2)); mDrift.set(api.fmt(drift, 2)); mBlocks.set(String(blocks));
      mSim.set(M.cosine(cur[0], cur[1]).toFixed(3));
      mNorm.tone(mag > 6 ? '#ef6472' : '#5bd97a');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> قوة المحوّل مش في الانتباه وحده، بل في تركيبه: انتباه يخلط المعلومة، وصل متبقي يحميها، تطبيع يثبّت حجمها، وشبكة أمامية تحوّلها. شيل أي جزء، والتدريب العميق بيبقى أصعب.',
      '<b>Takeaway:</b> The transformer’s power is the assembly, not attention alone: attention mixes information, the residual preserves it, the norm holds its scale, and the feed-forward transforms it. Remove any part and deep training gets harder.'));
  }
});
