LAB.define({
  // المحطة 61 — التكميم: كم بيخسر النموذج لما نحفظ أوزانه بـ4 أو 8 بت؟
  // الحساب حقيقي: مقياس لكل تينسور أو لكل صف، تقريب، ثم إعادة بناء وقياس الخطأ.
  id: 'quantisation', num: 61, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18V9M8 18V6M12 18V12M16 18V7M20 18V11"/><path d="M3 21h18" opacity=".4"/></svg>',
  title: { ar: 'التكميم: أوزان بأقل بتّات', en: 'Quantisation: weights in fewer bits' },
  subtitle: { ar: 'ضغط مقابل دقة', en: 'Compression against accuracy' },
  card: { ar: 'كل وزن بيتقرّب لأقرب مستوى ممكن — والخطأ هو الفرق اللي بنخسره.', en: 'Each weight snaps to the nearest level; the error is what we lose.' },
  fact: {
    ar: 'التكميم المتماثل بيحسب مقياسًا واحدًا s = أقصى قيمة مطلقة / (2^(b−1) − 1)، وكل وزن بيبقى عددًا صحيحًا مضروبًا في s. بـ8 بت الخطأ صغير جدًا، وبـ3 أو 4 بت الوزن بيبقى خشن. المقياس لكل صف (per-channel) بيقلل الخطأ لأن كل صف بياخد مداه هو، مش مدى المصفوفة كلها.',
    en: 'Symmetric quantisation picks one scale s = max|w| / (2^(b−1) − 1) and stores each weight as an integer times s. At 8 bits the error is tiny; at 3 or 4 bits weights get coarse. A per-row (per-channel) scale cuts the error because each row uses its own range rather than the whole tensor’s.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> 8 بت ثم 3 بت، وبعدين شغّل «مقياس لكل صف» عند 3 بت.',
    en: '<b>Try this:</b> 8 bits then 3 bits, then turn on per-row scale at 3 bits.'
  },
  source: { label: 'Dettmers et al., LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (2022)', url: 'https://arxiv.org/abs/2208.07339' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var d = 6, bits = 4, perRow = false;
    var rnd = M.rng(21);
    var W = M.mat(d, d, rnd, 0.9);

    var mErr = api.metric({ label: { ar: 'الخطأ النسبي', en: 'Relative error' } });
    var mBits = api.metric({ label: { ar: 'الحجم مقابل float32', en: 'Size vs float32' } });
    var mMax = api.metric({ label: { ar: 'أقصى خطأ لوزن', en: 'Max weight error' } });
    var mScale = api.metric({ label: { ar: 'عدد المقاييس', en: 'Scales stored' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد البتّات', en: 'Bits per weight' }, min: 2, max: 8, step: 1, value: bits,
      oninput: function (v) { bits = v; run(); } });
    api.ui.toggle(api.panel, { label: { ar: 'مقياس لكل صف', en: 'Per-row scale' }, value: perRow, onchange: function (v) { perRow = v; run(); } });

    var res;
    function run() {
      var D = [], scales = 0, maxErr = 0, err = 0, tot = 0;
      if (perRow) {
        W.forEach(function (row) {
          var q = M.quantize([row], bits); scales++;
          D.push(q.D[0]);
          row.forEach(function (v, j) { var e = v - q.D[0][j]; err += e * e; tot += v * v; maxErr = Math.max(maxErr, Math.abs(e)); });
        });
      } else {
        var q2 = M.quantize(W, bits); D = q2.D; scales = 1;
        W.forEach(function (row, i) { row.forEach(function (v, j) { var e = v - D[i][j]; err += e * e; tot += v * v; maxErr = Math.max(maxErr, Math.abs(e)); }); });
      }
      res = { D: D, rel: Math.sqrt(err / (tot || 1)) };
      mErr.set((res.rel * 100).toFixed(1) + '%'); mBits.set(bits + ' / 32'); mMax.set(maxErr.toFixed(4)); mScale.set(String(scales));
      mErr.tone(res.rel < 0.05 ? '#5bd97a' : res.rel < 0.2 ? '#f7b23f' : '#ef6472');
      draw();
    }

    function heat(ctx, x0, y0, cell, mat, title, maxAbs) {
      M.plot.label(ctx, x0, y0 - 8, title, 'rgba(170,195,220,0.9)', 'left', 10, 700);
      for (var i = 0; i < mat.length; i++) for (var j = 0; j < mat[i].length; j++) {
        var v = mat[i][j] / maxAbs;                 // −1..1
        var r = v > 0 ? Math.round(30 + 200 * v) : Math.round(30 + 120 * -v);
        var g = v > 0 ? Math.round(60 + 90 * v) : Math.round(60 + 150 * -v);
        var b = v > 0 ? Math.round(70 + 20 * v) : Math.round(140 + 90 * -v);
        ctx.fillStyle = 'rgb(' + r + ',' + g + ',' + b + ')';
        ctx.fillRect(x0 + j * cell, y0 + i * cell, cell - 2, cell - 2);
      }
    }

    function draw() {
      var ctx = st.ctx, Wd = st.w, H = st.h;
      M.plot.bg(ctx, Wd, H);
      if (!res) return;
      var maxAbs = 0;
      W.forEach(function (row) { row.forEach(function (v) { maxAbs = Math.max(maxAbs, Math.abs(v)); }); });
      var cell = Math.min(34, (H - 90) / d, (Wd / 2 - 60) / d);
      heat(ctx, 24, 40, cell, W, api.t('الأوزان الأصلية', 'original weights'), maxAbs);
      heat(ctx, Wd / 2 + 24, 40, cell, res.D, api.t('بعد التكميم (' + bits + ' بت)', 'after quantisation (' + bits + ' bit)'), maxAbs);
      M.plot.label(ctx, 24, H - 24, api.t('كل مربع وزن · اللون = القيمة (أزرق سالب، أحمر موجب)',
        'each square is a weight · colour = value (blue negative, red positive)'), 'rgba(150,175,205,0.85)', 'left', 9);
      M.plot.label(ctx, Wd / 2 + 24, H - 24, api.t('نفس المقياس اللوني للحالتين', 'same colour scale for both'), 'rgba(150,175,205,0.85)', 'left', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> 8 بت شبه مجاني في الدقة وبيوفّر 4 أضعاف الحجم؛ 4 بت مقبول؛ 2–3 بت بتخسر كتير إلا لو استخدمت مقياسًا لكل صف أو لكل مجموعة. القاعدة: كل ما المدي بيختلف بين الصفوف، المقياس المشترك بيظلم الصفوف الصغيرة.',
      '<b>Takeaway:</b> 8 bits is nearly free in accuracy and cuts size 4×; 4 bits is workable; 2–3 bits lose a lot unless you scale per row or per group. The rule: when rows have different ranges, a shared scale crushes the small ones.'));
  }
});
