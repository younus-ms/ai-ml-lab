LAB.define({
  // المحطة 43 — التجميع والثبات للترجمة: نفس الشكل في مواضع مختلفة.
  // نقارن خرج max pooling لصور مُزاحة، ونقيس الفرق بينها فعليًا.
  id: 'pooling', num: 43, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="3" width="18" height="18" rx="2"/><rect x="5" y="5" width="7" height="7" rx="1"/><rect x="12" y="12" width="7" height="7" rx="1"/></svg>',
  title: { ar: 'التجميع: الشكل نفسه لو اتحرك', en: 'Pooling: the same shape, moved' },
  subtitle: { ar: 'ثبات للترجمة', en: 'Translation invariance' },
  card: { ar: 'الشكل في موضعين مختلفين بيعطي نفس خرج التجميع تقريبًا — وده المطلوب.', en: 'The shape at two different positions gives almost the same pooled output, which is the point.' },
  fact: {
    ar: 'max pooling بياخد أكبر قيمة في كل مربع. لو الشكل اتحرك خطوة أو خطوتين، أكبر قيمة في المربع بتفضل قريبة من نفسها، فالخرج بيثبت. الثبات مش كامل: مع إزاحة كبيرة بيختلف. متوسط الفرق المعروض محسوب بين خرج الصورة الأصلية وخرج كل إزاحة.',
    en: 'Max pooling takes the largest value in each block. If the shape moves a step or two, the block maximum stays close to the same value, so the output is stable. The invariance is not complete: with a large shift it changes. The displayed mean difference is computed between the pooled output of the original and that of each shift.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شغّل «بدون تجميع» — الفرق بين الإزاحات بيقفز، لأن كل بكسل بيتحرك.',
    en: '<b>Try this:</b> switch pooling off: the difference between shifts jumps, because every pixel moves.'
  },
  source: { label: 'Scherer, Müller & Behnke, Evaluation of pooling operations (ICANN 2010)', url: 'https://doi.org/10.1007/978-3-642-15825-4_10' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var usePool = true, size = 12, shape = 4;

    var mDiff = api.metric({ label: { ar: 'متوسط الفرق', en: 'Mean difference' } });
    var mMax = api.metric({ label: { ar: 'أقصى فرق', en: 'Worst difference' } });
    var mV = api.metric({ label: { ar: 'حجم الخرج', en: 'Output size' } });
    var mP = api.metric({ label: { ar: 'التجميع', en: 'Pooling' } });

    api.ui.toggle(api.panel, { label: { ar: 'max pooling', en: 'Max pooling' }, value: true,
      onLabel: { ar: 'مفعّل', en: 'On' }, offLabel: { ar: 'متوقف', en: 'Off' }, onchange: function (v) { usePool = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'حجم الشكل', en: 'Shape size' }, min: 2, max: 6, step: 1, value: shape,
      oninput: function (v) { shape = v; draw(); } });

    function makeImg(shift) {
      var img = [];
      for (var y = 0; y < size; y++) {
        var row = [];
        for (var x = 0; x < size; x++) {
          var inside = y >= 2 && y < 2 + shape && x >= 1 + shift && x < 1 + shift + shape;
          row.push(inside ? 1 : 0);
        }
        img.push(row);
      }
      return img;
    }
    function encode(img) { return usePool ? M.pool2(img) : img; }
    function flat(m) { var o = []; m.forEach(function (r) { r.forEach(function (v) { o.push(v); }); }); return o; }

    function draw() {
      var base = flat(encode(makeImg(0)));
      var diffs = [], shifts = [];
      for (var s = 0; s <= 4; s++) {
        var v = flat(encode(makeImg(s)));
        var d = 0;
        for (var i = 0; i < Math.min(v.length, base.length); i++) d += Math.abs(v[i] - base[i]);
        diffs.push(d / Math.max(1, base.length));
        shifts.push({ s: s, img: makeImg(s), enc: encode(makeImg(s)) });
      }
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // خمس صور صغيرة مع خرجها
      var cw = (W - 60) / 5;
      shifts.forEach(function (sh, k) {
        var cell = Math.min(cw * 0.55 / size, (H * 0.4) / size);
        var ox = 20 + k * cw, oy = 40;
        for (var y = 0; y < size; y++) for (var x = 0; x < size; x++) {
          ctx.fillStyle = sh.img[y][x] ? 'rgba(120,220,240,0.9)' : 'rgba(20,32,48,1)';
          ctx.fillRect(ox + x * cell, oy + y * cell, cell - 0.6, cell - 0.6);
        }
        M.plot.label(ctx, ox, 28, api.t('إزاحة ', 'shift ') + sh.s, 'rgba(180,200,220,0.85)', 'left', 9.5);
        // خرج التجميع تحت الصورة
        var ey = oy + size * cell + 14;
        var ecell = cell * (usePool ? 2 : 1);
        sh.enc.forEach(function (row, y2) {
          row.forEach(function (v, x2) {
            ctx.fillStyle = 'rgba(' + Math.round(40 + 180 * v) + ',' + Math.round(120 + 100 * v) + ',' + Math.round(160 + 60 * v) + ',0.85)';
            ctx.fillRect(ox + x2 * ecell, ey + y2 * ecell, ecell - 0.6, ecell - 0.6);
          });
        });
      });
      M.plot.label(ctx, 20, H - 20, api.t('الصور الخمس بإزاحات مختلفة، وأسفلها خرج التجميع', 'five shifted images with their pooled output below'), 'rgba(180,200,220,0.8)', 'left', 10);
      // شريط الفروق
      var fy = H * 0.62, fh = H * 0.22;
      var f = M.plot.frame(ctx, W - 40, fh, { pad: { l: 34, r: 14, t: 8, b: 20 }, xmin: -0.5, xmax: 4.5, ymin: 0, ymax: Math.max(0.2, Math.max.apply(null, diffs)) });
      ctx.save(); ctx.translate(20, fy);
      var f2 = M.plot.frame(ctx, W - 40, fh, { pad: { l: 34, r: 14, t: 8, b: 20 }, xmin: -0.5, xmax: 4.5, ymin: 0, ymax: Math.max(0.2, Math.max.apply(null, diffs)) });
      M.plot.bars(ctx, f2, diffs, usePool ? '#37d6c2' : '#ef6472', 0.5);
      M.plot.label(ctx, 34, 10, api.t('الفرق عن الصورة الأصلية عند كل إزاحة', 'difference from the original at each shift'), 'rgba(180,200,220,0.85)', 'left', 10);
      ctx.restore();
      mDiff.set(api.fmt(diffs.reduce(function (a, b) { return a + b; }, 0) / diffs.length, 3));
      mMax.set(api.fmt(Math.max.apply(null, diffs), 3));
      mV.set(usePool ? (size / 2) + '×' + (size / 2) : size + '×' + size);
      mP.set(usePool ? api.t('مفعّل', 'on') : api.t('متوقف', 'off'));
      mDiff.tone(usePool ? '#5bd97a' : '#f7b23f');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التجميع بيحوّل «فين بالظبط» إلى «فيه هنا»، فالشكل المزاح بيدي نفس الخرج تقريبًا. ده يفسّر ليه CNN بيتعرّف على الشكل في أي موضع، لكنه كمان بيضيّع الموقع الدقيق — وده مشكلة لو الموقع مهم.',
      '<b>Takeaway:</b> Pooling turns “exactly where” into “around here”, so a shifted shape gives nearly the same output. That is why a CNN recognises a shape anywhere, and also why it loses precise position, a problem when position matters.'));
  }
});
