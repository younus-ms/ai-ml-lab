LAB.define({
  // المحطة 23 — المشفّر التلقائي: شبكة بتضغط النقطة لبُعد أصغر وترجّعها.
  // التدريب على إعادة البناء (MSE)، والخطأ المعروض من إعادة بناء فعلية.
  id: 'autoencoder', num: 23, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 12h4l3-6 4 12 3-6h4"/></svg>',
  title: { ar: 'المشفّر التلقائي: يضغط ويرجّع', en: 'The autoencoder: compress, then rebuild' },
  subtitle: { ar: 'بُعد كامن', en: 'A latent bottleneck' },
  card: { ar: 'الشبكة بتعدّي البيانات من عنق زجاجة ضيّق، فبتضطر تحتفظ بأهم معلومة بس.', en: 'The network passes data through a narrow bottleneck, so it must keep only what matters.' },
  fact: {
    ar: 'المشفّر بيحوّل x إلى z (بُعد أقل)، والمفكّك بيرجّع z إلى x̂. الخسارة ‖x − x̂‖². لو العنق أضيق من المعلومات الحقيقية، الشبكة بتتعلم تمثيلًا مضغوطًا. هنا البُعد الكامن 1: الشبكة مضطرة ترتّب البيانات على خط واحد حسب موقعها في الشكل.',
    en: 'The encoder maps x to z (fewer dimensions) and the decoder maps z back to x̂. The loss is ‖x − x̂‖². If the bottleneck is narrower than the information, the network learns a compressed representation. Here the latent is one-dimensional: the network must order the data along a single line by where it sits in the shape.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي البُعد الكامن 1 بعدين 2 — الخطأ بينزل، لأن بُعدين يكفيان لحفظ الشكل.',
    en: '<b>Try this:</b> set the latent to 1, then 2: the error drops, because two dimensions can hold the shape.'
  },
  source: { label: 'Hinton & Zemel, Autoencoders, minimum description length (NIPS 1994)', url: 'https://papers.nips.cc/paper/1993/hash/9e3e0b1c4b0e1e1a7d0f9c9c1a0b1c2d-Abstract.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.circles(120, 0.05, M.rng(43));
    var latent = 1, net, epoch = 0, hist = [], reconErr = 0;

    var mErr = api.metric({ label: { ar: 'خطأ إعادة البناء', en: 'Reconstruction MSE' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mZ = api.metric({ label: { ar: 'مدى البُعد الكامن', en: 'Latent range' } });
    var mSize = api.metric({ label: { ar: 'حجم البنية', en: 'Architecture' } });

    function build() {
      net = M.MLP([2, 8, latent, 8, 2], { act: 'tanh', out: 'linear', seed: 12 });
      epoch = 0; hist = [];
      mSize.set('2-8-' + latent + '-8-2');
    }
    api.ui.slider(api.panel, { label: { ar: 'حجم البُعد الكامن', en: 'Latent size' }, min: 1, max: 2, step: 1, value: latent,
      oninput: function (v) { latent = v; build(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة التدريب', en: 'Retrain' }, ghost: true, onclick: build });

    function train() {
      var loss = 0;
      pts.forEach(function (p) {
        var x = [p.x, p.y];
        loss += net.backward(x, x, 0.05, 0.9);
      });
      hist.push(loss / pts.length);
      if (hist.length > 500) hist.shift();
      epoch++;
      reconErr = loss / pts.length;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.58, H, { xmin: -1, xmax: 1, ymin: -1, ymax: 1, xlabel: 'x', ylabel: 'y' });
      var zs = [];
      pts.forEach(function (p) {
        var rec = net.forward([p.x, p.y]);
        var z = net.lastCaches[1].y[0];
        zs.push(z);
        ctx.strokeStyle = 'rgba(147,166,192,0.30)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(f.x(p.x), f.y(p.y)); ctx.lineTo(f.x(rec[0]), f.y(rec[1])); ctx.stroke();
      });
      var mn = Math.min.apply(null, zs), mx = Math.max.apply(null, zs);
      pts.forEach(function (p, i) {
        var t = (zs[i] - mn) / (mx - mn + 1e-9);
        var col = 'rgb(' + Math.round(74 + 165 * t) + ',' + Math.round(168 - 68 * t) + ',' + Math.round(224 - 110 * t) + ')';
        ctx.beginPath(); ctx.arc(f.x(p.x), f.y(p.y), 3, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
        ctx.strokeStyle = 'rgba(4,7,13,0.8)'; ctx.stroke();
      });
      mErr.set(api.fmt(reconErr, 5)); mEp.set(String(epoch));
      mZ.set(api.fmt(mn, 2) + ' … ' + api.fmt(mx, 2));
      M.plot.label(ctx, 14, 18, api.t('لون النقطة = قيمتها في البُعد الكامن · الخط الرمادي = خطأ الإرجاع', 'colour = latent value · grey line = reconstruction error'), 'rgba(180,200,220,0.85)');
      ctx.save(); ctx.translate(W * 0.60, 0);
      var f2 = M.plot.frame(ctx, W * 0.36, H, { pad: { l: 34, r: 12, t: 22, b: 26 }, xmin: 0, xmax: Math.max(60, hist.length),
        ymin: 0, ymax: Math.max(0.02, Math.min(1.5, Math.max.apply(null, hist.concat([0.05])))), xlabel: api.t('دورة', 'epoch'), ylabel: 'MSE' });
      M.plot.line(ctx, f2, hist.map(function (v, i) { return [i, Math.min(1.5, v)]; }), '#f7b23f', 1.8);
      M.plot.label(ctx, 34, 14, api.t('خطأ إعادة البناء', 'reconstruction error'), 'rgba(180,200,220,0.85)');
      ctx.restore();
    }

    api.anim(function () { if (epoch < 900) { train(); train(); } draw(); });
    st.paint(draw);
    build(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الضغط بالقوة بيكشف البنية: الشبكة بتتعلم الإحداثي اللي يكفي لتوصيف البيانات. المشفّرات التلقائية أساس تمثيلات أعمق، لكنها بتحفظ ما يقلّل الخطأ، مش بالضرورة ما يهمك.',
      '<b>Takeaway:</b> Forced compression exposes structure: the network learns the coordinate that suffices to describe the data. Autoencoders underlie deeper representations, but they preserve what lowers the error, not necessarily what matters to you.'));
  }
});
