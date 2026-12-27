LAB.define({
  // المحطة 54 — softmax ودرجة الحرارة: نفس الأرقام، توزيع مختلف.
  // الاحتمالات محسوبة فعليًا بـ softmax على logits قابلة للتعديل.
  id: 'softmax-temperature', num: 54, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 19h16"/><path d="M6 19V9M11 19V5M16 19v-7M21 19v-4" opacity=".8"/><path d="M4 5c3 0 4 3 7 3s4-3 9-3" opacity=".4"/></svg>',
  title: { ar: 'softmax والحرارة: من التوزيع الحادّ إلى المسطّح', en: 'Softmax and temperature: from sharp to flat' },
  subtitle: { ar: 'اختيار الرمز التالي', en: 'Choosing the next token' },
  card: { ar: 'الحرارة بتقسم الأرقام قبل softmax: صغيرة = حسم، كبيرة = تنويع.', en: 'Temperature divides the scores before softmax: small means decisive, large means varied.' },
  fact: {
    ar: 'softmax بيحوّل أرقامًا (logits) إلى احتمالات: p_i = e^(z_i/T) / Σ e^(z_j/T). لو T صغيرة، الفرق بين الأرقام بيتضخّم والتوزيع بيبقى حادًّا (النموذج شبه حاسم). لو T كبيرة، الفروق بتتلاشى والتوزيع بيقرب من المتساوي. الحرارة لا تغيّر ترتيب الاحتمالات، فقط حدّتها.',
    en: 'Softmax turns scores (logits) into probabilities: p_i = e^(z_i/T) / Σ e^(z_j/T). A small T magnifies the differences and sharpens the distribution (the model is nearly decisive); a large T flattens it toward uniform. Temperature never changes the ranking, only the sharpness.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> T = 0.2 بعدين 2 — نفس الرمز الأول، لكن احتمال الرمز الثالث بيتغيّر كثيرًا.',
    en: '<b>Try this:</b> T = 0.2 then 2: the top token stays, but the third token’s probability moves a lot.'
  },
  source: { label: 'Hinton, Vinyals & Dean, Distilling the knowledge in a neural network (2015), §3', url: 'https://arxiv.org/abs/1503.02531' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var words = ['mat', 'dog', 'floor', 'park', 'roof', 'moon'];
    var logits = [3.2, 1.8, 1.1, 0.4, -0.6, -1.4];
    var T = 1, probs = [];

    var mTop = api.metric({ label: { ar: 'أعلى احتمال', en: 'Top probability' } });
    var mEnt = api.metric({ label: { ar: 'الإنتروبيا', en: 'Entropy (bits)' } });
    var mEff = api.metric({ label: { ar: 'عدد الخيارات الفعّالة', en: 'Effective choices' } });
    var mT = api.metric({ label: { ar: 'الحرارة', en: 'Temperature' } });

    api.ui.slider(api.panel, { label: { ar: 'درجة الحرارة T', en: 'Temperature T' }, min: 0.1, max: 3, step: 0.05, value: T,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { T = v; draw(); } });
    words.forEach(function (w, i) {
      api.ui.slider(api.panel, { label: { ar: 'logit: ' + w, en: 'logit: ' + w }, min: -3, max: 5, step: 0.1, value: logits[i],
        format: function (v) { return v.toFixed(1); }, oninput: function (v) { logits[i] = v; draw(); } });
    });

    function draw() {
      probs = M.softmax(logits, T);
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // أعمدة الاحتمالات
      var f = M.plot.frame(ctx, W * 0.58, H, { pad: { l: 34, r: 14, t: 26, b: 34 }, xmin: 0, xmax: words.length, ymin: 0, ymax: 1,
        xlabel: api.t('الرمز التالي', 'next token'), ylabel: api.t('الاحتمال', 'probability') });
      probs.forEach(function (p, i) {
        var x0 = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.18) / words.length;
        var x1 = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.82) / words.length;
        ctx.fillStyle = i === 0 ? '#37d6c2' : 'rgba(74,168,224,0.75)';
        ctx.fillRect(x0, f.y(p), x1 - x0, f.y(0) - f.y(p));
        M.plot.label(ctx, (x0 + x1) / 2, f.y(p) - 5, (p * 100).toFixed(0) + '%', '#eaf1fa', 'center', 10, 700);
        M.plot.label(ctx, (x0 + x1) / 2, f.box.y1 + 16, words[i], 'rgba(180,200,220,0.9)', 'center', 10);
      });
      M.plot.label(ctx, 34, 16, api.t('توزيع الرمز التالي عند هذه الحرارة', 'next-token distribution at this temperature'), 'rgba(180,200,220,0.85)');
      // منحنى: أعلى احتمال والإنتروبيا مع تغيّر T
      ctx.save(); ctx.translate(W * 0.60, 0);
      var top = [], ent = [];
      for (var t = 1; t <= 60; t++) {
        var TT = 0.1 + (t / 60) * 2.9;
        var p2 = M.softmax(logits, TT);
        top.push([TT, Math.max.apply(null, p2)]);
        ent.push([TT, -p2.reduce(function (a, q) { return a + (q > 0 ? q * Math.log2(q) : 0); }, 0) / 3]);
      }
      var f2 = M.plot.frame(ctx, W * 0.38, H, { pad: { l: 34, r: 12, t: 26, b: 30 }, xmin: 0.1, xmax: 3, ymin: 0, ymax: 1,
        xlabel: api.t('الحرارة T', 'temperature T'), ylabel: api.t('القيمة', 'value') });
      M.plot.line(ctx, f2, top, '#37d6c2', 2);
      M.plot.line(ctx, f2, ent, '#f7b23f', 1.8, [4, 3]);
      M.plot.line(ctx, f2, [[T, 0], [T, 1]], 'rgba(234,241,250,0.4)', 1, [3, 3]);
      M.plot.label(ctx, 34, 14, api.t('أخضر = أعلى احتمال · أصفر = الإنتروبيا/3', 'green = top probability · amber = entropy/3'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      var H2 = -probs.reduce(function (a, q) { return a + (q > 0 ? q * Math.log2(q) : 0); }, 0);
      mTop.set((Math.max.apply(null, probs) * 100).toFixed(1), '%');
      mEnt.set(H2.toFixed(2)); mEff.set(Math.pow(2, H2).toFixed(2)); mT.set(T.toFixed(2));
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الحرارة مفتاح سلوك التوليد: صغيرة = نص متوقّع ومتكرر، كبيرة = تنويع ومخاطرة بأخطاء. وهي لا تضيف معلومة — تعيد توزيع الثقة الموجودة. ولهذا لا تُصلح نموذجًا ضعيفًا.',
      '<b>Takeaway:</b> Temperature is the generation behaviour knob: small gives predictable, repetitive text; large gives variety and risk of error. It adds no information, only redistributes existing confidence, which is why it cannot fix a weak model.'));
  }
});
