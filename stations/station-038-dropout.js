LAB.define({
  // المحطة 38 — Dropout: أثناء التدريب بنصفّر مدخلات عشوائية، فالشبكة مش بتعتمد
  // على ميزة واحدة. نقارن شبكتين على نفس التقسيم: بدون dropout ومع dropout.
  id: 'dropout', num: 38, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="6" cy="7" r="2"/><circle cx="6" cy="17" r="2"/><circle cx="12" cy="12" r="2" opacity=".35"/><circle cx="18" cy="7" r="2"/><circle cx="18" cy="17" r="2"/><path d="M8 8l2.5 3M8 16l2.5-3M14 11l3-3M14 13l3 3" opacity=".6"/></svg>',
  title: { ar: 'Dropout: الإسقاط العشوائي كمنع للحفظ', en: 'Dropout: random deletion as a brake on memorising' },
  subtitle: { ar: 'تنظيم في الشبكة', en: 'Regularisation inside the network' },
  card: { ar: 'كل خطوة بنشيل جزء من المدخلات — والأرقام بتقول إمتى يفيد وإمتى يضر.', en: 'Every step removes part of the input, and the numbers show when that helps and when it hurts.' },
  fact: {
    ar: 'Dropout بيصفّر كل وحدة باحتمال p في كل خطوة تدريب، وبعدين بيقسم التنشيطات على (1−p) في الاختبار حتى يبقى المتوسط ثابتًا. المعنى: النموذج بيتدرّب على «مجموعة فرعية» من الشبكة كل مرة، فما يقدرش يبني اعتمادًا هشًّا على وحدة واحدة. النتيجة المعتادة: فرق أصغر بين دقة التدريب والاختبار.',
    en: 'Dropout zeroes each unit with probability p at every training step, then scales activations by 1/(1−p) at test time so the mean stays the same. The model trains on a different subset of the network each time, so it cannot build a fragile dependence on one unit. The usual result is a smaller gap between training and test accuracy.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك p من 0.05 لـ 0.6 وقارن الاختبار في العمودين. في شبكة صغيرة بمدخلين، الإسقاط بيشيل نص الإشارة — وده بالظبط سبب وجوب القياس بدل الافتراض.',
    en: '<b>Try this:</b> sweep p from 0.05 to 0.6 and compare the two test bars. In a tiny network with two inputs, dropout removes half the signal — which is exactly why you measure instead of assuming.'
  },
  source: { label: 'Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov, Dropout (JMLR 2014)', url: 'https://jmlr.org/papers/v15/srivastava14a.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var all = M.data.circles(260, 0.18, M.rng(139));
    var sp = M.split(all, 0.7, 11);
    var p = 0.3, epoch = 0;
    var plain = { net: M.MLP([2, 16, 2], { act: 'tanh', seed: 21 }), hist: [] };
    var drop = { net: M.MLP([2, 16, 2], { act: 'tanh', seed: 21 }), hist: [] };
    var rnd = M.rng(149);

    var mTrP = api.metric({ label: { ar: 'تدريب بدون', en: 'Train, no dropout' } });
    var mTeP = api.metric({ label: { ar: 'اختبار بدون', en: 'Test, no dropout' } });
    var mTrD = api.metric({ label: { ar: 'تدريب مع', en: 'Train, with dropout' } });
    var mTeD = api.metric({ label: { ar: 'اختبار مع', en: 'Test, with dropout' } });

    api.ui.slider(api.panel, { label: { ar: 'نسبة الإسقاط p', en: 'Dropout rate p' }, min: 0.05, max: 0.7, step: 0.05, value: p,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { p = v; } });
    api.ui.button(api.panel, { label: { ar: 'إعادة التدريب', en: 'Retrain' }, ghost: true,
      onclick: function () {
        plain = { net: M.MLP([2, 16, 2], { act: 'tanh', seed: 21 }), hist: [] };
        drop = { net: M.MLP([2, 16, 2], { act: 'tanh', seed: 21 }), hist: [] };
        epoch = 0;
      } });

    function acc(net, set) {
      return set.length ? set.filter(function (q) {
        var o = net.forward([q.x, q.y]); return (o[1] > o[0] ? 1 : 0) === q.c;
      }).length / set.length : 0;
    }

    function train() {
      var lossP = 0, lossD = 0;
      sp.train.forEach(function (q) {
        lossP += plain.net.backward([q.x, q.y], [q.c ? 0 : 1, q.c ? 1 : 0], 0.06, 0.9);
        // dropout على المدخلات: نصفّر ميزة عشوائية باحتمال p أثناء التدريب فقط.
        var inp = [q.x, q.y];
        if (rnd() < p) inp[0] = 0;
        if (rnd() < p) inp[1] = 0;
        lossD += drop.net.backward(inp, [q.c ? 0 : 1, q.c ? 1 : 0], 0.06, 0.9);
      });
      plain.hist.push(lossP / sp.train.length); drop.hist.push(lossD / sp.train.length);
      if (plain.hist.length > 400) { plain.hist.shift(); drop.hist.shift(); }
      epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var mx = 0.8;
      plain.hist.concat(drop.hist).forEach(function (v) { if (isFinite(v)) mx = Math.max(mx, v); });
      var f = M.plot.frame(ctx, W * 0.58, H, { xmin: 0, xmax: Math.max(50, epoch), ymin: 0, ymax: Math.min(1.5, mx),
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('خسارة التدريب', 'training loss') });
      M.plot.line(ctx, f, plain.hist.map(function (v, i) { return [i, Math.min(1.5, v)]; }), 'rgba(147,166,192,0.95)', 1.8);
      M.plot.line(ctx, f, drop.hist.map(function (v, i) { return [i, Math.min(1.5, v)]; }), '#37d6c2', 2);
      M.plot.label(ctx, 16, 18, api.t('رمادي = بدون dropout · أخضر = مع dropout', 'grey = no dropout · green = with dropout'), 'rgba(180,200,220,0.85)');
      // أعمدة: تدريب/اختبار لكل إعداد
      ctx.save(); ctx.translate(W * 0.60, 0);
      var f2 = M.plot.frame(ctx, W * 0.38, H, { pad: { l: 24, r: 12, t: 28, b: 28 }, xmin: 0, xmax: 2, ymin: 0, ymax: 1, grid: false });
      var vals = [[acc(plain.net, sp.train), acc(plain.net, sp.test)], [acc(drop.net, sp.train), acc(drop.net, sp.test)]];
      vals.forEach(function (pair, i) {
        pair.forEach(function (v, k) {
          var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i * 0.5 + k * 0.22 + 0.06);
          var x1 = x0 + (f2.box.x1 - f2.box.x0) * 0.18;
          ctx.fillStyle = k === 0 ? 'rgba(74,168,224,0.85)' : '#f7b23f';
          ctx.fillRect(x0, f2.y(v), x1 - x0, f2.y(0) - f2.y(v));
          M.plot.label(ctx, (x0 + x1) / 2, f2.y(v) - 5, Math.round(v * 100) + '', '#eaf1fa', 'center', 9.5, 700);
        });
        M.plot.label(ctx, f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i * 0.5 + 0.25), f2.box.y1 + 16, i ? 'dropout' : 'plain', 'rgba(180,200,220,0.9)', 'center', 9.5);
      });
      M.plot.label(ctx, 24, 16, api.t('أزرق = تدريب · أصفر = اختبار', 'blue = train · amber = test'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mTrP.set(api.fmt(acc(plain.net, sp.train) * 100, 1), '%'); mTeP.set(api.fmt(acc(plain.net, sp.test) * 100, 1), '%');
      mTrD.set(api.fmt(acc(drop.net, sp.train) * 100, 1), '%'); mTeD.set(api.fmt(acc(drop.net, sp.test) * 100, 1), '%');
    }

    api.anim(function () { if (epoch < 300) { train(); } draw(); });
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> Dropout أداة تنظيم، مش ضمان. في شبكة كبيرة بمدخلات كتيرة بيقلّل الاعتماد الهشّ ويرفع دقة الاختبار؛ وفي شبكة صغيرة بمدخلين بيشيل نصف المعلومة وبيضر. الدرس: التنظيم يُقاس على مجموعة تحقّق، ولا يُفترض.',
      '<b>Takeaway:</b> Dropout is a tool, not a guarantee. In a large network with many inputs it weakens fragile dependence and lifts test accuracy; in a tiny network with two inputs it deletes half the information and hurts. The lesson: regularisation is measured on validation, never assumed.'));
  }
});
