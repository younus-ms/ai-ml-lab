LAB.define({
  // المحطة 6 — تقسيم البيانات: نفس النموذج بيتدرّب، وثلاثة أرقام بتتحرك:
  // تدريب، تحقّق، اختبار. الفرق بينهم هو الحكم على التعميم.
  id: 'splits', num: 6, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="6" width="12" height="5" rx="1.4"/><rect x="3" y="14" width="7" height="5" rx="1.4"/><rect x="13" y="14" width="8" height="5" rx="1.4"/></svg>',
  title: { ar: 'التدريب والتحقّق والاختبار: تلاتة مش واحد', en: 'Train, validation, test: three sets, not one' },
  subtitle: { ar: 'أين يُقاس التعميم', en: 'Where generalisation is measured' },
  card: { ar: 'النموذج بيتدرّب على التدريب، بنختار على التحقّق، وبنحكم على الاختبار — مرة واحدة.', en: 'Fit on train, choose on validation, judge on test, once.' },
  fact: {
    ar: 'لو قست على نفس البيانات اللي اتدربت عليها، النتيجة دايمًا حلوة ومش بتقول حاجة. التحقّق بيستخدم لاختيار الإعدادات (عدد الدورات، الدرجة، التنظيم)، والاختبار بيتفتح مرة واحدة في الآخر. لو استخدمت الاختبار في الاختيار، بقى جزء من التدريب وبقى رقمه متفائل.',
    en: 'Measure on the data the model trained on and the score is always good and says nothing. Validation chooses settings (epochs, capacity, regularisation); test is opened once at the end. If you use test for choosing, it becomes part of training and its number is optimistic.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> قلّل نسبة التدريب لـ 30% وشوف فجوة التدريب/الاختبار بتكبر.',
    en: '<b>Try this:</b> drop the training share to 30% and watch the train/test gap widen.'
  },
  source: { label: 'Hastie et al., ESL (2009), §7.2 — the three-way split', url: 'https://hastie.su.domains/ElemStatLearn/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.5 });
    var all = M.data.circles(240, 0.1, M.rng(33));
    var trainFrac = 0.6, valFrac = 0.2;
    var net, epoch = 0, hist = { train: [], val: [] }, acc = { train: 0, val: 0, test: 0 };
    var sets = null, bestVal = 0, bestEp = 0;

    var mTr = api.metric({ label: { ar: 'دقة التدريب', en: 'Train accuracy' } });
    var mVl = api.metric({ label: { ar: 'دقة التحقّق', en: 'Validation accuracy' } });
    var mTe = api.metric({ label: { ar: 'دقة الاختبار', en: 'Test accuracy' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });

    api.ui.slider(api.panel, {
      label: { ar: 'نسبة التدريب', en: 'Training share' }, min: 0.3, max: 0.8, step: 0.05, value: trainFrac,
      format: function (v) { return Math.round(v * 100) + '%'; },
      oninput: function (v) { trainFrac = v; reset(); }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'نسبة التحقّق', en: 'Validation share' }, min: 0.05, max: 0.35, step: 0.05, value: valFrac,
      format: function (v) { return Math.round(v * 100) + '%'; },
      oninput: function (v) { valFrac = v; reset(); }
    });
    api.ui.button(api.panel, {
      label: { ar: 'إعادة التقسيم والتدريب', en: 'Resplit and retrain' }, ghost: true, onclick: reset
    });

    function reset() {
      var rnd = M.rng(77), arr = M.shuffle(all.slice(), rnd);
      var n = arr.length, nt = Math.round(n * trainFrac), nv = Math.round(n * valFrac);
      sets = { train: arr.slice(0, nt), val: arr.slice(nt, nt + nv), test: arr.slice(nt + nv) };
      net = M.MLP([2, 10, 10, 2], { act: 'tanh', seed: 8 });
      epoch = 0; hist = { train: [], val: [] }; bestVal = 0; bestEp = 0;
    }

    function evaluate(set) {
      var ok = 0;
      set.forEach(function (p) {
        var o = net.forward([p.x, p.y]);
        if ((o[1] > o[0] ? 1 : 0) === p.c) ok++;
      });
      return set.length ? ok / set.length : 0;
    }

    function trainEpoch() {
      var loss = 0;
      sets.train.forEach(function (p) {
        loss += net.backward([p.x, p.y], [p.c === 1 ? 0 : 1, p.c === 1 ? 1 : 0], 0.08, 0.9);
      });
      hist.train.push(loss / sets.train.length);
      hist.val.push(1 - evaluate(sets.val));
      if (hist.train.length > 400) { hist.train.shift(); hist.val.shift(); }
      epoch++;
      var v = evaluate(sets.val);
      if (v > bestVal) { bestVal = v; bestEp = epoch; }
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // منحنيات الخسارة: تدريب (أخضر) وتحقق (أصفر)
      var mx = 0.7;
      hist.train.forEach(function (v) { if (v < 5) mx = Math.max(mx, v); });
      var f = M.plot.frame(ctx, W * 0.5, H, { xmin: 0, xmax: Math.max(30, epoch), ymin: 0, ymax: mx,
        xlabel: api.t('الدورة', 'epoch'), ylabel: api.t('الخسارة', 'loss') });
      M.plot.line(ctx, f, hist.train.map(function (v, i) { return [i, v]; }), '#5bd97a', 1.8);
      M.plot.line(ctx, f, hist.val.map(function (v, i) { return [i, v]; }), '#f7b23f', 1.8);
      M.plot.label(ctx, 12, 16, api.t('— تدريب  — تحقّق', '— train  — validation'), 'rgba(180,200,220,0.85)');
      // أعمدة الثلاثة أرقام
      ctx.save(); ctx.translate(W * 0.52, 0);
      var f2 = M.plot.frame(ctx, W * 0.48, H, { pad: { l: 30, r: 16, t: 30, b: 30 }, xmin: 0, xmax: 3, ymin: 0, ymax: 1, grid: false });
      var vals = [acc.train, acc.val, acc.test], cols = ['#5bd97a', '#f7b23f', '#4aa8e0'];
      var names = [api.t('تدريب', 'train'), api.t('تحقّق', 'val'), api.t('اختبار', 'test')];
      vals.forEach(function (v, i) {
        var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.2) / 3;
        var x1 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.8) / 3;
        ctx.fillStyle = cols[i];
        ctx.fillRect(x0, f2.y(v), x1 - x0, f2.y(0) - f2.y(v));
        M.plot.label(ctx, (x0 + x1) / 2, f2.y(v) - 6, Math.round(v * 100) + '%', cols[i], 'center', 11, 700);
        M.plot.label(ctx, (x0 + x1) / 2, f2.box.y1 + 16, names[i], 'rgba(180,200,220,0.9)', 'center', 10.5);
      });
      ctx.restore();
    }

    api.anim(function () {
      if (epoch < 90) { trainEpoch(); }
      acc.train = evaluate(sets.train); acc.val = evaluate(sets.val); acc.test = evaluate(sets.test);
      mTr.set(api.fmt(acc.train * 100, 1), '%'); mVl.set(api.fmt(acc.val * 100, 1), '%'); mTe.set(api.fmt(acc.test * 100, 1), '%');
      mEp.set(String(epoch) + ' · best ' + bestEp);
      draw();
    });
    reset();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> رقم التدريب مش دليل. التحقّق هو اللي بيختار، والاختبار هو اللي بيحكم، ومرة واحدة. الفجوة بين التدريب والاختبار هي أول علامة على إن النموذج بيحفظ.',
      '<b>Takeaway:</b> The training number is not evidence. Validation chooses, test judges, once. The gap between train and test is the first sign that the model is memorising.'));
    st.paint(draw);
    draw();
  }
});
