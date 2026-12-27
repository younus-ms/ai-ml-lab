LAB.define({
  // المحطة 65 — تسريب البيانات: اختيار الميزة على كل البيانات قبل التقسيم بيجمّل النتيجة.
  // البيانات هنا ضوضاء خالصة (y عشوائي)، فأي دقة فوق 50% هي تسريب محسوب.
  id: 'data-leakage', num: 65, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 3c3 4 5 6.5 5 9a5 5 0 0 1-10 0c0-2.5 2-5 5-9z"/><path d="M12 18v3" opacity=".5"/></svg>',
  title: { ar: 'تسريب البيانات', en: 'Data leakage' },
  subtitle: { ar: 'نتيجة ممتازة على ورق، وفشل في الواقع', en: 'Great on paper, useless in production' },
  card: { ar: 'لو اخترت الميزة قبل التقسيم، النموذج شاف الإجابات — والدقة بتبقى وهم.', en: 'Choose the feature before splitting and the model has seen the answers: the score is a mirage.' },
  fact: {
    ar: 'هنا y عشوائي تمامًا: مفيش أي إشارة حقيقية. لو اخترنا أقوى ميزة من 40 ميزة ضوضاء على البيانات كلها وبعدين عملنا تحقّق متقاطع، الدقة بتطلع فوق النص لأن الاختيار نفسه شاف بيانات الاختبار. الاختيار الصح إنه يحصل جوه كل طيّة على بيانات التدريب بس، وساعتها الدقة بترجع 50% — وهي الحقيقة.',
    en: 'Here y is pure noise: there is no real signal. If you pick the strongest of 40 noise features on all the data and then cross-validate, accuracy lands above half because the selection itself saw the test rows. Done correctly, selection happens inside each fold on training rows only, and accuracy falls back to 50%, which is the truth.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد عدد الميزات — التسريب بيكبر مع كل ميزة زيادة.',
    en: '<b>Try this:</b> raise the feature count: leakage grows with every extra feature.'
  },
  source: { label: 'Kaufman et al., Leakage in Data Mining: Formulation, Detection, and Avoidance (2012)', url: 'https://dl.acm.org/doi/10.1145/2382577.2382579' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var n = 120, p = 40, leaky = true;
    var rnd = M.rng(17);
    var X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var row = M.randn(p, rnd, 1);
      X.push(row); Y.push(rnd() < 0.5 ? 1 : 0);      // الهدف عشوائي بالكامل
    }
    var mLeak = api.metric({ label: { ar: 'دقة التحقق (مقيّمة على كل البيانات)', en: 'CV accuracy (selected on all)' } });
    var mHon = api.metric({ label: { ar: 'دقة التحقق (اختيار داخل الطيّة)', en: 'CV accuracy (selected in fold)' } });
    var mTrue = api.metric({ label: { ar: 'الدقة الحقيقية', en: 'True accuracy' } });
    var mGap = api.metric({ label: { ar: 'الفرق الوهمي', en: 'Phantom gap' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الميزات', en: 'Number of features' }, min: 5, max: 60, step: 1, value: p,
      oninput: function (v) { p = v; gen(); } });
    api.ui.toggle(api.panel, { label: { ar: 'تسريب (اختيار قبل التقسيم)', en: 'Leak (select before split)' }, value: true,
      onValue: null, onchange: function (v) { leaky = v; run(); } });

    function gen() { X = []; Y = []; for (var i = 0; i < n; i++) { X.push(M.randn(p, rnd, 1)); Y.push(rnd() < 0.5 ? 1 : 0); } run(); }

    // مصنّف ميزة واحدة: إشارة الارتباط + عتبة = متوسط الفئتين.
    function bestFeat(rows, ys) {
      var best = 0, bestC = -1;
      for (var j = 0; j < p; j++) {
        var m1 = 0, m0 = 0, c1 = 0, c0 = 0;
        for (var i = 0; i < rows.length; i++) { if (ys[i]) { m1 += rows[i][j]; c1++; } else { m0 += rows[i][j]; c0++; } }
        var c = Math.abs((c1 ? m1 / c1 : 0) - (c0 ? m0 / c0 : 0));
        if (c > bestC) { bestC = c; best = j; }
      }
      return best;
    }
    function accOn(rows, ys, j, thr) {
      var ok = 0;
      for (var i = 0; i < rows.length; i++) { var pred = rows[i][j] > thr ? 1 : 0; if (pred === ys[i]) ok++; }
      return ok / rows.length;
    }

    function run() {
      var folds = 5, leakAcc = 0, honAcc = 0;
      // الاختيار على كل البيانات مرة واحدة (التسريب)
      var jAll = bestFeat(X, Y);
      for (var f = 0; f < folds; f++) {
        var trI = [], teI = [];
        for (var i = 0; i < n; i++) (i % folds === f ? teI : trI).push(i);
        var rowsTr = trI.map(function (k) { return X[k]; }), ysTr = trI.map(function (k) { return Y[k]; });
        var rowsTe = teI.map(function (k) { return X[k]; }), ysTe = teI.map(function (k) { return Y[k]; });
        var thrAll = 0, s1 = 0, s0 = 0, c1 = 0, c0 = 0;
        rowsTr.forEach(function (r, k) { if (ysTr[k]) { s1 += r[jAll]; c1++; } else { s0 += r[jAll]; c0++; } });
        thrAll = ((c1 ? s1 / c1 : 0) + (c0 ? s0 / c0 : 0)) / 2;
        leakAcc += accOn(rowsTe, ysTe, jAll, thrAll) / folds;
        // الاختيار الصحيح: على بيانات التدريب فقط
        var jF = bestFeat(rowsTr, ysTr);
        var a1 = 0, a0 = 0, d1 = 0, d0 = 0;
        rowsTr.forEach(function (r, k) { if (ysTr[k]) { a1 += r[jF]; d1++; } else { a0 += r[jF]; d0++; } });
        var thrF = ((d1 ? a1 / d1 : 0) + (d0 ? a0 / d0 : 0)) / 2;
        honAcc += accOn(rowsTe, ysTe, jF, thrF) / folds;
      }
      var shown = leaky ? leakAcc : honAcc;
      mLeak.set(Math.round(100 * leakAcc) + '%'); mHon.set(Math.round(100 * honAcc) + '%');
      mTrue.set('50%'); mGap.set(((leaky ? leakAcc : honAcc) - 0.5) * 100 > 0 ? '+' + Math.round(100 * ((leaky ? leakAcc : honAcc) - 0.5)) + ' pt' : '0 pt');
      res = { leak: leakAcc, hon: honAcc, shown: shown };
      draw();
    }
    var res;

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 18, t: 28, b: 40 }, xmin: 0, xmax: 3, ymin: 0, ymax: 1,
        ylabel: api.t('دقة', 'accuracy') });
      var items = [[0.5, res.leak, api.t('مقيّمة (تسريب)', 'scored (leak)'), '#ef6472'],
        [1.5, res.hon, api.t('صحيحة', 'honest'), '#37d6c2'],
        [2.5, 0.5, api.t('الحقيقة', 'truth'), 'rgba(160,185,215,0.8)']];
      items.forEach(function (o) {
        var x = f.x(o[0]);
        ctx.fillStyle = o[3]; ctx.fillRect(x - 30, f.y(o[1]), 60, f.y(0) - f.y(o[1]));
        M.plot.label(ctx, x, f.y(o[1]) - 8, Math.round(o[1] * 100) + '%', '#eaf1fa', 'center', 13, 800);
        M.plot.label(ctx, x, f.box.y1 + 18, o[2], 'rgba(180,200,220,0.9)', 'center', 10);
      });
      M.plot.label(ctx, W - 16, 18, api.t('y عشوائي: أي دقة فوق 50% تسريب', 'y is random: any accuracy above 50% is leakage'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التسريب بيبان كدقة عالية مش كخطأ. القاعدة: كل خطوة بتتعلّم من البيانات (اختيار ميزة، تطبيع، معايرة، اختيار نموذج) لازم تحصل جوه الطيّة، على بيانات التدريب بس.',
      '<b>Takeaway:</b> Leakage shows up as a high score, not as an error. The rule: every step that learns from data (feature selection, scaling, calibration, model choice) belongs inside the fold, on training rows only.'));
  }
});
