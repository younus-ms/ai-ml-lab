LAB.define({
  // المحطة 4 — الإفراط في التعلّم: درجة كثيرة الحدود هي «سعة» النموذج.
  // الملاءمة بالمربعات الصغرى حقيقية، وخطأ التدريب والاختبار محسوبان على بيانات منفصلة.
  id: 'overfitting', num: 4, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 20h18M3 20V4"/><path d="M4 16c3-1 3-9 6-9s3 10 6 10 4-8 4-8"/></svg>',
  title: { ar: 'الإفراط والتقصير في التعلّم', en: 'Overfitting and underfitting' },
  subtitle: { ar: 'سعة النموذج', en: 'Model capacity' },
  card: { ar: 'درجة واحدة بسيطة جدًا، وعشر درجات بتحفظ الضجيج. الاختبار هو الحكم.', en: 'Degree one is too simple, degree ten memorises the noise. The test set is the judge.' },
  fact: {
    ar: 'لما نزوّد درجة كثيرة الحدود، النموذج يقدر يمشي ورا كل نقطة تدريب — حتى الضجيج. خطأ التدريب ينزل لحد الصفر، لكن خطأ الاختبار بيطلع تاني. النقطة اللي عندها أقل خطأ اختبار هي السعة المناسبة. ده نفس اللي بيحصل في الشبكات الكبيرة لما تتحفظ بدل ما تتعمّم.',
    en: 'As polynomial degree rises, the model can follow every training point, noise included. Training error falls to zero while test error turns back up. The degree with the lowest test error is the right capacity. The same thing happens when large networks memorise instead of generalise.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد الدرجة لـ 9 وشوف الخط بيرقص بين النقط، ورقم الاختبار بيطلع.',
    en: '<b>Try this:</b> push the degree to 9 and watch the curve dance between the points while the test number climbs.'
  },
  source: { label: 'Hastie, Tibshirani & Friedman, Elements of Statistical Learning (2009), §2.9', url: 'https://hastie.su.domains/ElemStatLearn/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.54 });
    var all = M.data.wave(70, 0.18, M.rng(12));
    var sp = M.split(all, 0.7, 5);
    var train = sp.train, test = sp.test;
    var deg = 3;

    var mTr = api.metric({ label: { ar: 'خطأ التدريب', en: 'Train MSE' } });
    var mTe = api.metric({ label: { ar: 'خطأ الاختبار', en: 'Test MSE' } });
    var mGap = api.metric({ label: { ar: 'الفجوة', en: 'Gap' } });
    var mVerdict = api.metric({ label: { ar: 'الحكم', en: 'Verdict' } });

    api.ui.slider(api.panel, {
      label: { ar: 'درجة كثيرة الحدود', en: 'Polynomial degree' }, min: 1, max: 9, step: 1, value: deg,
      oninput: function (v) { deg = v; draw(); }
    });
    api.ui.slider(api.panel, {
      label: { ar: 'عدد نقاط التدريب', en: 'Training points' }, min: 8, max: 60, step: 1, value: train.length,
      oninput: function (v) { train = sp.train.slice(0, v); draw(); }
    });
    api.ui.button(api.panel, {
      label: { ar: 'بيانات جديدة', en: 'New data' }, ghost: true,
      onclick: function () {
        all = M.data.wave(70, 0.18, M.rng(Math.floor(Math.random() * 9999)));
        sp = M.split(all, 0.7, Math.floor(Math.random() * 999)); train = sp.train; test = sp.test; draw();
      }
    });

    var model = null, trErr = 0, teErr = 0;
    function fit() {
      model = M.polyfit(train, deg);
      function mse(set) {
        var s = 0;
        set.forEach(function (p) { var d = model.predict(p.x) - p.y; s += d * d; });
        return s / Math.max(1, set.length);
      }
      trErr = mse(train); teErr = mse(test);
    }

    function draw() {
      fit();
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.1, xmax: 1.1, ymin: -1.3, ymax: 1.3,
        xlabel: 'x', ylabel: 'y' });
      // الدالة الحقيقية
      var truth = [];
      for (var i = 0; i <= 120; i++) { var x = -1.1 + 2.2 * i / 120; truth.push([x, Math.sin(x * Math.PI * 1.6) * 0.7]); }
      M.plot.line(ctx, f, truth, 'rgba(147,166,192,0.5)', 1.2, [5, 5]);
      // النموذج
      var curve = [];
      for (var j = 0; j <= 200; j++) {
        var xx = -1.1 + 2.2 * j / 200, yy = model.predict(xx);
        if (isFinite(yy) && Math.abs(yy) < 3) curve.push([xx, yy]);
      }
      M.plot.line(ctx, f, curve, '#37d6c2', 2.2);
      M.plot.dots(ctx, f, train.map(function (p) { return [p.x, p.y]; }), '#5bd97a', 3);
      M.plot.dots(ctx, f, test.map(function (p) { return [p.x, p.y]; }), '#f7b23f', 3.4);
      M.plot.label(ctx, 14, 18, api.t('● تدريب  ● اختبار  --- الحقيقة', '● train  ● test  --- truth'), 'rgba(180,200,220,0.85)');
      mTr.set(api.fmt(trErr, 4)); mTe.set(api.fmt(teErr, 4)); mGap.set(api.fmt(Math.max(0, teErr - trErr), 4));
      var verdict = trErr < 0.01 && teErr > 0.08 ? api.t('حفظ', 'memorising')
        : teErr < 0.05 ? api.t('مناسب', 'about right') : api.t('مبسّط زيادة', 'too simple');
      mVerdict.set(verdict);
      mVerdict.tone(verdict === api.t('حفظ', 'memorising') ? '#ef6472' : verdict === api.t('مناسب', 'about right') ? '#5bd97a' : '#f7b23f');
    }

    api.anim(function (dt, t) { if (Math.floor(t * 2) % 2 === 0) draw(); });
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> النموذج القوي يقدر يحفظ، والنموذج البسيط مش بيقدر يمثل الشكل أصلًا. الحكم مش على أرقام التدريب — الحكم على بيانات ما شافهاش. عشان كده أي رقم دقة من غير مجموعة اختبار منفصلة رقم مش موثوق.',
      '<b>Takeaway:</b> A powerful model can memorise; a simple one cannot even represent the shape. The verdict comes from data it has never seen, not from training numbers. That is why any accuracy without a separate test set is not trustworthy.'));
    st.paint(draw);
    draw();
  }
});
