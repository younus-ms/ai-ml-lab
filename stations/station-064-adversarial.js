LAB.define({
  // المحطة 64 — الأمثلة العدائية: إزاحة صغيرة في اتجاه التدرّج بتقلب القرار.
  // حساب حقيقي: مشتقة الخسارة بالنسبة للمدخل، ثم خطوة بإشارتها (FGSM).
  id: 'adversarial', num: 64, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="12" r="8.5"/><path d="M12 8v8M8 12h8" opacity=".5"/><path d="M15.5 4.5l4 4"/></svg>',
  title: { ar: 'الأمثلة العدائية', en: 'Adversarial examples' },
  subtitle: { ar: 'تغيير لا يُرى يقلب القرار', en: 'An invisible nudge flips the decision' },
  card: { ar: 'حرّك كل نقطة خطوة صغيرة في اتجاه يزيد الخطأ — الدقة بتنزل بسرعة.', en: 'Move each point a small step in the direction that raises the loss: accuracy collapses.' },
  fact: {
    ar: 'في المصنّف الخطي، مشتقة الخسارة بالنسبة للمدخل هي (p − y)·w. فأسوأ إزاحة بحجم ε هي ε·sign((p − y)·w) — بنحرّك كل بُعد في الاتجاه اللي بيزوّد الخطأ. عشان الإزاحة صغيرة، الصورة بتبان زي ما هي، لكن القرار بيغيّر. الحل: تدريب على أمثلة عدائية، أو تقليل الاعتماد على أبعاد مفردة.',
    en: 'For a linear classifier the loss gradient with respect to the input is (p − y)·w, so the worst nudge of size ε is ε·sign((p − y)·w): every dimension moves in the direction that raises the loss. The shift is small enough to be invisible, yet the decision flips. The fix is adversarial training or reducing reliance on single dimensions.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ε من 0.1 لـ1.2 — شوف النقاط القريبة من الحد بس هي اللي بتتقلب.',
    en: '<b>Try this:</b> ε from 0.1 to 1.2: the points nearest the boundary are the ones that flip.'
  },
  source: { label: 'Goodfellow, Shlens & Szegedy, Explaining and Harnessing Adversarial Examples (ICLR 2015)', url: 'https://arxiv.org/abs/1412.6572' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var eps = 0.5, showShift = true;
    var rnd = M.rng(31);
    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    var pts = [];
    for (var i = 0; i < 90; i++) {
      var y = i % 2;
      pts.push({ x: [(y ? 0.7 : -0.7) + M.gauss(rnd) * 0.55, (y ? 0.45 : -0.45) + M.gauss(rnd) * 0.55], y: y });
    }
    // مصنّف لوجستيكي مدرّب فعليًا
    var w = [0, 0], b = 0;
    for (var ep = 0; ep < 400; ep++) {
      var gw = [0, 0], gb = 0;
      pts.forEach(function (p) {
        var z = w[0] * p.x[0] + w[1] * p.x[1] + b, e = sig(z) - p.y;
        gw[0] += e * p.x[0]; gw[1] += e * p.x[1]; gb += e;
      });
      w[0] -= 0.6 * gw[0] / pts.length; w[1] -= 0.6 * gw[1] / pts.length; b -= 0.6 * gb / pts.length;
    }
    function adv(p, e) {
      var z = w[0] * p.x[0] + w[1] * p.x[1] + b, pr = sig(z);
      var g0 = (pr - p.y) * w[0], g1 = (pr - p.y) * w[1];
      return [p.x[0] + e * Math.sign(g0), p.x[1] + e * Math.sign(g1)];
    }
    function correctAt(p, e) {
      var x = adv(p, e), z = w[0] * x[0] + w[1] * x[1] + b;
      return (sig(z) >= 0.5 ? 1 : 0) === p.y;
    }

    var mClean = api.metric({ label: { ar: 'دقة أصلية', en: 'Clean accuracy' } });
    var mAdv = api.metric({ label: { ar: 'دقة بعد الإزاحة', en: 'Accuracy after shift' } });
    var mFlip = api.metric({ label: { ar: 'نقاط انقلبت', en: 'Points flipped' } });
    var mEps = api.metric({ label: { ar: 'حجم الإزاحة ε', en: 'Shift size ε' } });

    api.ui.slider(api.panel, { label: { ar: 'حجم الإزاحة ε', en: 'Shift size ε' }, min: 0, max: 1.5, step: 0.05, value: eps, digits: 2,
      oninput: function (v) { eps = v; draw(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var clean = pts.filter(function (p) { return correctAt(p, 0); }).length;
      var after = pts.filter(function (p) { return correctAt(p, eps); }).length;
      mClean.set(Math.round(100 * clean / pts.length) + '%');
      mAdv.set(Math.round(100 * after / pts.length) + '%');
      mFlip.set(String(clean - after)); mEps.set(eps.toFixed(2));
      mAdv.tone(after / pts.length > 0.85 ? '#5bd97a' : '#ef6472');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 42, r: 16, t: 26, b: 34 }, xmin: -2.2, xmax: 2.2, ymin: -2.2, ymax: 2.2 });
      M.plot.cells(ctx, f, 46, 46, function (x, y) {
        var z = sig(w[0] * x + w[1] * y + b);
        return z > 0.5 ? 'rgba(74,168,224,0.14)' : 'rgba(239,100,114,0.14)';
      });
      pts.forEach(function (p) {
        var q = adv(p, eps);
        var wasRight = correctAt(p, 0), nowRight = correctAt(p, eps);
        if (showShift && eps > 0) {
          ctx.strokeStyle = nowRight ? 'rgba(120,220,180,0.35)' : 'rgba(239,100,114,0.75)';
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(f.x(p.x[0]), f.y(p.x[1])); ctx.lineTo(f.x(q[0]), f.y(q[1])); ctx.stroke();
        }
        M.plot.dots(ctx, f, [p.x], wasRight ? '#37d6c2' : '#f7b23f', 3.4, 0.35);
        M.plot.dots(ctx, f, [q], nowRight ? '#37d6c2' : '#ef6472', 3.4, 1);
      });
      M.plot.label(ctx, W - 16, 18, api.t('باهت: الأصلية · واضح: بعد الإزاحة', 'faint: original · solid: after shift'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الشبكة بتعتمد على اتجاهات دقيقة، وإزاحة صغيرة في الاتجاه الغلط كافية. الحل مش «تنضيف البيانات» بس، لكن تدريب على أمثلة عدائية أو تقييد حساسية النموذج — والدفاع لازم يُقاس بنفس الهجوم.',
      '<b>Takeaway:</b> The network leans on precise directions, so a small nudge the wrong way is enough. Cleaning data does not fix it; adversarial training or limiting the model’s sensitivity does, and a defence has to be measured with the same attack.'));
  }
});
