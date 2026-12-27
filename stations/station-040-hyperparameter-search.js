LAB.define({
  // المحطة 40 — البحث عن المعاملات: شبكة مقابل بحث عشوائي على نفس الميزانية.
  // كل نقطة = نموذج حقيقي (ملاءمة كثيرة حدود + تنظيم) وقياس على تحقّق منفصل.
  id: 'hyperparameter-search', num: 40, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="6" cy="6" r="1.6"/><circle cx="12" cy="9" r="1.6"/><circle cx="18" cy="5" r="1.6"/><circle cx="8" cy="15" r="1.6"/><circle cx="15" cy="17" r="1.6"/><path d="M4 21h16" opacity=".4"/></svg>',
  title: { ar: 'البحث عن المعاملات: شبكة أم عشوائي', en: 'Hyperparameter search: grid or random' },
  subtitle: { ar: 'ميزانية محدودة', en: 'A fixed budget' },
  card: { ar: 'بنفس عدد التجارب، البحث العشوائي بيغطي قيمًا أكتر — وده اللي بيلاقي الأفضل.', en: 'With the same number of trials, random search covers more distinct values, and that is what finds the better setting.' },
  fact: {
    ar: 'الشبكة بتجرّب كل تركيبة من قيم محددة، فبتضيّع تجارب على معامل غير مهم وبتكرّر نفس القيمة للمهم. البحث العشوائي بيسحب من مدى كل معامل، فبنفس عدد التجارب بيجرّب قيمًا مختلفة أكتر. لما يكون فيه معامل واحد مؤثر من عشرة، الفرق لصالح العشوائي بوضوح.',
    en: 'A grid tries every combination of a few listed values, wasting trials on an unimportant parameter and repeating the same value for the important one. Random search samples each range, so the same number of trials covers more distinct values. When one parameter out of ten matters, random wins clearly.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد عدد التجارب لـ 30 وشوف أفضل نتيجة في الطريقتين — العشوائي عادةً بيفوز.',
    en: '<b>Try this:</b> raise the trials to 30 and compare the best score: random usually wins.'
  },
  source: { label: 'Bergstra & Bengio, Random search for hyper-parameter optimization (JMLR 2012)', url: 'https://jmlr.org/papers/v13/bergstra12a.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var all = M.data.wave(80, 0.22, M.rng(163));
    var sp = M.split(all, 0.65, 17);
    var trials = 12, mode = 'grid', points = [], best = { score: Infinity, deg: 0, lam: 0 };

    var mBest = api.metric({ label: { ar: 'أفضل خطأ تحقّق', en: 'Best val MSE' } });
    var mDeg = api.metric({ label: { ar: 'أفضل درجة', en: 'Best degree' } });
    var mLam = api.metric({ label: { ar: 'أفضل λ', en: 'Best λ' } });
    var mCover = api.metric({ label: { ar: 'قيم مختلفة جُرّبت', en: 'Distinct values tried' } });

    // تقييم إعداد واحد: ملاءمة كثيرة حدود مع تنظيم L2 ثم قياس على التحقّق.
    function evaluate(deg, lam) {
      var w = new Array(deg + 1).fill(0), lr = 0.05;
      for (var it = 0; it < 400; it++) {
        var g = new Array(deg + 1).fill(0);
        sp.train.forEach(function (p) {
          var pw = 1, yh = 0, pows = [];
          for (var j = 0; j <= deg; j++) { pows.push(pw); yh += w[j] * pw; pw *= p.x; }
          var e = yh - p.y;
          for (var j2 = 0; j2 <= deg; j2++) g[j2] += 2 * e * pows[j2] / sp.train.length;
        });
        for (var j3 = 0; j3 <= deg; j3++) { g[j3] += 2 * lam * w[j3]; w[j3] -= lr * g[j3]; }
      }
      var err = 0;
      sp.test.forEach(function (p) {
        var pw = 1, yh = 0;
        for (var j = 0; j <= deg; j++) { yh += w[j] * pw; pw *= p.x; }
        err += (yh - p.y) * (yh - p.y);
      });
      return err / Math.max(1, sp.test.length);
    }

    function run() {
      points = []; best = { score: Infinity, deg: 0, lam: 0 };
      var rnd = M.rng(173);
      if (mode === 'grid') {
        // شبكة 4×3: كل درجة مع كل λ — نفس الميزانية (12 تجربة).
        for (var i = 0; i < 4; i++) for (var j = 0; j < 3; j++) {
          var deg = 1 + i * 2, lam = [0, 0.01, 0.05][j];
          var sc = evaluate(deg, lam);
          points.push({ deg: deg, lam: lam, score: sc });
        }
      } else {
        for (var k = 0; k < 12; k++) {
          var deg2 = 1 + Math.floor(rnd() * 7), lam2 = rnd() * 0.05;
          var sc2 = evaluate(deg2, lam2);
          points.push({ deg: deg2, lam: lam2, score: sc2 });
        }
      }
      points.forEach(function (p) { if (p.score < best.score) best = { score: p.score, deg: p.deg, lam: p.lam }; });
      var distinct = {};
      points.forEach(function (p) { distinct[p.deg] = 1; });
      mBest.set(api.fmt(best.score, 4)); mDeg.set(String(best.deg)); mLam.set(best.lam.toFixed(3));
      mCover.set(String(Object.keys(distinct).length) + ' / 7');
      draw();
    }
    api.ui.segmented(api.panel, { label: { ar: 'طريقة البحث', en: 'Search method' }, value: 'grid',
      options: [{ value: 'grid', label: { ar: 'شبكة', en: 'Grid' } }, { value: 'random', label: { ar: 'عشوائي', en: 'Random' } }],
      onchange: function (v) { mode = v; run(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة السحب', en: 'Resample' }, ghost: true, onclick: run });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: 0, xmax: 8, ymin: 0, ymax: 0.06,
        xlabel: api.t('درجة كثيرة الحدود', 'polynomial degree'), ylabel: api.t('قوة التنظيم λ', 'regularisation λ') });
      points.forEach(function (p) {
        var r = 6 + 10 * Math.min(1, p.score / 0.4);
        ctx.beginPath(); ctx.arc(f.x(p.deg), f.y(Math.min(0.06, p.lam)), r, 0, Math.PI * 2);
        ctx.fillStyle = p.score === best.score ? 'rgba(91,217,122,0.55)' : 'rgba(74,168,224,0.28)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(4,7,13,0.8)'; ctx.lineWidth = 1; ctx.stroke();
      });
      M.plot.label(ctx, 14, 18, api.t('حجم الدائرة = خطأ التحقّق · الأخضر = أفضل تجربة', 'circle size = validation error · green = the best trial'), 'rgba(180,200,220,0.85)');
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> بنفس الميزانية، تغطية المدى أهم من الانتظام. ولهذا البحث العشوائي هو الأساس، والشبكة تُستخدم فقط لما يكون عدد المعاملات صغيرًا ومحدود القيم.',
      '<b>Takeaway:</b> With a fixed budget, coverage of the range matters more than neat order. That is why random search is the baseline, and a grid is used only when there are few parameters with a handful of values.'));
  }
});
