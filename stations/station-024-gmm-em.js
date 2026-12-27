LAB.define({
  // المحطة 24 — خليط جاوس و EM: كل خطوة E تحسب مسؤولية كل نقطة عن كل مكوّن،
  // وخطوة M تحدّث المتوسطات والتباينات والأوزان. الأرقام من البيانات نفسها.
  id: 'gmm-em', num: 24, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 19c2 0 3-9 6-9s4 9 6 9 4-6 6-6"/><path d="M3 19c2 0 3-5 6-5s4 5 6 5 4-3 6-3" opacity=".5"/></svg>',
  title: { ar: 'EM وخليط الجاوس: كل نقطة بتنتمي بنسبة', en: 'EM and Gaussian mixtures: every point belongs by a share' },
  subtitle: { ar: 'تجميع احتمالي', en: 'Probabilistic clustering' },
  card: { ar: 'مش «نقطة من المجموعة 1» — كل نقطة لها نسبة انتماء لكل مكوّن.', en: 'Not “a point of cluster 1”: every point carries a share in each component.' },
  fact: {
    ar: 'خليط الجاوس بيفترض أن البيانات جاية من عدة توزيعات طبيعية بأوزان مختلفة. خطوة E بتحسب مسؤولية كل مكوّن عن كل نقطة: γ_ik ∝ π_k·N(x_i|μ_k,σ_k). خطوة M بتعيد تقدير الأوزان والمتوسطات والتباينات من هذه المسؤوليات. لوغاريتم الإمكان بيزيد في كل تكرار (أو يثبت).',
    en: 'A Gaussian mixture assumes the data came from several normal distributions with different weights. The E step computes each component’s responsibility for each point: γ_ik ∝ π_k·N(x_i|μ_k,σ_k). The M step re-estimates the weights, means and variances from those responsibilities. The log-likelihood rises at every iteration, or stops.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> قرّب المكوّنين من بعض — التباين بيكبر والمسؤوليات بتختلط.',
    en: '<b>Try this:</b> move the two components closer: variance grows and the responsibilities blur.'
  },
  source: { label: 'Dempster, Laird & Rubin, Maximum likelihood from incomplete data via the EM algorithm (1977)', url: 'https://doi.org/10.1111/j.2517-6161.1977.tb01600.x' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.5 });
    var sep = 1.6, data = [], params = [], ll = [], iters = 0;

    var mLL = api.metric({ label: { ar: 'لوغاريتم الإمكان', en: 'Log-likelihood' } });
    var mIt = api.metric({ label: { ar: 'التكرارات', en: 'Iterations' } });
    var mMu = api.metric({ label: { ar: 'المتوسطان', en: 'The two means' } });
    var mW = api.metric({ label: { ar: 'الأوزان', en: 'Mixing weights' } });

    function makeData() {
      var rnd = M.rng(57); data = [];
      for (var i = 0; i < 260; i++) {
        var c = rnd() < 0.4 ? 0 : 1;
        data.push({ v: (c ? sep : 0) + M.gauss(rnd) * 0.45, c: c });
      }
      params = [{ mu: 0.2, sd: 0.6, w: 0.5 }, { mu: 1.1, sd: 0.6, w: 0.5 }];
      ll = []; iters = 0;
    }
    api.ui.slider(api.panel, { label: { ar: 'تباعد المكوّنين', en: 'Component separation' }, min: 0.4, max: 3, step: 0.05, value: sep,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { sep = v; makeData(); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة التهيئة', en: 'Restart EM' }, ghost: true, onclick: makeData });

    function pdf(x, mu, sd) { return Math.exp(-Math.pow(x - mu, 2) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI)); }

    function emStep() {
      // خطوة E: مسؤولية كل مكوّن عن كل نقطة (مع تطبيع).
      var resp = data.map(function (p) {
        var a = params[0].w * pdf(p.v, params[0].mu, params[0].sd);
        var b = params[1].w * pdf(p.v, params[1].mu, params[1].sd);
        var s = a + b + 1e-12;
        return [a / s, b / s];
      });
      // خطوة M: تحديث كل معامل من المسؤوليات.
      params = params.map(function (q, k) {
        var nk = 0, sum = 0;
        data.forEach(function (p, i) { nk += resp[i][k]; sum += resp[i][k] * p.v; });
        var mu = sum / (nk || 1), varSum = 0;
        data.forEach(function (p, i) { varSum += resp[i][k] * Math.pow(p.v - mu, 2); });
        return { mu: mu, sd: Math.sqrt(Math.max(1e-4, varSum / (nk || 1))), w: nk / data.length };
      });
      // لوغاريتم الإمكان بعد التحديث
      var L = 0;
      data.forEach(function (p) {
        L += Math.log(Math.max(1e-12, params[0].w * pdf(p.v, params[0].mu, params[0].sd) + params[1].w * pdf(p.v, params[1].mu, params[1].sd)));
      });
      ll.push(L / data.length); iters++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var lo = -1.5, hi = Math.max(3.2, sep + 1.2);
      var f = M.plot.frame(ctx, W * 0.6, H, { pad: { l: 30, r: 14, t: 22, b: 30 }, xmin: lo, xmax: hi, ymin: 0, ymax: 1.1,
        xlabel: api.t('القيمة', 'value'), ylabel: api.t('الكثافة', 'density') });
      // النقاط كخطوط رأسية على الأرض
      data.forEach(function (p) {
        ctx.strokeStyle = p.c ? 'rgba(239,100,114,0.35)' : 'rgba(74,168,224,0.35)';
        ctx.beginPath(); ctx.moveTo(f.x(p.v), f.y(0)); ctx.lineTo(f.x(p.v), f.y(0) + 12); ctx.stroke();
      });
      // المنحنيات المقدّرة
      params.forEach(function (q, k) {
        var curve = [];
        for (var i = 0; i <= 160; i++) {
          var x = lo + (hi - lo) * i / 160;
          curve.push([x, q.w * pdf(x, q.mu, q.sd)]);
        }
        M.plot.line(ctx, f, curve, k ? '#ef6472' : '#4aa8e0', 2.4);
        M.plot.line(ctx, f, [[q.mu, 0], [q.mu, q.w * pdf(q.mu, q.mu, q.sd)]], k ? 'rgba(239,100,114,0.5)' : 'rgba(74,168,224,0.5)', 1, [4, 4]);
      });
      M.plot.label(ctx, 12, 16, api.t('الخطوط = كثافة كل مكوّن × وزنه', 'curves = each component’s density times its weight'), 'rgba(180,200,220,0.85)');
      // منحنى الإمكان
      ctx.save(); ctx.translate(W * 0.62, 0);
      var f2 = M.plot.frame(ctx, W * 0.36, H, { pad: { l: 34, r: 12, t: 22, b: 28 }, xmin: 0, xmax: Math.max(6, iters),
        ymin: Math.min.apply(null, ll.concat([0])), ymax: Math.max.apply(null, ll.concat([-1])), xlabel: api.t('تكرار', 'iteration'), ylabel: 'log L' });
      M.plot.line(ctx, f2, ll.map(function (v, i) { return [i + 1, v]; }), '#37d6c2', 2);
      M.plot.label(ctx, 34, 14, api.t('الإمكان بيزيد كل خطوة', 'likelihood rises each step'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mLL.set(ll.length ? api.fmt(ll[ll.length - 1], 3) : '—');
      mIt.set(String(iters));
      mMu.set(params[0].mu.toFixed(2) + ' / ' + params[1].mu.toFixed(2));
      mW.set(params[0].w.toFixed(2) + ' / ' + params[1].w.toFixed(2));
    }

    api.anim(function () { if (iters < 40) { emStep(); emStep(); } draw(); });
    st.paint(draw); makeData(); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> EM بيبدّل بين «مين المسؤول عن النقطة» و«حدّث المعاملات»، وده بيخلّي الإمكان يزيد. النتيجة أنعم من k-means: تباين لكل مكوّن ووزن لكل مكوّن، وانتماء جزئي بدل قرار حاد.',
      '<b>Takeaway:</b> EM alternates between “who is responsible for this point” and “update the parameters”, which pushes the likelihood up. The result is softer than k-means: a variance and a weight per component, and partial membership instead of a hard decision.'));
  }
});
