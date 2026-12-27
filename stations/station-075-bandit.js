LAB.define({
  // المحطة 75 — ماكينة الحظ: استكشاف مقابل استغلال، والندم محسوب من أفضل ذراع حقيقية.
  id: 'bandit', num: 75, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M5 19V9M10 19V5M15 19v-7M20 19V8"/><path d="M3 21h18" opacity=".4"/></svg>',
  title: { ar: 'الاستكشاف مقابل الاستغلال', en: 'Explore against exploit' },
  subtitle: { ar: 'مسألة الذراع متعددة السحب', en: 'The multi-armed bandit' },
  card: { ar: 'كل ذراع ليها متوسط مكافأة مختلف، وكل سحب بيعلّمك شوية عنها.', en: 'Each arm pays a different mean, and every pull teaches you a little about it.' },
  fact: {
    ar: 'مع ε صغيرة بنسحب الذراع الأفضل حسب تقديرنا معظم الوقت، وباحتمال ε بنجرّب ذراعًا عشوائيًا. الندم = مجموع الفرق بين أفضل مكافأة ممكنة والمكافأة اللي خدناها. استكشاف أكتر بيقلل الندم في البداية (تعلّم أسرع) لكنه بيكلّفك سحبات على أذرع سيئة — والمقايضة دي بتظهر في المنحنى.',
    en: 'With small ε we pull the currently best arm most of the time and a random arm with probability ε. Regret is the summed gap between the best possible reward and what we got. More exploration lowers early regret by learning faster but costs pulls on bad arms, and that trade-off shows in the curve.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ε = 0 (استغلال فقط) ثم 0.1 ثم 0.5 — قارن الندم النهائي.',
    en: '<b>Try this:</b> ε = 0 (exploit only), then 0.1, then 0.5: compare final regret.'
  },
  source: { label: 'Sutton & Barto, Reinforcement Learning: An Introduction, ch. 2', url: 'http://incompleteideas.net/book/the-book.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var eps = 0.1, pulls = 600;
    var trueMeans = [0.25, 0.45, 0.62, 0.35, 0.55];
    var best = Math.max.apply(null, trueMeans);
    var rnd = M.rng(9);
    var mRegret = api.metric({ label: { ar: 'الندم الكلي', en: 'Total regret' } });
    var mBestArm = api.metric({ label: { ar: 'الذراع المختارة أكتر', en: 'Most-pulled arm' } });
    var mPulls = api.metric({ label: { ar: 'سحبات', en: 'Pulls' } });
    var mEps = api.metric({ label: { ar: 'ε', en: 'ε' } });

    api.ui.slider(api.panel, { label: { ar: 'نسبة الاستكشاف ε', en: 'Exploration ε' }, min: 0, max: 0.6, step: 0.01, value: eps, digits: 2,
      oninput: function (v) { eps = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد السحبات', en: 'Pulls' }, min: 100, max: 2000, step: 100, value: pulls,
      oninput: function (v) { pulls = v; run(); } });

    var res;
    function run() {
      var n = trueMeans.length, counts = M.zeros(n), sums = M.zeros(n);
      var curve = [], regret = 0;
      for (var t = 0; t < pulls; t++) {
        var est = sums.map(function (s, i) { return counts[i] ? s / counts[i] : 0; });
        var arm;
        if (rnd() < eps || t < n) arm = t < n ? t : Math.floor(rnd() * n);
        else { var b = 0; for (var i = 1; i < n; i++) if (est[i] > est[b]) b = i; arm = b; }
        var r = trueMeans[arm] + M.gauss(rnd) * 0.25;
        counts[arm]++; sums[arm] += r;
        regret += best - trueMeans[arm];
        if (t % 10 === 0) curve.push([t, regret]);
      }
      var ests = sums.map(function (s, i) { return counts[i] ? s / counts[i] : 0; });
      var most = counts.indexOf(Math.max.apply(null, counts));
      res = { counts: counts, ests: ests, curve: curve, regret: regret };
      mRegret.set(regret.toFixed(1)); mBestArm.set(String(most + 1) + ' (' + counts[most] + ')');
      mPulls.set(String(pulls)); mEps.set(eps.toFixed(2));
      mRegret.tone(regret < 30 ? '#5bd97a' : regret < 90 ? '#f7b23f' : '#ef6472');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      // أعمدة الأذرع: المتوسط الحقيقي مقابل التقدير
      var f = M.plot.frame(ctx, W, H, { pad: { l: 40, r: 16, t: 26, b: 92 }, xmin: 0, xmax: trueMeans.length, ymin: 0, ymax: 0.9,
        ylabel: api.t('متوسط المكافأة', 'mean reward') });
      var n = trueMeans.length, slot = (f.box.x1 - f.box.x0) / n;
      for (var i = 0; i < n; i++) {
        var cx = f.box.x0 + slot * (i + 0.5);
        ctx.fillStyle = 'rgba(74,168,224,0.45)';
        ctx.fillRect(cx - 26, f.y(trueMeans[i]), 22, f.y(0) - f.y(trueMeans[i]));
        ctx.fillStyle = 'rgba(55,214,194,0.85)';
        ctx.fillRect(cx + 4, f.y(res.ests[i]), 22, f.y(0) - f.y(res.ests[i]));
        M.plot.label(ctx, cx, f.box.y1 + 16, api.t('ذراع ', 'arm ') + (i + 1), 'rgba(180,200,220,0.9)', 'center', 10);
        M.plot.label(ctx, cx, f.box.y1 + 32, res.counts[i] + api.t(' سحبة', ' pulls'), 'rgba(150,175,205,0.85)', 'center', 9);
        if (trueMeans[i] === Math.max.apply(null, trueMeans)) M.plot.label(ctx, cx, f.y(trueMeans[i]) - 6, api.t('الأفضل', 'best'), '#f7b23f', 'center', 9, 700);
      }
      M.plot.label(ctx, W - 16, 18, api.t('أزرق: الحقيقي · تركوازي: تقديرنا', 'blue: true · teal: our estimate'), 'rgba(160,185,215,0.85)', 'right', 9);
      // منحنى الندم
      var f2 = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 16, t: H * 0.66, b: 30 }, xmin: 0, xmax: pulls, ymin: 0, ymax: Math.max(20, res.regret * 1.1),
        xlabel: api.t('سحبة', 'pull'), ylabel: api.t('ندم', 'regret') });
      M.plot.line(ctx, f2, res.curve, '#f7b23f', 2);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> استكشاف صفر بيقفل على أول انطباع؛ استكشاف كبير بيضيّع مكافآت. الندم بيكشف المقايضة على طول التجربة، مش بس في النهاية — ولهذا الخوارزميات الأفضل بتقلل الاستكشاف مع الوقت.',
      '<b>Takeaway:</b> Zero exploration locks onto a first impression; heavy exploration wastes reward. Regret shows the trade-off across the whole run, not just at the end, which is why better algorithms reduce exploration over time.'));
  }
});
