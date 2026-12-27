LAB.define({
  // المحطة 78 — تقليل الاستكشاف: ε ثابتة مقابل ε بتقل مع الوقت، وندم مقارن.
  id: 'exploration-decay', num: 78, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 6c6 0 6 12 18 12"/><path d="M3 12h18" opacity=".35"/><path d="M18 3l3 3-3 3" opacity=".7"/></svg>',
  title: { ar: 'تقليل الاستكشاف مع الوقت', en: 'Decaying exploration' },
  subtitle: { ar: 'تعلّم أولًا، ثم استغل', en: 'Learn first, then exploit' },
  card: { ar: 'ε عالية في البداية للاستكشاف، وبعدين بتنزل — الندم بيقل.', en: 'High ε at first for exploration, then falling: regret drops.' },
  fact: {
    ar: 'الاستكشاف الثابت بيكلّف للأبد: كل سحب عشوائي بعد ما عرفت الإجابة هو خسارة. جدول نزول مثل ε_t = ε0 / (1 + t/τ) بيدي استكشافًا كبيرًا في البداية ثم يقترب من الاستغلال. المقارنة هنا بين نفس الذراع ونفس البذرة، والفرق في الندم محسوب لا مُقدَّر.',
    en: 'Fixed exploration costs forever: every random pull after the answer is known is a loss. A schedule such as ε_t = ε0 / (1 + t/τ) explores heavily early and approaches exploitation later. This compares the same arms and the same seed, and the regret difference is computed, not assumed.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ε0 = 0.3 و τ صغيرة (سرعة نزول) — شوف الفرق في الندم.',
    en: '<b>Try this:</b> ε0 = 0.3 with a small τ (fast decay): watch the regret gap.'
  },
  source: { label: 'Sutton & Barto, Reinforcement Learning: An Introduction, ch. 2 (decaying ε)', url: 'http://incompleteideas.net/book/the-book.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var eps0 = 0.3, tau = 80, pulls = 800;
    var means = [0.3, 0.5, 0.65, 0.4];
    var best = Math.max.apply(null, means);
    var mFixed = api.metric({ label: { ar: 'ندم ε ثابتة', en: 'Regret, fixed ε' } });
    var mDecay = api.metric({ label: { ar: 'ندم ε متناقصة', en: 'Regret, decaying ε' } });
    var mGain = api.metric({ label: { ar: 'الفرق', en: 'Difference' } });
    var mEpsEnd = api.metric({ label: { ar: 'ε عند النهاية', en: 'ε at the end' } });

    api.ui.slider(api.panel, { label: { ar: 'ε الابتدائية', en: 'Starting ε' }, min: 0.02, max: 0.6, step: 0.01, value: eps0, digits: 2,
      oninput: function (v) { eps0 = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'τ (سرعة النزول)', en: 'τ (decay speed)' }, min: 10, max: 300, step: 10, value: tau,
      oninput: function (v) { tau = v; run(); } });

    var res;
    function play(decay) {
      var rnd = M.rng(77), counts = M.zeros(means.length), sums = M.zeros(means.length), regret = 0, curve = [];
      for (var t = 0; t < pulls; t++) {
        var e = decay ? eps0 / (1 + t / tau) : eps0;
        var arm;
        if (rnd() < e) arm = Math.floor(rnd() * means.length);
        else {
          var est = sums.map(function (s, i) { return counts[i] ? s / counts[i] : -Infinity; });
          arm = est.indexOf(Math.max.apply(null, est));
        }
        counts[arm]++; sums[arm] += means[arm] + M.gauss(rnd) * 0.25;
        regret += best - means[arm];
        if (t % 8 === 0) curve.push([t, regret]);
      }
      return { regret: regret, curve: curve };
    }
    function run() { var a = play(false), b = play(true); res = { fixed: a, decay: b }; draw(); }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      mFixed.set(res.fixed.regret.toFixed(1)); mDecay.set(res.decay.regret.toFixed(1));
      mGain.set((res.fixed.regret - res.decay.regret).toFixed(1));
      mEpsEnd.set((eps0 / (1 + pulls / tau)).toFixed(3));
      mGain.tone(res.fixed.regret > res.decay.regret ? '#5bd97a' : '#f7b23f');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 18, t: 28, b: 36 }, xmin: 0, xmax: pulls, ymin: 0,
        ymax: Math.max(res.fixed.regret, res.decay.regret) * 1.12, xlabel: api.t('سحبة', 'pull'), ylabel: api.t('ندم', 'regret') });
      M.plot.line(ctx, f, res.fixed.curve, '#4aa8e0', 2);
      M.plot.line(ctx, f, res.decay.curve, '#37d6c2', 2);
      M.plot.label(ctx, W - 18, 22, api.t('أزرق: ε ثابتة · تركوازي: ε متناقصة', 'blue: fixed ε · teal: decaying ε'), 'rgba(170,195,220,0.9)', 'right', 10);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الاستكشاف لازم ينزل مع التعلّم. الجدول البسيط ε/(1+t/τ) بيوفّر معظم الفايدة، والاختيار الحقيقي هو سرعة النزول: بطيء جدًا = خسارة مستمرة، سريع جدًا = بتقفل على تقدير مبكر.',
      '<b>Takeaway:</b> Exploration has to fall as learning proceeds. A simple ε/(1+t/τ) schedule captures most of the gain, and the real choice is decay speed: too slow wastes reward, too fast locks onto an early estimate.'));
  }
});
