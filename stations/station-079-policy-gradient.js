LAB.define({
  // المحطة 79 — تدرّج السياسة (REINFORCE): بنزوّد احتمال الحركة اللي جابت مكافأة أعلى من المتوقع.
  id: 'policy-gradient', num: 79, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 20V4"/><path d="M4 20h16"/><path d="M7 15l4-5 3 3 5-7" /></svg>',
  title: { ar: 'تدرّج السياسة: التعلّم من المكافأة', en: 'Policy gradient: learning from reward' },
  subtitle: { ar: 'REINFORCE بخط أساس', en: 'REINFORCE with a baseline' },
  card: { ar: 'بنحسب لوغاريتم احتمال الحركة اللي اخترناها، ونضربه في المكافأة ناقص المتوقع.', en: 'Take the log-probability of the chosen action, multiplied by reward minus expectation.' },
  fact: {
    ar: 'السياسة هنا توزيع softmax على ثلاث حركات. التحديث: θ ← θ + α·(r − b)·∇log π(a)، و∇log π(a) = onehot(a) − π. خط الأساس b (متوسط المكافأة) مش بيغيّر اتجاه التحديث في المتوسط، لكنه بيقلل التباين جدًا — وشوف الفرق لما تقفله.',
    en: 'The policy is a softmax over three actions. The update is θ ← θ + α·(r − b)·∇log π(a) with ∇log π(a) = onehot(a) − π. The baseline b (mean reward) does not change the expected direction of the update, but it cuts variance sharply, which the toggle makes visible.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اقفل خط الأساس — التعلّم بيبقى أعصى وأبطأ.',
    en: '<b>Try this:</b> turn the baseline off: learning gets noisier and slower.'
  },
  source: { label: 'Williams, Simple Statistical Gradient-Following Algorithms (Machine Learning, 1992)', url: 'https://link.springer.com/article/10.1007/BF00992696' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var means = [0.2, 0.55, 0.35];
    var lr = 0.12, useBase = true;
    var rnd = M.rng(63);
    var theta = [0, 0, 0], base = 0, t = 0;
    var hist = [], rewardHist = [];

    var mBest = api.metric({ label: { ar: 'احتمال أفضل حركة', en: 'Probability of best action' } });
    var mAvg = api.metric({ label: { ar: 'متوسط المكافأة (آخر 100)', en: 'Mean reward (last 100)' } });
    var mBase = api.metric({ label: { ar: 'خط الأساس', en: 'Baseline' } });
    var mSteps = api.metric({ label: { ar: 'خطوات', en: 'Steps' } });

    api.ui.slider(api.panel, { label: { ar: 'معدل التعلّم α', en: 'Learning rate α' }, min: 0.01, max: 0.5, step: 0.01, value: lr, digits: 2,
      oninput: function (v) { lr = v; reset(); } });
    api.ui.toggle(api.panel, { label: { ar: 'خط الأساس', en: 'Baseline' }, value: true, onchange: function (v) { useBase = v; reset(); } });
    api.ui.button(api.panel, { label: { ar: '2000 خطوة', en: '2000 steps' }, onclick: function () { run(2000); } });

    function reset() { theta = [0, 0, 0]; base = 0; t = 0; hist = []; rewardHist = []; run(400); }
    function probs() { return M.softmax(theta, 1); }
    function run(n) {
      for (var i = 0; i < n; i++) {
        var p = probs(), r = rnd(), acc = 0, a = 0;
        for (var k = 0; k < p.length; k++) { acc += p[k]; if (r <= acc) { a = k; break; } }
        var rew = means[a] + M.gauss(rnd) * 0.3;
        var b = useBase ? base : 0;
        for (var j = 0; j < theta.length; j++) theta[j] += lr * (rew - b) * ((j === a ? 1 : 0) - p[j]);
        base += 0.01 * (rew - base);
        t++;
        if (t % 20 === 0) { hist.push([t, probs()[1]]); rewardHist.push([t, rew]); }
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var p = probs();
      mBest.set(Math.round(p[1] * 100) + '%'); mBase.set(useBase ? base.toFixed(2) : api.t('مقفول', 'off')); mSteps.set(String(t));
      var last = rewardHist.slice(-5);
      mAvg.set(last.length ? (last.reduce(function (a, b) { return a + b[1]; }, 0) / last.length).toFixed(2) : '-');

      // أعمدة الاحتمالات
      // الأعمدة في النص العلوي فقط، ومنحنى التعلّم في النص السفلي — بدون تراكب
      var bw = Math.min(70, (W - 120) / 3), baseY = H * 0.46;
      for (var i = 0; i < 3; i++) {
        var x = 40 + i * (bw + 30), h = (baseY - 76) * p[i];
        ctx.fillStyle = i === 1 ? 'rgba(55,214,194,0.85)' : 'rgba(74,168,224,0.55)';
        ctx.fillRect(x, baseY - h, bw, h);
        M.plot.label(ctx, x + bw / 2, baseY + 15, api.t('حركة ', 'action ') + (i + 1), 'rgba(180,200,220,0.9)', 'center', 10);
        M.plot.label(ctx, x + bw / 2, baseY - h - 6, Math.round(p[i] * 100) + '%', '#eaf1fa', 'center', 11, 700);
      }
      M.plot.label(ctx, 40, 22, api.t('السياسة (softmax) · الحركة 2 هي الأفضل', 'policy (softmax) · action 2 is best'), 'rgba(170,195,220,0.9)', 'left', 10);

      // منحنى تعلّم
      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 16, t: H * 0.58, b: 34 }, xmin: 0, xmax: Math.max(200, t), ymin: 0, ymax: 1,
        xlabel: api.t('خطوة', 'step'), ylabel: api.t('π(حركة 2)', 'π(action 2)') });
      M.plot.line(ctx, f, hist, '#f7b23f', 2);
    }
    st.paint(draw); reset();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> تدرّج السياسة بيتعلّم مباشرةً التوزيع اللي بيولّد الحركة، وده بيسمح بسياسات عشوائية — مفيد لما الإجراءات متعددة أو متصلة. خط الأساس بيقلل التباين من غير ما يغيّر الاتجاه، ولهذا كل تنفيذ عملي بيستخدمه.',
      '<b>Takeaway:</b> Policy gradient learns the distribution that produces actions, which allows stochastic policies, useful when actions are many or continuous. A baseline cuts variance without changing the direction, which is why every practical implementation uses one.'));
  }
});
