LAB.define({
  // المحطة 77 — عامل الخصم: قيمة المكافأة البعيدة، محسوبة بالمعادلة نفسها.
  id: 'discount', num: 77, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 6h6l3 6 3-6h6"/><path d="M12 12v8" opacity=".5"/><path d="M9 20h6"/></svg>',
  title: { ar: 'عامل الخصم: قيمة المستقبل', en: 'Discount factor: the value of later' },
  subtitle: { ar: 'γ اللي بيحدد بُعد النظر', en: 'γ decides how far the agent looks' },
  card: { ar: 'مكافأة بعد 10 خطوات بتساوي γ^10 من قيمتها الآن.', en: 'A reward ten steps away is worth γ^10 of its face value.' },
  fact: {
    ar: 'في سلسلة من الحالات، قيمة الحالة i = γ^(المسافة للهدف) × المكافأة. مع γ = 0.9 المكافأة بعد 10 خطوات بتبقى 0.35 من قيمتها، ومع γ = 0.99 بتبقى 0.90. الخصم مش زينة: بيخلّي القيمة محدودة وبيخلّي الوكيل يفضّل المكافأة القريبة، وده مفيد لو البيئة ممكن تتغيّر أو الحلقة تطول.',
    en: 'On a chain of states, the value of state i is γ^(distance to goal) × reward. At γ = 0.9 a reward ten steps away is worth 0.35 of face value; at γ = 0.99 it is 0.90. Discounting is not decoration: it keeps value bounded and makes the agent prefer nearer reward, which helps when the environment can change or episodes run long.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> γ = 0.5 بعدين 0.99 — شوف قد إيه القيمة بتوصل بعيد.',
    en: '<b>Try this:</b> γ = 0.5 then 0.99: see how far the value reaches.'
  },
  source: { label: 'Sutton & Barto, Reinforcement Learning: An Introduction, ch. 3', url: 'http://incompleteideas.net/book/the-book.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var gamma = 0.9, n = 12, reward = 1;
    var mFar = api.metric({ label: { ar: 'قيمة أبعد حالة', en: 'Value at the far end' } });
    var mReach = api.metric({ label: { ar: 'مدى الوصول (10%+)', en: 'Reach (10%+)' } });
    var mSum = api.metric({ label: { ar: 'مجموع القيم', en: 'Sum of values' } });
    var mG = api.metric({ label: { ar: 'γ', en: 'γ' } });

    api.ui.slider(api.panel, { label: { ar: 'عامل الخصم γ', en: 'Discount γ' }, min: 0.1, max: 0.99, step: 0.01, value: gamma, digits: 2,
      oninput: function (v) { gamma = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'طول السلسلة', en: 'Chain length' }, min: 4, max: 20, step: 1, value: n,
      oninput: function (v) { n = v; draw(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var vals = [];
      for (var i = 0; i < n; i++) vals.push(Math.pow(gamma, n - 1 - i) * reward);
      var reach = 0;
      for (var j = 0; j < n; j++) if (Math.pow(gamma, j) >= 0.1) reach = j + 1;
      mFar.set(vals[0].toFixed(3)); mReach.set(reach + api.t(' خطوة', ' steps'));
      mSum.set(vals.reduce(function (a, b) { return a + b; }, 0).toFixed(2)); mG.set(gamma.toFixed(2));
      mReach.tone(reach >= n - 1 ? '#5bd97a' : reach >= n / 2 ? '#f7b23f' : '#ef6472');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 44, r: 16, t: 26, b: 42 }, xmin: 0, xmax: n, ymin: 0, ymax: 1,
        xlabel: api.t('الحالة (الهدف في آخر السلسلة)', 'state (goal at the end of the chain)'), ylabel: api.t('القيمة', 'value') });
      var slot = (f.box.x1 - f.box.x0) / n;
      for (var k = 0; k < n; k++) {
        var cx = f.box.x0 + slot * (k + 0.5);
        ctx.fillStyle = k === n - 1 ? '#f7b23f' : 'rgba(55,214,194,0.8)';
        ctx.fillRect(cx - slot * 0.32, f.y(vals[k]), slot * 0.64, f.y(0) - f.y(vals[k]));
        if (vals[k] > 0.06) M.plot.label(ctx, cx, f.y(vals[k]) - 5, vals[k].toFixed(2), '#cfdcec', 'center', 8);
      }
      M.plot.label(ctx, W - 16, 18, api.t('الهدف (1.00) في آخر السلسلة', 'goal (1.00) at the end of the chain'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> γ بيحدد بُعد نظر الوكيل. قريب من 1 = بيخطّط لمكافآت بعيدة لكن التعلّم أبطأ وأقل استقرارًا؛ صغير = بياخد أقرب مكافأة ويفوّت الحل الأفضل. اختيار γ قرار هندسي مش تفصيلة.',
      '<b>Takeaway:</b> γ sets how far the agent looks. Near 1 plans for distant reward but learns slower and less stably; small takes the nearest reward and misses the better path. Choosing γ is an engineering decision, not a detail.'));
  }
});
