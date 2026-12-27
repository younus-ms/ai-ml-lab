LAB.define({
  // المحطة 89 — خليط الخبراء: بوابة بتوزّع النقاط على خبراء، كل خبير بيتخصّص في منطقة.
  id: 'mixture-of-experts', num: 89, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="5" r="2"/><path d="M12 7v3"/><path d="M12 10L5 16M12 10l7 6"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="18" r="2"/><circle cx="19" cy="18" r="2"/></svg>',
  title: { ar: 'خليط الخبراء: بوابة وقرار', en: 'Mixture of experts: a gate and a decision' },
  subtitle: { ar: 'تخصّص بدل نموذج واحد كبير', en: 'Specialisation instead of one big model' },
  card: { ar: 'البوابة بتوزّن الخبراء حسب النقطة، وكل خبير بيتدرّب على المناطق اللي بتختاره.', en: 'The gate weights experts per point, and each expert trains on the regions that pick it.' },
  fact: {
    ar: 'الخرج = Σ g_i(x)·خبير_i(x)، والبواية g دالة softmax على logits خطية. التدريب مشترك: الخطأ بيوصل للخبراء بوزن g_i، وللبوابة بوزن الفرق بين الخبراء. النتيجة إن الخبراء بيتوزّعوا على مناطق مختلفة من الفضاء — وده أساس الـMoE في النماذج الكبيرة، اللي بيشغّل جزءًا من الشبكة لكل رمز.',
    en: 'The output is Σ g_i(x)·expert_i(x), where the gate g is a softmax over linear logits. Training is joint: error reaches each expert weighted by g_i and reaches the gate weighted by how much experts disagree. Experts end up covering different regions, which is the basis of MoE in large models, where only part of the network runs per token.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شوف الخريطة — الخبراء بيتقسّموا الفضاء، والبوابة بتختار حسب الموقع.',
    en: '<b>Try this:</b> read the map: experts divide the space and the gate chooses by position.'
  },
  source: { label: 'Jacobs et al., Adaptive Mixtures of Local Experts (Neural Computation, 1991)', url: 'https://ieeexplore.ieee.org/document/6797059' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var nExp = 3, steps = 0;
    var rnd = M.rng(149);
    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    // أربع كتل بترتيب XOR: ما فيش خط واحد يفصلها، لكن كل منطقة ليها خبير
    var data = [], cents = [[1, 1, 1], [-1, -1, 1], [1, -1, 0], [-1, 1, 0]];
    for (var i = 0; i < 320; i++) {
      var cc = cents[i % 4];
      data.push({ x: [cc[0] + M.gauss(rnd) * 0.32, cc[1] + M.gauss(rnd) * 0.32], c: cc[2] });
    }
    // خبراء خطيون + بوابة خطية
    var EW = [], EB = [], GW = [], GB = 0;
    function init() {
      EW = []; EB = [];
      for (var e = 0; e < nExp; e++) { EW.push([M.gauss(rnd) * 0.5, M.gauss(rnd) * 0.5]); EB.push(0); }
      GW = []; for (var g = 0; g < nExp; g++) GW.push([M.gauss(rnd) * 0.3, M.gauss(rnd) * 0.3]);
      GB = 0; steps = 0;
    }
    function gate(x) {
      var z = GW.map(function (w) { return w[0] * x[0] + w[1] * x[1] + GB; });
      return M.softmax(z, 1);
    }
    function expertOut(e, x) { return sig(EW[e][0] * x[0] + EW[e][1] * x[1] + EB[e]); }
    function mix(x) { var g = gate(x), s = 0; for (var e = 0; e < nExp; e++) s += g[e] * expertOut(e, x); return s; }

    var mAcc = api.metric({ label: { ar: 'دقة الخليط', en: 'Mixture accuracy' } });
    var mOne = api.metric({ label: { ar: 'دقة خبير واحد', en: 'Single expert' } });
    var mLoad = api.metric({ label: { ar: 'توزيع الحمل', en: 'Load split' } });
    var mSteps = api.metric({ label: { ar: 'خطوات', en: 'Steps' } });

    api.ui.button(api.panel, { label: { ar: 'درّب 300 خطوة', en: 'Train 300 steps' }, onclick: function () { train(300); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Reset' }, ghost: true, onclick: function () { init(); draw(); } });

    function train(n) {
      for (var t = 0; t < n; t++) {
        var p = data[Math.floor(rnd() * data.length)];
        var g = gate(p.x), outs = [];
        for (var e = 0; e < nExp; e++) outs.push(expertOut(e, p.x));
        var pred = 0;
        for (var e2 = 0; e2 < nExp; e2++) pred += g[e2] * outs[e2];
        var err = pred - p.c;
        // تدرّج الخبراء والبواية
        for (var e3 = 0; e3 < nExp; e3++) {
          var dE = err * g[e3] * outs[e3] * (1 - outs[e3]);
          EW[e3][0] -= 0.6 * dE * p.x[0]; EW[e3][1] -= 0.6 * dE * p.x[1]; EB[e3] -= 0.6 * dE;
        }
        var gd = [];
        for (var e4 = 0; e4 < nExp; e4++) gd.push(err * outs[e4] * g[e4]);
        var mean = gd.reduce(function (a, b) { return a + b; }, 0) / nExp;
        for (var e5 = 0; e5 < nExp; e5++) {
          var dg = (gd[e5] - mean) * 0.6;
          GW[e5][0] -= dg * p.x[0]; GW[e5][1] -= dg * p.x[1];
        }
        steps++;
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var acc = data.filter(function (p) { return (mix(p.x) >= 0.5 ? 1 : 0) === p.c; }).length / data.length;
      var oneAcc = data.filter(function (p) { return (expertOut(0, p.x) >= 0.5 ? 1 : 0) === p.c; }).length / data.length;
      var load = [0, 0, 0];
      data.forEach(function (p) { var g = gate(p.x); var b = 0; for (var e = 1; e < nExp; e++) if (g[e] > g[b]) b = e; load[b]++; });
      mAcc.set(Math.round(acc * 100) + '%'); mOne.set(Math.round(oneAcc * 100) + '%');
      mLoad.set(load.map(function (v) { return Math.round(100 * v / data.length) + '%'; }).join(' / '));
      mSteps.set(String(steps));
      mAcc.tone(acc > 0.85 ? '#5bd97a' : '#f7b23f');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 30, r: 16, t: 26, b: 30 }, xmin: -2, xmax: 2, ymin: -2, ymax: 2 });
      var pal = ['rgba(55,214,194,0.22)', 'rgba(74,168,224,0.22)', 'rgba(247,178,63,0.22)'];
      M.plot.cells(ctx, f, 40, 40, function (x, y) { var g = gate([x, y]); var b = 0; for (var e = 1; e < nExp; e++) if (g[e] > g[b]) b = e; return pal[b]; });
      M.plot.dots(ctx, f, data.map(function (p) { return p.x; }), function (p, i) { return data[i].c ? '#37d6c2' : '#ef6472'; }, 2.6, 0.9);
      M.plot.label(ctx, W - 16, 18, api.t('الخلفية: الخبير الفائز · النقاط: الفئات', 'background: winning expert · dots: classes'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); init(); train(1200);
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الخليط بيقسّم المساحة بين خبراء ببوابة متدرّبة، وده بيسمح بتخصّص بدون تكبير النموذج كله. المشكلة العملية هي الحمل: ممكن البوابة ترسل معظم النقاط لخبير واحد، ولهذا تحتاج موازنة حمل صريحة.',
      '<b>Takeaway:</b> A mixture divides the space among experts through a learned gate, allowing specialisation without enlarging the whole model. The practical problem is load: the gate can send most points to one expert, which is why explicit load balancing is needed.'));
  }
});
