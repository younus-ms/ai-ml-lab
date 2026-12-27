LAB.define({
  // المحطة 84 — التعلّم الاتحادي: كل عميل بيدرّب محليًا، والسيرفر بيجمع المتوسطات.
  // البيانات لا تخرج من العميل؛ هنا بنحاكي ده بتدريب محلي حقيقي ومتوسط أوزان.
  id: 'federated', num: 84, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="12" r="2.6"/><circle cx="4" cy="6" r="2"/><circle cx="20" cy="6" r="2"/><circle cx="4" cy="18" r="2"/><circle cx="20" cy="18" r="2"/><path d="M6 7l4 3M18 7l-4 3M6 17l4-3M18 17l-4-3"/></svg>',
  title: { ar: 'التعلّم الاتحادي: تدريب بلا جمع البيانات', en: 'Federated learning: train without collecting data' },
  subtitle: { ar: 'متوسط الأوزان بدل متوسط البيانات', en: 'Average weights, not data' },
  card: { ar: 'كل عميل بيدرّب على بياناته، والسيرفر بيجمع الأوزان ويوزّعها من جديد.', en: 'Each client trains on its own data; the server averages the weights and sends them back.' },
  fact: {
    ar: 'في كل جولة: السيرفر بيبعت الأوزان الحالية للعملاء، كل عميل بيدرّب محليًا على بياناته، والسيرفر بيجمع الأوزان بمتوسط مرجّح بعدد العينات. البيانات نفسها ما بتتحركش. الثمن: بيانات العملاء غير متجانسة (non-IID)، فالمتوسط ممكن ينجرف — وشوف الفرق عن التدريب المركزي بنفس عدد الخطوات.',
    en: 'Each round the server sends the current weights to clients, each client trains locally, and the server averages the weights weighted by sample count. The data itself never moves. The price is that client data is non-IID, so the average can drift, which the comparison against centralised training at the same step count makes visible.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> 12 عميل ثم 3 — مع عملاء أقل وغير متجانسين، الفجوة عن المركزي بتكبر.',
    en: '<b>Try this:</b> 12 clients then 3: with fewer, less homogeneous clients the gap to centralised grows.'
  },
  source: { label: 'McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data (AISTATS 2017)', url: 'https://arxiv.org/abs/1602.05629' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var nClients = 6, localEpochs = 3, rounds = 20, skew = 1;
    var rnd = M.rng(107);
    function gen(n, shift) {
      var a = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, ang = rnd() * Math.PI;
        a.push({ x: [(c ? 0.5 : -0.5) + Math.cos(ang) * 0.5 + M.gauss(rnd) * 0.45 + shift, (c ? 0.3 : -0.3) + Math.sin(ang) * 0.5 + M.gauss(rnd) * 0.45], c: c });
      }
      return a;
    }
    var test = gen(200, 0);
    var clients = [];
    function makeClients() {
      clients = [];
      for (var k = 0; k < nClients; k++) {
        // كل عميل عنده انزياح مختلف في المدخلات (non-IID حقيقي)
        clients.push({ data: gen(60, (k / Math.max(1, nClients - 1) - 0.5) * 1.6 * skew) });
      }
    }
    function copyW(net) { return { W: net.W.map(function (m) { return m.map(function (r) { return r.slice(); }); }), B: net.B.map(function (b) { return b.slice(); }) }; }
    function pasteW(net, src) {
      for (var l = 0; l < net.W.length; l++) {
        for (var i = 0; i < net.W[l].length; i++) { for (var j = 0; j < net.W[l][i].length; j++) net.W[l][i][j] = src.W[l][i][j]; net.B[l][i] = src.B[l][i]; }
      }
    }
    function onehot(c) { return c ? [0, 1] : [1, 0]; }
    function acc(net) { return test.filter(function (p) { var o = net.predict(p.x); return (o[1] > o[0] ? 1 : 0) === p.c; }).length / test.length; }

    var mFed = api.metric({ label: { ar: 'دقة اتحادية', en: 'Federated accuracy' } });
    var mCent = api.metric({ label: { ar: 'دقة مركزية', en: 'Centralised accuracy' } });
    var mGap = api.metric({ label: { ar: 'الفجوة', en: 'Gap' } });
    var mComm = api.metric({ label: { ar: 'أوزان اتبعتت', en: 'Weights transferred' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد العملاء', en: 'Clients' }, min: 2, max: 12, step: 1, value: nClients,
      oninput: function (v) { nClients = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'جولات', en: 'Rounds' }, min: 5, max: 40, step: 1, value: rounds,
      oninput: function (v) { rounds = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'حِدّة عدم التجانس', en: 'Heterogeneity' }, min: 0, max: 2, step: 0.1, value: skew, digits: 1,
      oninput: function (v) { skew = v; run(); } });

    var res;
    function run() {
      makeClients();
      var global = M.MLP([2, 8, 2], { act: 'tanh', out: 'softmax', seed: 13 });
      var central = M.MLP([2, 8, 2], { act: 'tanh', out: 'softmax', seed: 13 });
      var allData = [];
      clients.forEach(function (c) { allData = allData.concat(c.data); });
      var fedCurve = [], centCurve = [], transferred = 0;
      for (var r = 0; r < rounds; r++) {
        // تدريب اتحادي
        var accW = null, totalN = 0;
        clients.forEach(function (c) {
          var local = M.MLP([2, 8, 2], { act: 'tanh', out: 'softmax', seed: 13 });
          pasteW(local, copyW(global));
          for (var e = 0; e < localEpochs; e++) M.shuffle(c.data.slice(), rnd).forEach(function (p) { local.backward(p.x, onehot(p.c), 0.03, 0.7, 0); });
          var w = copyW(local);
          if (!accW) accW = { W: w.W.map(function (m) { return m.map(function (row) { return row.map(function () { return 0; }); }); }), B: w.B.map(function (b) { return b.map(function () { return 0; }); }) };
          for (var l = 0; l < w.W.length; l++) for (var i = 0; i < w.W[l].length; i++) {
            for (var j = 0; j < w.W[l][i].length; j++) accW.W[l][i][j] += w.W[l][i][j] * c.data.length;
            accW.B[l][i] += w.B[l][i] * c.data.length;
          }
          totalN += c.data.length;
          transferred += local.paramCount();
        });
        for (var l2 = 0; l2 < accW.W.length; l2++) for (var i2 = 0; i2 < accW.W[l2].length; i2++) {
          for (var j2 = 0; j2 < accW.W[l2][i2].length; j2++) accW.W[l2][i2][j2] /= totalN;
          accW.B[l2][i2] /= totalN;
        }
        pasteW(global, accW);
        // تدريب مركزي بنفس عدد الخطوات الكلية
        // تدريب مركزي بنفس عدد الخطوات، بدفعات صغيرة حتى لا يتأرجح المنحنى
        var steps = clients.length * localEpochs * 6;
        for (var s = 0; s < steps; s++) {
          var batch = [];
          for (var b = 0; b < 6; b++) batch.push(allData[Math.floor(rnd() * allData.length)]);
          batch.forEach(function (p) { central.backward(p.x, onehot(p.c), 0.02, 0.7, 0); });
        }
        fedCurve.push([r + 1, acc(global)]); centCurve.push([r + 1, acc(central)]);
      }
      var af = fedCurve[fedCurve.length - 1][1], ac = centCurve[centCurve.length - 1][1];
      mFed.set(Math.round(af * 100) + '%'); mCent.set(Math.round(ac * 100) + '%');
      mGap.set(((ac - af) * 100).toFixed(1) + ' pt'); mComm.set(String(transferred));
      mFed.tone(ac - af < 0.05 ? '#5bd97a' : '#f7b23f');
      res = { fed: fedCurve, cent: centCurve };
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 48, r: 18, t: 28, b: 38 }, xmin: 1, xmax: rounds, ymin: 0.4, ymax: 1,
        xlabel: api.t('جولة', 'round'), ylabel: api.t('دقة الاختبار', 'test accuracy') });
      M.plot.line(ctx, f, res.cent, '#4aa8e0', 2);
      M.plot.line(ctx, f, res.fed, '#37d6c2', 2);
      M.plot.label(ctx, W - 18, 22, api.t('أزرق: تدريب مركزي · تركوازي: اتحادي', 'blue: centralised · teal: federated'), 'rgba(170,195,220,0.9)', 'right', 10);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التعلّم الاتحادي بيقرّب من المركزي لما بيانات العملاء متشابهة، وبيقل عنه لما تكون مختلفة بشدة — لأن متوسط الأوزان مش متوسط نماذج مدرّبة على نفس التوزيع. الفايدة إن البيانات ما بتتحركش، والثمن عدم تجانس وتكلفة اتصال.',
      '<b>Takeaway:</b> Federated learning approaches centralised training when client data looks alike and falls behind when it differs sharply, because averaging weights is not averaging models trained on one distribution. The gain is that data never moves; the price is heterogeneity and communication.'));
  }
});
