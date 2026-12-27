LAB.define({
  // المحطة 29 — دوال التنشيط: نفس الشبكة بأربع دوال، وتدريب حقيقي لكل واحدة.
  // المنحنيات مرسومة من الدالة نفسها، والدقة من تدريب منفصل.
  id: 'activations', num: 29, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 18h6c2 0 3-12 5-12h7"/><path d="M3 12h18" opacity=".35"/></svg>',
  title: { ar: 'دوال التنشيط: ليه الشكل مهم', en: 'Activation functions: why the shape matters' },
  subtitle: { ar: 'اللاخطية', en: 'Non-linearity' },
  card: { ar: 'بدون لاخطية الشبكة كلها خط واحد؛ وكل دالة ليها شكل ومشتقة مختلفة.', en: 'Without non-linearity the whole network is one line; each function brings a different shape and derivative.' },
  fact: {
    ar: 'الدالة اللاخطية هي اللي بتدّي الشبكة قدرتها. ReLU (max(0,z)) مشتقّتها 0 أو 1 فالتدرّج بيمرّ بسهولة، لكن الخلايا السالبة بتقف. tanh محدودة وتشتقّتها صغيرة عند الأطراف. سيجمويد مشابهة لكن أبطأ. بدون أي لاخطية، تركيب طبقات خطية = طبقة خطية واحدة.',
    en: 'The non-linear function is where the network’s power comes from. ReLU has derivative 0 or 1, so gradients pass easily, but negative units switch off. tanh is bounded with small derivatives at the edges; sigmoid is similar but slower. Without any non-linearity, stacked linear layers collapse into one linear layer.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اختار «خطي» وشوف الدقة بتنزل لحوالين 50% — الشبكة بقت خطًّا واحدًا.',
    en: '<b>Try this:</b> pick “linear” and watch accuracy collapse toward 50%: the network became one line.'
  },
  source: { label: 'Glorot, Bordes & Bengio, Deep sparse rectifier networks (AISTATS 2011)', url: 'https://proceedings.mlr.press/v15/glorot11a.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.52 });
    var pts = M.data.circles(150, 0.09, M.rng(53));
    var kinds = ['relu', 'tanh', 'sigmoid', 'linear'];
    var names = { relu: 'ReLU', tanh: 'tanh', sigmoid: 'sigmoid', linear: 'linear' };
    var nets = {}, epoch = 0;
    kinds.forEach(function (k, i) {
      nets[k] = { net: M.MLP([2, 10, 2], { act: k, seed: 60 + i }), acc: 0, loss: 0 };
    });
    var focus = 'relu';

    var mAcc = api.metric({ label: { ar: 'دقة المختارة', en: 'Selected accuracy' } });
    var mAll = api.metric({ label: { ar: 'كل الدقات', en: 'All accuracies' } });
    var mEp = api.metric({ label: { ar: 'الدورة', en: 'Epoch' } });
    var mSlope = api.metric({ label: { ar: 'المشتقة عند 0', en: 'Derivative at 0' } });

    api.ui.segmented(api.panel, { label: { ar: 'الدالة', en: 'Activation' }, value: 'relu',
      options: kinds.map(function (k) { return { value: k, label: { ar: names[k], en: names[k] } }; }),
      onchange: function (v) { focus = v; draw(); } });

    function train() {
      kinds.forEach(function (k) {
        var loss = 0;
        pts.forEach(function (p) { loss += nets[k].net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], 0.06, 0.9); });
        nets[k].loss = loss / pts.length;
        nets[k].acc = M.accuracy(pts, function (p) { var o = nets[k].net.forward([p.x, p.y]); return o[1] > o[0] ? 1 : 0; });
      });
      epoch++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // المنحنيات الأربعة
      var f = M.plot.frame(ctx, W * 0.52, H, { xmin: -3, xmax: 3, ymin: -1.3, ymax: 3.2, xlabel: 'z', ylabel: 'f(z)' });
      var cols = { relu: '#37d6c2', tanh: '#f7b23f', sigmoid: '#9a8cf8', linear: '#93a6c2' };
      kinds.forEach(function (k) {
        var curve = [];
        for (var i = 0; i <= 120; i++) {
          var z = -3 + 6 * i / 120;
          var v = k === 'relu' ? Math.max(0, z) : k === 'tanh' ? Math.tanh(z) : k === 'sigmoid' ? 1 / (1 + Math.exp(-z)) : z;
          curve.push([z, v]);
        }
        M.plot.line(ctx, f, curve, cols[k], k === focus ? 2.8 : 1.4);
      });
      M.plot.label(ctx, 14, 18, api.t('الخط السميك = الدالة المختارة', 'thick line = the selected function'), 'rgba(180,200,220,0.85)');
      // أعمدة الدقة لكل دالة
      ctx.save(); ctx.translate(W * 0.54, 0);
      var f2 = M.plot.frame(ctx, W * 0.46, H, { pad: { l: 28, r: 14, t: 30, b: 30 }, xmin: 0, xmax: 4, ymin: 0, ymax: 1, grid: false });
      kinds.forEach(function (k, i) {
        var x0 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.22) / 4;
        var x1 = f2.box.x0 + (f2.box.x1 - f2.box.x0) * (i + 0.78) / 4;
        ctx.fillStyle = cols[k];
        ctx.fillRect(x0, f2.y(nets[k].acc), x1 - x0, f2.y(0) - f2.y(nets[k].acc));
        M.plot.label(ctx, (x0 + x1) / 2, f2.y(nets[k].acc) - 5, Math.round(nets[k].acc * 100) + '', '#eaf1fa', 'center', 10.5, 700);
        M.plot.label(ctx, (x0 + x1) / 2, f2.box.y1 + 15, names[k], 'rgba(180,200,220,0.9)', 'center', 9.5);
      });
      M.plot.label(ctx, 28, 16, api.t('دقة كل دالة على نفس البيانات', 'accuracy of each function on the same data'), 'rgba(180,200,220,0.85)');
      ctx.restore();
      mAcc.set(api.fmt(nets[focus].acc * 100, 1), '%');
      mAll.set(kinds.map(function (k) { return Math.round(nets[k].acc * 100); }).join('/'));
      mEp.set(String(epoch));
      mSlope.set(focus === 'relu' ? '0 / 1' : focus === 'tanh' ? '1.00' : focus === 'sigmoid' ? '0.25' : '1.00');
    }

    api.anim(function () { if (epoch < 250) { train(); train(); } draw(); });
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الشكل بيحدّد سلوك التدرّج. ReLU بيسرّع التدريب لأنه مشبَع في جهة واحدة فقط، وده سبب انتشاره. الخطي بيلغي فائدة العمق تمامًا — وده أهم درس في المحطة.',
      '<b>Takeaway:</b> The shape sets the gradient’s behaviour. ReLU trains fast because it saturates on one side only, which is why it spread. A linear activation throws away the point of depth entirely, the most important lesson here.'));
  }
});
