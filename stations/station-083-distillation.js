LAB.define({
  // المحطة 83 — التقطير: طالب صغير بيتعلّم من احتمالات المعلّم، مش من الإجابة الصح بس.
  id: 'distillation', num: 83, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M9 3h6v5l3 9a3 3 0 0 1-2.8 4H8.8A3 3 0 0 1 6 17l3-9z"/><path d="M9 11h6" opacity=".5"/></svg>',
  title: { ar: 'التقطير: المعلّم بيعلّم الطالب', en: 'Distillation: a teacher trains a student' },
  subtitle: { ar: 'الإجابات الناعمة تنقل أكثر من الإجابة الصح', en: 'Soft answers carry more than the hard label' },
  card: { ar: 'الطالب بيتعلّم من احتمالات المعلّم الكاملة — فيها معلومات عن كل فئة مش بس الصح.', en: 'The student learns the teacher’s full probabilities, which carry information about every class.' },
  fact: {
    ar: 'الإجابة الصح (one-hot) بتقول «الفئة 1» وخلاص. المعلّم بيقول «0.7 فئة 1 و0.25 فئة 0» — وده بيوضّح للطالب إن النقطة قريبة من الحد. التقطير بيستخدم الاحتمالات الناعمة (مع حرارة T تلطّفها) كهدف للطالب الصغير، فبيوصل لدقة أعلى من التدريب على الإجابات الصح بنفس الحجم.',
    en: 'A hard label says “class 1” and stops. The teacher says “0.7 class 1, 0.25 class 0”, which tells the student the point sits near the boundary. Distillation uses those soft probabilities (softened by temperature T) as the student’s target, so a small student beats the same student trained on hard labels.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شغّل «هدف ناعم» وقارن دقة الطالب بالهدف الصح.',
    en: '<b>Try this:</b> toggle soft targets and compare student accuracy against hard labels.'
  },
  source: { label: 'Hinton, Vinyals & Dean, Distilling the Knowledge in a Neural Network (2015)', url: 'https://arxiv.org/abs/1503.02531' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var soft = true, temp = 2.0, epochs = 25;
    var rnd = M.rng(101);
    function gen(n) {
      var a = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, ang = rnd() * Math.PI;
        a.push({ x: [(c ? 0.5 : -0.5) + Math.cos(ang) * 0.45 + M.gauss(rnd) * 0.5, (c ? 0.3 : -0.3) + Math.sin(ang) * 0.45 + M.gauss(rnd) * 0.5], c: c });
      }
      return a;
    }
    var train = gen(360), test = gen(200);
    var teacher = M.MLP([2, 24, 24, 2], { act: 'tanh', out: 'softmax', seed: 3 });
    function trainNet(net, epochs, targetFn, lr) {
      lr = lr == null ? 0.02 : lr;
      for (var e = 0; e < epochs; e++) {
        var order = M.shuffle(train.slice(), rnd);
        order.forEach(function (p) { net.backward(p.x, targetFn(p), lr, 0.5, 0); });
      }
    }
    function onehot(c) { return c ? [0, 1] : [1, 0]; }
    function acc(net) { return test.filter(function (p) { var o = net.predict(p.x); return (o[1] > o[0] ? 1 : 0) === p.c; }).length / test.length; }

    trainNet(teacher, 45, function (p) { return onehot(p.c); }, 0.015);
    var studentHard = M.MLP([2, 6, 2], { act: 'tanh', out: 'softmax', seed: 9 });
    trainNet(studentHard, epochs, function (p) { return onehot(p.c); }, 0.03);
    var studentSoft = M.MLP([2, 6, 2], { act: 'tanh', out: 'softmax', seed: 9 });

    var mT = api.metric({ label: { ar: 'دقة المعلّم', en: 'Teacher accuracy' } });
    var mH = api.metric({ label: { ar: 'طالب (إجابة صح)', en: 'Student (hard)' } });
    var mS = api.metric({ label: { ar: 'طالب (هدف ناعم)', en: 'Student (soft)' } });
    var mP = api.metric({ label: { ar: 'معاملات الطالب/المعلّم', en: 'Student/teacher params' } });

    function rebuild() {
      studentSoft = M.MLP([2, 6, 2], { act: 'tanh', out: 'softmax', seed: 9 });
      var t2 = Math.max(0.2, temp);
      trainNet(studentSoft, epochs, function (p) {
        if (!soft) return onehot(p.c);
        var q = teacher.predict(p.x);
        // تلطيف: p^(1/T) ثم تطبيع
        var a = Math.pow(q[0], 1 / t2), b = Math.pow(q[1], 1 / t2), s = a + b;
        return [a / s, b / s];
      }, 0.03);
      var at = acc(teacher), ah = acc(studentHard), as = acc(studentSoft);
      mT.set(Math.round(at * 100) + '%'); mH.set(Math.round(ah * 100) + '%'); mS.set(Math.round(as * 100) + '%');
      mP.set(studentSoft.paramCount() + ' / ' + teacher.paramCount());
      mS.tone(as >= ah ? '#5bd97a' : '#f7b23f');
      res = { at: at, ah: ah, as: as };
      draw();
    }
    var res;

    api.ui.toggle(api.panel, { label: { ar: 'هدف ناعم من المعلّم', en: 'Soft teacher targets' }, value: true,
      onchange: function (v) { soft = v; rebuild(); } });
    api.ui.slider(api.panel, { label: { ar: 'حرارة التلطيف T', en: 'Soften temperature T' }, min: 0.5, max: 5, step: 0.1, value: temp, digits: 1,
      oninput: function (v) { temp = v; rebuild(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 48, r: 18, t: 28, b: 38 }, xmin: 0, xmax: 3, ymin: 0, ymax: 1, ylabel: api.t('دقة الاختبار', 'test accuracy') });
      var items = [[0.5, res.at, api.t('معلّم كبير', 'big teacher'), '#4aa8e0'],
        [1.5, res.ah, api.t('طالب: إجابة صح', 'student: hard'), '#ef6472'],
        [2.5, res.as, api.t('طالب: هدف ناعم', 'student: soft'), '#37d6c2']];
      items.forEach(function (o) {
        var x = f.x(o[0]);
        ctx.fillStyle = o[3]; ctx.fillRect(x - 34, f.y(o[1]), 68, f.y(0) - f.y(o[1]));
        M.plot.label(ctx, x, f.y(o[1]) - 7, Math.round(o[1] * 100) + '%', '#eaf1fa', 'center', 12, 800);
        M.plot.label(ctx, x, f.box.y1 + 16, o[2], 'rgba(180,200,220,0.9)', 'center', 9);
      });
      M.plot.label(ctx, W - 16, 18, api.t('الطالبان بنفس الحجم وبنفس البذرة', 'both students have the same size and seed'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التقطير بينقل المعرفة اللي في توزيع احتمالات المعلّم، مش الإجابة الصح بس. عشان كده طالب صغير بيتفوّق على نفسه المدربة على الإجابات الصح — وبنفس عدد المعاملات.',
      '<b>Takeaway:</b> Distillation transfers what sits in the teacher’s probability distribution, not just the label. That is why a small student beats the same student trained on hard labels, with the same parameter count.'));
  }
});
