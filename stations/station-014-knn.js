LAB.define({
  // المحطة 14 — الجار الأقرب kNN: مفيش تدريب، القرار بيتاخد وقت السؤال بالتصويت.
  // الحدود مرسومة من تصنيف كل خلية في شبكة، والدقة من تصنيف كل نقطة.
  id: 'knn', num: 14, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="12" r="2.4"/><circle cx="6" cy="7" r="1.7"/><circle cx="18" cy="8" r="1.7"/><circle cx="8" cy="18" r="1.7"/><circle cx="17" cy="17" r="1.7"/></svg>',
  title: { ar: 'kNN: القرار بيتاخد بالسؤال وقت اللزوم', en: 'kNN: the decision is taken when the question is asked' },
  subtitle: { ar: 'تعلّم كسول', en: 'Lazy learning' },
  card: { ar: 'مفيش أوزان تتدرّب: النموذج هو البيانات نفسها، والتصويت من أقرب k جار.', en: 'No weights are trained: the model is the data, and the vote comes from the k nearest neighbours.' },
  fact: {
    ar: 'kNN مش بيتدرّب، بيحتفظ بالبيانات. عند التصنيف بيحسب المسافة لكل نقطة وياخد تصويت أقرب k. k صغير = حد متعرّج وحساس للضجيج (تباين عالي)، k كبير = حد ناعم وميّال للفئة الأغلب (انحياز عالي). ده نفس مقايضة الانحياز/التباين لكن بمفتاح واحد.',
    en: 'kNN does not train; it stores the data. To classify it measures the distance to every point and takes a vote among the k nearest. Small k gives a jagged boundary sensitive to noise (high variance); large k gives a smooth boundary leaning to the majority class (high bias). The same bias–variance trade with one knob.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> k = 1 بعدين k = 25 — شوف الحد بيتنعّم والدقة بتتحرك.',
    en: '<b>Try this:</b> k = 1 then k = 25: the boundary smooths out and accuracy moves.'
  },
  source: { label: 'Cover & Hart, Nearest neighbor pattern classification (IEEE Trans. IT 1967)', url: 'https://doi.org/10.1109/TIT.1967.1053964' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.circles(150, 0.1, M.rng(29));
    var k = 5, probe = { x: 0.1, y: 0.2 };

    var mK = api.metric({ label: { ar: 'عدد الجيران k', en: 'k neighbours' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mVote = api.metric({ label: { ar: 'تصويت الاستعلام', en: 'Probe vote' } });
    var mD = api.metric({ label: { ar: 'أبعد جار مستخدم', en: 'Farthest used' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الجيران k', en: 'Neighbours k' }, min: 1, max: 31, step: 2, value: k,
      oninput: function (v) { k = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'موضع الاستعلام x', en: 'Probe x' }, min: -1, max: 1, step: 0.02, value: probe.x,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { probe.x = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'موضع الاستعلام y', en: 'Probe y' }, min: -1, max: 1, step: 0.02, value: probe.y,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { probe.y = v; draw(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.2, xmax: 1.2, ymin: -1.2, ymax: 1.2, xlabel: 'x', ylabel: 'y' });
      var model = M.knn(pts, k);
      M.plot.cells(ctx, f, 60, 50, function (x, y) {
        return model.predict({ x: x, y: y }) ? 'rgba(239,100,114,0.12)' : 'rgba(74,168,224,0.12)';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.4);
      var nb = model.neighbors(probe, k);
      nb.forEach(function (o) {
        ctx.strokeStyle = 'rgba(247,178,63,0.55)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(f.x(probe.x), f.y(probe.y)); ctx.lineTo(f.x(o.q.x), f.y(o.q.y)); ctx.stroke();
      });
      M.plot.dots(ctx, f, [[probe.x, probe.y]], '#f7b23f', 6);
      var votes = nb.reduce(function (a, o) { a[o.q.c] = (a[o.q.c] || 0) + 1; return a; }, {});
      var acc = M.accuracy(pts, function (p) { return model.predict(p); });
      mK.set(String(k)); mAcc.set(api.fmt(acc * 100, 1), '%'); mAcc.tone(acc > 0.9 ? '#5bd97a' : '#f7b23f');
      mVote.set((votes[1] || 0) + ' / ' + (votes[0] || 0));
      mD.set(api.fmt(Math.sqrt(nb.length ? nb[nb.length - 1].d : 0), 2));
      M.plot.label(ctx, 14, 18, api.t('أصفر = نقطة الاستعلام وجيرانها المختارون', 'amber = the probe and its chosen neighbours'), 'rgba(180,200,220,0.85)');
    }

    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> kNN بيوضّح أن «التعلّم» مش لازم يكون أوزان: البيانات نفسها نموذج. لكن التكلفة عند السؤال (مقارنة بكل نقطة)، والمسافة في أبعاد كثيرة بتفقد معناها — وده حدوده الحقيقية.',
      '<b>Takeaway:</b> kNN shows that learning need not mean weights: the data itself is the model. But the cost sits at query time (a comparison with every point), and distance loses meaning in many dimensions, which is its real limit.'));
  }
});
