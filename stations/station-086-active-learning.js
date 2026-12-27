LAB.define({
  // المحطة 86 — التعلّم النشط: نفس عدد الملصقات، لكن نختار أي النقاط نوسم.
  id: 'active-learning', num: 86, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="6" cy="7" r="2"/><circle cx="17" cy="6" r="2"/><circle cx="9" cy="17" r="2"/><circle cx="18" cy="16" r="2"/><path d="M8 8l7 7" opacity=".6"/></svg>',
  title: { ar: 'التعلّم النشط: أي نقطة نوسم؟', en: 'Active learning: which point to label?' },
  subtitle: { ar: 'نفس الميزانية، اختيار أفضل', en: 'Same budget, better choices' },
  card: { ar: 'وسم النقاط القريبة من الحد بيعلّم النموذج أكتر من وسم نقاط عشوائية.', en: 'Labelling points near the boundary teaches more than labelling at random.' },
  fact: {
    ar: 'التعلّم النشط بيبدأ بعدد صغير من الملصقات، وكل جولة بيختار النقطة اللي النموذج أقل تأكد منها (أقرب للحد). المنحنى بيقارن دقة النموذج مع نفس عدد الملصقات: اختيار عشوائي مقابل اختيار بعدم التأكد. الفرق هو قيمة الاختيار، والملصقات هي التكلفة الحقيقية.',
    en: 'Active learning starts from a few labels and each round picks the point the model is least sure about (closest to the boundary). The curve compares accuracy at the same label count for random selection against uncertainty selection. The gap is the value of choosing, and labels are the real cost.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> 30 ملصقًا — الفرق بيبان أوضح في البداية، وبيقل مع زيادة الملصقات.',
    en: '<b>Try this:</b> stop at 30 labels: the gap is largest early and shrinks as labels grow.'
  },
  source: { label: 'Settles, Active Learning Literature Survey (2010)', url: 'https://burrsettles.com/pub/settles.activelearning.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var budget = 40, rnd = M.rng(127);
    function gen(n) {
      var a = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, ang = rnd() * Math.PI;
        a.push({
          x: (c ? 0.55 : -0.55) + Math.cos(ang) * 0.5 + M.gauss(rnd) * 0.55,
          y: (c ? 0.3 : -0.3) + Math.sin(ang) * 0.5 + M.gauss(rnd) * 0.55,
          c: c
        });
      }
      return a;
    }
    var pool = gen(300), test = gen(200);
    var mAct = api.metric({ label: { ar: 'دقة (اختيار نشط)', en: 'Accuracy (active)' } });
    var mRand = api.metric({ label: { ar: 'دقة (عشوائي)', en: 'Accuracy (random)' } });
    var mGain = api.metric({ label: { ar: 'الفرق', en: 'Gain' } });
    var mLabels = api.metric({ label: { ar: 'ملصقات مستخدمة', en: 'Labels used' } });

    api.ui.slider(api.panel, { label: { ar: 'ميزانية الملصقات', en: 'Label budget' }, min: 10, max: 200, step: 10, value: budget,
      oninput: function (v) { budget = v; run(); } });

    function acc(model) { return test.filter(function (p) { return model.predict(p) === p.c; }).length / test.length; }

    var res;
    function run() {
      // نشط: نبدأ بـ10 عشوائية ثم نضيف الأقل تأكدًا
      var labeled = M.shuffle(pool.slice(), rnd).slice(0, 4).map(function (p) { return { x: p.x, y: p.y, c: p.c }; });
      var used = [], actCurve = [], randCurve = [];
      var rlabeled = M.shuffle(pool.slice(), rnd).slice(0, 4).map(function (p) { return { x: p.x, y: p.y, c: p.c }; });
      var remaining = pool.filter(function (p) { return labeled.indexOf(p) < 0; });
      var rremaining = pool.filter(function (p) { return rlabeled.indexOf(p) < 0; });
      for (var step = 0; step < budget; step++) {
        var m1 = M.knn(labeled, 3), m2 = M.knn(rlabeled, 3);
        actCurve.push([labeled.length, acc(m1)]);
        randCurve.push([rlabeled.length, acc(m2)]);
        if (!remaining.length || !rremaining.length) break;
        // النقطة الأقل تأكدًا: أبعد مسافة عن أقرب جار من الفئة الأخرى — نستخدم توزيع الأصوات
        var best = null, bestScore = -1;
        remaining.forEach(function (p) {
          var nb = m1.neighbors(p, 6), votes = [0, 0];
          nb.forEach(function (o) { votes[o.q.c]++; });
          var score = 1 - Math.abs(votes[0] - votes[1]) / 6;   // تعادل الأصوات = أعلى عدم تأكد
          if (score > bestScore) { bestScore = score; best = p; }
        });
        labeled.push({ x: best.x, y: best.y, c: best.c });
        remaining.splice(remaining.indexOf(best), 1);
        var rp = rremaining.splice(Math.floor(rnd() * rremaining.length), 1)[0];
        rlabeled.push({ x: rp.x, y: rp.y, c: rp.c });
      }
      res = { act: actCurve, rand: randCurve };
      var a1 = actCurve[actCurve.length - 1][1], a2 = randCurve[randCurve.length - 1][1];
      mAct.set(Math.round(a1 * 100) + '%'); mRand.set(Math.round(a2 * 100) + '%');
      mGain.set(((a1 - a2) * 100).toFixed(1) + ' pt'); mLabels.set(String(budget));
      mAct.tone(a1 >= a2 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var f = M.plot.frame(ctx, W, H, { pad: { l: 48, r: 18, t: 28, b: 38 }, xmin: 4, xmax: budget, ymin: 0.5, ymax: 1,
        xlabel: api.t('عدد الملصقات', 'labels used'), ylabel: api.t('دقة الاختبار', 'test accuracy') });
      M.plot.line(ctx, f, res.rand, '#4aa8e0', 2);
      M.plot.line(ctx, f, res.act, '#37d6c2', 2);
      M.plot.label(ctx, W - 18, 22, api.t('أزرق: اختيار عشوائي · تركوازي: اختيار نشط', 'blue: random · teal: active'), 'rgba(170,195,220,0.9)', 'right', 10);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الاختيار بيشتري دقة بنفس الميزانية، وأكبر فايدة بتبقى في البداية لما الملصقات قليلة. لكن الاختيار بعدم التأكد لوحده ممكن يختار نقاطًا شاذة، فالتنوّع مطلوب — ولهذا الطرق العملية بتخلط عدم التأكد بالتنوّع.',
      '<b>Takeaway:</b> Choosing buys accuracy at the same budget, and the gain is largest early when labels are scarce. Pure uncertainty can chase outliers, though, so diversity matters, which is why practical methods mix the two.'));
  }
});
