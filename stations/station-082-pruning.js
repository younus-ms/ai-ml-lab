LAB.define({
  // المحطة 82 — التشذيب: عمق الشجرة ومتى يبدأ الحفظ بدل التعلّم.
  id: 'pruning', num: 82, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M6 4v6M6 10l-3 4M6 10l3 4M14 4v4M14 8l4 3M14 8l-3 3"/><path d="M3 18h18" opacity=".4"/></svg>',
  title: { ar: 'التشذيب: عمق الشجرة', en: 'Pruning: how deep a tree' },
  subtitle: { ar: 'نقطة يبدأ عندها الحفظ', en: 'Where memorisation starts' },
  card: { ar: 'كل ما الشجرة تعمّق، دقة التدريب بتطلع — ودقة الاختبار بتبدأ تنزل.', en: 'The deeper the tree, the higher training accuracy, until test accuracy turns down.' },
  fact: {
    ar: 'الشجرة العميقة بتقسّم الفضاء لخلايا صغيرة، وفي النهاية كل نقطة تدريب بتبقى لوحدها. دقة التدريب بتوصل 100% بينما دقة الاختبار بتنزل — الفرق بينهم هو الإفراط في التعلّم. التشذيب (أو تحديد العمق) بيوقف التقسيم عند حد أدنى لحجم الورقة أو أقصى للعمق.',
    en: 'A deep tree splits the space into tiny cells until each training point sits alone. Training accuracy reaches 100% while test accuracy falls, and the gap is overfitting. Pruning (or a depth limit) stops splitting at a minimum leaf size or a maximum depth.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك العمق من 1 لـ10 — شوف وين دقة الاختبار بتبدأ تنزل.',
    en: '<b>Try this:</b> move depth from 1 to 10 and find where test accuracy turns down.'
  },
  source: { label: 'Breiman et al., Classification and Regression Trees (1984)', url: 'https://www.routledge.com/Classification-and-Regression-Trees/Breiman-Friedman-Olshen-Stone/p/book/9780412048418' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var depth = 6, minLeaf = 1;
    var rnd = M.rng(91);
    var train = [], test = [];
    for (var i = 0; i < 240; i++) {
      var c = rnd() < 0.5 ? 1 : 0;
      train.push({ x: (c ? 0.8 : -0.8) + M.gauss(rnd) * 0.9, y: (c ? 0.5 : -0.5) + M.gauss(rnd) * 0.9, c: c });
    }
    for (var j = 0; j < 200; j++) {
      var c2 = rnd() < 0.5 ? 1 : 0;
      test.push({ x: (c2 ? 0.8 : -0.8) + M.gauss(rnd) * 0.9, y: (c2 ? 0.5 : -0.5) + M.gauss(rnd) * 0.9, c: c2 });
    }
    var mTr = api.metric({ label: { ar: 'دقة التدريب', en: 'Train accuracy' } });
    var mTe = api.metric({ label: { ar: 'دقة الاختبار', en: 'Test accuracy' } });
    var mGap = api.metric({ label: { ar: 'الفجوة', en: 'Gap' } });
    var mLeaves = api.metric({ label: { ar: 'أوراق', en: 'Leaves' } });

    api.ui.slider(api.panel, { label: { ar: 'أقصى عمق', en: 'Max depth' }, min: 1, max: 10, step: 1, value: depth,
      oninput: function (v) { depth = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'أقل عدد نقاط في الورقة', en: 'Min points per leaf' }, min: 1, max: 20, step: 1, value: minLeaf,
      oninput: function (v) { minLeaf = v; draw(); } });

    function leaves(node) { return node.leaf ? 1 : leaves(node.L) + leaves(node.R); }
    function acc(model, set) { return set.filter(function (p) { return model.predict(p) === p.c; }).length / set.length; }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var model = M.tree(train, { maxDepth: depth, minLeaf: minLeaf });
      var tr = acc(model, train), te = acc(model, test);
      mTr.set(Math.round(tr * 100) + '%'); mTe.set(Math.round(te * 100) + '%');
      mGap.set(((tr - te) * 100).toFixed(0) + ' pt'); mLeaves.set(String(leaves(model.root)));
      mGap.tone(tr - te < 0.08 ? '#5bd97a' : tr - te < 0.2 ? '#f7b23f' : '#ef6472');

      // منحنى الدقة مقابل العمق
      var trC = [], teC = [];
      for (var d = 1; d <= 10; d++) {
        var m = M.tree(train, { maxDepth: d, minLeaf: minLeaf });
        trC.push([d, acc(m, train)]); teC.push([d, acc(m, test)]);
      }
      var f = M.plot.frame(ctx, W, H, { pad: { l: 48, r: 18, t: 28, b: 38 }, xmin: 1, xmax: 10, ymin: 0.5, ymax: 1,
        xlabel: api.t('أقصى عمق', 'max depth'), ylabel: api.t('دقة', 'accuracy') });
      M.plot.line(ctx, f, trC, '#4aa8e0', 2);
      M.plot.line(ctx, f, teC, '#37d6c2', 2);
      M.plot.dots(ctx, f, [[depth, te]], '#f7b23f', 5);
      M.plot.label(ctx, W - 18, 22, api.t('أزرق: تدريب · تركوازي: اختبار · برتقالي: اختيارك', 'blue: train · teal: test · amber: your choice'), 'rgba(170,195,220,0.9)', 'right', 10);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التشذيب مش رفاهية: الشجرة العميقة بتحفظ الضوضاء. القاعدة العملية إنك تختار العمق بمجموعة تحقق، مش بدقة التدريب — وكل ما الضوضاء أكتر، كل ما العمق الأمثل أقل.',
      '<b>Takeaway:</b> Pruning is not optional: a deep tree memorises noise. The practical rule is to choose depth on a validation set, not on training accuracy, and the noisier the data the shallower the optimum.'));
  }
});
