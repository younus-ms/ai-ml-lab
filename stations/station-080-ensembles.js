LAB.define({
  // المحطة 80 — التجميع: شجرة واحدة مقابل تصويت غابة، على نفس البيانات ونفس الاختبار.
  id: 'ensembles', num: 80, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="5" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="18" r="2"/><path d="M12 7v4M12 11L7 16M12 11l5 5"/></svg>',
  title: { ar: 'التجميع: أصوات بدل صوت واحد', en: 'Ensembles: votes instead of one voice' },
  subtitle: { ar: 'شجرة واحدة مقابل غابة', en: 'One tree against a forest' },
  card: { ar: 'كل شجرة بتغلط بشكل مختلف، والتصويت بيلغي جزء من الأخطاء.', en: 'Each tree errs differently, and voting cancels part of the error.' },
  fact: {
    ar: 'الشجرة الواحدة عالية التباين: تغيير بسيط في البيانات بيغيّر شكلها. الغابة بتدرّب شجرات على عيّنات bootstrap مختلفة وبتاخد تصويت الأغلبية، فالتنبؤات المستقلة أخطاءها بتتقاطع. هنا الاتنين بيتدرّبوا على نفس البيانات وبيتقاسوا على نفس مجموعة الاختبار، والفرق محسوب مش مفترض.',
    en: 'A single tree has high variance: a small data change alters its shape. A forest trains trees on different bootstrap samples and takes a majority vote, so independent errors partially cancel. Here both are trained on the same data and scored on the same test split, and the difference is computed, not assumed.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> 1 شجرة ثم 25 — الدقة بتطلع وحدود القرار بتبقى أنعم.',
    en: '<b>Try this:</b> 1 tree then 25: accuracy rises and the boundary smooths.'
  },
  source: { label: 'Breiman, Random Forests (Machine Learning, 2001)', url: 'https://link.springer.com/article/10.1023/A:1010933404324' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var nTrees = 15, noise = 0.18;
    var rnd = M.rng(71);
    function gen(n, noise) {
      var a = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2;
        var ang = rnd() * Math.PI, r = 0.9;
        var x = c ? 0.5 + Math.cos(ang) * r + M.gauss(rnd) * noise : -0.5 - Math.cos(ang) * r + M.gauss(rnd) * noise;
        var y = c ? Math.sin(ang) * r - 0.3 + M.gauss(rnd) * noise : -Math.sin(ang) * r + 0.3 + M.gauss(rnd) * noise;
        a.push({ x: x, y: y, c: c });
      }
      return a;
    }
    var train = gen(220, noise), test = gen(160, noise);

    var mOne = api.metric({ label: { ar: 'دقة شجرة واحدة', en: 'Single-tree accuracy' } });
    var mFor = api.metric({ label: { ar: 'دقة الغابة', en: 'Forest accuracy' } });
    var mGain = api.metric({ label: { ar: 'الفرق', en: 'Gain' } });
    var mTrees = api.metric({ label: { ar: 'عدد الأشجار', en: 'Trees' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الأشجار', en: 'Number of trees' }, min: 1, max: 40, step: 1, value: nTrees,
      oninput: function (v) { nTrees = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'ضوضاء البيانات', en: 'Data noise' }, min: 0.05, max: 0.4, step: 0.01, value: noise, digits: 2,
      oninput: function (v) { noise = v; regen(); } });

    var one, forest, res;
    function regen() { train = gen(220, noise); test = gen(160, noise); run(); }
    function run() {
      one = M.tree(train, { maxDepth: 6, minLeaf: 2 });
      forest = M.forest(train, nTrees, { maxDepth: 6, rnd: M.rng(5) });
      var a1 = test.filter(function (p) { return one.predict(p) === p.c; }).length / test.length;
      var a2 = test.filter(function (p) { return forest.predict(p) === p.c; }).length / test.length;
      res = { a1: a1, a2: a2 };
      mOne.set(Math.round(a1 * 100) + '%'); mFor.set(Math.round(a2 * 100) + '%');
      mGain.set(((a2 - a1) * 100).toFixed(1) + ' pt'); mTrees.set(String(nTrees));
      mFor.tone(a2 >= a1 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var half = (W - 24) / 2;
      [[24, one, api.t('شجرة واحدة', 'single tree'), res.a1], [24 + half, forest, api.t('غابة (' + nTrees + ')', 'forest (' + nTrees + ')'), res.a2]].forEach(function (cfg) {
        var x0 = cfg[0], w = half - 12;
        var f = M.plot.frame(ctx, w, H, { pad: { l: 10, r: 10, t: 26, b: 26 }, xmin: -2.6, xmax: 2.6, ymin: -2.2, ymax: 2.2, grid: false });
        ctx.save(); ctx.translate(x0, 0);
        M.plot.cells(ctx, { x: f.x, y: f.y, box: f.box, xmin: f.xmin, xmax: f.xmax, ymin: f.ymin, ymax: f.ymax }, 40, 40, function (x, y) {
          return cfg[1].predict({ x: x, y: y }) === 1 ? 'rgba(55,214,194,0.20)' : 'rgba(239,100,114,0.20)';
        });
        M.plot.dots(ctx, { x: f.x, y: f.y }, test, function (p) { return p.c ? '#37d6c2' : '#ef6472'; }, 2.4, 0.9);
        M.plot.label(ctx, 8, 16, cfg[2] + ' · ' + Math.round(cfg[3] * 100) + '%', '#e6eef8', 'left', 11, 700);
        ctx.restore();
      });
      M.plot.label(ctx, W - 16, H - 10, api.t('النقاط: اختبار · الخلفية: قرار النموذج', 'dots: test set · background: decision'), 'rgba(150,175,205,0.8)', 'right', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التجميع بيقلل التباين من غير ما يزوّد التعقيد في أي نموذج واحد. الفايدة بتبان أكتر مع بيانات noisy ومع أشجار عميقة؛ ولو النموذج الواحد مستقر أصلًا، التصويت بيضيف القليل.',
      '<b>Takeaway:</b> An ensemble cuts variance without making any single model more complex. The gain is largest with noisy data and deep trees; when one model is already stable, voting adds little.'));
  }
});
