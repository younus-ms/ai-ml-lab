LAB.define({
  // المحطة 16 — شجرة القرار: تقسيمات متتالية على المحورين لتقليل نقاء جيني.
  // الشجرة مبنية فعليًا من البيانات، والحدود مرسومة من تنبؤاتها.
  id: 'decision-tree', num: 16, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="9" y="3" width="6" height="4" rx="1"/><rect x="3" y="16" width="6" height="4" rx="1"/><rect x="15" y="16" width="6" height="4" rx="1"/><path d="M12 7v5M6 16v-4h12v4"/></svg>',
  title: { ar: 'شجرة القرار: أسئلة متتالية تقسم المساحة', en: 'A decision tree: questions that cut the plane' },
  subtitle: { ar: 'تقسيمات متعامدة', en: 'Axis-aligned splits' },
  card: { ar: 'كل عقدة سؤال «هل x أكبر من كذا؟» — والشجرة بتبني الأسئلة من البيانات.', en: 'Every node asks “is x above this value?” and the tree builds the questions from the data.' },
  fact: {
    ar: 'الشجرة بتختار عند كل عقدة الميزة والعتبة اللي بيقلّلا نقاء جيني: G = 1 − Σ p_k². التقسيم بيكرّر لحد عمق معيّن. النتيجة: حدود متعامدة (مستقيمة على المحاور) — قوية في البيانات الجدولية، وضعيفة في الحدود المائلة أو المنحنية إلا بعمق كبير.',
    en: 'At each node the tree picks the feature and threshold that most reduce Gini impurity: G = 1 − Σ p_k². Splitting repeats to a set depth. The result is axis-aligned boundaries: strong on tabular data, weak on diagonal or curved boundaries unless it grows deep.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ارفع العمق لـ 6 وشوف المساحة بتتقطّع لمربعات صغيرة — ده الحفظ بعينه.',
    en: '<b>Try this:</b> raise the depth to 6 and watch the plane break into small boxes: that is memorising.'
  },
  source: { label: 'Breiman et al., Classification and Regression Trees (1984)', url: 'https://www.taylorfrancis.com/books/mono/10.1201/9781315139470/classification-regression-trees-leo-breiman' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.circles(200, 0.14, M.rng(52));
    var depth = 3, tree;

    var mD = api.metric({ label: { ar: 'العمق', en: 'Depth' } });
    var mLeaves = api.metric({ label: { ar: 'الأوراق', en: 'Leaves' } });
    var mAcc = api.metric({ label: { ar: 'دقة التدريب', en: 'Train accuracy' } });
    var mG = api.metric({ label: { ar: 'نقاء الجذر', en: 'Root impurity' } });

    api.ui.slider(api.panel, { label: { ar: 'أقصى عمق', en: 'Max depth' }, min: 1, max: 6, step: 1, value: depth,
      oninput: function (v) { depth = v; rebuild(); } });
    api.ui.button(api.panel, { label: { ar: 'بيانات جديدة', en: 'New data' }, ghost: true,
      onclick: function () { pts = M.data.circles(200, 0.14, M.rng(Math.floor(Math.random() * 999))); rebuild(); } });

    function leaves(node, acc) {
      if (node.leaf) { acc.push(node); return acc; }
      leaves(node.L, acc); leaves(node.R, acc); return acc;
    }

    function rebuild() {
      tree = M.tree(pts, { maxDepth: depth, minLeaf: 2 });
      var lv = leaves(tree.root, []);
      mD.set(String(depth)); mLeaves.set(String(lv.length));
      mAcc.set(api.fmt(M.accuracy(pts, function (p) { return tree.predict(p); }) * 100, 1), '%');
      mG.set(api.fmt(tree.root.gini, 3));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W * 0.58, H, { xmin: -1.2, xmax: 1.2, ymin: -1.2, ymax: 1.2, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 66, 54, function (x, y) {
        return tree.predict({ x: x, y: y }) ? 'rgba(239,100,114,0.14)' : 'rgba(74,168,224,0.14)';
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? '#ef6472' : '#4aa8e0'; }, 2.2);
      // الشجرة كنص مرتّب: قراءة التقسيمات أهم من رسم دوائر صغيرة غير مقروءة.
      ctx.save(); ctx.translate(W * 0.60, 0);
      var iw = W * 0.40, y0 = 30;
      M.plot.label(ctx, 4, 16, api.t('التقسيمات (أول 7 عقد)', 'the splits (first 7 nodes)'), 'rgba(180,200,220,0.9)', 'left', 10.5, 700);
      var lines = [];
      (function walk(node, depth, side) {
        if (lines.length >= 7) return;
        if (node.leaf) {
          lines.push({ d: depth, t: (side || '') + '→ ' + api.t('فئة ', 'class ') + node.c + '  (' + node.n + ')', c: node.c ? '#ef6472' : '#4aa8e0' });
          return;
        }
        lines.push({ d: depth, t: (side ? side + ' ' : '') + node.feat + ' ≤ ' + node.thr.toFixed(2) + '  g=' + node.gini.toFixed(2), c: 'rgba(200,215,235,0.9)' });
        walk(node.L, depth + 1, 'L');
        walk(node.R, depth + 1, 'R');
      })(tree.root, 0, '');
      lines.forEach(function (l, i) {
        M.plot.label(ctx, 4 + l.d * 14, y0 + i * 18, l.t, l.c, 'left', 10);
      });
      ctx.restore();
    }
    st.paint(draw); rebuild();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الشجرة قابلة للقراءة (كل مسار قرار إنساني)، لكنها متعامدة وحسّاسة للبيانات: تغيير صغير ممكن يغيّر التقسيمات كلها. عشان كده بنجمّع أشجارًا كثيرة بدل شجرة واحدة.',
      '<b>Takeaway:</b> A tree is readable, each path is a human decision, but its splits are axis-aligned and unstable: a small data change can rewrite the whole tree. That is why we combine many trees instead of trusting one.'));
  }
});
