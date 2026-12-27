LAB.define({
  // المحطة 2 — سطح الخسارة ونزول التدرّج: الخسارة دالة في (w,b)، والنموذج
  // بيمشي على السطح خطوة خطوة. الخريطة محسوبة فعليًا: MSE لكل زوج (w,b).
  id: 'loss-surface', num: 2, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 18c4-1 6-12 9-12s5 11 9 10"/><path d="M3 21h18"/><circle cx="12" cy="14" r="1.6"/></svg>',
  title: { ar: 'سطح الخسارة: النموذج بيدوّر على أرض منخفضة', en: 'The loss surface: the model walks downhill' },
  subtitle: { ar: 'نزول التدرّج بصريًا', en: 'Gradient descent, seen' },
  card: { ar: 'كل نقطة على الخريطة = زوج (ميل، تقاطع). النموذج بينزل من مكانه لحد القاع.', en: 'Every point on the map is a (slope, intercept) pair. The model steps downhill to the floor.' },
  fact: {
    ar: 'الخسارة مش رقم واحد، هي سطح كامل: لكل ميل w ولكل تقاطع b قيمة خسارة مختلفة. نزول التدرّج بيحسب الميل الهندسي للسطح في النقطة اللي هو واقف فيها وبيتحرك عكسه. الشكل البيضاوي للخطوط الكنتورية معناه أن الاتجاهين مش بنفس الحساسية، ولهذا المسار بيلف بدل ما يمشي مستقيم.',
    en: 'The loss is not one number, it is a whole surface: every slope w and intercept b gives a different loss. Gradient descent reads the local slope of that surface and moves against it. Elliptical contours mean the two directions differ in sensitivity, which is why the path curves instead of running straight.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> ابدأ من ركن بعيد بمعدّل تعلّم 0.02، بعدين 0.2. الأول بيوصل ببطء، والتاني بيرتد حوالين القاع.',
    en: '<b>Try this:</b> start in a far corner at learning rate 0.02, then 0.2. The first crawls in, the second bounces around the floor.'
  },
  source: { label: 'Goodfellow, Bengio & Courville, Deep Learning (2016), §4.3 gradient-based optimization', url: 'https://www.deeplearningbook.org/contents/numerical.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.62 });
    var pts = M.data.linear(40, 0.18, M.rng(3), 0.7);
    var lr = 0.08, w = -1.1, b = -1.2, path = [], running = true;

    function lossAt(w2, b2) {
      var s = 0;
      for (var i = 0; i < pts.length; i++) { var e = (w2 * pts[i].x + b2) - pts[i].y; s += e * e; }
      return s / pts.length;
    }
    var mW = api.metric({ label: { ar: 'الميل w', en: 'Slope w' } });
    var mB = api.metric({ label: { ar: 'التقاطع b', en: 'Intercept b' } });
    var mL = api.metric({ label: { ar: 'الخسارة', en: 'Loss' } });
    var mG = api.metric({ label: { ar: 'طول التدرّج', en: 'Gradient norm' } });

    api.ui.slider(api.panel, {
      label: { ar: 'معدّل التعلّم', en: 'Learning rate' }, min: 0.005, max: 0.3, step: 0.005, value: lr,
      format: function (v) { return v.toFixed(3); }, oninput: function (v) { lr = v; }
    });
    api.ui.button(api.panel, {
      label: { ar: 'إيقاف / استكمال', en: 'Pause / resume' },
      onclick: function () { running = !running; }
    });
    api.ui.button(api.panel, {
      label: { ar: 'رجّع النموذج للركن', en: 'Back to the corner' }, ghost: true,
      onclick: function () { w = -1.1; b = -1.2; path = []; }
    });

    function step() {
      var gw = 0, gb = 0;
      for (var i = 0; i < pts.length; i++) {
        var e = (w * pts[i].x + b) - pts[i].y;
        gw += 2 * e * pts[i].x; gb += 2 * e;
      }
      gw /= pts.length; gb /= pts.length;
      w -= lr * gw; b -= lr * gb;
      path.push([w, b]);
      if (path.length > 300) path.shift();
      return Math.hypot(gw, gb);
    }

    // الخريطة: شبكة 44×34 خلية، كل خلية خسارة محسوبة من نفس البيانات.
    var NX = 44, NY = 32;
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.5, xmax: 1.5, ymin: -1.5, ymax: 1.5,
        xlabel: api.t('الميل w', 'slope w'), ylabel: api.t('التقاطع b', 'intercept b') });
      var maxL = 0, grid = [];
      for (var ix = 0; ix < NX; ix++) {
        var col = [];
        for (var iy = 0; iy < NY; iy++) {
          var ww = -1.5 + 3 * ix / (NX - 1), bb = -1.5 + 3 * iy / (NY - 1);
          var L = lossAt(ww, bb); col.push(L); if (L > maxL) maxL = L;
        }
        grid.push(col);
      }
      // تلوين لوغاريتمي: الفروق قرب القاع صغيرة جدًا، فاللوغاريتم بيبيّنها.
      var cw = (f.box.x1 - f.box.x0) / NX, ch = (f.box.y1 - f.box.y0) / NY;
      for (var i = 0; i < NX; i++) for (var j = 0; j < NY; j++) {
        var t = Math.log(1 + grid[i][j]) / Math.log(1 + maxL);
        var g = Math.round(20 + 90 * (1 - t));
        ctx.fillStyle = 'rgb(' + Math.round(10 + 200 * t) + ',' + Math.round(40 + 120 * (1 - t)) + ',' + Math.round(60 + 60 * (1 - t)) + ')';
        ctx.fillRect(f.x(-1.5 + 3 * i / (NX - 1)) - cw / 2, f.y(-1.5 + 3 * (j + 1) / (NY - 1)), cw + 0.6, ch + 0.6);
      }
      // المسار
      M.plot.line(ctx, f, path, 'rgba(234,241,250,0.95)', 1.8);
      M.plot.dots(ctx, f, [[w, b]], '#37d6c2', 5);
      M.plot.label(ctx, f.x(w) + 8, f.y(b) - 8, api.t('النموذج', 'model'), '#37d6c2');
      M.plot.label(ctx, 12, 16, api.t('اللون الغامق = خسارة أقل', 'darker = lower loss'), 'rgba(180,200,220,0.8)');
    }

    api.anim(function () {
      var g = 0;
      if (running) { g = step(); }
      mL.set(api.fmt(lossAt(w, b), 4)); mW.set(w.toFixed(3)); mB.set(b.toFixed(3));
      mG.set(api.fmt(g, 3));
      draw();
    });
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التدريب = مشي على سطح. القاع هو الحل، والتدرّج هو البوصلة، ومعدّل التعلّم هو طول الخطوة. لو الخطوة كبيرة بترتد من الحيطة للحيطة، ولو صغيرة بتوصل بعد وقت طويل — وده بالظبط اللي بتظبطه في أي نموذج حقيقي.',
      '<b>Takeaway:</b> Training is a walk on a surface. The floor is the answer, the gradient is the compass, and the learning rate is the step length. Too long a step bounces off the walls; too short takes forever. That is exactly the knob you tune in any real model.'));
    st.paint(draw);
    draw();
  }
});
