LAB.define({
  // المحطة 19 — SVM الخطي: نبحث عن الخط اللي عنده أوسع هامش، مع عقوبة C للأخطاء.
  // التدريب: نزول تحت-تدرّج على 0.5‖w‖² + C·Σ max(0, 1 − y(w·x+b)).
  id: 'svm-margin', num: 19, category: 'supervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 15l18-8"/><path d="M4 19l16-7" opacity=".45"/><path d="M4 11l16-7" opacity=".45"/><circle cx="8" cy="14" r="1.8"/><circle cx="16" cy="9" r="1.8"/></svg>',
  title: { ar: 'SVM: أوسع هامش بين الفئتين', en: 'SVM: the widest street between two classes' },
  subtitle: { ar: 'هامش وعقوبة', en: 'Margin and penalty' },
  card: { ar: 'مش أي خط فاصل — الخط اللي أبعد ما يمكن عن أقرب نقطتين.', en: 'Not just any separating line: the one farthest from the nearest points.' },
  fact: {
    ar: 'SVM بيقلّل 0.5‖w‖² (أي يكبّر الهامش 2/‖w‖) مع عقوبة C على كل نقطة تدخل الهامش أو تتغلط. النقاط اللي بتحدد الهامش هي «المتجهات الداعمة»؛ الباقي مش مؤثر في الحل. C صغير = هامش واسع وتحمّل أخطاء، C كبير = هامش ضيق وحساسية للضجيج.',
    en: 'An SVM minimises 0.5‖w‖² (maximising the margin 2/‖w‖) with a penalty C on every point inside the margin or misclassified. The points that touch the margin are the support vectors; the rest do not affect the solution. Small C gives a wide, tolerant street; large C a narrow, noise-sensitive one.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> C = 0.05 بعدين C = 20 مع ضجيج عالي — شوف الخط بيحاول يلف حوالين كل نقطة.',
    en: '<b>Try this:</b> C = 0.05 then C = 20 with high noise: watch the line try to dodge every point.'
  },
  source: { label: 'Cortes & Vapnik, Support-vector networks (Machine Learning 1995)', url: 'https://doi.org/10.1007/BF00994018' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var noise = 0.2, C = 1, pts, w = [0, 0], b = 0, sv = [];

    var mM = api.metric({ label: { ar: 'عرض الهامش', en: 'Margin width' } });
    var mSV = api.metric({ label: { ar: 'متجهات داعمة', en: 'Support vectors' } });
    var mAcc = api.metric({ label: { ar: 'الدقة', en: 'Accuracy' } });
    var mC = api.metric({ label: { ar: 'العقوبة C', en: 'Penalty C' } });

    function reset() {
      pts = M.data.circles(160, noise, M.rng(83));
      train();
    }
    api.ui.slider(api.panel, { label: { ar: 'الضجيج', en: 'Noise' }, min: 0, max: 0.45, step: 0.01, value: noise,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { noise = v; reset(); } });
    api.ui.slider(api.panel, { label: { ar: 'العقوبة C', en: 'Penalty C' }, min: 0.05, max: 20, step: 0.05, value: C,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { C = v; train(); } });

    // نزول تحت-تدرّج على خسارة الهينج + عقوبة L2 على w.
    function train() {
      w = [0, 0]; b = 0;
      var lr = 0.05, n = pts.length;
      for (var e = 0; e < 600; e++) {
        var gw = [w[0] * 0.02, w[1] * 0.02], gb = 0;
        pts.forEach(function (p) {
          var y = p.c ? 1 : -1, m = y * (w[0] * p.x + w[1] * p.y + b);
          if (m < 1) { gw[0] -= C * y * p.x / n; gw[1] -= C * y * p.y / n; gb -= C * y / n; }
        });
        w[0] -= lr * gw[0]; w[1] -= lr * gw[1]; b -= lr * gb;
      }
      sv = pts.filter(function (p) {
        var y = p.c ? 1 : -1;
        return y * (w[0] * p.x + w[1] * p.y + b) <= 1.0001;
      });
      mM.set(api.fmt(2 / Math.hypot(w[0], w[1]), 2));
      mSV.set(String(sv.length)); mC.set(C.toFixed(2));
      mAcc.set(api.fmt(M.accuracy(pts, function (p) { return (w[0] * p.x + w[1] * p.y + b) > 0 ? 1 : 0; }) * 100, 1), '%');
      draw();
    }

    function lineAt(offset) {
      var out = [];
      if (Math.abs(w[1]) < 1e-6) return out;
      for (var i = 0; i <= 40; i++) {
        var x = -1.3 + 2.6 * i / 40, y = (offset - b - w[0] * x) / w[1];
        if (y > -1.4 && y < 1.4) out.push([x, y]);
      }
      return out;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.3, xmax: 1.3, ymin: -1.3, ymax: 1.3, xlabel: 'x', ylabel: 'y' });
      M.plot.cells(ctx, f, 58, 48, function (x, y) {
        var s = w[0] * x + w[1] * y + b;
        return Math.abs(s) < 1 ? 'rgba(247,178,63,0.12)' : null;
      });
      M.plot.dots(ctx, f, pts.map(function (p) { return [p.x, p.y]; }), function (p) { return p.c ? 'rgba(239,100,114,0.75)' : 'rgba(74,168,224,0.75)'; }, 2.3);
      M.plot.line(ctx, f, lineAt(1), 'rgba(247,178,63,0.55)', 1.2, [4, 4]);
      M.plot.line(ctx, f, lineAt(-1), 'rgba(247,178,63,0.55)', 1.2, [4, 4]);
      M.plot.line(ctx, f, lineAt(0), '#37d6c2', 2.4);
      // المتجهات الداعمة بدوائر حولها
      sv.forEach(function (p) {
        ctx.beginPath(); ctx.arc(f.x(p.x), f.y(p.y), 5.5, 0, Math.PI * 2);
        ctx.strokeStyle = '#f7b23f'; ctx.lineWidth = 1.6; ctx.stroke();
      });
      M.plot.label(ctx, 14, 18, api.t('الدوائر الصفراء = المتجهات الداعمة · الشريط = الهامش', 'amber rings = support vectors · the band is the margin'), 'rgba(180,200,220,0.85)');
    }
    st.paint(draw); reset();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الحل بيعتمد على نقاط قليلة عند الحد فقط، وده اللي بيميّز SVM: النقاط البعيدة مش مؤثرة. الهامش الواسع = تعميم أفضل، لكنه بيتكسر لو الحد الحقيقي منحنى — وده اللي بيحلّه الـ kernel.',
      '<b>Takeaway:</b> The solution depends only on the few points near the boundary, which is the SVM’s signature: distant points do not matter. A wide margin generalises better but breaks when the true boundary curves, which is what the kernel fixes.'));
  }
});
