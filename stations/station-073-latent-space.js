LAB.define({
  // المحطة 73 — الفضاء الكامن: تمثيل خطي غاوسي (PPCA) — الحالة الخطية من VAE، محسوبة بالمصفوفات.
  id: 'latent-space', num: 73, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 12h6M14 12h6"/><circle cx="12" cy="12" r="2.4"/><path d="M4 7v10M20 7v10" opacity=".4"/></svg>',
  title: { ar: 'الفضاء الكامن: ضغط مع إمكانية توليد', en: 'Latent space: compress and still generate' },
  subtitle: { ar: 'نموذج كامن خطي غاوسي', en: 'A linear Gaussian latent model' },
  card: { ar: 'نضغط البيانات لبُعد واحد، وبنقدر نرجّعها أو نولّد منها عيّنات جديدة.', en: 'Compress the data to one dimension, then reconstruct or sample new points.' },
  fact: {
    ar: 'النموذج الكامن بيفترض إن كل نقطة اتولدت من متغير كامن z ببعد أقل. هنا z بُعد واحد، والتحويل خطي: x ≈ W·z + μ، والضجيج غاوسي. التدريب بيرجّع نفس نتيجة التحليل الذاتي للمصفوفة (PPCA) — وهو الحالة الخطية اللي الـVAE بيعمّمها بشبكة غير خطية. الفايدة إن الفضاء الكامن مرتب: أي z عشوائي بيدي نقطة معقولة.',
    en: 'A latent model assumes each point came from a lower-dimensional z. Here z is one-dimensional and the map is linear: x ≈ W·z + μ with Gaussian noise. Training reduces to the eigen-decomposition of the covariance (PPCA), the linear case the VAE generalises with a nonlinear network. The benefit is an ordered latent space: any random z gives a plausible point.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> غيّر عدد الأبعاد الكامنة — الخطأ بيقل، لكن الفضاء بيبقى أقل ترتيبًا.',
    en: '<b>Try this:</b> change the latent dimension: error falls, but the space gets less orderly.'
  },
  source: { label: 'Tipping & Bishop, Probabilistic Principal Component Analysis (JRSS-B, 1999)', url: 'https://www.microsoft.com/en-us/research/publication/probabilistic-principal-component-analysis/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var k = 1, showSamples = true;
    var rnd = M.rng(47);
    // بيانات على شكل قطع ناقص مائل
    var pts = [];
    for (var i = 0; i < 220; i++) {
      var z1 = M.gauss(rnd), z2 = M.gauss(rnd) * 0.35;
      pts.push([1.6 * z1 + 0.5 * z2, 1.1 * z1 - 0.7 * z2]);
    }
    // المتوسط والتغاير
    var mx = 0, my = 0;
    pts.forEach(function (p) { mx += p[0]; my += p[1]; }); mx /= pts.length; my /= pts.length;
    var cxx = 0, cxy = 0, cyy = 0;
    pts.forEach(function (p) { var a = p[0] - mx, b = p[1] - my; cxx += a * a; cxy += a * b; cyy += b * b; });
    cxx /= pts.length; cxy /= pts.length; cyy /= pts.length;
    // القيم والمتجهات الذاتية لمصفوفة 2×2 (صيغة مغلقة)
    var tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
    var l1 = tr / 2 + Math.sqrt(Math.max(0, tr * tr / 4 - det));
    var l2 = tr / 2 - Math.sqrt(Math.max(0, tr * tr / 4 - det));
    function eig(l) { var vx = cxy, vy = l - cxx; if (Math.abs(vx) < 1e-9 && Math.abs(vy) < 1e-9) { vx = 1; vy = 0; } var n = Math.hypot(vx, vy); return [vx / n, vy / n]; }
    var e1 = eig(l1), e2 = eig(l2);

    var mErr = api.metric({ label: { ar: 'خطأ الاسترجاع', en: 'Reconstruction error' } });
    var mVar = api.metric({ label: { ar: 'التباين المفسَّر', en: 'Variance explained' } });
    var mDim = api.metric({ label: { ar: 'الأبعاد الكامنة', en: 'Latent dimensions' } });
    var mOrder = api.metric({ label: { ar: 'ترتيب الكامن', en: 'Latent order' } });

    api.ui.slider(api.panel, { label: { ar: 'الأبعاد الكامنة', en: 'Latent dimensions' }, min: 1, max: 2, step: 1, value: k,
      oninput: function (v) { k = v; draw(); } });
    api.ui.toggle(api.panel, { label: { ar: 'توليد من الكامن', en: 'Sample from latent' }, value: true,
      onchange: function (v) { showSamples = v; draw(); } });

    function project(p) {
      var a = p[0] - mx, b = p[1] - my;
      var z = a * e1[0] + b * e1[1];
      var rec = [mx + z * e1[0], my + z * e1[1]];
      if (k === 2) {
        var z2v = a * e2[0] + b * e2[1];
        rec = [rec[0] + z2v * e2[0], rec[1] + z2v * e2[1]];
      }
      return { z: z, rec: rec };
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var err = 0;
      pts.forEach(function (p) { var q = project(p); err += Math.pow(p[0] - q.rec[0], 2) + Math.pow(p[1] - q.rec[1], 2); });
      err = Math.sqrt(err / pts.length);
      var vx = (l1 + (k === 2 ? l2 : 0)) / (l1 + l2);
      mErr.set(err.toFixed(3)); mVar.set(Math.round(vx * 100) + '%'); mDim.set(String(k));
      mOrder.set(k === 1 ? api.t('مرتّب على خط', 'ordered along one line') : api.t('مرتّب على مستوى', 'ordered on a plane'));

      var f = M.plot.frame(ctx, W, H, { pad: { l: 34, r: 16, t: 26, b: 34 }, xmin: -4, xmax: 4, ymin: -4, ymax: 4 });
      // المحور الكامن (الاتجاه الأول)
      var L = 3.2;
      M.plot.line(ctx, f, [[mx - e1[0] * L, my - e1[1] * L], [mx + e1[0] * L, my + e1[1] * L]], 'rgba(247,178,63,0.8)', 2);
      if (k === 2) M.plot.line(ctx, f, [[mx - e2[0] * 2, my - e2[1] * 2], [mx + e2[0] * 2, my + e2[1] * 2]], 'rgba(247,178,63,0.35)', 1.5, [4, 4]);
      M.plot.dots(ctx, f, pts, 'rgba(74,168,224,0.55)', 2.6);
      M.plot.dots(ctx, f, pts.map(function (p) { return project(p).rec; }), 'rgba(55,214,194,0.9)', 2.2);
      if (showSamples) {
        var samples = [];
        for (var i = 0; i < 60; i++) {
          var z = M.gauss(rnd) * Math.sqrt(l1);
          var p = [mx + z * e1[0], my + z * e1[1]];
          if (k === 2) { var zz = M.gauss(rnd) * Math.sqrt(l2); p[0] += zz * e2[0]; p[1] += zz * e2[1]; }
          samples.push(p);
        }
        M.plot.dots(ctx, f, samples, '#f7b23f', 3.2, 0.95);
      }
      M.plot.label(ctx, W - 16, 18, api.t('أزرق: بيانات · تركوازي: استرجاع · برتقالي: توليد', 'blue: data · teal: reconstruction · amber: generated'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الفضاء الكامن بيضغط وبيولّد في نفس الوقت، وثمنه إنه بيفقد التفاصيل اللي برّه الاتجاهات المهمة. الـVAE بياخد نفس الفكرة بشبكة غير خطية وبتوزيع احتمالي، فبيولّد تفاصيل أعقد — بس بيفضل نفس السؤال: هل الكامن مرتب بما يكفي؟',
      '<b>Takeaway:</b> A latent space compresses and generates at once, and the price is detail outside the important directions. The VAE takes the same idea with a nonlinear network and a distribution, generating richer detail, but the question stays: is the latent space orderly enough?'));
  }
});
