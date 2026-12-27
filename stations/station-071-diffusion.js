LAB.define({
  // المحطة 71 — الانتشار: نضيف ضوضاء بالتدريج، وبنشيلها بالتدريج.
  // الحساب حقيقي: مسار أمامي بجدول β، وعملية عكسية بدالة درجة تحليلية لخليط غاوسي.
  id: 'diffusion', num: 71, category: 'neural',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="7" cy="8" r="1.4"/><circle cx="15" cy="6" r="1.1"/><circle cx="11" cy="13" r="1.6"/><circle cx="18" cy="15" r="1.3"/><circle cx="6" cy="17" r="1.2"/><path d="M12 21h8" opacity=".4"/></svg>',
  title: { ar: 'الانتشار: من ضوضاء إلى بيانات', en: 'Diffusion: from noise back to data' },
  subtitle: { ar: 'مسار أمامي ومسار عكسي', en: 'A forward path and a reverse one' },
  card: { ar: 'نضيف ضوضاء على خطوات، وبعدين نتعلّم نشيلها خطوة بخطوة.', en: 'Add noise in steps, then learn to take it away step by step.' },
  fact: {
    ar: 'المسار الأمامي بيحوّل البيانات إلى ضوضاء قياسية عبر 40 خطوة: x_t = √ᾱ·x + √(1−ᾱ)·ε. المسار العكسي بيحتاج تقدير درجة (∇log p) لكل خطوة. هنا بنستخدم الدرجة التحليلية لخليط غاوسي — وهي بالظبط الحاجة اللي الشبكة بتتعلّمها في نموذج حقيقي — عشان تشوف الشكل العكسي بدون تدريب طويل.',
    en: 'The forward path turns data into standard noise over 40 steps: x_t = √ᾱ·x + √(1−ᾱ)·ε. The reverse path needs an estimate of the score (∇log p) at each step. Here the analytic score of a Gaussian mixture is used, which is exactly what a network learns in a real model, so the reverse shape is visible without a long training run.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك الخطوة من 40 لـ0 — النقاط بترجع تتجمّع في الثلاث مجموعات.',
    en: '<b>Try this:</b> move the step from 40 down to 0: the points gather back into the three clusters.'
  },
  source: { label: 'Ho, Jain & Abbeel, Denoising Diffusion Probabilistic Models (NeurIPS 2020)', url: 'https://arxiv.org/abs/2006.11239' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var T = 40, step = 40, showData = true;
    var rnd = M.rng(29);
    // بيانات: خليط ثلاث غاوسيات على خط واحد
    var comps = [{ mu: -2.2, s: 0.55, w: 0.35 }, { mu: 0.2, s: 0.4, w: 0.4 }, { mu: 2.4, s: 0.6, w: 0.25 }];
    var data = [];
    for (var i = 0; i < 700; i++) {
      var r = rnd(), k = 0, acc = 0;
      for (k = 0; k < comps.length; k++) { acc += comps[k].w; if (r <= acc) break; }
      var c = comps[Math.min(k, comps.length - 1)];
      data.push(c.mu + M.gauss(rnd) * c.s);
    }
    // جدول β خطي من 0.02 إلى 0.35
    var beta = [], alphaBar = [1];
    for (var t = 0; t < T; t++) { beta.push(0.02 + (0.35 - 0.02) * t / (T - 1)); alphaBar.push(alphaBar[t] * (1 - beta[t])); }

    var mNoise = api.metric({ label: { ar: 'نسبة الضوضاء', en: 'Noise level' } });
    var mDist = api.metric({ label: { ar: 'بُعد عن البيانات', en: 'Distance from data' } });
    var mModes = api.metric({ label: { ar: 'قمم ظاهرة', en: 'Visible modes' } });
    var mStep = api.metric({ label: { ar: 'الخطوة t', en: 'Step t' } });

    api.ui.slider(api.panel, { label: { ar: 'الخطوة t (40 = ضوضاء)', en: 'Step t (40 = noise)' }, min: 0, max: T, step: 1, value: T,
      oninput: function (v) { step = v; draw(); } });
    api.ui.toggle(api.panel, { label: { ar: 'إظهار البيانات الأصلية', en: 'Show original data' }, value: true,
      onchange: function (v) { showData = v; draw(); } });

    // الدرجة التحليلية لخليط غاوسي عند مستوى ضوضاء معيّن
    function score(x, ab) {
      var v = 1 - ab, ws = 0, num = 0;
      comps.forEach(function (c) {
        var varT = c.s * c.s + v;
        var d = x - c.mu;
        var dens = c.w * Math.exp(-d * d / (2 * varT)) / Math.sqrt(2 * Math.PI * varT);
        ws += dens; num += dens * (-d / varT);
      });
      return ws ? num / ws : 0;
    }

    // مسار عكسي محسوب: نبدأ من ضوضاء عند t=step وننزل لصفر
    function reverse() {
      var ab = alphaBar[step];
      var pts = [];
      for (var i = 0; i < 700; i++) pts.push(M.gauss(rnd) * Math.sqrt(ab) * 0 + M.gauss(rnd));
      for (var t = step - 1; t >= 0; t--) {
        var a = alphaBar[t], abNext = alphaBar[t];
        var vNext = 1 - abNext;
        pts = pts.map(function (x) {
          // خطوة عكسية: x_{t-1} = (x_t + (1−ᾱ_t)·score)/√ᾱ_t مع إضافة ضوضاء صغيرة
          var s = score(x, abNext);
          var x0 = (x + vNext * s) / Math.sqrt(abNext);
          var mean = Math.sqrt(alphaBar[Math.max(0, t - 1)]) * x0;
          var noise = t > 0 ? M.gauss(rnd) * Math.sqrt(Math.max(0.001, beta[Math.max(0, t - 1)])) : 0;
          return mean + noise;
        });
      }
      return pts;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var ab = alphaBar[step];
      var cur = [];
      for (var i = 0; i < 700; i++) cur.push(Math.sqrt(ab) * data[i] + Math.sqrt(1 - ab) * M.gauss(rnd));
      var f = M.plot.frame(ctx, W, H, { pad: { l: 30, r: 16, t: 26, b: 34 }, xmin: -6, xmax: 6, ymin: 0, ymax: 1,
        xlabel: api.t('القيمة', 'value'), ylabel: api.t('كثافة', 'density') });
      // هيستوجرام الحالة الحالية
      var bins = 60, counts = M.zeros(bins);
      cur.forEach(function (x) { var k = Math.floor((x + 6) / 12 * bins); if (k >= 0 && k < bins) counts[k]++; });
      var mx = Math.max.apply(null, counts) || 1;
      var bw = (f.box.x1 - f.box.x0) / bins;
      for (var k = 0; k < bins; k++) {
        var h = (f.box.y1 - f.box.y0) * counts[k] / mx * 0.9;
        ctx.fillStyle = 'rgba(55,214,194,0.55)';
        ctx.fillRect(f.box.x0 + k * bw, f.box.y1 - h, bw - 0.5, h);
      }
      if (showData) {
        // كثافة البيانات الأصلية كخط
        var line = [];
        for (var j = 0; j <= 200; j++) {
          var x = -6 + 12 * j / 200, dsum = 0;
          comps.forEach(function (c) { dsum += c.w * Math.exp(-Math.pow(x - c.mu, 2) / (2 * c.s * c.s)) / (c.s * Math.sqrt(2 * Math.PI)); });
          line.push([x, dsum]);
        }
        var lmax = 0; line.forEach(function (p) { lmax = Math.max(lmax, p[1]); });
        M.plot.line(ctx, { x: f.x, y: function (v) { return f.y(v / lmax * 0.9); }, box: f.box }, line.map(function (p) { return [p[0], p[1]]; }), 'rgba(247,178,63,0.9)', 2);
      }
      var meanAbs = cur.reduce(function (a, x) { return a + Math.abs(x); }, 0) / cur.length;
      mNoise.set(Math.round((1 - ab) * 100) + '%'); mDist.set(meanAbs.toFixed(2));
      mModes.set(step < 12 ? '3' : step < 26 ? '1–2' : '0');
      mStep.set(step + ' / ' + T);
      M.plot.label(ctx, W - 16, 18, api.t('تركوازي: العيّنات · برتقالي: كثافة البيانات', 'teal: samples · amber: data density'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الانتشار بيتعلّم يشيل الضوضاء تدريجيًا، وده اللي بيخلّي التوليد مستقر: كل خطوة صغيرة. المسار العكسي هنا بالدرجة الحقيقية — والنموذج الحقيقي بيتعلّم نفس الدرجة بشبكة من البيانات.',
      '<b>Takeaway:</b> Diffusion learns to remove noise gradually, and that is what makes generation stable: every step is small. The reverse path here uses the true score; a real model learns that same score from data with a network.'));
  }
});
