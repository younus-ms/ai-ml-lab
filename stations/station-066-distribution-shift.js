LAB.define({
  // المحطة 66 — انزياح التوزيع: النموذج مدرّب على عالم، والدنيا اتغيّرت.
  id: 'distribution-shift', num: 66, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 18c3 0 3-9 6-9s3 9 6 9"/><path d="M9 18c3 0 3-6 6-6s3 6 6 6" opacity=".55"/></svg>',
  title: { ar: 'انزياح التوزيع', en: 'Distribution shift' },
  subtitle: { ar: 'نفس النموذج، بيانات مختلفة', en: 'Same model, different data' },
  card: { ar: 'بنحرّك توزيع الاختبار — الدقة بتنزل من غير ما نغيّر النموذج ولا وزن.', en: 'Shift the test distribution: accuracy falls without touching a single weight.' },
  fact: {
    ar: 'المصنّف بيتعلّم حدًا في مكان معيّن. لو المدخلات بقت بتوصل بمتوسط مختلف (كاميرا تانية، مدينة تانية، موسم تاني) النقطة بتبقى على الناحية الغلط من الحد. الانزياح في المتوسط أبسط أنواع الانزياح، وبيقيس الفرق بين الأداء المعملي والأداء في الواقع.',
    en: 'A classifier learns a boundary at a particular place. If inputs start arriving with a different mean (another camera, another city, another season) points land on the wrong side of that boundary. Mean shift is the simplest kind of shift and explains much of the gap between lab and field performance.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك δ لـ1.5 وشوف الدقة بتنزل قد إيه، وبعدين زوّد الضوضاء.',
    en: '<b>Try this:</b> push δ to 1.5 and watch accuracy fall, then raise the noise level.'
  },
  source: { label: 'Quiñonero-Candela et al., Dataset Shift in Machine Learning (MIT Press, 2009)', url: 'https://mitpress.mit.edu/9780262170055/dataset-shift-in-machine-learning/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var shift = 1.0, noise = 1.0;
    var rnd = M.rng(23);
    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    // تدريب: فئتان على محور واحد
    var tr = [];
    for (var i = 0; i < 200; i++) { var y = i % 2; tr.push({ x: (y ? 1 : -1) + M.gauss(rnd) * noise, y: y }); }
    // اختبار جديد بنفس الشكل، ونحرّكه لليمين
    function testAt(d) { var a = []; for (var i = 0; i < 200; i++) { var y = i % 2; a.push({ x: (y ? 1 : -1) + M.gauss(rnd) * noise + d, y: y }); } return a; }
    var w = 0, b = 0;
    for (var ep = 0; ep < 400; ep++) {
      var gw = 0, gb = 0;
      tr.forEach(function (p) { var e = sig(w * p.x + b) - p.y; gw += e * p.x; gb += e; });
      w -= 0.5 * gw / tr.length; b -= 0.5 * gb / tr.length;
    }
    function acc(set) { var ok = 0; set.forEach(function (p) { if ((sig(w * p.x + b) >= 0.5 ? 1 : 0) === p.y) ok++; }); return ok / set.length; }

    var mAcc = api.metric({ label: { ar: 'دقة على البيانات المنزاحة', en: 'Accuracy on shifted data' } });
    var mBase = api.metric({ label: { ar: 'دقة بلا انزياح', en: 'Accuracy with no shift' } });
    var mDrop = api.metric({ label: { ar: 'الهبوط', en: 'Drop' } });
    var mThr = api.metric({ label: { ar: 'موضع الحد', en: 'Boundary at' } });

    api.ui.slider(api.panel, { label: { ar: 'انزياح المتوسط δ', en: 'Mean shift δ' }, min: 0, max: 2.5, step: 0.1, value: shift, digits: 1,
      oninput: function (v) { shift = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'ضوضاء البيانات', en: 'Data noise' }, min: 0.4, max: 2, step: 0.1, value: noise, digits: 1,
      oninput: function (v) { noise = v; regen(); } });

    var te, curve;
    function regen() {
      tr = []; for (var i = 0; i < 200; i++) { var y = i % 2; tr.push({ x: (y ? 1 : -1) + M.gauss(rnd) * noise, y: y }); }
      w = 0; b = 0;
      for (var ep = 0; ep < 400; ep++) { var gw = 0, gb = 0; tr.forEach(function (p) { var e = sig(w * p.x + b) - p.y; gw += e * p.x; gb += e; }); w -= 0.5 * gw / tr.length; b -= 0.5 * gb / tr.length; }
      curve = []; for (var k = 0; k <= 25; k++) { var d = k / 10; curve.push([d, acc(testAt(d))]); }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      te = testAt(shift);
      var a = acc(te), base = acc(testAt(0));
      mAcc.set(Math.round(a * 100) + '%'); mBase.set(Math.round(base * 100) + '%');
      mDrop.set(Math.round((base - a) * 100) + ' pt'); mThr.set((-b / w).toFixed(2));
      mAcc.tone(a > 0.85 ? '#5bd97a' : a > 0.7 ? '#f7b23f' : '#ef6472');

      // الرسم العلوي: توزيعا التدريب والاختبار مع الحد
      var top = { x0: 30, x1: W - 20, y0: 24, y1: H * 0.45 };
      var xmin = -5, xmax = 7;
      var px = function (v) { return top.x0 + (v - xmin) / (xmax - xmin) * (top.x1 - top.x0); };
      var hist = function (set, color, yBase, hgt) {
        var bins = 40, counts = M.zeros(bins), mx = 1;
        set.forEach(function (p) { var k = Math.floor((p.x - xmin) / (xmax - xmin) * bins); if (k >= 0 && k < bins) counts[k]++; });
        counts.forEach(function (c) { mx = Math.max(mx, c); });
        var bw = (top.x1 - top.x0) / bins;
        for (var k = 0; k < bins; k++) {
          var h = hgt * counts[k] / mx;
          ctx.fillStyle = color;
          ctx.fillRect(top.x0 + k * bw, yBase - h, bw - 0.6, h);
        }
      };
      hist(tr, 'rgba(74,168,224,0.55)', top.y1 - 4, (top.y1 - top.y0) * 0.45);
      hist(te, 'rgba(55,214,194,0.6)', top.y1 - 4, (top.y1 - top.y0) * 0.45);
      var bx = px(-b / w);
      ctx.strokeStyle = '#f7b23f'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(bx, top.y0); ctx.lineTo(bx, top.y1); ctx.stroke();
      M.plot.label(ctx, bx + 6, top.y0 + 12, api.t('الحد المدرَّب', 'learned boundary'), '#f7b23f', 'left', 9, 700);
      M.plot.label(ctx, top.x0, top.y0 + 12, api.t('أزرق: تدريب · تركوازي: اختبار منزاح', 'blue: training · teal: shifted test'), 'rgba(160,185,215,0.85)', 'left', 9);

      // الرسم السفلي: الدقة كدالة في الانزياح
      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 18, t: H * 0.52, b: 34 }, xmin: 0, xmax: 2.5, ymin: 0, ymax: 1,
        xlabel: api.t('حجم الانزياح δ', 'shift δ'), ylabel: api.t('دقة', 'accuracy') });
      M.plot.line(ctx, f, curve, '#37d6c2', 2);
      M.plot.dots(ctx, f, [[shift, a]], '#f7b23f', 5);
    }
    st.paint(draw); regen();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> دقة المعمل مش وعد بدقة الواقع. لازم نقيس التوزيع اللي النموذج هيشوفه فعلًا، ونراقب المدخلات بعد النشر — ولو المتوسط اتغيّر، إعادة المعايرة أو إعادة التدريب أرخص من تصديق الرقم القديم.',
      '<b>Takeaway:</b> Lab accuracy is not a promise about the field. Measure the distribution the model will actually see and monitor inputs after deployment; when the mean moves, recalibrating or retraining beats trusting the old number.'));
  }
});
