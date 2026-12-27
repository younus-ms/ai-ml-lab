LAB.define({
  // المحطة 7 — التحقّق المتقاطع: نقسّم البيانات k طيّات، كل طيّة تكون اختبار مرة،
  // ونجمع النتيجة. كل رقم على الشاشة من تدريب فعلي لكل طيّة.
  id: 'cross-validation', num: 7, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="4" width="4" height="16" rx="1"/><rect x="8" y="4" width="4" height="16" rx="1"/><rect x="13" y="4" width="4" height="16" rx="1"/><rect x="18" y="4" width="3" height="16" rx="1"/></svg>',
  title: { ar: 'التحقّق المتقاطع: تجربة كل البيانات', en: 'Cross-validation: every point gets a turn' },
  subtitle: { ar: 'k طيّات', en: 'k folds' },
  card: { ar: 'كل طيّة بتتدرّب على الباقي وتتختبر على نفسها — النتيجة النهائية بمتوسط وانحراف.', en: 'Each fold trains on the rest and tests on itself. The result is a mean with a spread.' },
  fact: {
    ar: 'تقسيم واحد بيعتمد على حظ التقسيم. التحقّق المتقاطع بيعمل k تجارب، كل واحدة بتحجز جزء مختلف للاختبار، وبعدين بياخد المتوسط والانحراف. الانحراف مهم: لو كبير، معناها النتيجة بتتغيّر كتير حسب التقسيم، ورقم واحد مش كفاية.',
    en: 'One split depends on luck. Cross-validation runs k experiments, each holding out a different slice, then reports mean and spread. The spread matters: a large one means the score swings with the split, and one number is not enough.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلي k = 3 وبعدين 10 — شوف الانحراف بيقل والزمن بيكبر.',
    en: '<b>Try this:</b> set k to 3, then 10: the spread narrows and the cost grows.'
  },
  source: { label: 'Kohavi, A study of cross-validation and bootstrap (IJCAI 1995)', url: 'https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.5 });
    var data = M.data.moons(120, 0.12, M.rng(44));
    var k = 5, res = null;

    var mMean = api.metric({ label: { ar: 'المتوسط', en: 'Mean accuracy' } });
    var mStd = api.metric({ label: { ar: 'الانحراف', en: 'Std dev' } });
    var mCost = api.metric({ label: { ar: 'تدريبات', en: 'Models trained' } });
    var mRange = api.metric({ label: { ar: 'أضعف/أقوى طيّة', en: 'Worst / best fold' } });

    api.ui.slider(api.panel, {
      label: { ar: 'عدد الطيّات k', en: 'Folds k' }, min: 2, max: 10, step: 1, value: k,
      oninput: function (v) { k = v; run(); }
    });
    api.ui.button(api.panel, { label: { ar: 'خلط البيانات وإعادة', en: 'Shuffle and rerun' }, ghost: true,
      onclick: function () { data = M.data.moons(120, 0.12, M.rng(Math.floor(Math.random() * 9999))); run(); } });

    function run() {
      var folds = M.kfold(data, k, 91);
      var scores = [];
      for (var i = 0; i < k; i++) {
        var testSet = folds[i], trainSet = [];
        for (var j = 0; j < k; j++) if (j !== i) trainSet = trainSet.concat(folds[j]);
        var net = M.MLP([2, 8, 8, 2], { act: 'tanh', seed: 200 + i });
        for (var e = 0; e < 60; e++) {
          for (var s = 0; s < trainSet.length; s++) {
            var p = trainSet[s];
            net.backward([p.x, p.y], [p.c ? 0 : 1, p.c ? 1 : 0], 0.08, 0.9);
          }
        }
        scores.push(M.accuracy(testSet, function (p) { var o = net.forward([p.x, p.y]); return o[1] > o[0] ? 1 : 0; }));
      }
      var mean = scores.reduce(function (a, b) { return a + b; }, 0) / scores.length;
      var sd = Math.sqrt(scores.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / scores.length);
      res = { scores: scores, mean: mean, sd: sd };
      mMean.set(api.fmt(mean * 100, 1), '%');
      mStd.set(api.fmt(sd * 100, 2), '%');
      mCost.set(String(k));
      mRange.set(api.fmt(Math.min.apply(null, scores) * 100, 0) + ' / ' + api.fmt(Math.max.apply(null, scores) * 100, 0));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      // شرائح الطيّات: تدريب رمادي واختبار ملوّن، ونتيجة كل طيّة بجانبها.
      var pad = 24, top = 30, rowH = Math.min(34, (H - top - pad) / k);
      for (var i = 0; i < k; i++) {
        var y = top + i * rowH;
        for (var j = 0; j < k; j++) {
          var x0 = pad + (W - pad * 2 - 150) * j / k;
          var wBar = (W - pad * 2 - 150) / k - 3;
          ctx.fillStyle = j === i ? 'rgba(247,178,63,0.85)' : 'rgba(74,168,224,0.28)';
          ctx.fillRect(x0, y, wBar, rowH - 6);
        }
        M.plot.label(ctx, W - pad - 146, y + rowH / 2 + 3, api.t('طيّة ', 'fold ') + (i + 1) + ': ' + Math.round(res.scores[i] * 100) + '%',
          '#eaf1fa', 'left', 11, 600);
      }
      M.plot.label(ctx, pad, 16, api.t('برتقالي = اختبار هذه الطيّة · أزرق = تدريب', 'orange = this fold’s test · blue = train'),
        'rgba(180,200,220,0.85)', 'left', 10.5);
      // شريط المتوسط والانحراف
      var by = H - 16;
      var mx = res.mean;
      ctx.strokeStyle = 'rgba(55,214,194,0.8)'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(pad, by); ctx.lineTo(W - pad, by); ctx.stroke();
      var px = pad + (W - pad * 2) * mx;
      var spread = (W - pad * 2) * res.sd;
      ctx.fillStyle = 'rgba(55,214,194,0.35)';
      ctx.fillRect(px - spread, by - 4, spread * 2, 8);
      ctx.fillStyle = '#37d6c2'; ctx.beginPath(); ctx.arc(px, by, 4, 0, Math.PI * 2); ctx.fill();
      M.plot.label(ctx, px, by - 12, api.t('المتوسط ', 'mean ') + Math.round(mx * 100) + '%', '#37d6c2', 'center', 10.5, 700);
    }

    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التحقّق المتقاطع بيستغل كل البيانات في القياس، وبيعطيك تقدير مع مجال خطأ. لما k يكبر، كل نموذج بيتدرّب على بيانات أكتر (انحياز أقل) بس التكلفة بتتضاعف. الرقم من غير انحراف رقم ناقص.',
      '<b>Takeaway:</b> Cross-validation measures on all the data and returns an estimate with a spread. Larger k trains each model on more data (less bias) at multiplied cost. A score without its spread is an incomplete score.'));
    st.paint(run);
    run();
  }
});
