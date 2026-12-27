LAB.define({
  // المحطة 67 — العدالة: نفس النموذج، معدل خطأ مختلف بين مجموعتين.
  // الحساب حقيقي: انحدار لوجستيكي على ميزة واحدة، ثم TPR/FPR لكل مجموعة على حدة.
  id: 'fairness', num: 67, category: 'foundations',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 4v16M5 8h14"/><path d="M5 8l-2.5 5h5zM19 8l-2.5 5h5z"/><path d="M8 20h8" opacity=".5"/></svg>',
  title: { ar: 'العدالة: معدل خطأ مختلف لمجموعتين', en: 'Fairness: one model, two error rates' },
  subtitle: { ar: 'التحيّز في البيانات يظهر في القرار', en: 'Bias in the data shows up in the decisions' },
  card: { ar: 'لو المجموعة (أ) ظهرت في بيانات التدريب أقل، النموذج بيتعلّمها أقل — والنتيجة معدل اكتشاف أقل.', en: 'If group A appears less in training, the model learns it less, and its detection rate falls.' },
  fact: {
    ar: 'المعدل الإيجابي الحقيقي (TPR) هو نسبة الحالات الموجبة اللي النموذج لقاها، والمعدل الإيجابي الكاذب (FPR) نسبة الأبرياء اللي اتأشّر عليهم. الفرق بين المجموعتين في TPR معناه إن نفس النموذج بيلاقي الحالات في مجموعة أكتر من التانية. إعادة الوزن بتخلي كل مجموعة تساهم بالتساوي في التدريب، فبتقلل الفرق — بثمن صغير في الدقة الكلية.',
    en: 'True positive rate (TPR) is the share of real positives the model finds; false positive rate (FPR) is the share of negatives it flags. A TPR gap between groups means the same model finds cases in one group more often than the other. Reweighting makes each group contribute equally to training and shrinks the gap, at a small cost in overall accuracy.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شغّل إعادة الوزن وشوف الفرق بين المجموعتين — والدقة الكلية.',
    en: '<b>Try this:</b> turn reweighting on and watch the gap between groups, and the overall accuracy.'
  },
  source: { label: 'Hardt, Price & Srebro, Equality of Opportunity in Supervised Learning (NeurIPS 2016)', url: 'https://arxiv.org/abs/1610.02413' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var reweight = false, thr = 0.5;
    var rnd = M.rng(41);
    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    // المجموعة 0 نادرة في البيانات (25%) وموزّعها أوسع؛ المجموعة 1 أغلبية.
    var pts = [];
    for (var i = 0; i < 600; i++) {
      var g = rnd() < 0.25 ? 0 : 1;
      var y = rnd() < (g === 0 ? 0.45 : 0.35) ? 1 : 0;
      var x = (y ? 1.0 : -0.6) + (g === 0 ? 0.9 : 0.0) + M.gauss(rnd) * 1.0;
      pts.push({ g: g, y: y, x: x });
    }

    var mAcc = api.metric({ label: { ar: 'الدقة الكلية', en: 'Overall accuracy' } });
    var mT0 = api.metric({ label: { ar: 'TPR للمجموعة أ', en: 'TPR group A' } });
    var mT1 = api.metric({ label: { ar: 'TPR للمجموعة ب', en: 'TPR group B' } });
    var mGap = api.metric({ label: { ar: 'فرق TPR', en: 'TPR gap' } });

    api.ui.toggle(api.panel, { label: { ar: 'إعادة الوزن حسب المجموعة', en: 'Reweight by group' }, value: false,
      onchange: function (v) { reweight = v; fit(); } });
    api.ui.slider(api.panel, { label: { ar: 'حد القرار', en: 'Decision threshold' }, min: 0.2, max: 0.8, step: 0.01, value: 0.5, digits: 2,
      oninput: function (v) { thr = v; draw(); } });

    var w = 0, b = 0, rates;
    function fit() {
      // وزن كل نقطة: 1، أو 1/(تكرار مجموعتها) لإعادة الوزن
      var n0 = pts.filter(function (p) { return p.g === 0; }).length;
      var n1 = pts.length - n0;
      w = 0; b = 0;
      for (var ep = 0; ep < 600; ep++) {
        var gw = 0, gb = 0;
        pts.forEach(function (p) {
          var wt = reweight ? (p.g === 0 ? pts.length / (2 * n0) : pts.length / (2 * n1)) : 1;
          var e = (sig(w * p.x + b) - p.y) * wt;
          gw += e * p.x; gb += e;
        });
        w -= 0.35 * gw / pts.length; b -= 0.35 * gb / pts.length;
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var stat = function (g) {
        var tp = 0, fn = 0, fp = 0, tn = 0;
        pts.forEach(function (p) {
          if (p.g !== g) return;
          var pred = sig(w * p.x + b) >= thr ? 1 : 0;
          if (p.y) { if (pred) tp++; else fn++; } else { if (pred) fp++; else tn++; }
        });
        return { tpr: tp / Math.max(1, tp + fn), fpr: fp / Math.max(1, fp + tn), n: tp + fn + fp + tn };
      };
      var A = stat(0), B = stat(1);
      var acc = 0; pts.forEach(function (p) { if ((sig(w * p.x + b) >= thr ? 1 : 0) === p.y) acc++; }); acc /= pts.length;
      mAcc.set(Math.round(acc * 100) + '%');
      mT0.set((A.tpr * 100).toFixed(0) + '%'); mT1.set((B.tpr * 100).toFixed(0) + '%');
      mGap.set(((A.tpr - B.tpr) * 100).toFixed(0) + ' pt');
      mGap.tone(Math.abs(A.tpr - B.tpr) < 0.05 ? '#5bd97a' : Math.abs(A.tpr - B.tpr) < 0.12 ? '#f7b23f' : '#ef6472');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 18, t: 28, b: 36 }, xmin: 0, xmax: 3, ymin: 0, ymax: 1,
        ylabel: api.t('نسبة', 'rate') });
      var items = [[0.5, A.tpr, api.t('أ: TPR', 'A: TPR'), '#37d6c2'], [1.2, B.tpr, api.t('ب: TPR', 'B: TPR'), '#4aa8e0'],
        [2.0, A.fpr, api.t('أ: FPR', 'A: FPR'), 'rgba(247,178,63,0.85)'], [2.7, B.fpr, api.t('ب: FPR', 'B: FPR'), 'rgba(247,178,63,0.5)']];
      items.forEach(function (o) {
        var x = f.x(o[0]);
        ctx.fillStyle = o[3]; ctx.fillRect(x - 22, f.y(o[1]), 44, f.y(0) - f.y(o[1]));
        M.plot.label(ctx, x, f.y(o[1]) - 7, Math.round(o[1] * 100) + '%', '#eaf1fa', 'center', 11, 700);
        M.plot.label(ctx, x, f.box.y1 + 16, o[2], 'rgba(180,200,220,0.9)', 'center', 9);
      });
      M.plot.label(ctx, W - 16, 18, api.t('المجموعة أ 25% من البيانات · ب 75%', 'group A is 25% of the data · B 75%'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); fit();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> العدالة مش خاصية واحدة: TPR متساوي، FPR متساوي، ودقة متساوية بتتناقض مع بعض لو معدلات الأساس مختلفة. المهم إننا نقيسها لكل مجموعة، ونقرر أي تعريف يناسب الاستخدام — والاستخدام هنا هو اللي بيحدد.',
      '<b>Takeaway:</b> Fairness is not one property: equal TPR, equal FPR and equal accuracy conflict once base rates differ. What matters is measuring per group and deciding which definition fits the use, because the use decides.'));
  }
});
