LAB.define({
  // المحطة 56 — top-p (nucleus): نأخذ أصغر مجموعة احتمالاتها التراكمية ≥ p.
  // عدد الرموز المحتفظ بها بيتغيّر مع كل توزيع، وده الفرق عن top-k.
  id: 'top-p', num: 56, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 20h18"/><path d="M4 20c4 0 6-14 8-14s4 14 8 14"/><path d="M7 12h10" opacity=".5"/></svg>',
  title: { ar: 'top-p: القصّ المتكيّف', en: 'Top-p: the adaptive cut' },
  subtitle: { ar: 'النواة', en: 'The nucleus' },
  card: { ar: 'بدل عدد ثابت، بناخد أصغر مجموعة بتغطي احتمال p — فالقصّ بيكيّف نفسه.', en: 'Instead of a fixed count, keep the smallest set covering probability p, so the cut adapts itself.' },
  fact: {
    ar: 'top-p بيرتّب الرموز، ويجمع الاحتمالات لحد ما يوصل p، ويحتفظ بالمجموعة دي فقط. لما النموذج واثق، مجموعة صغيرة تكفي؛ ولما يكون متردد، المجموعة تكبر تلقائيًا. عشان كده top-p أنسب من top-k في التوليد المفتوح.',
    en: 'Top-p sorts tokens and accumulates probability until it reaches p, keeping only that set. When the model is confident, a small set suffices; when it is unsure, the set grows automatically. That is why top-p suits open-ended generation better than top-k.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> قارن p = 0.5 وp = 0.95 على نفس التوزيع — عدد الرموز المحتفظ بها بيتغيّر.',
    en: '<b>Try this:</b> compare p = 0.5 with p = 0.95 on the same distribution: the number of kept tokens changes.'
  },
  source: { label: 'Holtzman et al., The curious case of neural text degeneration (ICLR 2020)', url: 'https://arxiv.org/abs/1904.09751' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var words = ['the', 'cat', 'sat', 'on', 'mat', 'and', 'dog', 'ran'];
    var sharpness = 1, pCut = 0.9;

    var mKept = api.metric({ label: { ar: 'رموز محتفظ بها', en: 'Tokens kept' } });
    var mMass = api.metric({ label: { ar: 'الكتلة المغطاة', en: 'Mass covered' } });
    var mVsK = api.metric({ label: { ar: 'يعادل top-k', en: 'Equivalent k' } });
    var mP = api.metric({ label: { ar: 'p', en: 'p' } });

    api.ui.slider(api.panel, { label: { ar: 'حِدّة التوزيع', en: 'Distribution sharpness' }, min: 0.3, max: 3, step: 0.05, value: sharpness,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { sharpness = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'حدّ الاحتمال p', en: 'Probability cut p' }, min: 0.1, max: 0.99, step: 0.01, value: pCut,
      format: function (v) { return v.toFixed(2); }, oninput: function (v) { pCut = v; draw(); } });

    function dist() {
      var logits = [3.4, 2.6, 2.1, 1.7, 1.2, 0.6, 0.2, -0.4];
      return M.softmax(logits.map(function (z) { return z * sharpness; }), 1);
    }

    function draw() {
      var p = dist();
      var order = p.map(function (v, i) { return { v: v, i: i }; }).sort(function (a, b) { return b.v - a.v; });
      var acc = 0, keep = [];
      for (var i = 0; i < order.length; i++) { keep.push(order[i].i); acc += order[i].v; if (acc >= pCut) break; }
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // شريط تراكمي
      var f = M.plot.frame(ctx, W * 0.56, H, { pad: { l: 34, r: 12, t: 26, b: 34 }, xmin: 0, xmax: words.length, ymin: 0, ymax: 1,
        xlabel: api.t('الرموز مرتّبة', 'tokens in order'), ylabel: api.t('احتمال تراكمي', 'cumulative probability') });
      var run = 0;
      order.forEach(function (o, idx) {
        var x0 = f.box.x0 + (f.box.x1 - f.box.x0) * idx / order.length;
        var x1 = f.box.x0 + (f.box.x1 - f.box.x0) * (idx + 1) / order.length;
        var inside = idx < keep.length;
        ctx.fillStyle = inside ? 'rgba(55,214,194,0.55)' : 'rgba(120,140,165,0.16)';
        ctx.fillRect(x0, f.y(run + o.v), x1 - x0, f.y(run) - f.y(run + o.v));
        run += o.v;
        M.plot.label(ctx, (x0 + x1) / 2, f.box.y1 + 16, words[o.i], inside ? '#37d6c2' : 'rgba(150,170,195,0.7)', 'center', 9);
      });
      M.plot.line(ctx, f, [[0, pCut], [words.length, pCut]], 'rgba(247,178,63,0.85)', 1.4, [5, 4]);
      M.plot.label(ctx, f.box.x1 - 8, f.y(pCut) - 6, 'p = ' + pCut.toFixed(2), '#f7b23f', 'right');
      M.plot.label(ctx, 34, 16, api.t('الكتلة التراكمية والحدّ p', 'cumulative mass and the cut p'), 'rgba(180,200,220,0.85)');
      // مقارنة: كم كان top-k سيقصّ
      ctx.save(); ctx.translate(W * 0.58, 0);
      M.plot.label(ctx, 10, 40, api.t('الرموز المحتفظ بها', 'tokens kept'), 'rgba(180,200,220,0.9)', 'left', 11, 700);
      keep.forEach(function (idx, k) {
        M.plot.label(ctx, 10, 70 + k * 24, (k + 1) + '. ' + words[idx], '#37d6c2', 'left', 12, 600);
        M.plot.label(ctx, W * 0.36, 70 + k * 24, (p[idx] * 100).toFixed(1) + '%', 'rgba(200,215,235,0.9)', 'right', 11);
      });
      M.plot.label(ctx, 10, H - 40, api.t('top-k المكافئ: ', 'equivalent top-k: ') + keep.length, '#f7b23f', 'left', 11, 700);
      ctx.restore();
      mKept.set(String(keep.length)); mMass.set((acc * 100).toFixed(1), '%');
      mVsK.set('k=' + keep.length); mP.set(pCut.toFixed(2));
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> top-p بيقيس «قد إيه ثقة» بدل «كام رمز». لما التوزيع حادّ يقصّ بقوة، ولما يكون مسطّحًا يوسّع. النتيجة نص أقل تكرارًا وأقل هلوسة من أخذ عيّنة كاملة.',
      '<b>Takeaway:</b> Top-p measures how much confidence there is rather than how many tokens. It cuts hard when the distribution is sharp and widens when it is flat, giving text that repeats less and hallucinates less than full sampling.'));
  }
});
