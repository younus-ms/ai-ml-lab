LAB.define({
  // المحطة 69 — الأمثلة داخل السياق: النموذج بيستنتج القاعدة من الأمثلة اللي قبله.
  // النموذج هنا أقرب جار على متجهات حروف ثنائية — حساب حقيقي، مش تمثيل للنموذج اللغوي.
  id: 'in-context', num: 69, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 9h6M7 13h10M7 16h4" opacity=".6"/></svg>',
  title: { ar: 'الأمثلة داخل السياق', en: 'In-context examples' },
  subtitle: { ar: 'القاعدة بتتعلّم من الطلب نفسه', en: 'The rule is learned from the request itself' },
  card: { ar: 'كل مثال بتضيفه بيدّي النموذج دليلًا أكتر على القاعدة — لحد نقطة التشبّع.', en: 'Each example gives the model more evidence about the rule, up to saturation.' },
  fact: {
    ar: 'في التعلّم داخل السياق مفيش تحديث أوزان: الأمثلة بتبقى جزء من المدخل، والنموذج بيستنتج القاعدة منها. هنا النموذج المبسّط هو أقرب جار على متجهات حروف: بيقارن الكلمة الجديدة بالأمثلة ويأخد تصنيف أقربها. الدقة بترتفع مع عدد الأمثلة لحد ما الأمثلة تبقى كافية — وبعد كده الزيادة بتضيف طولًا مش دقة.',
    en: 'In in-context learning no weights update: examples sit inside the input and the model infers the rule from them. The simplified model here is a nearest neighbour over character-bigram vectors: it compares the new word with the examples and takes the nearest label. Accuracy rises with the number of examples until they are enough, after which extra examples add length, not accuracy.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> k من 0 لـ8 — عند صفر أمثلة النموذج بيخمّن، والدقة بتطلع مع أول أمثلة.',
    en: '<b>Try this:</b> k from 0 to 8: with zero examples the model guesses, and accuracy climbs with the first few.'
  },
  source: { label: 'Brown et al., Language Models are Few-Shot Learners (NeurIPS 2020)', url: 'https://arxiv.org/abs/2005.14165' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    // المهمة: هل الكلمة «طويلة» (5 حروف أو أكتر)؟ القاعدة مخفية عن النموذج.
    // الكلمات مولّدة من جذور وصيغ، فالكلمات الطويلة بتشترك في مقاطع مع أمثلة طويلة.
    var roots = ['كتب', 'درس', 'علم', 'حسب', 'شعر', 'نظر'];
    var forms = function (r) { return [r, r + 'ة', 'م' + r + 'ة', 'ال' + r, r + 'ات', 'م' + r + 'ين']; };
    var pool = [];
    roots.forEach(function (r) { pool = pool.concat(forms(r)); });
    var label = function (w) { return w.replace(/\s/g, '').length >= 5 ? 1 : 0; };
    var vec = function (w) {
      var v = {}, s = '^' + w + '$';
      for (var i = 0; i < s.length - 1; i++) { var k = s[i] + s[i + 1]; v[k] = (v[k] || 0) + 1; }
      return v;
    };
    var cos = function (a, b) {
      var dot = 0, na = 0, nb = 0, k;
      for (k in a) { na += a[k] * a[k]; if (b[k]) dot += a[k] * b[k]; }
      for (k in b) nb += b[k] * b[k];
      return na && nb ? dot / Math.sqrt(na * nb) : 0;
    };
    var rnd = M.rng(3);
    var shuffled = M.shuffle(pool.slice(), rnd);
    var test = shuffled.slice(0, 10), trainPool = shuffled.slice(10);
    var k = 4;

    var mAcc = api.metric({ label: { ar: 'دقة على كلمات جديدة', en: 'Accuracy on new words' } });
    var mRule = api.metric({ label: { ar: 'قاعدة المهمة', en: 'Task rule' } });
    var mBest = api.metric({ label: { ar: 'أفضل مثال', en: 'Closest example' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الأمثلة k', en: 'Number of examples k' }, min: 0, max: 12, step: 1, value: k,
      oninput: function (v) { k = v; draw(); } });

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var ex = trainPool.slice(0, k);
      var ok = 0, rows = [];
      test.forEach(function (w) {
        var vw = vec(w), best = null, bs = -1;
        ex.forEach(function (e) { var s = cos(vw, vec(e)); if (s > bs) { bs = s; best = e; } });
        var pred = best ? label(best) : 0;
        if (pred === label(w)) ok++;
        rows.push({ w: w, pred: pred, truth: label(w), near: best, s: bs });
      });
      var acc = ok / test.length;
      mAcc.set(Math.round(acc * 100) + '%'); mRule.set(api.t('طويلة = 5+ حروف', 'long = 5+ letters'));
      mBest.set(k ? (rows[0].near || '-') : api.t('لا مثال', 'no example'));
      mAcc.tone(acc > 0.8 ? '#5bd97a' : acc > 0.6 ? '#f7b23f' : '#ef6472');

      // قائمة الأمثلة
      M.plot.label(ctx, 20, 24, api.t('الأمثلة في السياق', 'examples in context'), 'rgba(170,195,220,0.9)', 'left', 10, 700);
      var line = ex.map(function (e) { return e + '→' + (label(e) ? 'طويلة' : 'قصيرة'); }).join(' · ');
      M.plot.label(ctx, 20, 42, k ? line : api.t('(مفيش أمثلة — النموذج بيخمّن)', '(no examples: the model guesses)'), '#cfdcec', 'left', 9);

      // جدول الاختبار
      var y = 70, rowH = Math.min(22, (H - 100) / Math.max(1, test.length));
      M.plot.label(ctx, 20, y - 8, api.t('كلمة', 'word'), 'rgba(150,175,205,0.8)', 'left', 9);
      M.plot.label(ctx, 190, y - 8, api.t('تنبؤ', 'predicted'), 'rgba(150,175,205,0.8)', 'left', 9);
      M.plot.label(ctx, 300, y - 8, api.t('الحقيقة', 'truth'), 'rgba(150,175,205,0.8)', 'left', 9);
      M.plot.label(ctx, 400, y - 8, api.t('أقرب مثال', 'nearest example'), 'rgba(150,175,205,0.8)', 'left', 9);
      rows.forEach(function (r, i) {
        var yy = y + i * rowH;
        M.plot.label(ctx, 20, yy, r.w, '#e6eef8', 'left', 10);
        M.plot.label(ctx, 190, yy, r.pred ? api.t('طويلة', 'long') : api.t('قصيرة', 'short'), r.pred === r.truth ? '#5bd97a' : '#ef6472', 'left', 10);
        M.plot.label(ctx, 300, yy, r.truth ? api.t('طويلة', 'long') : api.t('قصيرة', 'short'), 'rgba(180,200,220,0.9)', 'left', 10);
        M.plot.label(ctx, 400, yy, (r.near || '-') + ' (' + r.s.toFixed(2) + ')', 'rgba(150,175,205,0.85)', 'left', 9);
      });
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الأمثلة بتحدّد القاعدة، وترتيبها ومحتواها بيغيّروا النتيجة: مثال واحد غلط بيضلّل النموذج. القاعدة العملية: أمثلة قليلة متنوّعة وصحيحة أفضل من كتير متشابهة — وكل مثال بيستهلك من نافذة السياق.',
      '<b>Takeaway:</b> Examples define the rule, and their content and order change the answer: one wrong example misleads the model. The practical rule is a few varied, correct examples rather than many similar ones, and every example spends context window.'));
  }
});
