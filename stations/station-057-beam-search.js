LAB.define({
  // المحطة 57 — البحث الشعاعي: نوسّع أفضل k مسارات في كل خطوة، لا واحدًا فقط.
  // النموذج هنا bigram حقيقي محسوب من نص، والمسارات باحتمالاتها الفعلية.
  id: 'beam-search', num: 57, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 12h6M9 12l6-6M9 12l6 6"/><circle cx="18" cy="6" r="2"/><circle cx="18" cy="18" r="2"/><circle cx="18" cy="12" r="2"/></svg>',
  title: { ar: 'البحث الشعاعي: أكثر من مسار في نفس الوقت', en: 'Beam search: more than one path at a time' },
  subtitle: { ar: 'توليد حسّاس للاحتمال', en: 'Likelihood-driven generation' },
  card: { ar: 'بدل اختيار أفضل رمز كل خطوة، بنحتفظ بأفضل k مسارات كاملة.', en: 'Instead of the best token at each step, keep the best k whole paths.' },
  fact: {
    ar: 'الجشع (k=1) بيختار أفضل رمز الآن، وأحيانًا يفوّت جملة أفضل ككل. البحث الشعاعي بيحتفظ بـk مسارات ويوسّعها كلها، ويرتّبها بمجموع لوغاريتمات الاحتمال (أي حاصل الضرب). k أكبر = جملة أدقّ احتماليًا لكن أبطأ وأكثر تكرارًا.',
    en: 'Greedy (k=1) takes the best token now and can miss a better sentence overall. Beam search keeps k paths, expands them all, and ranks by the sum of log-probabilities (the product). Larger k gives a more probable sentence, at the cost of speed and repetition.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> k = 1 بعدين 4 — شوف المسار الفائز واحتماله بيختلفوا.',
    en: '<b>Try this:</b> k = 1 then 4: the winning path and its probability change.'
  },
  source: { label: 'Freitag & Al-Onaizan, Beam search strategies for neural machine translation (2017)', url: 'https://arxiv.org/abs/1702.01806' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var corpus = 'the cat sat on the mat . the cat ate the fish . the dog sat on the mat . ' +
      'the dog ate the meat . a cat sat on a mat . a dog sat on a mat . the cat ran to the mat .';
    var model = M.bigram(corpus);
    var k = 3, len = 6, res = null;

    var mBest = api.metric({ label: { ar: 'أفضل مسار', en: 'Best path' } });
    var mLp = api.metric({ label: { ar: 'مجموع اللوغاريتم', en: 'Total log-prob' } });
    var mPaths = api.metric({ label: { ar: 'مسارات فحصت', en: 'Paths explored' } });
    var mK = api.metric({ label: { ar: 'عرض الشعاع', en: 'Beam width' } });

    api.ui.slider(api.panel, { label: { ar: 'عرض الشعاع k', en: 'Beam width k' }, min: 1, max: 5, step: 1, value: k,
      oninput: function (v) { k = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'طول التوليد', en: 'Generation length' }, min: 3, max: 9, step: 1, value: len,
      oninput: function (v) { len = v; run(); } });

    function run() { res = M.beam(model, 'the', k, len); draw(); }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      // كل خطوة صف، والمسارات أعمدة
      var rows = res.steps.length;
      var rowH = Math.min(40, (H - 80) / Math.max(1, rows));
      res.steps.forEach(function (step, r) {
        step.slice(0, k).forEach(function (b, c) {
          var x = 40 + c * ((W - 80) / Math.max(1, k));
          var y = 50 + r * rowH;
          var alpha = 0.15 + 0.5 * Math.max(0, 1 + b.lp / 20);
          ctx.fillStyle = 'rgba(55,214,194,' + Math.min(0.85, alpha) + ')';
          ctx.fillRect(x, y, (W - 90) / Math.max(1, k) - 8, rowH - 8);
          M.plot.label(ctx, x + 6, y + rowH / 2 + 2, b.toks.slice(-2).join(' '), '#04070d', 'left', 10, 700);
          M.plot.label(ctx, x + (W - 90) / Math.max(1, k) - 16, y + rowH / 2 + 2, b.lp.toFixed(1), 'rgba(4,7,13,0.85)', 'right', 9);
        });
      });
      M.plot.label(ctx, 40, 34, api.t('كل صف خطوة توليد · كل عمود مسار · الرقم = مجموع اللوغاريتم', 'each row is a step · each column a path · number = total log-prob'), 'rgba(180,200,220,0.85)');
      var best = res.beams[0];
      mBest.set(best.toks.join(' ')); mLp.set(best.lp.toFixed(2));
      mPaths.set(String(rows * k)); mK.set(String(k));
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> البحث الشعاعي بيحسّن احتمال الجملة، مش بالضرورة جودتها: النص المولّد بيه يميل للتكرار والجمل المألوفة. ولهذا في المحادثة بنستخدم أخذ عيّنات مع top-p، وفي الترجمة الآلية بنستخدم الشعاع.',
      '<b>Takeaway:</b> Beam search improves a sentence’s probability, not necessarily its quality: output tends to repeat and settle on familiar phrasing. That is why chat uses sampling with top-p while machine translation uses beams.'));
  }
});
