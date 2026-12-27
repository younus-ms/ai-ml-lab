LAB.define({
  // المحطة 53 — التقطيع BPE: النموذج بيتعلّم يدمج أكثر زوج متكرر، خطوة بخطوة.
  // الدمجات محسوبة من النص الموجود في المحطة، والتقطيع معروض بالنتيجة الفعلية.
  id: 'tokenization', num: 53, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 7h5M4 12h9M4 17h6"/><path d="M14 7h6M16 12h4M13 17h7" opacity=".6"/></svg>',
  title: { ar: 'التقطيع: النموذج بيقرأ قطعًا مش حروفًا', en: 'Tokenisation: the model reads pieces, not letters' },
  subtitle: { ar: 'دمج الأزواج', en: 'Byte-pair merges' },
  card: { ar: 'كل خطوة بتدمج أكثر زوج حروف تكرارًا — فالكلمات الشائعة بتبقى قطعة واحدة.', en: 'Each step merges the most frequent pair, so common words end up as a single piece.' },
  fact: {
    ar: 'BPE بيبدأ بالحروف، ويعدّ أزواج الحروف المتجاورة في النص، ويدمج أكثرها تكرارًا في رمز واحد، ويكرّر. النتيجة مفردات تغطي النص بأقل عدد قطع. عشان كده النموذج بيدفع لكل «قطعة» مش لكل حرف، والكلمات الغريبة بتتقسم لقطع مألوفة.',
    en: 'BPE starts from characters, counts adjacent pairs in the text, merges the most frequent pair into one symbol, and repeats. The result is a vocabulary that covers the text with few pieces. That is why a model pays per token, not per letter, and why rare words split into familiar pieces.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد الدمجات لـ 30 وشوف الكلمة بتتقسم لقطع أقل وأطول.',
    en: '<b>Try this:</b> raise merges to 30 and watch the word split into fewer, longer pieces.'
  },
  source: { label: 'Sennrich, Haddow & Birch, Subword units (ACL 2016); Karpathy, minbpe', url: 'https://aclanthology.org/P16-1162/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var text = 'low lower lowest newer newest wider widest low lower low newer low wider ' +
      'the cat sat on the mat the cat likes the mat a lower cat a newer mat';
    var merges = 12, word = 'lowest', bpe;

    var mRules = api.metric({ label: { ar: 'عدد الدمجات', en: 'Merges' } });
    var mPieces = api.metric({ label: { ar: 'قطع الكلمة', en: 'Pieces' } });
    var mVocab = api.metric({ label: { ar: 'حجم المفردات', en: 'Vocabulary' } });
    var mBest = api.metric({ label: { ar: 'أكثر زوج تكرارًا', en: 'Top pair' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد الدمجات', en: 'Merges' }, min: 0, max: 30, step: 1, value: merges,
      oninput: function (v) { merges = v; build(); } });
    api.ui.text(api.panel, { label: { ar: 'كلمة للتقطيع', en: 'Word to split' }, value: word, maxLength: 20,
      oninput: function (v) { word = v; build(); } });

    function build() {
      bpe = M.bpe(text, merges);
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // قائمة الدمجات
      M.plot.label(ctx, 16, 24, api.t('الدمجات بالترتيب', 'merges in order'), 'rgba(180,200,220,0.9)', 'left', 11, 700);
      bpe.rules.slice(0, 14).forEach(function (r, i) {
        var y = 48 + i * 20;
        M.plot.label(ctx, 16, y, (i + 1) + '. ' + r.a + ' + ' + r.b + ' → ' + r.a + r.b, 'rgba(200,215,235,0.9)', 'left', 11);
        M.plot.label(ctx, W * 0.34, y, '(' + r.count + ')', 'rgba(150,170,195,0.9)', 'right', 10.5);
      });
      // تقطيع الكلمة
      ctx.save(); ctx.translate(W * 0.40, 0);
      M.plot.label(ctx, 0, 24, api.t('تقطيع الكلمة', 'splitting the word'), 'rgba(180,200,220,0.9)', 'left', 11, 700);
      var pieces = bpe.apply(word || 'lowest');
      var x = 0;
      pieces.forEach(function (p, i) {
        var wpx = Math.max(26, p.length * 13 + 14);
        ctx.fillStyle = 'rgba(55,214,194,' + (0.14 + 0.1 * (i % 3)) + ')';
        ctx.strokeStyle = 'rgba(55,214,194,0.6)'; ctx.lineWidth = 1;
        ctx.fillRect(x, 44, wpx, 34); ctx.strokeRect(x, 44, wpx, 34);
        M.plot.label(ctx, x + wpx / 2, 66, p, '#dbe7f5', 'center', 12, 700);
        x += wpx + 6;
      });
      M.plot.label(ctx, 0, 100, api.t('عدد القطع: ', 'pieces: ') + pieces.length, 'rgba(180,200,220,0.85)', 'left', 10.5);
      // مقارنة: كل الكلمات بعد نفس الدمجات
      M.plot.label(ctx, 0, 140, api.t('أمثلة على كلمات أخرى', 'other words after the same merges'), 'rgba(180,200,220,0.9)', 'left', 11, 700);
      ['lower', 'newest', 'wider', 'the'].forEach(function (w2, i) {
        var ps = bpe.apply(w2);
        M.plot.label(ctx, 0, 166 + i * 22, w2 + ':  ' + ps.join(' | '), '#93a6c0', 'left', 11);
      });
      ctx.restore();
      mRules.set(String(bpe.rules.length)); mPieces.set(String(pieces.length));
      mVocab.set(String(Object.keys(bpe.vocab).length));
      mBest.set(bpe.rules.length ? bpe.rules[0].a + bpe.rules[0].b : '—');
    }
    st.paint(draw); build();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التقطيع قرار تصميمي: بيحدّد طول السياق وتكلفة النموذج وقدرته على تمثيل الكلمات النادرة. لغة زي العربية بتتقطّع لقطع أكتر من الإنجليزية، وده يفسّر جزءًا من فرق التكلفة.',
      '<b>Takeaway:</b> Tokenisation is a design decision: it sets context length, cost and the ability to represent rare words. A language like Arabic splits into more pieces than English, which explains part of the cost difference.'));
  }
});
