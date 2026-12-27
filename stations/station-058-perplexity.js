LAB.define({
  // المحطة 58 — تقييم نماذج اللغة: إنتروبيا وحيرة (perplexity) من نموذج bigram حقيقي.
  // الأرقام محسوبة على نص اختبار منفصل، والفرق بين التدريب والاختبار معروض.
  id: 'perplexity', num: 58, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 18h16M4 18V6"/><path d="M6 14c3 0 4-6 7-6s4 6 7 6"/><path d="M6 9h3" opacity=".4"/></svg>',
  title: { ar: 'تقييم نماذج اللغة: الحيرة', en: 'Evaluating a language model: perplexity' },
  subtitle: { ar: 'قياس على نص لم يُرَ', en: 'Measured on unseen text' },
  card: { ar: 'الحيرة = «كام خيار النموذج محتار بينهم» لكل رمز. أقل = أفضل.', en: 'Perplexity is how many options the model is torn between per token. Lower is better.' },
  fact: {
    ar: 'الحيرة = 2^الإنتروبيا (أو e^متوسط سالب اللوغاريتم). لو النموذج بيعطي احتمال 1/8 لكل رمز صحيح، فالحيرة 8. تُقاس على نص اختبار منفصل، وإلا فالنموذج بيحفظ النص ويبدو ممتازًا. الفرق بين حيرة التدريب والاختبار هو مقياس الحفظ.',
    en: 'Perplexity = 2^entropy (or e^mean negative log-prob). If the model gives 1/8 probability to the right token, perplexity is 8. It is measured on separate test text, otherwise the model memorises and looks excellent. The gap between train and test perplexity measures memorisation.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> غيّر حجم نص التدريب — الحيرة على الاختبار بتتحسن مع بيانات أكتر.',
    en: '<b>Try this:</b> change the amount of training text: test perplexity improves with more data.'
  },
  source: { label: 'Jurafsky & Martin, Speech and Language Processing (3rd ed.), ch. 3', url: 'https://web.stanford.edu/~jurafsky/slp3/3.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.54 });
    var trainText = 'the cat sat on the mat . the dog sat on the mat . the cat ate the fish . ' +
      'the dog ate the meat . a cat sat on a mat . a dog ran to the park . the cat ran to the mat .';
    var testText = 'the cat sat on the mat . a dog ran to the park . the cat ate the fish . the dog sat on a mat .';
    var share = 1, model, res = null;

    var mPP = api.metric({ label: { ar: 'حيرة الاختبار', en: 'Test perplexity' } });
    var mPT = api.metric({ label: { ar: 'حيرة التدريب', en: 'Train perplexity' } });
    var mGap = api.metric({ label: { ar: 'الفجوة', en: 'Gap' } });
    var mUnk = api.metric({ label: { ar: 'رموز غير معروفة', en: 'Unknown tokens' } });

    api.ui.slider(api.panel, { label: { ar: 'نسبة نص التدريب المستخدم', en: 'Share of training text' }, min: 0.3, max: 1, step: 0.05, value: share,
      format: function (v) { return Math.round(v * 100) + '%'; }, oninput: function (v) { share = v; build(); } });

    function build() {
      var words = trainText.split(' ');
      var used = words.slice(0, Math.max(8, Math.round(words.length * share))).join(' ');
      model = M.bigram(used);
      var tr = model.logprob(trainText.toLowerCase().match(/[a-z']+|[.,!?]/g) || []);
      var te = model.logprob(testText.toLowerCase().match(/[a-z']+|[.,!?]/g) || []);
      var nTr = (trainText.match(/[a-z']+|[.,!?]/g) || []).length - 1;
      var nTe = (testText.match(/[a-z']+|[.!?]/g) || []).length - 1;
      var ppTr = Math.exp(-tr / Math.max(1, nTr)), ppTe = Math.exp(-te / Math.max(1, nTe));
      var unknown = 0;
      (testText.toLowerCase().match(/[a-z']+/g) || []).forEach(function (w) { if (!(w in model.uni)) unknown++; });
      res = { ppTr: ppTr, ppTe: ppTe, unknown: unknown };
      mPP.set(api.fmt(ppTe, 2)); mPT.set(api.fmt(ppTr, 2));
      mGap.set(api.fmt(ppTe - ppTr, 2)); mUnk.set(String(unknown));
      mPP.tone(ppTe < 20 ? '#5bd97a' : '#f7b23f');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var padL = 46, padR = 20, padT = 34, padB = 46;
      var base = H - padB, top = padT;
      var mx = Math.max(res.ppTr, res.ppTe) * 1.25;
      // محور رأسي بسيط
      ctx.strokeStyle = 'rgba(150,175,205,0.35)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, top); ctx.lineTo(padL, base); ctx.lineTo(W - padR, base); ctx.stroke();
      [0, 0.5, 1].forEach(function (f) {
        var y = base - (base - top) * f;
        M.plot.label(ctx, padL - 6, y + 3, (mx * f).toFixed(1), 'rgba(150,175,205,0.8)', 'right', 9);
        if (f > 0) { ctx.strokeStyle = 'rgba(150,175,205,0.12)'; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke(); }
      });
      M.plot.label(ctx, 20, top - 14, api.t('الحيرة (أقل = أفضل)', 'perplexity (lower is better)'), 'rgba(180,200,220,0.9)', 'left', 10);
      var innerW = W - padL - padR, bw = Math.min(90, innerW / 3);
      var items = [[res.ppTr, api.t('تدريب', 'train'), '#4aa8e0'], [res.ppTe, api.t('اختبار', 'test'), '#37d6c2']];
      items.forEach(function (o, i) {
        var cx = padL + innerW * (0.28 + 0.44 * i);
        var h = (base - top) * (o[0] / mx);
        ctx.fillStyle = o[2];
        ctx.fillRect(cx - bw / 2, base - h, bw, h);
        M.plot.label(ctx, cx, base - h - 8, o[0].toFixed(2), '#eaf1fa', 'center', 14, 800);
        M.plot.label(ctx, cx, base + 18, o[1], 'rgba(180,200,220,0.9)', 'center', 11);
      });
      M.plot.label(ctx, W - padR, top - 14, api.t('رموز لم يرها النموذج: ', 'tokens the model never saw: ') + res.unknown,
        res.unknown ? '#ef6472' : '#5bd97a', 'right', 11, 700);
    }
    st.paint(draw); build();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الحيرة مقياس للمفاجأة، لا للصحة: نص سليم باحتمال عالٍ أفضل من نص سليم باحتمال منخفض. لكنها لا تقيس هل الجملة مفيدة أو صحيحة — ولهذا تُقرأ مع تقييم بشري أو مهام محددة.',
      '<b>Takeaway:</b> Perplexity measures surprise, not truth: correct text at high probability beats correct text at low probability. It does not measure whether a sentence is useful or correct, which is why it is read alongside human evaluation or specific tasks.'));
  }
});
