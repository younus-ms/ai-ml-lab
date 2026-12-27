LAB.define({
  // المحطة 74 — التوليد على مستوى الحرف: نموذج ثلاثي الحروف محسوب من نص، وتوليد بخطوة واحدة.
  id: 'char-generation', num: 74, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M5 6h9M5 12h14M5 18h7"/><path d="M18 15l2 3-2 3" opacity=".6"/></svg>',
  title: { ar: 'التوليد حرفًا حرفًا', en: 'Generating one character at a time' },
  subtitle: { ar: 'نموذج لغوي صغير جدًا', en: 'A very small language model' },
  card: { ar: 'النموذج بيتوقّع الحرف التالي من آخر حرفين — والتوليد تكرار لهذا التوقّع.', en: 'The model predicts the next character from the last two, and generation repeats that prediction.' },
  fact: {
    ar: 'نموذج الحروف بيبني جدول احتمالات لكل سياق (آخر حرفين). التوليد بيختار حرفًا من التوزيع، ويضيفه للسياق، ويكرر. الحرارة بتغيّر شكل الاختيار: حرارة منخفضة = نص مألوف ومتكرر، عالية = تنوّع وأخطاء. وكل ده نفس المبدأ اللي في النماذج الكبيرة، بس بذاكرة أطول بكثير.',
    en: 'A character model builds a probability table per context (the last two characters). Generation samples a character, appends it to the context, and repeats. Temperature changes the choice: low gives familiar, repetitive text; high gives variety and errors. This is the same principle as large models, with far longer memory.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرارة 0.2 بعدين 1.2 — الأول بيكرر، والتاني بيخترع حروفًا غريبة.',
    en: '<b>Try this:</b> temperature 0.2 then 1.2: the first repeats, the second invents odd characters.'
  },
  source: { label: 'Karpathy, The Unreasonable Effectiveness of Recurrent Neural Networks (2015)', url: 'http://karpathy.github.io/2015/05/21/rnn-effectiveness/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var corpus = 'الذكاء الاصطناعي يتعلم من البيانات. النموذج يتوقع الحرف التالي من السياق. ' +
      'كلما زادت البيانات تحسن التوقع. التعلم يحتاج بيانات كثيرة وحسابا طويلا. ' +
      'النموذج الصغير يتعلم الانماط و يكررها.';
    var temp = 0.8, len = 90, out = '', lastDist = null, lastCtx = '';

    // جدول ثلاثي الحروف: السياق = آخر حرفين
    var table = {};
    for (var i = 2; i < corpus.length; i++) {
      var ctx = corpus[i - 2] + corpus[i - 1];
      (table[ctx] = table[ctx] || {});
      table[ctx][corpus[i]] = (table[ctx][corpus[i]] || 0) + 1;
    }
    var rnd = M.rng(19);

    var mChars = api.metric({ label: { ar: 'حروف مولّدة', en: 'Characters generated' } });
    var mCtx = api.metric({ label: { ar: 'سياقات مختلفة', en: 'Distinct contexts' } });
    var mEnt = api.metric({ label: { ar: 'إنتروبيا التوزيع', en: 'Distribution entropy' } });
    var mTemp = api.metric({ label: { ar: 'الحرارة', en: 'Temperature' } });

    api.ui.slider(api.panel, { label: { ar: 'الحرارة', en: 'Temperature' }, min: 0.1, max: 1.6, step: 0.05, value: temp, digits: 2,
      oninput: function (v) { temp = v; gen(); } });
    api.ui.slider(api.panel, { label: { ar: 'طول النص', en: 'Length' }, min: 30, max: 220, step: 10, value: len,
      oninput: function (v) { len = v; gen(); } });
    api.ui.button(api.panel, { label: { ar: 'ولّد من جديد', en: 'Generate again' }, onclick: gen });

    function gen() {
      var ctx = 'ال', s = ctx;
      for (var i = 0; i < len; i++) {
        var dist = table[ctx];
        if (!dist) { ctx = 'ال'; s += ' '; continue; }
        var keys = Object.keys(dist), counts = keys.map(function (k) { return dist[k]; });
        var sum = counts.reduce(function (a, b) { return a + b; }, 0);
        var probs = M.softmax(counts.map(function (c) { return Math.log(c / sum); }), temp);
        var r = rnd(), acc = 0, pick = keys[0];
        for (var j = 0; j < keys.length; j++) { acc += probs[j]; if (r <= acc) { pick = keys[j]; break; } }
        s += pick; ctx = ctx[1] + pick;
        if (j === 0 && i === len - 1) lastDist = { keys: keys, probs: probs };
      }
      out = s;
      lastCtx = ctx;
      // توزيع سياق البداية «ال» للعرض — عنده بدائل متعددة فيبان التوزيع فعلًا
      var ctxShow = 'ال';
      var d = table[ctxShow] || table['ال'];
      var ks = Object.keys(d || {}), cs = ks.map(function (k) { return d[k]; });
      var sm = cs.reduce(function (a, b) { return a + b; }, 0) || 1;
      lastDist = { keys: ks, probs: M.softmax(cs.map(function (c) { return Math.log(c / sm); }), temp) };
      lastCtx = ctxShow;
      var ent = 0; lastDist.probs.forEach(function (p) { if (p > 0) ent -= p * Math.log(p); });
      mChars.set(String(out.length)); mCtx.set(String(Object.keys(table).length));
      mEnt.set(ent.toFixed(2) + ' ' + api.t('بت', 'bits')); mTemp.set(temp.toFixed(2));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // النص المولّد، سطرًا سطرًا
      M.plot.label(ctx, 20, 26, api.t('النص المولّد', 'generated text'), 'rgba(170,195,220,0.9)', 'left', 10, 700);
      M.plot.font(ctx, 15, 500); ctx.fillStyle = '#e6eef8'; ctx.textAlign = 'left';
      var words = out.split(' '), line = '', y = 54;
      for (var i = 0; i < words.length; i++) {
        var test = line ? line + ' ' + words[i] : words[i];
        if (ctx.measureText(test).width > W - 44) { ctx.fillText(line, 20, y); y += 24; line = words[i]; }
        else line = test;
      }
      if (line) { ctx.fillText(line, 20, y); y += 24; }

      // توزيع الحرف التالي
      if (lastDist && lastDist.keys.length) {
        var base = H - 26, top = Math.max(y + 40, H - 150);
        M.plot.label(ctx, 20, top - 10, api.t('توزيع الحرف التالي (سياق البداية)', 'next-character distribution (starting context)'), 'rgba(170,195,220,0.9)', 'left', 10);
        var n = lastDist.keys.length, bw = Math.min(34, (W - 60) / n);
        for (var k = 0; k < n; k++) {
          var x = 24 + k * (bw + 6), h = (base - top - 10) * lastDist.probs[k];
          ctx.fillStyle = 'rgba(55,214,194,0.7)';
          ctx.fillRect(x, base - h, bw, h);
          M.plot.label(ctx, x + bw / 2, base + 12, lastDist.keys[k] === ' ' ? '␣' : lastDist.keys[k], 'rgba(180,200,220,0.9)', 'center', 10);
          if (lastDist.probs[k] > 0.12) M.plot.label(ctx, x + bw / 2, base - h - 4, Math.round(lastDist.probs[k] * 100) + '%', '#cfdcec', 'center', 8);
        }
      }
    }
    st.paint(draw); gen();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> نموذج الحروف بيعيد إنتاج أنماط النص اللي شافه، ومش بيفهم معنى. التوليد هو أخذ عيّنة متكرر من توزيع شرطي — وكل ما السياق أطول، كل ما التوقّع أدق. الفرق بينه وبين النماذج الكبيرة هو حجم السياق والبيانات، مش المبدأ.',
      '<b>Takeaway:</b> A character model reproduces patterns it saw and understands no meaning. Generation is repeated sampling from a conditional distribution, and the longer the context the sharper the prediction. The difference from large models is context and data, not principle.'));
  }
});
