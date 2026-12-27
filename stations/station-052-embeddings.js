LAB.define({
  // المحطة 52 — التضمينات وتشابه الجيب: الكلمات بقت متجهات، والمعنى بقى مسافة.
  // المتجهات مبنية من مصفوفة تجاور PPMI على نص صغير، والتشابه محسوب فعليًا.
  id: 'embeddings', num: 52, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="7" cy="9" r="2"/><circle cx="14" cy="7" r="2"/><circle cx="17" cy="15" r="2"/><circle cx="8" cy="17" r="2"/><path d="M9 9l3-1M15 9l1 4M15 16l-5 1" opacity=".6"/></svg>',
  title: { ar: 'التضمينات: المعنى بقى مسافة', en: 'Embeddings: meaning becomes distance' },
  subtitle: { ar: 'تشابه الجيب', en: 'Cosine similarity' },
  card: { ar: 'كل كلمة متجه، والكلمات اللي بتظهر في سياق واحد بتقرب من بعضها.', en: 'Every word is a vector, and words that share contexts end up close together.' },
  fact: {
    ar: 'نبني مصفوفة تجاور: كم مرة ظهرت كل كلمة قريبة من كل كلمة. بعدين نحوّلها لـ PPMI (نقيس المفاجأة: مشاهدات أكتر من المتوقّع)، فتصبح الكلمة متجهًا بأبعاد = عدد الكلمات. التشابه = جيب الزاوية بين المتجهين، وبيتجاهل الطول (تكرار الكلمة). الأرقام كلها من النص الموجود في المحطة.',
    en: 'Build a co-occurrence matrix: how often each word appears near each other word, then convert to PPMI (surprise: seen more than expected). Each word becomes a vector whose dimensions are the vocabulary, and similarity is the cosine between vectors, ignoring length (word frequency). Every number here comes from the text in the station.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اختار كلمة وشوف أقرب جيرانها — «قطة» هتلاقي جيرانها حيوانات وأفعال القطط.',
    en: '<b>Try this:</b> pick a word and read its nearest neighbours: “cat” lands among animals and cat verbs.'
  },
  source: { label: 'Mikolov et al., word2vec (NIPS 2013); Levy & Goldberg, Neural word embedding as implicit matrix factorization (NIPS 2014)', url: 'https://arxiv.org/abs/1301.3781' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var corpus = 'the cat sat on the mat . the dog sat on the rug . the cat chased the mouse . ' +
      'the dog chased the cat . a cat likes fish . a dog likes meat . the kitten is a small cat . ' +
      'the puppy is a small dog . fish swim in water . dogs run in parks . cats sleep on mats .';
    var words = ['cat', 'dog', 'kitten', 'puppy', 'fish', 'mat', 'chased', 'sat', 'small', 'likes'];
    var win = 2, sel = 0, vecs = {};

    var mSel = api.metric({ label: { ar: 'الكلمة', en: 'Word' } });
    var mNN = api.metric({ label: { ar: 'أقرب جار', en: 'Nearest neighbour' } });
    var mSim = api.metric({ label: { ar: 'التشابه', en: 'Similarity' } });
    var mDim = api.metric({ label: { ar: 'أبعاد المتجه', en: 'Vector size' } });

    api.ui.slider(api.panel, { label: { ar: 'الكلمة المختارة', en: 'Selected word' }, min: 0, max: words.length - 1, step: 1, value: sel,
      format: function (v) { return words[v]; }, oninput: function (v) { sel = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'نافذة السياق', en: 'Context window' }, min: 1, max: 4, step: 1, value: win,
      oninput: function (v) { win = v; build(); } });

    function build() {
      var toks = corpus.toLowerCase().match(/[a-z']+/g) || [];
      var idx = {}; words.forEach(function (w, i) { idx[w] = i; });
      var C = words.map(function () { return new Array(words.length).fill(0); });
      var rowSum = new Array(words.length).fill(0), total = 0;
      for (var i = 0; i < toks.length; i++) {
        if (!(toks[i] in idx)) continue;
        for (var d = 1; d <= win; d++) {
          [i - d, i + d].forEach(function (j) {
            if (j < 0 || j >= toks.length || !(toks[j] in idx)) return;
            C[idx[toks[i]]][idx[toks[j]]] += 1 / d;    // القريب يوزن أكتر
            rowSum[idx[toks[i]]] += 1 / d; total += 1 / d;
          });
        }
      }
      // PPMI: log( (C·total) / (rowSum · colSum) ) مع قصّ عند الصفر.
      var colSum = new Array(words.length).fill(0);
      words.forEach(function (_, c) { words.forEach(function (_, r) { colSum[c] += C[r][c]; }); });
      vecs = {};
      words.forEach(function (w, r) {
        var v = [];
        words.forEach(function (_, c) {
          var expected = rowSum[r] * colSum[c] / (total || 1);
          var pmi = C[r][c] > 0 ? Math.log((C[r][c] / (total || 1)) / (expected / (total || 1) || 1e-9)) : 0;
          v.push(Math.max(0, pmi));
        });
        vecs[w] = v;
      });
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var n = words.length, cell = Math.min((W * 0.55) / n, (H - 90) / n), ox = 70, oy = 60;
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
        var s = M.cosine(vecs[words[i]], vecs[words[j]]);
        var t = (s + 1) / 2;
        ctx.fillStyle = 'rgba(' + Math.round(40 + 200 * t) + ',' + Math.round(120 + 60 * (1 - Math.abs(t - 0.5) * 2)) + ',' + Math.round(220 - 140 * t) + ',0.9)';
        ctx.fillRect(ox + j * cell, oy + i * cell, cell - 1.5, cell - 1.5);
        if (cell > 26) M.plot.label(ctx, ox + j * cell + cell / 2 - 1, oy + i * cell + cell / 2 + 4, s.toFixed(2), t > 0.6 ? '#04070d' : '#dbe7f5', 'center', 8.5);
      }
      for (var k = 0; k < n; k++) {
        M.plot.label(ctx, ox + k * cell + cell / 2 - 1, oy - 8, words[k], i === undefined ? '' : 'rgba(180,200,220,0.85)', 'center', 8.5);
        M.plot.label(ctx, ox - 8, oy + k * cell + cell / 2 + 3, words[k], k === sel ? '#37d6c2' : 'rgba(180,200,220,0.85)', 'right', 9, k === sel ? 700 : 500);
      }
      M.plot.label(ctx, ox - 8, oy - 24, api.t('مصفوفة تشابه الجيب بين الكلمات', 'cosine similarity between words'), 'rgba(180,200,220,0.85)', 'left', 10);
      // قائمة أقرب الجيران
      var list = words.map(function (w) { return { w: w, s: M.cosine(vecs[words[sel]], vecs[w]) }; })
        .filter(function (o) { return o.w !== words[sel]; })
        .sort(function (a, b) { return b.s - a.s; }).slice(0, 5);
      ctx.save(); ctx.translate(W * 0.72, 0);
      M.plot.label(ctx, 0, 40, api.t('أقرب جيران «', 'nearest neighbours of “') + words[sel] + '»', 'rgba(180,200,220,0.9)', 'left', 11, 700);
      list.forEach(function (o, i) {
        M.plot.label(ctx, 0, 70 + i * 26, o.w, '#eaf1fa', 'left', 13, 600);
        M.plot.label(ctx, W * 0.24, 70 + i * 26, o.s.toFixed(3), '#37d6c2', 'right', 12, 700);
        ctx.fillStyle = 'rgba(55,214,194,0.25)';
        ctx.fillRect(0, 76 + i * 26, Math.max(2, (W * 0.24) * Math.max(0, o.s)), 3);
      });
      ctx.restore();
      mSel.set(words[sel]); mNN.set(list.length ? list[0].w : '—');
      mSim.set(list.length ? list[0].s.toFixed(3) : '—'); mDim.set(String(words.length));
    }
    st.paint(draw); build();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التضمين مش سحر: هو إحصاء سياق. الكلمات اللي بتشارك السياق بتشارك الاتجاه، ولهذا التشابه بيعبّر عن معنى عملي. النماذج الكبيرة بتتعلم التضمينات بالتدريب، لكن المنطق نفسه: السياق بيحدّد المعنى.',
      '<b>Takeaway:</b> An embedding is not magic: it is context statistics. Words that share contexts share directions, so similarity expresses usable meaning. Large models learn embeddings by training, but the logic is the same: context defines meaning.'));
  }
});
