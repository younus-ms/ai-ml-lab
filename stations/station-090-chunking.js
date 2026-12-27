LAB.define({
  // المحطة 90 — نافذة السياق والتقطيع: حجم المقطع والتراكب يحدّدان هل المعلومة توصل ولا لأ.
  id: 'chunking', num: 90, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="6" width="8" height="5" rx="1"/><rect x="12" y="6" width="9" height="5" rx="1" opacity=".7"/><rect x="3" y="14" width="11" height="5" rx="1" opacity=".7"/><rect x="15" y="14" width="6" height="5" rx="1" opacity=".4"/></svg>',
  title: { ar: 'التقطيع: هل المعلومة داخل المقطع؟', en: 'Chunking: is the answer inside the chunk?' },
  subtitle: { ar: 'حجم المقطع والتراكب', en: 'Chunk size and overlap' },
  card: { ar: 'لو المعلومة اتقسمت بين مقطعين، الاسترجاع ممكن يفوّتها.', en: 'If the answer is split across two chunks, retrieval can miss it.' },
  fact: {
    ar: 'مستند طويل بيتقسّم لمقاطع، والاسترجاع بيرجّع أعلى k مقاطع تشابهًا مع السؤال. المقطع الصغير بيخلّي التشابه أدقّ لكنه بيقطّع الجملة؛ التراكب بيمنع القطع لكنه بيزوّد عدد المقاطع. هنا بيتحسب فعليًا: عدد المقاطع، وهل المقطع اللي فيه الإجابة موجود في أعلى k بعد ترتيب تشابه حقيقي.',
    en: 'A long document is split into chunks and retrieval returns the top k by similarity to the question. Small chunks make similarity sharper but cut sentences; overlap prevents cutting but adds chunks. Here the chunk count and whether the chunk holding the answer ranks in the top k are computed from a real similarity ranking.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> مقاطع صغيرة بدون تراكب — الإجابة بتتقسم، والإصابة بتنزل.',
    en: '<b>Try this:</b> small chunks with no overlap: the answer splits and hits fall.'
  },
  source: { label: 'Lewis et al., Retrieval-Augmented Generation (NeurIPS 2020)', url: 'https://arxiv.org/abs/2005.11401' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var size = 5, overlap = 0, topK = 2;
    // مستند: 40 جملة، والإجابة في الجملة 27
    var pool = ['warehouse schedule review', 'delivery route planning note', 'inventory audit reminder',
      'supplier meeting summary', 'packaging cost update', 'customer survey results', 'staff rota change',
      'port congestion report', 'training session plan', 'fuel price watch'];
    var sents = [];
    for (var i = 0; i < 40; i++) sents.push('s' + (i + 1) + ' ' + pool[i % pool.length]);
    var answerIdx = 26;
    sents[answerIdx] = 's' + (answerIdx + 1) + ' refund window is thirty days from delivery';
    sents[7] = 's8 refund process needs a manager approval';
    var query = 'refund window days';

    var mChunks = api.metric({ label: { ar: 'عدد المقاطع', en: 'Chunks' } });
    var mHit = api.metric({ label: { ar: 'الإجابة في أعلى k', en: 'Answer in top k' } });
    var mRank = api.metric({ label: { ar: 'ترتيب مقطع الإجابة', en: 'Answer chunk rank' } });
    var mTokens = api.metric({ label: { ar: 'رموز مسترجعة', en: 'Retrieved tokens' } });

    api.ui.slider(api.panel, { label: { ar: 'حجم المقطع (جمل)', en: 'Chunk size (sentences)' }, min: 1, max: 12, step: 1, value: size,
      oninput: function (v) { size = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'التراكب', en: 'Overlap' }, min: 0, max: 6, step: 1, value: overlap,
      oninput: function (v) { overlap = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'أعلى k', en: 'Top k' }, min: 1, max: 6, step: 1, value: topK,
      oninput: function (v) { topK = v; run(); } });

    var res;
    function run() {
      var step = Math.max(1, size - Math.min(overlap, size - 1));
      var chunks = [];
      for (var i = 0; i < sents.length; i += step) {
        chunks.push({ from: i, to: Math.min(sents.length, i + size), text: sents.slice(i, i + size).join(' ') });
        if (i + size >= sents.length) break;
      }
      var toks = function (s) { return (s.toLowerCase().match(/[a-z]+/g) || []); };
      var df = {};
      chunks.forEach(function (c) { var seen = {}; toks(c.text).forEach(function (w) { if (!seen[w]) { seen[w] = 1; df[w] = (df[w] || 0) + 1; } }); });
      var N = chunks.length, q = toks(query);
      var scored = chunks.map(function (c) {
        var tf = {}, words = toks(c.text);
        words.forEach(function (w) { tf[w] = (tf[w] || 0) + 1; });
        var v = {}, norm = 0;
        Object.keys(tf).forEach(function (w) { v[w] = (tf[w] / words.length) * Math.log((N + 1) / ((df[w] || 0) + 0.5)); norm += v[w] * v[w]; });
        norm = Math.sqrt(norm) || 1;
        var dot = 0;
        q.forEach(function (w) { if (v[w]) dot += (v[w] / norm) * (1 / Math.sqrt(q.length)); });
        var has = c.from <= answerIdx && answerIdx < c.to;
        return { c: c, score: dot, has: has };
      }).sort(function (a, b) { return b.score - a.score; });
      var rank = scored.findIndex(function (s) { return s.has; }) + 1;
      res = { scored: scored, rank: rank, chunks: chunks.length };
      mChunks.set(String(chunks.length));
      mHit.set(rank > 0 && rank <= topK ? api.t('نعم', 'yes') : api.t('لا', 'no'));
      mRank.set(rank ? String(rank) : '-');
      mTokens.set(String(scored.slice(0, topK).reduce(function (a, s) { return a + (s.c.to - s.c.from); }, 0)));
      mHit.tone(rank > 0 && rank <= topK ? '#5bd97a' : '#ef6472');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var rowH = Math.min(34, (H - 78) / res.chunks);
      var shown = res.scored.slice(0, Math.min(res.chunks, Math.floor((H - 90) / rowH)));
      M.plot.label(ctx, 20, 22, api.t('الترتيب · المقطع · الجمل · التشابه', 'rank · chunk · sentences · similarity'), 'rgba(160,185,215,0.85)', 'left', 9);
      shown.forEach(function (s, i) {
        var y = 46 + i * rowH;
        var inTop = i < topK;
        if (inTop) { ctx.fillStyle = 'rgba(55,214,194,0.10)'; ctx.fillRect(14, y - 14, W - 28, rowH - 2); }
        if (s.has) { ctx.fillStyle = 'rgba(247,178,63,0.18)'; ctx.fillRect(14, y - 14, W - 28, rowH - 2); }
        M.plot.label(ctx, 20, y, String(i + 1), 'rgba(180,200,220,0.9)', 'left', 10, 700);
        M.plot.label(ctx, 48, y, api.t('جمل ', 'sent ') + (s.c.from + 1) + '–' + s.c.to, s.has ? '#f7b23f' : '#cfdcec', 'left', 10, s.has ? 800 : 500);
        if (s.has) M.plot.label(ctx, 190, y, api.t('الإجابة هنا', 'answer here'), '#f7b23f', 'left', 9, 700);
        M.plot.label(ctx, W - 20, y, s.score.toFixed(3), inTop ? '#37d6c2' : 'rgba(180,200,220,0.85)', 'right', 10, 700);
      });
      if (res.chunks > shown.length) M.plot.label(ctx, 20, H - 14, api.t('+' + (res.chunks - shown.length) + ' مقطع تحته', '+' + (res.chunks - shown.length) + ' more below'), 'rgba(160,185,215,0.7)', 'left', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التقطيع قرار هندسي: صغير = تشابه أدقّ لكن الجملة تتقسم؛ كبير = سياق كامل لكن التشابه بيضعف لأن المقطع فيه كلام كتير. التراكب حل وسط بثمن عدد مقاطع أكبر، ولهذا بيُختبر على أسئلة حقيقية مش على حدس.',
      '<b>Takeaway:</b> Chunking is an engineering choice: small gives sharper similarity but splits sentences; large keeps context but dilutes similarity. Overlap is a compromise that costs more chunks, which is why it is tested on real questions rather than guessed.'));
  }
});
