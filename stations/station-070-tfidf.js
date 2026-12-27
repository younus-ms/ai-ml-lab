LAB.define({
  // المحطة 70 — الاسترجاع بـTF-IDF: ترتيب مستندات حقيقي بحساب التكرار والأوزان.
  id: 'tfidf', num: 70, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg>',
  title: { ar: 'الاسترجاع بـTF-IDF', en: 'Retrieval with TF-IDF' },
  subtitle: { ar: 'الكلمة النادرة بتفرق أكتر', en: 'A rare word carries more weight' },
  card: { ar: 'بنرتّب المستندات بتشابه الكلمات مع السؤال، مع تقليل وزن الكلمات الشائعة.', en: 'Rank documents by word overlap with the query, down-weighting common words.' },
  fact: {
    ar: 'TF هو تكرار الكلمة في المستند، وIDF هو لوغاريتم (عدد المستندات / عدد المستندات اللي فيها الكلمة) — فكلمة موجودة في كل المستندات وزنها يقرب من صفر. المتجه بيتطوّل لوحدة، والترتيب بالضرب النقطي (جيب تمام الزاوية). إطفاء IDF بيخلّي الكلمات الشائعة تسيطر على الترتيب.',
    en: 'TF is a word’s count in a document; IDF is log(total documents / documents containing the word), so a word in every document weighs almost nothing. Vectors are normalised to unit length and ranked by dot product (cosine). Turning IDF off lets common words dominate the ranking.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> اكتب «سعر الشحن» ثم اقفل IDF — شوف الترتيب بيتلخبط.',
    en: '<b>Try this:</b> search “shipping price” then turn IDF off: the ranking scrambles.'
  },
  source: { label: 'Robertson & Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond (2009)', url: 'https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.55 });
    var docs = [
      { t: { ar: 'سياسة الشحن', en: 'Shipping policy' }, body: 'shipping cost delivery free over 500 cairo giza days' },
      { t: { ar: 'الاسترجاع والاستبدال', en: 'Returns and exchanges' }, body: 'returns refund exchange 30 days receipt condition' },
      { t: { ar: 'الضمان', en: 'Warranty' }, body: 'warranty repair two years electronics receipt service' },
      { t: { ar: 'طرق الدفع', en: 'Payment methods' }, body: 'payment card cash instalments months bank transfer' },
      { t: { ar: 'ساعات العمل', en: 'Opening hours' }, body: 'hours open sunday thursday nine six friday closed' },
      { t: { ar: 'التركيب', en: 'Installation' }, body: 'installation service cairo included technician visit' },
      { t: { ar: 'خصم الطلبة', en: 'Student discount' }, body: 'student discount card fifteen percent verification' },
      { t: { ar: 'الطلبات الكبيرة', en: 'Bulk orders' }, body: 'bulk orders quote twenty units delivery schedule' },
      { t: { ar: 'نقاط الولاء', en: 'Loyalty points' }, body: 'loyalty points reward ten pounds spend account' },
      { t: { ar: 'اتصل بنا', en: 'Contact us' }, body: 'contact phone email support hours address' }
    ];
    var query = 'shipping cost delivery', useIdf = true, k = 3;

    var mTop = api.metric({ label: { ar: 'أفضل مستند', en: 'Top document' } });
    var mScore = api.metric({ label: { ar: 'درجته', en: 'Its score' } });
    var mHits = api.metric({ label: { ar: 'كلمات السؤال المطابقة', en: 'Query words matched' } });
    var mTerms = api.metric({ label: { ar: 'كلمات مميّزة', en: 'Distinct terms' } });

    api.ui.text(api.panel, { label: { ar: 'السؤال', en: 'Query' }, value: query, oninput: function (v) { query = v; run(); } });
    api.ui.toggle(api.panel, { label: { ar: 'وزن IDF', en: 'IDF weighting' }, value: true, onchange: function (v) { useIdf = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'عدد النتائج', en: 'Results shown' }, min: 1, max: 10, step: 1, value: k, oninput: function (v) { k = v; run(); } });

    var res;
    function run() {
      var toks = function (s) { return (s.toLowerCase().match(/[a-z\u0600-\u06FF]+/g) || []); };
      var N = docs.length, df = {};
      docs.forEach(function (d) { var seen = {}; toks(d.body).forEach(function (w) { if (!seen[w]) { seen[w] = 1; df[w] = (df[w] || 0) + 1; } }); });
      var q = toks(query);
      var scored = docs.map(function (d) {
        var tf = {}, words = toks(d.body);
        words.forEach(function (w) { tf[w] = (tf[w] || 0) + 1; });
        var v = {}, norm = 0;
        Object.keys(tf).forEach(function (w) {
          var idf = useIdf ? Math.log((N + 1) / (df[w] + 0.5)) : 1;
          v[w] = (tf[w] / words.length) * idf;
          norm += v[w] * v[w];
        });
        norm = Math.sqrt(norm) || 1;
        var qn = 0, qv = {};
        q.forEach(function (w) { if (!qv[w]) { qv[w] = (useIdf ? Math.log((N + 1) / ((df[w] || 0) + 0.5)) : 1); qn += qv[w] * qv[w]; } });
        qn = Math.sqrt(qn) || 1;
        var dot = 0, hits = 0;
        Object.keys(qv).forEach(function (w) { if (v[w]) { dot += (v[w] / norm) * (qv[w] / qn); hits++; } });
        return { d: d, score: dot, hits: hits };
      }).sort(function (a, b) { return b.score - a.score; });
      res = { scored: scored, q: q };
      mTop.set(api.pick(scored[0].d.t)); mScore.set(scored[0].score.toFixed(3));
      mHits.set(scored[0].hits + ' / ' + q.length); mTerms.set(String(Object.keys(df).length));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      M.plot.label(ctx, 20, 24, api.t('الترتيب', 'rank'), 'rgba(150,175,205,0.85)', 'left', 9);
      M.plot.label(ctx, 70, 24, api.t('المستند', 'document'), 'rgba(150,175,205,0.85)', 'left', 9);
      M.plot.label(ctx, W - 20, 24, api.t('التشابه', 'similarity'), 'rgba(150,175,205,0.85)', 'right', 9);
      var rowH = Math.min(30, (H - 70) / 10);
      res.scored.slice(0, k).forEach(function (r, i) {
        var y = 48 + i * rowH;
        var w = Math.max(0.001, r.score) * (W - 260);
        ctx.fillStyle = i === 0 ? 'rgba(55,214,194,0.35)' : 'rgba(74,168,224,0.16)';
        ctx.fillRect(60, y - 13, w, rowH - 6);
        M.plot.label(ctx, 20, y, String(i + 1), 'rgba(180,200,220,0.9)', 'left', 11, 700);
        M.plot.label(ctx, 70, y, api.pick(r.d.t), '#e6eef8', 'left', 11, i === 0 ? 800 : 500);
        M.plot.label(ctx, W - 20, y, r.score.toFixed(3), i === 0 ? '#37d6c2' : 'rgba(180,200,220,0.9)', 'right', 11, 700);
      });
      var rest = res.scored.length - k;
      if (rest > 0) M.plot.label(ctx, 70, 48 + k * rowH + 6, api.t('+ ' + rest + ' مستندًا في الأسفل', '+ ' + rest + ' more below'), 'rgba(150,175,205,0.7)', 'left', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> IDF بيعلي الكلمات اللي بتفرّق، واللي بيتكرر في كل المستندات بيبقى بلا قيمة تقريبًا. الاسترجاع الجيد بيبدأ من سؤال فيه كلمات محددة، وTF-IDF أبسط من التضمينات لكنه واضح ومحسوب بالكامل.',
      '<b>Takeaway:</b> IDF raises words that discriminate; a word in every document is nearly worthless. Good retrieval starts with a specific query, and TF-IDF is simpler than embeddings but transparent and fully computed.'));
  }
});
