LAB.define({
  // المحطة 59 — الضبط الدقيق مقابل الاسترجاع: ذاكرة داخل الأوزان أم مستندات خارجها؟
  // النموذج هنا ذاكرة بحثية مبسّطة (جدول)، والاسترجاع تشابه جيبي حقيقي على متجهات كلمات.
  id: 'finetune-vs-rag', num: 59, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="4" width="7" height="16" rx="1.5"/><rect x="14" y="4" width="7" height="16" rx="1.5"/><path d="M12 4v16" opacity=".4"/></svg>',
  title: { ar: 'الضبط الدقيق أم الاسترجاع؟', en: 'Fine-tuning or retrieval?' },
  subtitle: { ar: 'ذاكرة داخل الأوزان مقابل مستندات خارجية', en: 'Memory in the weights vs documents outside' },
  card: { ar: 'الضبط الدقيق بيحفظ المعلومة جوه؛ الاسترجاع بيجيبها من مستند وقت السؤال.', en: 'Fine-tuning bakes a fact in; retrieval fetches it at question time.' },
  fact: {
    ar: 'الضبط الدقيق بيحطّ المعلومة في الأوزان، وده معناه إنها بتبقى موجودة دايمًا لكن صعب تتغيّر وتغرق مع بيانات تانية. الاسترجاع (RAG) بيسيب المعلومة في مستند، ويجيب أقرب مقطع لكل سؤال — دقيق ومتحدّث، لكن لو الاسترجاع فشل الإجابة تفشل. المحطة بتقيس الاتنين على أسئلة النموذج شافها وأسئلة لأ.',
    en: 'Fine-tuning puts the fact in the weights: always available, hard to change, and it can blur with other data. Retrieval (RAG) leaves the fact in a document and fetches the nearest passage per question: precise and updatable, but if retrieval misses the answer misses. The station measures both on questions the model saw and questions it did not.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> قلّل عدد العناصر المحفوظة — دقة الضبط الدقيق بتنزل، والاسترجاع بيفضل زي ما هو.',
    en: '<b>Try this:</b> cut the number of memorised items: fine-tuning accuracy drops, retrieval holds.'
  },
  source: { label: 'Lewis et al., Retrieval-Augmented Generation (NeurIPS 2020)', url: 'https://arxiv.org/abs/2005.11401' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var items = [
      { k: 'refund window', a: 'refunds within 30 days', w: 'refund window days return money' },
      { k: 'shipping cost', a: 'free over 500 EGP', w: 'shipping cost delivery price' },
      { k: 'warranty', a: 'two years on electronics', w: 'warranty guarantee repair years' },
      { k: 'support hours', a: '9 to 6, Sunday to Thursday', w: 'support hours phone open' },
      { k: 'payment plans', a: 'instalments over 6 months', w: 'payment plans instalments months' },
      { k: 'returns address', a: 'Giza warehouse, gate 3', w: 'returns address warehouse giza' },
      { k: 'student discount', a: '15 percent with a student card', w: 'student discount card percent' },
      { k: 'bulk orders', a: 'quote above 20 units', w: 'bulk orders quote units' },
      { k: 'installation', a: 'included inside Cairo', w: 'installation cairo included service' },
      { k: 'loyalty points', a: 'one point per 10 EGP', w: 'loyalty points reward spend' }
    ];
    var seen = 6, thr = 0.32;
    var vec = function (s) { var v = {}; s.split(' ').forEach(function (w) { v[w] = (v[w] || 0) + 1; }); return v; };
    var cos = function (a, b) {
      var dot = 0, na = 0, nb = 0, k;
      for (k in a) { na += a[k] * a[k]; if (b[k]) dot += a[k] * b[k]; }
      for (k in b) nb += b[k] * b[k];
      return (na && nb) ? dot / Math.sqrt(na * nb) : 0;
    };
    var mFT = api.metric({ label: { ar: 'دقة الضبط الدقيق (أسئلة جديدة)', en: 'Fine-tune accuracy (new)' } });
    var mRAG = api.metric({ label: { ar: 'دقة الاسترجاع (أسئلة جديدة)', en: 'RAG accuracy (new)' } });
    var mAbs = api.metric({ label: { ar: 'امتناع الاسترجاع', en: 'RAG abstentions' } });
    var mQ = api.metric({ label: { ar: 'أسئلة جديدة', en: 'New questions' } });

    api.ui.slider(api.panel, { label: { ar: 'عناصر محفوظة في الأوزان', en: 'Items memorised in weights' }, min: 2, max: 10, step: 1, value: seen,
      oninput: function (v) { seen = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'حد قبول الاسترجاع', en: 'Retrieval accept threshold' }, min: 0.05, max: 0.8, step: 0.01, value: thr,
      digits: 2, oninput: function (v) { thr = v; run(); } });

    var res;
    function run() {
      var mem = items.slice(0, seen);
      var fresh = items.slice(seen);
      var ftOk = 0, ragOk = 0, abst = 0;
      var rows = [];
      fresh.forEach(function (it) {
        // الضبط الدقيق: بيردّ بأقرب حاجة حفظها (ومش عارف إن السؤال جديد)
        var best = mem[0], bv = -1;
        mem.forEach(function (m) { var s = cos(vec(it.w), vec(m.w)); if (s > bv) { bv = s; best = m; } });
        var ftAns = best.a, ftRight = best === it;
        // الاسترجاع: بيقبل لو التشابه فوق الحد، وإلا يمتنع
        var bv2 = -1, best2 = null;
        items.forEach(function (m) { var s = cos(vec(it.w), vec(m.w)); if (s > bv2) { bv2 = s; best2 = m; } });
        var ragAns = bv2 >= thr ? best2.a : null;
        if (!ragAns) abst++;
        if (ftRight) ftOk++;
        if (ragAns === it.a) ragOk++;
        rows.push({ q: it.k, ft: ftAns, ftRight: ftRight, rag: ragAns, ragRight: ragAns === it.a, s: bv2 });
      });
      res = { rows: rows, ft: ftOk, rag: ragOk, abst: abst, n: fresh.length, seen: seen };
      mFT.set(fresh.length ? Math.round(100 * ftOk / fresh.length) + '%' : '-');
      mRAG.set(fresh.length ? Math.round(100 * ragOk / fresh.length) + '%' : '-');
      mAbs.set(String(abst)); mQ.set(String(fresh.length));
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!res) return;
      var colX = [24, W * 0.3, W * 0.63];
      M.plot.label(ctx, colX[0], 22, api.t('السؤال', 'question'), 'rgba(160,185,215,0.9)', 'left', 10, 700);
      M.plot.label(ctx, colX[1], 22, api.t('ضبط دقيق', 'fine-tuned'), 'rgba(160,185,215,0.9)', 'left', 10, 700);
      M.plot.label(ctx, colX[2], 22, api.t('استرجاع', 'retrieval'), 'rgba(160,185,215,0.9)', 'left', 10, 700);
      var rowH = Math.min(30, (H - 60) / Math.max(1, res.rows.length));
      res.rows.forEach(function (r, i) {
        var y = 44 + i * rowH;
        if (i % 2 === 0) { ctx.fillStyle = 'rgba(255,255,255,0.02)'; ctx.fillRect(12, y - 12, W - 24, rowH); }
        M.plot.label(ctx, colX[0], y, r.q, '#cfdcec', 'left', 10);
        M.plot.label(ctx, colX[1], y, r.ft, r.ftRight ? '#5bd97a' : '#ef6472', 'left', 9);
        M.plot.label(ctx, colX[2], y, r.rag ? r.rag : api.t('(امتنع)', '(abstains)'),
          r.ragRight ? '#5bd97a' : (r.rag ? '#ef6472' : '#f7b23f'), 'left', 9);
      });
      M.plot.label(ctx, 24, H - 12, api.t('أخضر = إجابة صحيحة · أحمر = إجابة خاطئة · أصفر = امتناع',
        'green = correct · red = wrong · amber = abstained'), 'rgba(150,175,205,0.85)', 'left', 9);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المعلومة اللي بتتغيّر كتير مكانها المستند مش الأوزان. الضبط الدقيق أنسب للأسلوب والمهارة، والاسترجاع أنسب للحقائق — والأفضل عادةً الاتنين مع بعض: نموذج مضبوط بيقرأ مستندات مسترجعة.',
      '<b>Takeaway:</b> Facts that change often belong in documents, not weights. Fine-tuning suits style and skill, retrieval suits facts, and the usual answer is both: a tuned model that reads retrieved documents.'));
  }
});
