LAB.define({
  // المحطة 98 — خريطة الانتباه على جملة: أي كلمة بتبص على أي كلمة.
  id: 'attention-sentence', num: 98, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="3" width="18" height="18" rx="2" opacity=".4"/><path d="M8 3v18M16 3v18M3 8h18M3 16h18" opacity=".5"/><circle cx="8" cy="16" r="2.2"/><circle cx="16" cy="8" r="2.2"/></svg>',
  title: { ar: 'خريطة الانتباه على جملة', en: 'Attention over a sentence' },
  subtitle: { ar: 'ضرب نقطي، softmax، ودرجة حرارة', en: 'Dot products, softmax, temperature' },
  card: { ar: 'اختار كلمة وشوف مين بتبص عليه فعلًا.', en: 'Pick a word and see what it attends to.' },
  fact: {
    ar: 'المتجهات هنا متدرّبة من تكرار الكلمات في مدونة صغيرة (PPMI + SVD)، والانتباه بيتحسب فعليًا: درجة = q·k/√d ثم softmax. التحويلان Q وK هنا إسقاطان ثابتان ببذرة معروفة، فالمحطة بتوضّح هندسة الانتباه مش نموذجًا مدرَّبًا لمهمة. درجة الحرارة بتحدد هل التوزيع بيتركّز على كلمة واحدة ولا بيتوزّع.',
    en: 'The vectors come from word co-occurrence in a small corpus (PPMI + SVD) and attention is computed for real: score = q·k/√d, then softmax. The Q and K transforms here are fixed seeded projections, so this station shows the geometry of attention rather than a task-trained head. Temperature decides whether the distribution concentrates on one word or spreads.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> نزّل درجة الحرارة — التوزيع بيتوزّع على كلمات أكتر.',
    en: '<b>Try this:</b> raise the temperature: the distribution spreads over more words.'
  },
  source: { label: 'Vaswani et al., Attention Is All You Need (NeurIPS 2017)', url: 'https://arxiv.org/abs/1706.03762' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.62 });
    var rnd = M.rng(98);
    var sent = ['the', 'model', 'reads', 'the', 'sentence', 'and', 'attends', 'to', 'the', 'context'];
    var corpus = [
      'the model reads the sentence and attends to the context',
      'the model attends to the context of the sentence',
      'a model reads a sentence and attends to a context',
      'the context of the sentence is read by the model',
      'attention reads the context and the sentence',
      'the sentence attends to the model and the context',
      'a sentence has a context and a model reads it',
      'the model reads the context of the sentence'
    ].map(function (s) { return s.split(' '); });
    // PPMI على نافذة 2 ثم متجهات بأبعاد 8 عبر SVD مبسّط (قيم مفردة أولى)
    var vocab = {}, words = [];
    corpus.forEach(function (s) { s.forEach(function (w) { if (!(w in vocab)) { vocab[w] = words.length; words.push(w); } }); });
    var V = words.length, C = [];
    for (var i = 0; i < V; i++) C.push(M.zeros(V));
    corpus.forEach(function (s) {
      for (var i = 0; i < s.length; i++) for (var d = 1; d <= 2; d++) {
        if (i + d < s.length) { C[vocab[s[i]]][vocab[s[i + d]]]++; C[vocab[s[i + d]]][vocab[s[i]]]++; }
      }
    });
    var tot = 0;
    for (var a = 0; a < V; a++) for (var b = 0; b < V; b++) tot += C[a][b];
    var rowS = M.zeros(V), colS = M.zeros(V);
    for (var a2 = 0; a2 < V; a2++) for (var b2 = 0; b2 < V; b2++) { rowS[a2] += C[a2][b2]; colS[b2] += C[a2][b2]; }
    var P = [];
    for (var a3 = 0; a3 < V; a3++) {
      var row = M.zeros(V);
      for (var b3 = 0; b3 < V; b3++) {
        var pmi = Math.log((C[a3][b3] * tot) / Math.max(1e-9, rowS[a3] * colS[b3]));
        row[b3] = Math.max(0, pmi);
      }
      P.push(row);
    }
    // متجهات: أخذ أول 8 أعمدة من PPMI مع تسوية (تقريب بسيط لتحليل القيم المفردة)
    var dim = 8, emb = [];
    for (var a4 = 0; a4 < V; a4++) {
      var v = M.zeros(dim), norm = 0;
      for (var b4 = 0; b4 < V; b4++) { v[b4 % dim] += P[a4][b4]; norm += P[a4][b4] * P[a4][b4]; }
      norm = Math.sqrt(norm) || 1;
      for (var k = 0; k < dim; k++) v[k] /= norm;
      emb.push(v);
    }
    var Wq = M.mat(dim, dim, rnd, 0.6), Wk = M.mat(dim, dim, rnd, 0.6);
    function proj(W, x) { var out = M.zeros(dim); for (var i = 0; i < dim; i++) { var s = 0; for (var j = 0; j < dim; j++) s += W[i][j] * x[j]; out[i] = s; } return out; }
    var temp = 1, qIdx = 4;
    var mTop = api.metric({ label: { ar: 'أعلى كلمة', en: 'Top word' } });
    var mEnt = api.metric({ label: { ar: 'إنتروبيا', en: 'Entropy (bits)' } });
    var mFocus = api.metric({ label: { ar: 'تركيز', en: 'Focus share' } });
    var mQ = api.metric({ label: { ar: 'الكلمة المفتاحية', en: 'Query word' } });

    api.ui.slider(api.panel, { label: { ar: 'الكلمة المفتاحية (موضع)', en: 'Query position' }, min: 0, max: sent.length - 1, step: 1, value: 4,
      format: function (v) { return '#' + (v + 1) + ' ' + sent[v]; }, oninput: function (v) { qIdx = v; run(); } });
    api.ui.slider(api.panel, { label: { ar: 'درجة الحرارة', en: 'Temperature' }, min: 0.3, max: 3, step: 0.1, value: 1, digits: 1,
      oninput: function (v) { temp = v; run(); } });

    var A = null;
    function run() {
      var Q = [], K = [];
      sent.forEach(function (w) { Q.push(proj(Wq, emb[vocab[w]])); K.push(proj(Wk, emb[vocab[w]])); });
      var att = M.attention(Q, K, K, null);
      // درجة الحرارة بتُطبّق على كل الصفوف قبل الـsoftmax من جديد
      A = att.scores.map(function (row) { return M.softmax(row.map(function (v) { return v / temp; }), 1); });
      var qRow = A[qIdx];
      var best = 0;
      for (var i = 1; i < qRow.length; i++) if (qRow[i] > qRow[best]) best = i;
      var ent = 0;
      qRow.forEach(function (p) { if (p > 1e-9) ent -= p * Math.log(p) / Math.LN2; });
      mTop.set(sent[best] + ' #' + (best + 1)); mEnt.set(ent.toFixed(2));
      mFocus.set(Math.round(qRow[best] * 100) + '%'); mQ.set('#' + (qIdx + 1));
      draw();
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!A) return;
      var padL = 90, padT = 74, n = sent.length;
      var cw = Math.min(64, (W - padL - 40) / n), chh = Math.min(38, (H - padT - 60) / n);
      // رؤوس الأعمدة
      sent.forEach(function (w, j) {
        ctx.save(); ctx.translate(padL + j * cw + cw / 2, padT - 10); ctx.rotate(-Math.PI / 4);
        M.plot.label(ctx, 0, 0, w, j === qIdx ? '#f7b23f' : 'rgba(180,200,220,0.9)', 'left', 9, j === qIdx ? 800 : 500);
        ctx.restore();
      });
      sent.forEach(function (w, i) {
        M.plot.label(ctx, padL - 10, padT + i * chh + chh / 2 + 3, w, i === qIdx ? '#f7b23f' : 'rgba(180,200,220,0.9)', 'right', 9, i === qIdx ? 800 : 500);
      });
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
        var a = A[i][j];
        ctx.fillStyle = i === qIdx ? 'rgba(55,214,194,' + (0.05 + 0.9 * a) + ')' : 'rgba(74,168,224,' + (0.03 + 0.55 * a) + ')';
        ctx.fillRect(padL + j * cw, padT + i * chh, cw - 2, chh - 2);
        if (i === qIdx) {
          M.plot.label(ctx, padL + j * cw + cw / 2 - 1, padT + i * chh + chh / 2 + 3, Math.round(a * 100) + '',
            a > 0.35 ? '#04121c' : 'rgba(230,245,255,0.85)', 'center', 8, 700);
        }
      }
      M.plot.label(ctx, padL, H - 26, api.t('الصف المضيء: توزيع انتباه الكلمة المفتاحية على كل كلمة',
        'lit row: the query word\'s attention over every word'), 'rgba(170,190,215,0.85)', 'left', 9);
      M.plot.label(ctx, W - 20, 22, api.t('درجة الحرارة ', 'temperature ') + temp.toFixed(1), '#f7b23f', 'right', 10, 700);
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الانتباه توزيع احتمالي مش اختيار: كل كلمة بتاخد وزن، والـsoftmax بيمنع الأوزان إنها تخرج عن المجموع 1. درجة الحرارة تحدد حِدّة التوزيع، والقصّ على كلمة واحدة بيخسّر السياق اللي حوالين المعنى.',
      '<b>Takeaway:</b> Attention is a distribution, not a choice: every word gets a weight and the softmax keeps the weights summing to one. Temperature sets how sharp the distribution is, and collapsing onto one word loses the surrounding context.'));
  }
});
