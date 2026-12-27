LAB.define({
  // المحطة 91 — تقييم الترجمة بتداخل الـn-grams: دقة مقصوصة + عقوبة إيجاز.
  id: 'bleu', num: 91, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 7h16M4 12h10M4 17h7"/><path d="M16 14l3 3-3 3" opacity=".7"/></svg>',
  title: { ar: 'قياس الترجمة: تداخل الـn-grams', en: 'Scoring a translation: n-gram overlap' },
  subtitle: { ar: 'دقة مقصوصة وعقوبة إيجاز', en: 'Clipped precision and a brevity penalty' },
  card: { ar: 'عدّل الجملة وشوف كل رتبة n-gram بتحسب إزاي.', en: 'Edit the sentence and watch each n-gram order score.' },
  fact: {
    ar: 'BLEU بيحسب لكل رتبة n: عدد الـn-grams اللي في المرشّح والموجودة في المرجع، مقصوصة بعدد مرات ظهورها في المرجع (عشان التكرار مش يزوّد النتيجة)، مقسومة على كل n-grams المرشّح. بعدين المتوسط الهندسي للرتب الأربعة × عقوبة الإيجاز BP = exp(1 − r/c) لو c < r. مفيش معنى للدقة لو الجملة قصيرة، ولهذا العقوبة موجودة.',
    en: 'For each order n, BLEU counts the candidate n-grams that appear in the reference, clipped to how often the reference contains them (so repetition cannot inflate the score), divided by all candidate n-grams. It then takes the geometric mean over four orders times the brevity penalty BP = exp(1 − r/c) when c < r. Precision without length control is meaningless, which is why the penalty exists.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> كرّر كلمة صح مرات — الدقة مش بتزيد بفضل القصّ.',
    en: '<b>Try this:</b> repeat a correct word: clipping stops precision from rising.'
  },
  source: { label: 'Papineni et al., BLEU: a Method for Automatic Evaluation of Machine Translation (ACL 2002)', url: 'https://aclanthology.org/P02-1040/' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.5 });
    var ref = 'the cat sat on the mat'.split(' ');
    var cand = 'the cat is on the mat'.split(' ');
    var stats = null;

    var mB1 = api.metric({ label: { ar: 'دقة 1-gram', en: '1-gram precision' } });
    var mB2 = api.metric({ label: { ar: 'دقة 2-gram', en: '2-gram precision' } });
    var mBP = api.metric({ label: { ar: 'عقوبة الإيجاز', en: 'Brevity penalty' } });
    var mScore = api.metric({ label: { ar: 'BLEU', en: 'BLEU' } });

    var input = api.ui.text(api.panel, { label: { ar: 'الترجمة المرشّحة', en: 'Candidate translation' }, value: cand.join(' '),
      oninput: function (v) { cand = v.trim().length ? v.trim().split(/\s+/) : []; run(); } });
    api.ui.button(api.panel, { label: { ar: 'جملة مطابقة', en: 'Exact match' }, ghost: true, onclick: function () { input.set(ref.join(' ')); cand = ref.slice(); run(); } });
    api.ui.button(api.panel, { label: { ar: 'تكرار مبالغ', en: 'Over-repetition' }, ghost: true, onclick: function () { var s = 'the the the the cat sat on the mat'; input.set(s); cand = s.split(' '); run(); } });

    function ngrams(a, n) { var out = []; for (var i = 0; i + n <= a.length; i++) out.push(a.slice(i, i + n).join(' ')); return out; }
    function run() {
      var res = { p: [], hit: [], total: [] };
      for (var n = 1; n <= 4; n++) {
        var cn = ngrams(cand, n), rn = ngrams(ref, n);
        var refCount = {}; rn.forEach(function (g) { refCount[g] = (refCount[g] || 0) + 1; });
        var used = {}, hit = 0, marks = [];
        cn.forEach(function (g) {
          var ok = refCount[g] && (used[g] || 0) < refCount[g];
          if (ok) { used[g] = (used[g] || 0) + 1; hit++; }
          marks.push({ g: g, ok: !!ok });
        });
        res.p.push(cn.length ? hit / cn.length : 0);
        res.hit.push(hit); res.total.push(cn.length);
        if (n === 1) res.marks = marks;
      }
      var c = cand.length, r = ref.length;
      res.bp = c === 0 ? 0 : (c >= r ? 1 : Math.exp(1 - r / c));
      var logsum = 0, okAll = true;
      res.p.forEach(function (v) { if (v <= 0) okAll = false; logsum += Math.log(v || 1e-12); });
      res.bleu = c === 0 ? 0 : res.bp * Math.exp(logsum / 4);
      stats = res;
      mB1.set((res.p[0] * 100).toFixed(0) + '%'); mB2.set((res.p[1] * 100).toFixed(0) + '%');
      mBP.set(res.bp.toFixed(2)); mScore.set((res.bleu * 100).toFixed(1));
      mScore.tone(res.bleu > 0.4 ? '#5bd97a' : res.bleu > 0.15 ? '#f7b23f' : '#ef6472');
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      if (!stats) return;
      var top = 40, bh = 26, gap = 18;
      M.plot.label(ctx, 20, 22, api.t('دقة كل رتبة (مقصوصة)', 'precision per order (clipped)'), 'rgba(160,185,215,0.85)', 'left', 9);
      var barW = W - 200;
      for (var n = 0; n < 4; n++) {
        var y = top + n * (bh + gap);
        var frac = stats.p[n];
        ctx.fillStyle = 'rgba(255,255,255,0.05)'; ctx.fillRect(20, y, barW, bh);
        ctx.fillStyle = frac > 0.6 ? 'rgba(55,214,194,0.75)' : frac > 0.3 ? 'rgba(247,178,63,0.75)' : 'rgba(239,100,114,0.7)';
        ctx.fillRect(20, y, Math.max(2, barW * frac), bh);
        M.plot.label(ctx, 30, y + bh / 2 + 1, (n + 1) + '-gram  ' + stats.hit[n] + '/' + stats.total[n], '#0a1220', 'left', 10, 800);
        M.plot.label(ctx, 20 + barW + 14, y + bh / 2 + 1, (frac * 100).toFixed(0) + '%', '#cfdcec', 'left', 11, 700);
      }
      var yy = top + 4 * (bh + gap) + 10;
      M.plot.label(ctx, 20, yy, api.t('عقوبة الإيجاز', 'brevity penalty') + '  ' + stats.bp.toFixed(3), 'rgba(180,200,220,0.9)', 'left', 10);
      M.plot.label(ctx, 20, yy + 22, api.t('BLEU = عقوبة الإيجاز × المتوسط الهندسي = ', 'BLEU = brevity penalty × geometric mean = ') + (stats.bleu * 100).toFixed(1),
        '#f7b23f', 'left', 12, 800);
      // شرائط 1-grams: مطابق / غير مطابق
      var my = yy + 56;
      M.plot.label(ctx, 20, my, api.t('كلمات المرشّح: أخضر = موجودة في المرجع', 'candidate words: green = present in reference'), 'rgba(160,185,215,0.8)', 'left', 9);
      var x = 20;
      (stats.marks || []).forEach(function (mk) {
        var w = ctx.measureText ? 0 : 0;
        var label = mk.g;
        var tw = 9 + label.length * 6.4;
        ctx.fillStyle = mk.ok ? 'rgba(55,214,194,0.22)' : 'rgba(239,100,114,0.22)';
        ctx.fillRect(x, my + 10, tw, 22);
        M.plot.label(ctx, x + tw / 2, my + 21, label, mk.ok ? '#37d6c2' : '#ef6472', 'center', 10, 600);
        x += tw + 6;
      });
    }
    st.paint(draw); run();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> BLEU بيقيس تداخل سطحي: ترجمة صحيحة بترتيب مختلف أو بمرادفات بتنخفض درجتها، والقصّ بيمنع الغش بالتكرار. لهذا بيُستخدم مع مقاييس دلالية ومع مراجعة بشرية، ومش كرقم نهائي.',
      '<b>Takeaway:</b> BLEU measures surface overlap: a correct translation with different word order or synonyms scores lower, and clipping blocks gaming by repetition. That is why it is used alongside semantic metrics and human review, not as a final number.'));
  }
});
