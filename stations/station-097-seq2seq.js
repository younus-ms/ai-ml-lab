LAB.define({
  // المحطة 97 — تسلسل إلى تسلسل: مُرمِّز يلخّص، ومُفكِّك يولّد رمزًا رمزًا.
  id: 'seq2seq', num: 97, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 12h4M8 8v8"/><path d="M12 9h3M12 12h6M12 15h3"/><path d="M19 8v8" opacity=".6"/></svg>',
  title: { ar: 'تسلسل إلى تسلسل: مٌرمِّز ومُفكِّك', en: 'Sequence to sequence: encoder and decoder' },
  subtitle: { ar: 'الترجمة رمزًا رمزًا', en: 'Translating one token at a time' },
  card: { ar: 'درّب المُفكِّك وشوف الدقة على مستوى التسلسل كامل.', en: 'Train the decoder and watch whole-sequence accuracy.' },
  fact: {
    ar: 'مُرمِّز RNN بيقرأ الجملة المصدر ويلخّصها في متجه واحد، ومُفكِّك RNN بيولّد رموز الهدف واحد ورا التاني بدءًا من هذا المتجه. التدريب بـteacher forcing: المُفكِّك بياخد الرمز الصحيح السابق وقت التدريب، والتوليد الحقيقي بياخد اللي هو قاله. التحويل هنا: عكس الترتيب مع إزاحة حرف — لغة مصغّرة بحيث تشوف الفشل والنجاح بسرعة.',
    en: 'An RNN encoder reads the source sentence into one context vector, and an RNN decoder generates target tokens one at a time from it. Training uses teacher forcing: the decoder is fed the correct previous token, while real generation feeds back its own. The mapping here is reversal plus a letter shift, small enough that failure and success are visible quickly.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> زوّد طول الجملة — متجه واحد بيبدأ ينسى.',
    en: '<b>Try this:</b> lengthen the sentences: one context vector starts to forget.'
  },
  source: { label: 'Sutskever, Vinyals & Le, Sequence to Sequence Learning with Neural Networks (NeurIPS 2014)', url: 'https://arxiv.org/abs/1409.3215' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var rnd = M.rng(97);
    var SRC = ['a', 'b', 'c', 'd'], TGT = ['p', 'q', 'r', 's'], EOS = 4, T = 5;
    var len = 3, D = 6, Hd = 10, lr = 0.15;
    function zeros(n) { var a = []; for (var i = 0; i < n; i++) a.push(0); return a; }
    function mat(r, c, s) { var m = []; for (var i = 0; i < r; i++) { var row = []; for (var j = 0; j < c; j++) row.push(M.gauss(rnd) * s); m.push(row); } return m; }
    function zeroMat(r, c) { var m = []; for (var i = 0; i < r; i++) m.push(zeros(c)); return m; }
    var P;
    function init() {
      P = {
        Es: mat(4, D, 0.5), Wx: mat(Hd, D, 0.4), Wh: mat(Hd, Hd, 0.35), bh: zeros(Hd),
        Et: mat(T, D, 0.5), Wc: mat(Hd, Hd, 0.4), Wy: mat(Hd, D, 0.4), Ws: mat(Hd, Hd, 0.35), bs: zeros(Hd),
        Wo: mat(T, Hd, 0.4), bo: zeros(T)
      };
    }
    function enc(seq) {
      var h = zeros(Hd), hs = [];
      for (var t = 0; t < seq.length; t++) {
        var e = P.Es[seq[t]], nh = zeros(Hd);
        for (var i = 0; i < Hd; i++) {
          var z = P.bh[i];
          for (var k = 0; k < D; k++) z += P.Wx[i][k] * e[k];
          for (var j = 0; j < Hd; j++) z += P.Wh[i][j] * h[j];
          nh[i] = Math.tanh(z);
        }
        hs.push(h); h = nh;
      }
      return { c: h, hs: hs };
    }
    function decStep(c, prev, s) {
      var e = prev < T ? P.Et[prev] : zeros(D), ns = zeros(Hd), logits = zeros(T);
      for (var i = 0; i < Hd; i++) {
        var z = P.bs[i];
        for (var j = 0; j < Hd; j++) z += P.Wc[i][j] * c[j] + P.Ws[i][j] * s[j];
        for (var k = 0; k < D; k++) z += P.Wy[i][k] * e[k];
        ns[i] = Math.tanh(z);
      }
      for (var o = 0; o < T; o++) { var zz = P.bo[o]; for (var h2 = 0; h2 < Hd; h2++) zz += P.Wo[o][h2] * ns[h2]; logits[o] = zz; }
      return { s: ns, p: M.softmax(logits, 1) };
    }
    function pairs(n) {
      var out = [];
      for (var i = 0; i < n; i++) {
        var src = [];
        for (var t = 0; t < len; t++) src.push(Math.floor(rnd() * 4));
        var tgt = src.slice().reverse().map(function (v) { return (v + 1) % 4; });
        out.push({ src: src, tgt: tgt.concat([EOS]) });
      }
      return out;
    }
    var data = pairs(40), hist = [], steps = 0, epoch = 0;
    function seqAcc(set) {
      var ok = 0, tok = 0, tot = 0;
      set.forEach(function (p) {
        var g = generate(p.src), good = true;
        for (var i = 0; i < p.tgt.length; i++) { tot++; if (g[i] === p.tgt[i]) tok++; else good = false; }
        if (good) ok++;
      });
      return { seq: ok / set.length, tok: tok / tot };
    }
    function generate(src) {
      var E = enc(src), c = E.c, s = zeros(Hd), prev = T, out = [];
      for (var t = 0; t < 5; t++) {
        var r = decStep(c, prev, s); s = r.s;
        var best = 0; for (var k = 1; k < T; k++) if (r.p[k] > r.p[best]) best = k;
        out.push(best); prev = best;
        if (best === EOS) break;
      }
      return out;
    }
    function trainPair(p) {
      var E = enc(p.src), c = E.c, s = zeros(Hd), prev = T, states = [], probs = [];
      for (var t = 0; t < p.tgt.length; t++) {
        var r = decStep(c, prev, s);
        states.push({ sPrev: s, prev: prev, s: r.s }); probs.push(r.p);
        s = r.s; prev = p.tgt[t];
      }
      // تدرّج عكسي عبر زمن المفكّك
      var dWo = zeroMat(T, Hd), dbo = zeros(T), dWc = zeroMat(Hd, Hd), dWy = zeroMat(Hd, D), dWs = zeroMat(Hd, Hd), dbs = zeros(Hd);
      var dc = zeros(Hd), dsNext = zeros(Hd);
      for (var t2 = p.tgt.length - 1; t2 >= 0; t2--) {
        var stt = states[t2], dl = probs[t2].slice();
        dl[p.tgt[t2]] -= 1;
        for (var o = 0; o < T; o++) {
          dbo[o] += dl[o];
          for (var h2 = 0; h2 < Hd; h2++) dWo[o][h2] += dl[o] * stt.s[h2];
        }
        var ds = zeros(Hd);
        for (var h3 = 0; h3 < Hd; h3++) {
          var g = 0;
          for (var o2 = 0; o2 < T; o2++) g += P.Wo[o2][h3] * dl[o2];
          for (var h4 = 0; h4 < Hd; h4++) g += P.Ws[h4][h3] * dsNext[h4];
          ds[h3] = g;
        }
        var dpre = zeros(Hd);
        for (var h5 = 0; h5 < Hd; h5++) dpre[h5] = ds[h5] * (1 - stt.s[h5] * stt.s[h5]);
        for (var i = 0; i < Hd; i++) {
          dbs[i] += dpre[i];
          for (var j = 0; j < Hd; j++) { dWc[i][j] += dpre[i] * c[j]; dWs[i][j] += dpre[i] * stt.sPrev[j]; }
          if (stt.prev < T) for (var k = 0; k < D; k++) dWy[i][k] += dpre[i] * P.Et[stt.prev][k];
        }
        for (var h6 = 0; h6 < Hd; h6++) dc[h6] += 0;
        for (var i2 = 0; i2 < Hd; i2++) for (var j2 = 0; j2 < Hd; j2++) dc[j2] += P.Wc[i2][j2] * dpre[i2];
        dsNext = dpre;
      }
      // انتشار عكسي عبر زمن المُرمِّز
      var dhNext = dc.slice(), dWx = zeroMat(Hd, D), dWh = zeroMat(Hd, Hd), dbh = zeros(Hd), dEs = zeroMat(4, D);
      for (var t3 = p.src.length - 1; t3 >= 0; t3--) {
        var sPrev = t3 > 0 ? E.hs[t3] : zeros(Hd);
        var pre = zeros(Hd);
        for (var i3 = 0; i3 < Hd; i3++) pre[i3] = dhNext[i3] * (1 - (t3 === p.src.length - 1 ? E.c[i3] : E.hs[t3 + 1][i3]) * (t3 === p.src.length - 1 ? E.c[i3] : E.hs[t3 + 1][i3]));
        var dhPrev = zeros(Hd);
        for (var i4 = 0; i4 < Hd; i4++) {
          dbh[i4] += pre[i4];
          for (var k2 = 0; k2 < D; k2++) { dWx[i4][k2] += pre[i4] * P.Es[p.src[t3]][k2]; dEs[p.src[t3]][k2] += pre[i4] * P.Wx[i4][k2]; }
          for (var j3 = 0; j3 < Hd; j3++) { dWh[i4][j3] += pre[i4] * sPrev[j3]; dhPrev[j3] += P.Wh[i4][j3] * pre[i4]; }
        }
        dhNext = dhPrev;
      }
      // تحديث مع قصّ المعيار: التسلسلات بتولّد تدرّجات متفجرة بسرعة
      var all = [dWo, dbo, dWc, dWy, dWs, dbs, dWx, dWh, dbh, dEs], sq = 0;
      all.forEach(function (m) {
        if (typeof m[0] === 'number') m.forEach(function (v) { sq += v * v; });
        else m.forEach(function (row) { row.forEach(function (v) { sq += v * v; }); });
      });
      var gn = Math.sqrt(sq), scale = gn > 1 ? 1 / gn : 1;
      function upd(m, g) { for (var i = 0; i < m.length; i++) for (var j = 0; j < m[i].length; j++) m[i][j] -= lr * scale * g[i][j]; }
      function updv(v, g) { for (var i = 0; i < v.length; i++) v[i] -= lr * scale * g[i]; }
      upd(P.Wo, dWo); updv(P.bo, dbo); upd(P.Wc, dWc); upd(P.Wy, dWy); upd(P.Ws, dWs); updv(P.bs, dbs);
      upd(P.Wx, dWx); upd(P.Wh, dWh); updv(P.bh, dbh); upd(P.Es, dEs);
      steps++;
    }
    var mA = api.metric({ label: { ar: 'دقة التسلسل', en: 'Sequence accuracy' } });
    var mTok = api.metric({ label: { ar: 'دقة الرموز', en: 'Token accuracy' } });
    var mEp = api.metric({ label: { ar: 'الحقب', en: 'Epochs' } });
    var mOut = api.metric({ label: { ar: 'مثال', en: 'Sample' } });

    api.ui.slider(api.panel, { label: { ar: 'طول الجملة', en: 'Sentence length' }, min: 2, max: 6, step: 1, value: len,
      oninput: function (v) { len = v; data = pairs(40); init(); hist = []; steps = 0; epoch = 0; train(400); } });
    api.ui.button(api.panel, { label: { ar: 'درّب 60 حقبة', en: 'Train 60 epochs' }, onclick: function () { train(60); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة', en: 'Reset' }, ghost: true, onclick: function () { init(); hist = []; steps = 0; epoch = 0; train(400); } });

    function train(n) {
      for (var e = 0; e < n; e++) {
        for (var i = data.length - 1; i > 0; i--) { var j = Math.floor(rnd() * (i + 1)); var tmp = data[i]; data[i] = data[j]; data[j] = tmp; }
        data.forEach(function (p) { trainPair(p); });
        epoch++;
        var a = seqAcc(data);
        hist.push(a.seq);
      }
      var a2 = seqAcc(data);
      mA.set(Math.round(a2.seq * 100) + '%'); mTok.set(Math.round(a2.tok * 100) + '%'); mEp.set(String(epoch));
      var sample = data[0], g = generate(sample.src);
      mOut.set(sample.src.map(function (v) { return SRC[v]; }).join('') + ' → ' + g.map(function (v) { return v < 4 ? TGT[v] : '·'; }).join(''));
      draw();
    }
    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      // منحنى دقة التسلسل
      var f = M.plot.frame(ctx, W, H, { pad: { l: 46, r: 20, t: 26, b: 104 }, xmin: 0, xmax: Math.max(10, hist.length), ymin: 0, ymax: 1 });
      M.plot.line(ctx, f, hist.map(function (v, i) { return [i, v]; }), '#37d6c2', 2);
      M.plot.label(ctx, W / 2, H - 10, api.t('الحقب', 'epochs'), 'rgba(160,185,215,0.85)', 'center', 9);
      M.plot.label(ctx, 14, 18, api.t('دقة التسلسل', 'sequence accuracy'), 'rgba(160,185,215,0.85)', 'left', 9);
      var sample = data[0], g = generate(sample.src);
      var y = H - 86;
      M.plot.label(ctx, 20, y, api.t('المصدر: ', 'source: ') + sample.src.map(function (v) { return SRC[v]; }).join(' '), 'rgba(190,210,230,0.95)', 'left', 11, 700);
      M.plot.label(ctx, 20, y + 20, api.t('المطلوب: ', 'target: ') + sample.tgt.map(function (v) { return v < 4 ? TGT[v] : '·'; }).join(' '), 'rgba(190,210,230,0.95)', 'left', 11, 700);
      M.plot.label(ctx, 20, y + 40, api.t('المُولَّد: ', 'output: ') + g.map(function (v) { return v < 4 ? TGT[v] : '·'; }).join(' '), '#f7b23f', 'left', 11, 800);
    }
    st.paint(draw); init(); train(400);
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المُفكِّك بيتعلّم إن كل رمز يعتمد على اللي قبله وعلى متجه السياق، ولهذا الترتيب مهم. متجه سياق واحد بيكفي لجملة قصيرة، ومع الطول بيضيع — وده اللي دفع للانتباه في المحطة اللي بعدها.',
      '<b>Takeaway:</b> The decoder learns that each token depends on the previous one and on the context vector, which is why order matters. One context vector is enough for a short sentence and loses information as length grows, which is what motivated attention in the next station.'));
  }
});
