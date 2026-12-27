LAB.define({
  // المحطة 49 — الانتباه متعدد الرؤوس: رأس واحد بيركّز على نوع علاقة واحد،
  // ورؤوس متعددة بتشوف علاقات مختلفة في نفس الوقت. كل رأس بحساب مستقل.
  id: 'multihead', num: 49, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="12" cy="12" r="2"/><path d="M12 10V4M12 14v6M10 12H4M14 12h6"/><circle cx="12" cy="4" r="1.6"/><circle cx="20" cy="12" r="1.6"/></svg>',
  title: { ar: 'رؤوس متعددة: كل رأس بيشوف علاقة', en: 'Multiple heads: each one sees a relation' },
  subtitle: { ar: 'انتباه متوازٍ', en: 'Attention in parallel' },
  card: { ar: 'رأس بيركّز على الجوار، ورأس على التشابه الدلالي — والنتيجة دمج الاثنين.', en: 'One head looks at adjacency, another at meaning, and the output merges both.' },
  fact: {
    ar: 'بدل انتباه واحد ببُعد كبير، بنعمل h رؤوس بأبعاد أصغر، كل رأس بإسقاطات Q/K/V خاصة به، وبعدين نلصق الخرج ونضربه في مصفوفة. المكسب: كل رأس يقدر يتخصص في نوع علاقة (قريب/بعيد، نحوي/دلالي)، والتكلفة الحسابية تفضل قريبة من انتباه واحد.',
    en: 'Instead of one wide attention, use h heads of smaller dimension, each with its own Q/K/V projections, then concatenate the outputs and project. The gain: each head can specialise in a kind of relation (near/far, syntactic/semantic) while the cost stays close to a single head.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> شوف المصفوفتين — الأولى شبه قطرية والثانية بتلف حوالين كلمة واحدة.',
    en: '<b>Try this:</b> compare the two matrices: one is near-diagonal, the other focuses on a single word.'
  },
  source: { label: 'Vaswani et al., Attention is all you need (NIPS 2017), §3.2.2', url: 'https://arxiv.org/abs/1706.03762' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var toks = ['the', 'old', 'man', 'shouted'];
    var X = [[0.9, 0.1], [0.7, 0.3], [0.6, 0.5], [0.2, 0.9]];
    // رأس 1: إسقاطات تميل للجوار (مفاتيح قريبة من بعضها).
    var h1 = { WQ: [[0.95, 0.05], [0.05, 0.95]], WK: [[0.9, 0.1], [0.1, 0.9]] };
    // رأس 2: إسقاطات تميل لربط الفعل بفاعله (التمثيلات المتشابهة دلاليًا).
    var h2 = { WQ: [[0.4, 0.9], [0.9, 0.1]], WK: [[0.2, 0.8], [0.9, 0.2]] };
    var sharp = 2.2;

    var mH1 = api.metric({ label: { ar: 'تركيز الرأس 1', en: 'Head 1 focus' } });
    var mH2 = api.metric({ label: { ar: 'تركيز الرأس 2', en: 'Head 2 focus' } });
    var mEnt = api.metric({ label: { ar: 'إنتروبيا الرأس 2', en: 'Head 2 entropy' } });
    var mOut = api.metric({ label: { ar: 'أبعاد الخرج', en: 'Output size' } });

    api.ui.slider(api.panel, { label: { ar: 'حِدّة الانتباه', en: 'Attention sharpness' }, min: 0.5, max: 4, step: 0.1, value: sharp,
      format: function (v) { return v.toFixed(1); }, oninput: function (v) { sharp = v; draw(); } });

    function proj(Mx, Xm) {
      return Xm.map(function (row) { return [row[0] * Mx[0][0] + row[1] * Mx[1][0], row[0] * Mx[0][1] + row[1] * Mx[1][1]]; });
    }
    function headW(h) {
      var Q = proj(h.WQ, X).map(function (q) { return [q[0] * sharp, q[1] * sharp]; });
      var K = proj(h.WK, X), V = X;
      return M.attention(Q, K, V).weights;
    }

    function draw() {
      var w1 = headW(h1), w2 = headW(h2);
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      function matrix(w, ox, label, color) {
        var cell = Math.min((W * 0.3) / 4, (H - 110) / 4), oy = 56;
        M.plot.label(ctx, ox, 30, label, color, 'left', 11, 700);
        for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) {
          var a = w[i][j];
          ctx.fillStyle = 'rgba(55,214,194,' + (0.06 + 0.9 * a) + ')';
          ctx.fillRect(ox + j * cell, oy + i * cell, cell - 2, cell - 2);
          M.plot.label(ctx, ox + j * cell + cell / 2 - 1, oy + i * cell + cell / 2 + 4, a.toFixed(2), a > 0.5 ? '#04070d' : '#dbe7f5', 'center', 9, 700);
        }
        for (var k = 0; k < 4; k++) {
          M.plot.label(ctx, ox + k * cell + cell / 2 - 1, oy - 6, toks[k], 'rgba(180,200,220,0.85)', 'center', 8.5);
          M.plot.label(ctx, ox - 6, oy + k * cell + cell / 2 + 3, toks[k], 'rgba(180,200,220,0.85)', 'right', 8.5);
        }
        return cell;
      }
      matrix(w1, W * 0.04, api.t('الرأس 1: الجوار', 'head 1: adjacency'), '#4aa8e0');
      matrix(w2, W * 0.40, api.t('الرأس 2: العلاقة الدلالية', 'head 2: meaning'), '#f7b23f');
      // خرج مدموج: متوسط الرأسين لكل رمز
      ctx.save(); ctx.translate(W * 0.76, 0);
      var f = M.plot.frame(ctx, W * 0.22, H, { pad: { l: 8, r: 8, t: 50, b: 24 }, xmin: -0.1, xmax: 1.1, ymin: -0.1, ymax: 1.1, grid: false });
      var merged = X.map(function (x, i) {
        var a = [0, 0], b = [0, 0];
        w1[i].forEach(function (wt, j) { a[0] += wt * X[j][0]; a[1] += wt * X[j][1]; });
        w2[i].forEach(function (wt, j) { b[0] += wt * X[j][0]; b[1] += wt * X[j][1]; });
        return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      });
      merged.forEach(function (v, i) { M.plot.dots(ctx, f, [v], '#37d6c2', 5); M.plot.label(ctx, f.x(v[0]) + 5, f.y(v[1]) - 5, toks[i], 'rgba(200,215,235,0.85)'); });
      M.plot.label(ctx, 8, 26, api.t('الخرج المدموج', 'merged output'), 'rgba(180,200,220,0.85)', 'left', 10);
      ctx.restore();
      var f1 = Math.max.apply(null, w1[0]), f2 = Math.max.apply(null, w2[2]);
      mH1.set(toks[w1[0].indexOf(f1)]); mH2.set(toks[w2[2].indexOf(f2)]);
      mEnt.set((-w2[2].reduce(function (a, p) { return a + (p > 0 ? p * Math.log(p) : 0); }, 0)).toFixed(2));
      mOut.set('2 × 2');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> تعدد الرؤوس مش زيادة عمق، هو توزيع للمهمة: كل رأس يتعلم نوع العلاقة اللي يفيده. في النماذج الكبيرة، الرؤوس بتتخصص فعليًا — بعضها للجوار وبعضها للعلاقات النحوية أو الضمائر.',
      '<b>Takeaway:</b> Multiple heads are not extra depth but a division of labour: each head learns the relation it finds useful. In large models the heads do specialise, some on adjacency, others on syntax or pronouns.'));
  }
});
