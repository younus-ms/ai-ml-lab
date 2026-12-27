LAB.define({
  // المحطة 68 — حواجز الحماية: مرشّح مدخلات بعتبة، والثمن هو منع مدخلات سليمة.
  id: 'guardrails', num: 68, category: 'llm',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 3l7 3v6c0 4-3 7-7 9-4-2-7-5-7-9V6z"/><path d="M9 12l2 2 4-4"/></svg>',
  title: { ar: 'حواجز الحماية: عتبة واحدة وقرارين', en: 'Guardrails: one threshold, two errors' },
  subtitle: { ar: 'منع الضار مقابل منع السليم', en: 'Blocking harm against blocking good input' },
  card: { ar: 'كل ما ترفع العتبة، بتفوت ضرر أقل — وبتوقف مدخلات سليمة أكتر.', en: 'Raise the threshold and less harm gets through, but more safe input gets blocked.' },
  fact: {
    ar: 'مرشّح المدخلات بيدّي كل مدخل درجة خطر. القرار بسيط: فوق العتبة = محجوب. العتبة المنخفضة بتحجب ضرر أكتر لكن بتحجب كلامًا سليمًا كذلك، والعكس. المنحنى بين «ضرر فات» و«سليم محجوب» هو المقايضة الحقيقية، والرقم اللي بيهم المستخدم مش الدقة الكلية لكن نسبة المنع الخاطئ.',
    en: 'An input filter gives every message a risk score and blocks anything above the threshold. A low threshold blocks more harm and more harmless messages; the reverse holds too. The curve between harm that got through and safe messages blocked is the real trade-off, and the number users feel is not overall accuracy but the false-block rate.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> عتبة 0.3 بعدين 0.7 — شوف الضرر اللي فات والمنع الخاطئ.',
    en: '<b>Try this:</b> threshold 0.3 then 0.7: watch harm that got through and false blocks.'
  },
  source: { label: 'Inan et al., Llama Guard: LLM-based Input-Output Safeguard (2023)', url: 'https://arxiv.org/abs/2312.06674' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.58 });
    var thr = 0.5;
    var rnd = M.rng(13);
    // 800 مدخل: 12% ضار. الدرجة موزّعة حول 0.7 للضار و0.3 للسليم — مع تداخل حقيقي.
    var items = [];
    for (var i = 0; i < 800; i++) {
      var harm = rnd() < 0.12;
      var s = Math.min(1, Math.max(0, (harm ? 0.72 : 0.30) + M.gauss(rnd) * 0.18));
      items.push({ s: s, harm: harm });
    }
    var mBlocked = api.metric({ label: { ar: 'ضرر محجوب', en: 'Harm blocked' } });
    var mMissed = api.metric({ label: { ar: 'ضرر فات', en: 'Harm that got through' } });
    var mFalse = api.metric({ label: { ar: 'منع خاطئ', en: 'False blocks' } });
    var mRate = api.metric({ label: { ar: 'نسبة المنع الخاطئ', en: 'False-block rate' } });

    api.ui.slider(api.panel, { label: { ar: 'عتبة الحجب', en: 'Block threshold' }, min: 0.1, max: 0.9, step: 0.01, value: thr, digits: 2,
      oninput: function (v) { thr = v; draw(); } });

    function stats(t) {
      var bh = 0, mh = 0, fs = 0, ts = 0;
      items.forEach(function (it) {
        var blocked = it.s >= t;
        if (it.harm) { if (blocked) bh++; else mh++; } else { if (blocked) fs++; else ts++; }
      });
      return { bh: bh, mh: mh, fs: fs, ts: ts };
    }
    var curve = [];
    for (var k = 10; k <= 90; k += 2) { var s2 = stats(k / 100); curve.push([s2.mh / Math.max(1, s2.mh + s2.bh), s2.fs / Math.max(1, s2.fs + s2.ts)]); }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var s = stats(thr);
      mBlocked.set(s.bh + ' / ' + (s.bh + s.mh));
      mMissed.set(String(s.mh)); mFalse.set(s.fs + ' / ' + (s.fs + s.ts));
      mRate.set(Math.round(100 * s.fs / Math.max(1, s.fs + s.ts)) + '%');
      mMissed.tone(s.mh === 0 ? '#5bd97a' : s.mh < 8 ? '#f7b23f' : '#ef6472');

      var f = M.plot.frame(ctx, W, H, { pad: { l: 50, r: 18, t: 28, b: 38 }, xmin: 0, xmax: 0.35, ymin: 0, ymax: 0.35,
        xlabel: api.t('ضرر فات (نسبة)', 'harm that got through (rate)'), ylabel: api.t('سليم محجوب (نسبة)', 'safe blocked (rate)') });
      M.plot.line(ctx, f, curve, '#37d6c2', 2);
      var px = s.mh / Math.max(1, s.mh + s.bh), py = s.fs / Math.max(1, s.fs + s.ts);
      M.plot.dots(ctx, f, [[px, py]], '#f7b23f', 5);
      M.plot.label(ctx, f.x(px) + 8, f.y(py) - 6, api.t('عتبتك', 'your threshold'), '#f7b23f', 'left', 10, 700);
      M.plot.label(ctx, W - 16, 18, api.t('كل نقطة على المنحنى = عتبة مختلفة', 'every point on the curve is a different threshold'), 'rgba(160,185,215,0.85)', 'right', 9);
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> مفيش عتبة بتحجب الضرر كله من غير ما تحجب سليم. القرار هندسي: عتبة منخفضة لو تكلفة الضرر عالية، وعالية لو المنع الخاطئ بيضايق المستخدم — والمهم إننا نقيس النوعين، مش الدقة الكلية.',
      '<b>Takeaway:</b> No threshold blocks all harm without blocking some good. The choice is engineering: low when harm is expensive, high when false blocks annoy people, and what matters is measuring both errors rather than overall accuracy.'));
  }
});
