LAB.define({
  // المحطة 76 — Q-learning على شبكة: تحديث بيلمان حقيقي، وسياسة مستخرجة من الجدول.
  id: 'qlearning', num: 76, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M15 3v18M3 9h18M3 15h18" opacity=".35"/><circle cx="18" cy="6" r="1.8"/></svg>',
  title: { ar: 'Q-learning: قيمة كل خطوة', en: 'Q-learning: the value of each move' },
  subtitle: { ar: 'تعلّم من المكافأة المتأخرة', en: 'Learning from delayed reward' },
  card: { ar: 'كل خانة بتتعلّم قيمتها من قيمة الخانة اللي بعدها — من غير ما حد يقولها الطريق.', en: 'Each cell learns its value from the cell after it, with nobody telling it the route.' },
  fact: {
    ar: 'التحديث: Q(s,a) ← Q(s,a) + α[r + γ·max Q(s′,·) − Q(s,a)]. الجزء بين القوسين هو خطأ الفرق الزمني: الفرق بين اللي توقعناه واللي حصل فعلًا مع أفضل خطوة تالية. γ قريب من 1 بيخلّي المكافأة البعيدة تهم، وα بيحدد سرعة التعلّم. بعد التدريب السياسة هي أفضل حركة في كل خانة.',
    en: 'The update is Q(s,a) ← Q(s,a) + α[r + γ·max Q(s′,·) − Q(s,a)]. The bracket is the temporal-difference error: the gap between what we expected and what happened plus the best next move. γ near 1 makes distant reward matter; α sets learning speed. After training, the policy is the best move in each cell.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> γ = 0.2 بعدين 0.95 — مع γ صغير النموذج بياخد أقرب مكافأة ومش بيوصل.',
    en: '<b>Try this:</b> γ = 0.2 then 0.95: with small γ the agent grabs the nearest reward and never arrives.'
  },
  source: { label: 'Watkins & Dayan, Q-learning (Machine Learning, 1992)', url: 'https://link.springer.com/article/10.1007/BF00992698' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var N = 6, goal = [N - 1, N - 1], alpha = 0.2, gamma = 0.9, eps = 0.2;
    var walls = { '2,2': 1, '2,3': 1, '4,1': 1, '1,4': 1 };
    var rnd = M.rng(51);
    var Q = [], visits = [];
    for (var i = 0; i < N; i++) { var row = [], vr = []; for (var j = 0; j < N; j++) { row.push([0, 0, 0, 0]); vr.push(0); } Q.push(row); visits.push(vr); }
    var acts = [[-1, 0], [1, 0], [0, -1], [0, 1]];   // فوق، تحت، شمال، يمين
    var mEp = api.metric({ label: { ar: 'حلقات تدريب', en: 'Episodes trained' } });
    var mSteps = api.metric({ label: { ar: 'خطوات للوصول', en: 'Steps to goal' } });
    var mRew = api.metric({ label: { ar: 'المكافأة الكلية', en: 'Total reward' } });
    var mG = api.metric({ label: { ar: 'γ', en: 'γ' } });

    api.ui.slider(api.panel, { label: { ar: 'γ (أهمية المستقبل)', en: 'γ (future weight)' }, min: 0.1, max: 0.99, step: 0.01, value: gamma, digits: 2,
      oninput: function (v) { gamma = v; reset(); } });
    api.ui.slider(api.panel, { label: { ar: 'α (سرعة التعلّم)', en: 'α (learning rate)' }, min: 0.05, max: 0.8, step: 0.05, value: alpha, digits: 2,
      oninput: function (v) { alpha = v; reset(); } });
    api.ui.button(api.panel, { label: { ar: 'درّب 200 حلقة', en: 'Train 200 episodes' }, onclick: function () { train(200); } });
    api.ui.button(api.panel, { label: { ar: 'إعادة الضبط', en: 'Reset' }, ghost: true, onclick: reset });

    var episodes = 0, lastSteps = 0, lastRew = 0;
    function reset() {
      for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) { Q[i][j] = [0, 0, 0, 0]; visits[i][j] = 0; }
      episodes = 0; lastSteps = 0; lastRew = 0; draw();
    }
    function step(s, a) {
      var nx = s[0] + acts[a][0], ny = s[1] + acts[a][1];
      if (nx < 0 || ny < 0 || nx >= N || ny >= N || walls[nx + ',' + ny]) return { s: s, r: -1 };
      if (nx === goal[0] && ny === goal[1]) return { s: [nx, ny], r: 10 };
      return { s: [nx, ny], r: -0.05 };
    }
    function train(n) {
      for (var e = 0; e < n; e++) {
        var s = [0, 0], steps = 0, rew = 0;
        while (steps < 60 && !(s[0] === goal[0] && s[1] === goal[1])) {
          var a;
          if (rnd() < eps) a = Math.floor(rnd() * 4);
          else { var q = Q[s[0]][s[1]], b = 0; for (var k = 1; k < 4; k++) if (q[k] > q[b]) b = k; a = b; }
          var r = step(s, a);
          var nextMax = Math.max.apply(null, Q[r.s[0]][r.s[1]]);
          Q[s[0]][s[1]][a] += alpha * (r.r + gamma * nextMax - Q[s[0]][s[1]][a]);
          visits[s[0]][s[1]]++;
          s = r.s; steps++; rew += r.r;
        }
        episodes++; lastSteps = steps; lastRew = rew;
      }
      draw();
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      mEp.set(String(episodes)); mSteps.set(String(lastSteps)); mRew.set(lastRew.toFixed(1)); mG.set(gamma.toFixed(2));
      var pad = 24, size = Math.min(W - 2 * pad, H - 2 * pad - 20), cell = size / N;
      var ox = (W - size) / 2, oy = 30;
      var vals = [];
      for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) vals.push(Math.max.apply(null, Q[i][j]));
      var vmax = Math.max.apply(null, vals) || 1, vmin = Math.min.apply(null, vals);
      for (var i2 = 0; i2 < N; i2++) for (var j2 = 0; j2 < N; j2++) {
        var x = ox + j2 * cell, y = oy + i2 * cell;
        if (walls[i2 + ',' + j2]) { ctx.fillStyle = 'rgba(90,110,140,0.55)'; ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2); continue; }
        var v = Math.max.apply(null, Q[i2][j2]);
        var t = vmax > vmin ? (v - vmin) / (vmax - vmin) : 0;
        ctx.fillStyle = 'rgba(' + Math.round(20 + 40 * t) + ',' + Math.round(40 + 150 * t) + ',' + Math.round(80 + 90 * t) + ',0.75)';
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        if (i2 === goal[0] && j2 === goal[1]) {
          ctx.fillStyle = '#f7b23f'; ctx.beginPath(); ctx.arc(x + cell / 2, y + cell / 2, cell * 0.22, 0, Math.PI * 2); ctx.fill();
        } else {
          // سهم أفضل حركة
          var q = Q[i2][j2], b = 0;
          for (var k = 1; k < 4; k++) if (q[k] > q[b]) b = k;
          if (Math.abs(q[b]) > 1e-6) {
            // acts = [Δصف, Δعمود]، والرسم أفقـ/رأسي: العمود يحرّك x والصف يحرّك y
            var cx = x + cell / 2, cy = y + cell / 2, dx = acts[b][1], dy = acts[b][0];
            ctx.strokeStyle = 'rgba(230,240,255,0.9)'; ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.moveTo(cx - dx * cell * 0.18, cy - dy * cell * 0.18);
            ctx.lineTo(cx + dx * cell * 0.22, cy + dy * cell * 0.22); ctx.stroke();
            ctx.beginPath(); ctx.arc(cx + dx * cell * 0.22, cy + dy * cell * 0.22, 2, 0, Math.PI * 2); ctx.fillStyle = 'rgba(230,240,255,0.9)'; ctx.fill();
          }
        }
      }
      M.plot.label(ctx, ox, oy - 10, api.t('القيمة = أفتح كل ما قربنا من الهدف · السهم = أفضل حركة', 'brighter = higher value · arrow = best move'), 'rgba(160,185,215,0.85)', 'left', 9);
    }
    st.paint(draw); train(300);
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> المكافأة المتأخرة بتنتشر للخلف عبر التحديثات: الخانة اللي قبل الهدف بتاخد قيمته، واللي قبلها بتاخد قيمتها. γ هو اللي بيحدد قد إيه القيمة بتوصل بعيد، ولهذا γ صغير بيخلي الوكيل جشع وقصير النظر.',
      '<b>Takeaway:</b> Delayed reward propagates backwards through the updates: the cell before the goal takes its value, and the one before that takes its. γ decides how far value reaches, which is why a small γ makes the agent greedy and short-sighted.'));
  }
});
