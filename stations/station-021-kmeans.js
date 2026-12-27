LAB.define({
  // المحطة 21 — k-means: تخصيص كل نقطة لأقرب مركز، ثم تحريك المراكز لمتوسط نقاطها.
  // التكرار حقيقي، والقصور (inertia) مجموع مربعات المسافات محسوب كل خطوة.
  id: 'kmeans', num: 21, category: 'unsupervised',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="8" cy="8" r="2.6"/><circle cx="16" cy="15" r="2.6"/><circle cx="7" cy="16" r="1.6"/><circle cx="17" cy="7" r="1.6"/></svg>',
  title: { ar: 'k-means: مراكز بتتحرك لحد ما تستقر', en: 'k-means: centroids that move until they settle' },
  subtitle: { ar: 'تجميع بدون إشراف', en: 'Clustering without labels' },
  card: { ar: 'مفيش تصنيفات: النموذج بيقسّم النقاط لمجموعات ويحرّك المراكز بنفسه.', en: 'No labels at all: the model splits the points into groups and moves the centres itself.' },
  fact: {
    ar: 'k-means بيقلّل مجموع مربعات المسافة بين كل نقطة ومركزها: Σ‖x − μ_c‖². الخطوة الأولى تخصيص كل نقطة لأقرب مركز، والتانية تحريك كل مركز لمتوسط نقاطه. كل خطوة بتقلّل الهدف أو تسيبه ثابت، فالتقارب مضمون — لكن الحل بيعتمد على التهيئة، و k لازم تختاره أنت.',
    en: 'k-means minimises the sum of squared distances from each point to its centre: Σ‖x − μ_c‖². One step assigns each point to the nearest centre, the next moves each centre to the mean of its points. Every step lowers the objective or leaves it unchanged, so convergence is guaranteed, but the answer depends on initialisation and k is your choice.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> خلّي k = 5 على ثلاث مجموعات حقيقية — شوف مركزين بيتقاسموا نفس المجموعة.',
    en: '<b>Try this:</b> set k = 5 on three true groups: watch two centres share one cluster.'
  },
  source: { label: 'Lloyd, Least squares quantization in PCM (IEEE Trans. IT 1982)', url: 'https://doi.org/10.1109/TIT.1982.1056489' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.56 });
    var pts = M.data.blobs(3, 60, M.rng(31), 0.17);
    var k = 3, km = null, iter = 0;

    var mK = api.metric({ label: { ar: 'عدد المجموعات k', en: 'Clusters k' } });
    var mI = api.metric({ label: { ar: 'القصور', en: 'Inertia' } });
    var mIt = api.metric({ label: { ar: 'التكرارات', en: 'Iterations' } });
    var mSize = api.metric({ label: { ar: 'أحجام المجموعات', en: 'Cluster sizes' } });

    api.ui.slider(api.panel, { label: { ar: 'عدد المجموعات k', en: 'Clusters k' }, min: 1, max: 6, step: 1, value: k,
      oninput: function (v) { k = v; restart(); } });
    api.ui.button(api.panel, { label: { ar: 'تهيئة جديدة', en: 'New initialisation' }, onclick: restart });
    api.ui.button(api.panel, { label: { ar: 'بيانات جديدة', en: 'New data' }, ghost: true,
      onclick: function () { pts = M.data.blobs(3, 60, M.rng(Math.floor(Math.random() * 999)), 0.17); restart(); } });

    var colors = ['#37d6c2', '#f7b23f', '#9a8cf8', '#ef6472', '#4aa8e0', '#8fd14f'];

    function restart() {
      // نبدأ بمراكز عشوائية من النقاط نفسها (تهيئة شائعة)، والتكرار يشتغل بعدها.
      var rnd = M.rng(Math.floor(Math.random() * 9999));
      var cents = [];
      for (var i = 0; i < k; i++) { var p = pts[Math.floor(rnd() * pts.length)]; cents.push([p.x, p.y]); }
      km = { cents: cents, assign: pts.map(function () { return 0; }) };
      iter = 0;
      draw();
    }

    function stepOnce() {
      // خطوة تخصيص + تحديث مركز واحد لكل مجموعة.
      var sums = [], i, j;
      for (i = 0; i < k; i++) sums.push([0, 0, 0]);
      for (j = 0; j < pts.length; j++) {
        var best = 0, bd = Infinity;
        for (i = 0; i < k; i++) {
          var d = Math.pow(pts[j].x - km.cents[i][0], 2) + Math.pow(pts[j].y - km.cents[i][1], 2);
          if (d < bd) { bd = d; best = i; }
        }
        km.assign[j] = best; sums[best][0] += pts[j].x; sums[best][1] += pts[j].y; sums[best][2]++;
      }
      for (i = 0; i < k; i++) if (sums[i][2]) km.cents[i] = [sums[i][0] / sums[i][2], sums[i][1] / sums[i][2]];
      iter++;
    }

    function draw() {
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var f = M.plot.frame(ctx, W, H, { xmin: -1.2, xmax: 1.2, ymin: -1.2, ymax: 1.2, xlabel: 'x', ylabel: 'y' });
      var inertia = 0, sizes = [];
      for (var i = 0; i < k; i++) sizes.push(0);
      pts.forEach(function (p, j) {
        var c = km.assign[j];
        sizes[c]++;
        inertia += Math.pow(p.x - km.cents[c][0], 2) + Math.pow(p.y - km.cents[c][1], 2);
      });
      pts.forEach(function (p, j) {
        ctx.beginPath(); ctx.arc(f.x(p.x), f.y(p.y), 3, 0, Math.PI * 2);
        ctx.fillStyle = colors[km.assign[j]]; ctx.fill();
        ctx.strokeStyle = 'rgba(4,7,13,0.8)'; ctx.lineWidth = 1; ctx.stroke();
      });
      km.cents.forEach(function (c, i) {
        ctx.beginPath(); ctx.arc(f.x(c[0]), f.y(c[1]), 8, 0, Math.PI * 2);
        ctx.fillStyle = colors[i]; ctx.fill();
        ctx.strokeStyle = '#04070d'; ctx.lineWidth = 2; ctx.stroke();
        ctx.beginPath(); ctx.arc(f.x(c[0]), f.y(c[1]), 3.5, 0, Math.PI * 2); ctx.fillStyle = '#04070d'; ctx.fill();
      });
      mK.set(String(k)); mI.set(api.fmt(inertia, 3)); mIt.set(String(iter));
      mSize.set(sizes.join(' / '));
      M.plot.label(ctx, 14, 18, api.t('الدوائر الكبيرة = المراكز · اللون = المجموعة', 'large circles = centres · colour = cluster'), 'rgba(180,200,220,0.85)');
    }

    api.anim(function () {
      if (iter < 12) stepOnce();
      draw();
    });
    st.paint(draw);
    restart();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> التجميع بيلاقي بنية في البيانات بدون إجابات صحيحة، لكنه بيعتمد على k وعلى البداية، وبيفترض مجموعات كروية متقاربة الحجم. لو المجموعات ممدودة أو بأحجام مختلفة، k-means بيقسمها غلط.',
      '<b>Takeaway:</b> Clustering finds structure without right answers, but it depends on k and on the starting points, and it assumes round clusters of similar size. Stretched or unequal groups get cut the wrong way.'));
  }
});
