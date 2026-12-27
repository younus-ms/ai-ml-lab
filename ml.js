// ==========================================================================
// مكتبة تعلّم الآلة المشتركة (ml) — كل الحساب هنا، وكل محطة تستخدمها.
// لا مكتبات خارجية: مصفوفات JavaScript عادية، وتدريب حقيقي بالانتشار العكسي.
// الأقسام:
//   1) أرقام عشوائية ثابتة البذرة (نفس المحطة تعطي نفس النتيجة كل مرة).
//   2) مولّدات بيانات (خطي، دائرة، قمران، XOR، عناقيد، حلزون).
//   3) عمليات مصفوفات + دوال خسارة + softmax.
//   4) الشبكة العصبية MLP مع forward/backward وتحديث SGD/Momentum.
//   5) أدوات رسم: محاور، خطوط، نقاط، خرائط حرارية، أعمدة.
// ==========================================================================
(function () {
  'use strict';
  var LAB = window.LAB;
  var M = (LAB.ml = {});

  /* ---------- 1) عشوائية ---------- */
  // mulberry32: مولّد صغير سريع ببذرة، يعطي نفس التسلسل في كل تشغيل.
  M.rng = function (seed) {
    var a = (seed == null ? 42 : seed) >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  // توزيع طبيعي بتحويل Box–Muller (نستخدمه لتهيئة الأوزان وللضجيج).
  M.gauss = function (rnd) {
    var u = 1 - rnd(), v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  M.shuffle = function (arr, rnd) {
    for (var i = arr.length - 1; i > 0; i--) { var j = Math.floor(rnd() * (i + 1)); var t = arr[i]; arr[i] = arr[j]; arr[j] = t; }
    return arr;
  };

  /* ---------- 2) بيانات ---------- */
  // كل دالة ترجع مصفوفة نقاط [{x,y,c}] و c هي الفئة (0 أو 1) لمسائل التصنيف.
  M.data = {
    linear: function (n, noise, rnd, slope) {
      rnd = rnd || M.rng(1); slope = slope == null ? 0.8 : slope;
      var out = [];
      for (var i = 0; i < n; i++) {
        var x = rnd() * 2 - 1;
        out.push({ x: x, y: slope * x + 0.2 + M.gauss(rnd) * noise, c: 0 });
      }
      return out;
    },
    // دالة غير خطية (جيب) لإظهار أن الانحدار الخطي يعجز عن متابعتها.
    wave: function (n, noise, rnd) {
      rnd = rnd || M.rng(2);
      var out = [];
      for (var i = 0; i < n; i++) {
        var x = rnd() * 2 - 1;
        out.push({ x: x, y: Math.sin(x * Math.PI * 1.6) * 0.7 + M.gauss(rnd) * noise, c: 0 });
      }
      return out;
    },
    xor: function (n, noise, rnd) {
      rnd = rnd || M.rng(3); noise = noise == null ? 0.08 : noise;
      var out = [];
      for (var i = 0; i < n; i++) {
        var x = rnd() * 2 - 1, y = rnd() * 2 - 1;
        var c = (x > 0) !== (y > 0) ? 1 : 0;
        out.push({ x: x + M.gauss(rnd) * noise, y: y + M.gauss(rnd) * noise, c: c });
      }
      return out;
    },
    circles: function (n, noise, rnd) {
      rnd = rnd || M.rng(4); noise = noise == null ? 0.06 : noise;
      var out = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, r = c ? 0.62 : 0.22, a = rnd() * Math.PI * 2;
        out.push({ x: Math.cos(a) * r + M.gauss(rnd) * noise, y: Math.sin(a) * r + M.gauss(rnd) * noise, c: c });
      }
      return out;
    },
    moons: function (n, noise, rnd) {
      rnd = rnd || M.rng(5); noise = noise == null ? 0.07 : noise;
      var out = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, a = rnd() * Math.PI;
        var x = c ? 1 - Math.cos(a) : Math.cos(a);
        var y = c ? 0.5 - Math.sin(a) * 0.9 : Math.sin(a) * 0.9 - 0.2;
        out.push({ x: (x - 0.5) * 1.2 + M.gauss(rnd) * noise, y: (y - 0.2) * 1.2 + M.gauss(rnd) * noise, c: c });
      }
      return out;
    },
    blobs: function (k, per, rnd, spread) {
      rnd = rnd || M.rng(6); spread = spread == null ? 0.16 : spread;
      var centers = [];
      for (var i = 0; i < k; i++) { var a = i / k * Math.PI * 2; centers.push({ x: Math.cos(a) * 0.55, y: Math.sin(a) * 0.55 }); }
      var out = [];
      for (var c2 = 0; c2 < k; c2++) for (var j = 0; j < per; j++)
        out.push({ x: centers[c2].x + M.gauss(rnd) * spread, y: centers[c2].y + M.gauss(rnd) * spread, c: c2 });
      return out;
    },
    spiral: function (n, rnd) {
      rnd = rnd || M.rng(7);
      var out = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, t = (i / n) * 3.2 + 0.2, a = t * 2.2 + c * Math.PI;
        out.push({ x: Math.cos(a) * t * 0.28 + M.gauss(rnd) * 0.03, y: Math.sin(a) * t * 0.28 + M.gauss(rnd) * 0.03, c: c });
      }
      return out;
    }
  };

  /* ---------- 3) مصفوفات وخسائر ---------- */
  M.zeros = function (n) { var a = new Array(n); for (var i = 0; i < n; i++) a[i] = 0; return a; };
  M.randn = function (n, rnd, scale) { var a = new Array(n); for (var i = 0; i < n; i++) a[i] = M.gauss(rnd) * (scale == null ? 1 : scale); return a; };
  M.mat = function (rows, cols, rnd, scale) {
    var m = []; for (var r = 0; r < rows; r++) m.push(M.randn(cols, rnd, scale)); return m;
  };
  // ضرب مصفوفة (r×c) في متجه (c) → متجه (r).
  M.mv = function (W, x) {
    var out = new Array(W.length);
    for (var i = 0; i < W.length; i++) { var s = 0, Wi = W[i]; for (var j = 0; j < Wi.length; j++) s += Wi[j] * x[j]; out[i] = s; }
    return out;
  };
  M.softmax = function (z, temp) {
    var t = temp == null ? 1 : Math.max(1e-6, temp);
    var mx = -Infinity, i;
    for (i = 0; i < z.length; i++) if (z[i] / t > mx) mx = z[i] / t;
    var e = new Array(z.length), s = 0;
    for (i = 0; i < z.length; i++) { e[i] = Math.exp(z[i] / t - mx); s += e[i]; }
    for (i = 0; i < z.length; i++) e[i] /= s;
    return e;
  };
  M.mse = function (pred, y) { var s = 0; for (var i = 0; i < y.length; i++) { var d = pred[i] - y[i]; s += d * d; } return s / y.length; };
  // إنتروبيا متقاطعة لفئة واحدة (sigmoid) أو متعددة (softmax مع one-hot).
  M.ce = function (p, y) {
    var s = 0, eps = 1e-12;
    for (var i = 0; i < y.length; i++) if (y[i] > 0) s -= y[i] * Math.log(Math.max(eps, p[i]));
    return s;
  };
  M.accuracy = function (pts, predict) {
    var ok = 0;
    for (var i = 0; i < pts.length; i++) if (predict(pts[i]) === pts[i].c) ok++;
    return pts.length ? ok / pts.length : 0;
  };

  /* ---------- 4) الشبكة العصبية ---------- */
  // MLP: طبقات كاملة الاتصال + دوال تنشيط + softmax/sigmoid في الخرج.
  // التدريب: forward يحفظ القيم الوسيطة، backward يحسب التدرجات، ثم SGD.
  M.MLP = function (sizes, opt) {
    opt = opt || {};
    var rnd = opt.rnd || M.rng(opt.seed || 11);
    var act = opt.act || 'relu';          // relu | tanh | sigmoid | linear
    var outAct = opt.out || 'softmax';    // softmax | sigmoid | linear
    var L = sizes.length - 1;
    var W = [], B = [];
    for (var l = 0; l < L; l++) {
      var nIn = sizes[l], nOut = sizes[l + 1];
      // He للـ ReLU وXavier لغيره: يمنع انفجار/تلاشي الإشارة في البداية.
      var scale = Math.sqrt((act === 'relu' ? 2 : 1) / nIn);
      W.push(M.mat(nOut, nIn, rnd, scale));
      B.push(M.zeros(nOut));
    }
    var VW = W.map(function (m) { return m.map(function (r) { return M.zeros(r.length); }); });
    var VB = B.map(function (b) { return M.zeros(b.length); });
    var net = { W: W, B: B, sizes: sizes, act: act, out: outAct, L: L, lastHidden: null };

    function f(a, x) {
      var o = new Array(x.length);
      for (var i = 0; i < x.length; i++) {
        o[i] = a === 'relu' ? (x[i] > 0 ? x[i] : 0)
          : a === 'tanh' ? Math.tanh(x[i])
          : a === 'sigmoid' ? 1 / (1 + Math.exp(-x[i]))
          : x[i];
      }
      return o;
    }
    function df(a, z, y) {
      var o = new Array(z.length);
      for (var i = 0; i < z.length; i++) {
        o[i] = a === 'relu' ? (z[i] > 0 ? 1 : 0)
          : a === 'tanh' ? 1 - y[i] * y[i]
          : a === 'sigmoid' ? y[i] * (1 - y[i])
          : 1;
      }
      return o;
    }

    // forward: يمرّر المتجه خلال الطبقات ويحفظ (z,y) لكل طبقة للاستخدام في backward.
    net.forward = function (x) {
      var caches = [], cur = x;
      for (var l = 0; l < L; l++) {
        var z = M.mv(W[l], cur), i;
        for (i = 0; i < z.length; i++) z[i] += B[l][i];
        var isLast = l === L - 1;
        var y = f(isLast && outAct === 'softmax' ? 'linear' : (isLast && outAct === 'linear' ? 'linear' : act), z);
        caches.push({ x: cur, z: z, y: y });
        cur = y;
      }
      var zl = caches[L - 1].z;
      var out = outAct === 'softmax' ? M.softmax(zl) : outAct === 'sigmoid' ? f('sigmoid', zl) : zl;
      net.lastHidden = caches[L - 2] ? caches[L - 2].y : x;
      net.lastCaches = caches;
      return out;
    };

    // backward: خطأ الخرج ثم انتشار عكسي. يرجع متوسط الخسارة للدفعة.
    net.backward = function (x, target, lr, momentum, l2) {
      var p = net.forward(x);
      var caches = net.lastCaches;
      var delta = new Array(p.length), loss = 0, i, j;
      // مشتقة الخسارة مع الخرج: CE+softmax تبسّط إلى (p − y)، وMSE تعطي 2(p−y).
      if (outAct === 'softmax') {
        loss = M.ce(p, target);
        for (i = 0; i < p.length; i++) delta[i] = p[i] - target[i];
      } else if (outAct === 'sigmoid') {
        loss = M.ce(p, target);
        for (i = 0; i < p.length; i++) delta[i] = p[i] - target[i];
      } else {
        loss = M.mse(p, target);
        for (i = 0; i < p.length; i++) delta[i] = 2 * (p[i] - target[i]) / p.length;
      }
      for (var l = L - 1; l >= 0; l--) {
        var c = caches[l];
        // تدرّج الوزن = دلتا ⊗ مدخل الطبقة، والانحياز = دلتا.
        for (i = 0; i < W[l].length; i++) {
          for (j = 0; j < W[l][i].length; j++) {
            var g = delta[i] * c.x[j] + (l2 ? l2 * W[l][i][j] : 0);
            VW[l][i][j] = momentum * VW[l][i][j] - lr * g;
            W[l][i][j] += VW[l][i][j];
          }
          VB[l][i] = momentum * VB[l][i] - lr * delta[i];
          B[l][i] += VB[l][i];
        }
        if (l > 0) {
          var prev = caches[l - 1];
          var dPrev = M.zeros(prev.y.length);
          for (j = 0; j < prev.y.length; j++) {
            var s = 0;
            for (i = 0; i < W[l].length; i++) s += W[l][i][j] * delta[i];
            dPrev[j] = s;
          }
          var deriv = df(l === 1 ? (net.act) : net.act, prev.z, prev.y);
          for (j = 0; j < dPrev.length; j++) dPrev[j] *= deriv[j];
          delta = dPrev;
        }
      }
      return loss;
    };
    net.predict = function (x) { return net.forward(x); };
    net.paramCount = function () {
      var n = 0;
      for (var l = 0; l < L; l++) { n += W[l].length * W[l][0].length + B[l].length; }
      return n;
    };
    return net;
  };

  /* ---------- 5) الرسم ---------- */
  var P = (M.plot = {});
  P.bg = function (ctx, w, h) {
    var g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, '#050a14'); g.addColorStop(1, '#03060c');
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  };
  P.font = function (ctx, size, weight) {
    ctx.font = (weight || 500) + ' ' + (size || 10) + 'px "Noto Kufi Arabic",system-ui,sans-serif';
  };
  // إطار رسم: يرسم المحاور والشبكة ويرجع دالتَي تحويل x,y إلى إحداثيات اللوحة.
  P.frame = function (ctx, w, h, o) {
    o = o || {};
    var pad = o.pad || { l: 38, r: 14, t: 18, b: 26 };
    var x0 = pad.l, y0 = pad.t, x1 = w - pad.r, y1 = h - pad.b;
    var xmin = o.xmin == null ? -1 : o.xmin, xmax = o.xmax == null ? 1 : o.xmax;
    var ymin = o.ymin == null ? -1 : o.ymin, ymax = o.ymax == null ? 1 : o.ymax;
    var f = {
      x: function (v) { return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0); },
      y: function (v) { return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0); },
      box: { x0: x0, y0: y0, x1: x1, y1: y1 }, xmin: xmin, xmax: xmax, ymin: ymin, ymax: ymax
    };
    if (o.grid !== false) {
      ctx.strokeStyle = 'rgba(90,125,165,0.16)'; ctx.lineWidth = 1;
      var i, n = 4;
      for (i = 0; i <= n; i++) {
        var gx = x0 + (x1 - x0) * i / n, gy = y0 + (y1 - y0) * i / n;
        ctx.beginPath(); ctx.moveTo(gx, y0); ctx.lineTo(gx, y1); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x0, gy); ctx.lineTo(x1, gy); ctx.stroke();
      }
    }
    ctx.strokeStyle = 'rgba(120,155,195,0.5)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
    P.font(ctx, 10); ctx.fillStyle = 'rgba(140,165,195,0.85)'; ctx.textAlign = 'center';
    if (o.xlabel) ctx.fillText(o.xlabel, (x0 + x1) / 2, h - 6);
    if (o.ylabel) { ctx.save(); ctx.translate(11, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(o.ylabel, 0, 0); ctx.restore(); }
    return f;
  };
  // تعبئة خلفية كاملة بخلايا متلاصقة: كل خلية لون من دالة، بدون فراغات.
  // تُستخدم لرسم حدود القرار (احتمال/فئة) بدل نقاط متباعدة.
  P.cells = function (ctx, f, nx, ny, colorFn) {
    var cw = (f.box.x1 - f.box.x0) / nx, ch = (f.box.y1 - f.box.y0) / ny, i, j;
    for (i = 0; i < nx; i++) for (j = 0; j < ny; j++) {
      var x = f.xmin + (f.xmax - f.xmin) * (i + 0.5) / nx;
      var y = f.ymin + (f.ymax - f.ymin) * (j + 0.5) / ny;
      var c = colorFn(x, y);
      if (!c) continue;
      ctx.fillStyle = c;
      ctx.fillRect(f.box.x0 + i * cw, f.box.y0 + (ny - 1 - j) * ch, cw + 0.7, ch + 0.7);
    }
  };
  P.line = function (ctx, f, pts, color, width, dash) {
    if (!pts.length) return;
    ctx.save(); ctx.beginPath();
    if (dash) ctx.setLineDash(dash);
    for (var i = 0; i < pts.length; i++) {
      var px = f.x(pts[i][0]), py = f.y(pts[i][1]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = color; ctx.lineWidth = width == null ? 2 : width; ctx.stroke(); ctx.restore();
  };
  P.dots = function (ctx, f, pts, color, size, alpha) {
    ctx.save(); ctx.globalAlpha = alpha == null ? 1 : alpha;
    for (var i = 0; i < pts.length; i++) {
      var r = size == null ? 3 : size;
      ctx.beginPath(); ctx.arc(f.x(pts[i][0]), f.y(pts[i][1]), r, 0, Math.PI * 2);
      ctx.fillStyle = typeof color === 'function' ? color(pts[i], i) : color; ctx.fill();
      // حد داكن حول كل نقطة حتى تبان فوق خلفية حدود القرار مهما كان لونها.
      ctx.strokeStyle = 'rgba(4,7,13,0.85)'; ctx.lineWidth = 1; ctx.stroke();
    }
    ctx.restore();
  };
  P.label = function (ctx, x, y, str, color, align, size, weight) {
    P.font(ctx, size || 10, weight); ctx.fillStyle = color || 'rgba(200,215,235,0.9)';
    ctx.textAlign = align || 'left'; ctx.fillText(str, x, y);
  };
  P.bars = function (ctx, f, vals, color, gap) {
    var n = vals.length; if (!n) return;
    var bw = (f.box.x1 - f.box.x0) / n * (1 - (gap == null ? 0.25 : gap));
    for (var i = 0; i < n; i++) {
      var cx = f.box.x0 + (f.box.x1 - f.box.x0) * (i + 0.5) / n;
      var y = f.y(vals[i]);
      ctx.fillStyle = typeof color === 'function' ? color(i) : color;
      ctx.fillRect(cx - bw / 2, y, bw, f.y(0) - y);
    }
  };

  /* ---------- 6) نماذج التصنيف الكلاسيكية ---------- */
  // شجرة قرار CART: تختار عند كل عقدة الميزة والعتبة اللتين تقلّلان نقاء جيني.
  M.tree = function (pts, opt) {
    opt = opt || {};
    var maxDepth = opt.maxDepth == null ? 4 : opt.maxDepth;
    var minLeaf = opt.minLeaf == null ? 2 : opt.minLeaf;
    function gini(sub) {
      if (!sub.length) return 0;
      var c = {}, n = sub.length;
      for (var i = 0; i < sub.length; i++) c[sub[i].c] = (c[sub[i].c] || 0) + 1;
      var g = 1;
      for (var k in c) g -= Math.pow(c[k] / n, 2);
      return g;
    }
    function build(sub, depth) {
      var counts = {}, n = sub.length, i;
      for (i = 0; i < n; i++) counts[sub[i].c] = (counts[sub[i].c] || 0) + 1;
      var bestK = null, bestV = -1;
      for (var k in counts) if (counts[k] > bestV) { bestV = counts[k]; bestK = Number(k); }
      var node = { leaf: true, c: bestK, n: n, counts: counts, gini: gini(sub), depth: depth };
      if (depth >= maxDepth || n < 2 * minLeaf || Object.keys(counts).length === 1) return node;
      var best = null;
      ['x', 'y'].forEach(function (feat) {
        var vals = sub.map(function (p) { return p[feat]; }).sort(function (a, b) { return a - b; });
        for (var t = 1; t < vals.length; t++) {
          var thr = (vals[t - 1] + vals[t]) / 2;
          var L = [], R = [];
          for (var j = 0; j < sub.length; j++) (sub[j][feat] <= thr ? L : R).push(sub[j]);
          if (L.length < minLeaf || R.length < minLeaf) continue;
          var score = (L.length * gini(L) + R.length * gini(R)) / sub.length;
          if (!best || score < best.score) best = { feat: feat, thr: thr, score: score, L: L, R: R };
        }
      });
      if (!best) return node;
      node.leaf = false; node.feat = best.feat; node.thr = best.thr;
      node.L = build(best.L, depth + 1); node.R = build(best.R, depth + 1);
      return node;
    }
    var root = build(pts, 0);
    return {
      root: root,
      predict: function (p) {
        var nd = root;
        while (!nd.leaf) nd = (p[nd.feat] <= nd.thr ? nd.L : nd.R);
        return nd.c;
      }
    };
  };

  // غابة عشوائية: أشجار على عيّنات bootstrap ومجموعة ميزات جزئية، والقرار بالتصويت.
  M.forest = function (pts, nTrees, opt) {
    opt = opt || {};
    var rnd = opt.rnd || M.rng(21);
    var trees = [];
    for (var t = 0; t < nTrees; t++) {
      var boot = [];
      for (var i = 0; i < pts.length; i++) boot.push(pts[Math.floor(rnd() * pts.length)]);
      trees.push(M.tree(boot, { maxDepth: opt.maxDepth == null ? 5 : opt.maxDepth, minLeaf: 1 }));
    }
    return {
      trees: trees,
      predict: function (p) {
        var v = {}, best = null, bv = -1;
        trees.forEach(function (tr) { var c = tr.predict(p); v[c] = (v[c] || 0) + 1; });
        for (var k in v) if (v[k] > bv) { bv = v[k]; best = Number(k); }
        return best;
      },
      votes: function (p) {
        var v = {}; trees.forEach(function (tr) { var c = tr.predict(p); v[c] = (v[c] || 0) + 1; }); return v;
      }
    };
  };

  // شجرة انحدار: نفس فكرة CART لكن المعيار تقليل تباين القيمة الرقمية
  // (تُستخدم في gradient boosting حيث الهدف رقم لا فئة).
  M.regTree = function (pts, opt) {
    opt = opt || {};
    var maxDepth = opt.maxDepth == null ? 2 : opt.maxDepth;
    function mean(sub) { var s = 0; for (var i = 0; i < sub.length; i++) s += sub[i].c; return sub.length ? s / sub.length : 0; }
    function variance(sub) {
      var m = mean(sub), s = 0;
      for (var i = 0; i < sub.length; i++) s += (sub[i].c - m) * (sub[i].c - m);
      return sub.length ? s / sub.length : 0;
    }
    function build(sub, depth) {
      var node = { leaf: true, value: mean(sub), n: sub.length, depth: depth };
      if (depth >= maxDepth || sub.length < 4) return node;
      var best = null;
      ['x', 'y'].forEach(function (feat) {
        var vals = sub.map(function (p) { return p[feat]; }).sort(function (a, b) { return a - b; });
        for (var t = 1; t < vals.length; t++) {
          var thr = (vals[t - 1] + vals[t]) / 2, L = [], R = [];
          for (var j = 0; j < sub.length; j++) (sub[j][feat] <= thr ? L : R).push(sub[j]);
          if (L.length < 2 || R.length < 2) continue;
          var score = (L.length * variance(L) + R.length * variance(R)) / sub.length;
          if (!best || score < best.score) best = { feat: feat, thr: thr, score: score, L: L, R: R };
        }
      });
      if (!best) return node;
      node.leaf = false; node.feat = best.feat; node.thr = best.thr;
      node.L = build(best.L, depth + 1); node.R = build(best.R, depth + 1);
      return node;
    }
    var root = build(pts, 0);
    return {
      root: root,
      predict: function (p) {
        var nd = root;
        while (!nd.leaf) nd = (p[nd.feat] <= nd.thr ? nd.L : nd.R);
        return nd.value;
      }
    };
  };

  // Gradient boosting: أشجار انحدار ضحلة على بواقي (residuals) بخطوة تعلّم.
  M.boosting = function (pts, rounds, lr, opt) {
    opt = opt || {};
    var depth = opt.maxDepth == null ? 2 : opt.maxDepth;
    var F0 = pts.reduce(function (s, p) { return s + p.c; }, 0) / Math.max(1, pts.length);
    var f = pts.map(function () { return F0; });
    var models = [];
    for (var r = 0; r < rounds; r++) {
      var res = pts.map(function (p, i) { return { x: p.x, y: p.y, c: p.c - f[i] }; });
      var t = M.regTree(res, { maxDepth: depth });
      models.push(t);
      for (var i = 0; i < pts.length; i++) f[i] += lr * t.predict(pts[i]);
    }
    return {
      models: models, F0: F0,
      score: function (p) { var s = F0; for (var i = 0; i < models.length; i++) s += lr * models[i].predict(p); return s; },
      predict: function (p) { return this.score(p) > 0.5 ? 1 : 0; }
    };
  };

  // kNN: يحتفظ بالبيانات ويحسب المسافة عند السؤال. المسافة إقليدية.
  M.knn = function (pts, k) {
    return {
      predict: function (p) {
        var d = pts.map(function (q) { return { c: q.c, d: (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y) }; });
        d.sort(function (a, b) { return a.d - b.d; });
        var v = {}, best = null, bv = -1;
        for (var i = 0; i < Math.min(k, d.length); i++) v[d[i].c] = (v[d[i].c] || 0) + 1;
        for (var c in v) if (v[c] > bv) { bv = v[c]; best = Number(c); }
        return best;
      },
      neighbors: function (p, k2) {
        var d = pts.map(function (q) { return { q: q, d: (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y) }; });
        d.sort(function (a, b) { return a.d - b.d; });
        return d.slice(0, k2 || k);
      }
    };
  };

  // Naive Bayes بمتوسطات وتباين لكل فئة (افتراض استقلال الميزات).
  M.nb = function (pts) {
    var cls = {};
    pts.forEach(function (p) { (cls[p.c] = cls[p.c] || []).push(p); });
    var stats = {};
    Object.keys(cls).forEach(function (k) {
      var s = cls[k], n = s.length;
      var mx = s.reduce(function (a, p) { return a + p.x; }, 0) / n;
      var my = s.reduce(function (a, p) { return a + p.y; }, 0) / n;
      var vx = s.reduce(function (a, p) { return a + (p.x - mx) * (p.x - mx); }, 0) / n + 1e-3;
      var vy = s.reduce(function (a, p) { return a + (p.y - my) * (p.y - my); }, 0) / n + 1e-3;
      stats[k] = { prior: n / pts.length, mx: mx, my: my, vx: vx, vy: vy };
    });
    function logp(p, s) {
      return Math.log(s.prior) - 0.5 * (Math.log(2 * Math.PI * s.vx) + (p.x - s.mx) * (p.x - s.mx) / s.vx)
        - 0.5 * (Math.log(2 * Math.PI * s.vy) + (p.y - s.my) * (p.y - s.my) / s.vy);
    }
    return {
      stats: stats,
      probs: function (p) {
        var out = {};
        for (var k in stats) out[k] = logp(p, stats[k]);
        return out;
      },
      predict: function (p) {
        var best = null, bv = -Infinity;
        for (var k in stats) { var v = logp(p, stats[k]); if (v > bv) { bv = v; best = Number(k); } }
        return best;
      }
    };
  };

  // SVM خطي: هينج مع عقوبة C، تحسين بالإسقاط الجزئي (subgradient).
  M.svm = function (pts, C, lr, epochs) {
    var w = [0, 0], b = 0, rnd = M.rng(31);
    for (var e = 0; e < (epochs || 400); e++) {
      for (var i = 0; i < pts.length; i++) {
        var p = pts[i], y = p.c === 1 ? 1 : -1;
        var m = y * (w[0] * p.x + w[1] * p.y + b);
        if (m < 1) { w[0] += lr * (y * p.x - 1 / (epochs || 400) * w[0]); w[1] += lr * (y * p.y - 1 / (epochs || 400) * w[1]); b += lr * y * C; }
        else { w[0] -= lr * 1 / (epochs || 400) * w[0]; w[1] -= lr * 1 / (epochs || 400) * w[1]; }
      }
    }
    return {
      w: w, b: b,
      score: function (p) { return w[0] * p.x + w[1] * p.y + b; },
      predict: function (p) { return this.score(p) > 0 ? 1 : 0; }
    };
  };

  // k-means: تخصيص ثم تحديث المراكز، مع إرجاع تاريخ المراكز لرسم الحركة.
  M.kmeans = function (pts, k, iters, seed) {
    var rnd = M.rng(seed || 41);
    var cents = [];
    for (var i = 0; i < k; i++) { var p = pts[Math.floor(rnd() * pts.length)]; cents.push([p.x, p.y]); }
    var assign = new Array(pts.length).fill(0), hist = [], inertia = 0;
    for (var it = 0; it < iters; it++) {
      inertia = 0;
      for (var j = 0; j < pts.length; j++) {
        var best = 0, bd = Infinity;
        for (var c = 0; c < k; c++) {
          var d = (pts[j].x - cents[c][0]) * (pts[j].x - cents[c][0]) + (pts[j].y - cents[c][1]) * (pts[j].y - cents[c][1]);
          if (d < bd) { bd = d; best = c; }
        }
        assign[j] = best; inertia += bd;
      }
      hist.push(cents.map(function (c) { return [c[0], c[1]]; }));
      var sums = [];
      for (var c2 = 0; c2 < k; c2++) sums.push([0, 0, 0]);
      for (var j2 = 0; j2 < pts.length; j2++) { sums[assign[j2]][0] += pts[j2].x; sums[assign[j2]][1] += pts[j2].y; sums[assign[j2]][2]++; }
      for (var c3 = 0; c3 < k; c3++) if (sums[c3][2] > 0) cents[c3] = [sums[c3][0] / sums[c3][2], sums[c3][1] / sums[c3][2]];
    }
    return { centers: cents, assign: assign, inertia: inertia, hist: hist };
  };

  // PCA: نطرح المتوسط ثم نجد المتجهات الذاتية بطريقة القوة (power iteration).
  M.pca = function (pts, k) {
    var n = pts.length, mx = 0, my = 0, i;
    for (i = 0; i < n; i++) { mx += pts[i].x; my += pts[i].y; }
    mx /= n; my /= n;
    var cxx = 0, cxy = 0, cyy = 0;
    for (i = 0; i < n; i++) {
      var dx = pts[i].x - mx, dy = pts[i].y - my;
      cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
    }
    cxx /= n; cxy /= n; cyy /= n;
    var comps = [], deflated = [[cxx, cxy], [cxy, cyy]];
    for (var c = 0; c < (k || 2); c++) {
      var v = [0.7, 0.7];
      for (var it = 0; it < 60; it++) {
        var nx = deflated[0][0] * v[0] + deflated[0][1] * v[1];
        var ny = deflated[1][0] * v[0] + deflated[1][1] * v[1];
        var len = Math.hypot(nx, ny) || 1; v = [nx / len, ny / len];
      }
      var lam = v[0] * (deflated[0][0] * v[0] + deflated[0][1] * v[1]) + v[1] * (deflated[1][0] * v[0] + deflated[1][1] * v[1]);
      comps.push({ v: v, lambda: lam });
      // deflation: نطرح المكوّن الأول من المصفوفة للحصول على الثاني.
      deflated = [
        [deflated[0][0] - lam * v[0] * v[0], deflated[0][1] - lam * v[0] * v[1]],
        [deflated[1][0] - lam * v[1] * v[0], deflated[1][1] - lam * v[1] * v[1]]
      ];
    }
    var total = comps.reduce(function (a, c2) { return a + Math.max(0, c2.lambda); }, 0) || 1;
    return {
      mean: [mx, my], comps: comps, total: total,
      project: function (p) {
        var d = [p.x - mx, p.y - my];
        return comps.map(function (c2) { return d[0] * c2.v[0] + d[1] * c2.v[1]; });
      }
    };
  };

  // حلّ نظام خطي بالحذف الجاوسي (يُستخدم في ملاءمة كثيرات الحدود بالمربعات الصغرى).
  M.solve = function (A, y) {
    var n = y.length, a = A.map(function (r, i) { return r.concat([y[i]]); }), i, j, k;
    for (i = 0; i < n; i++) {
      var piv = i;
      for (k = i + 1; k < n; k++) if (Math.abs(a[k][i]) > Math.abs(a[piv][i])) piv = k;
      var t = a[i]; a[i] = a[piv]; a[piv] = t;
      if (Math.abs(a[i][i]) < 1e-12) a[i][i] = 1e-12;
      for (k = i + 1; k < n; k++) {
        var f = a[k][i] / a[i][i];
        for (j = i; j <= n; j++) a[k][j] -= f * a[i][j];
      }
    }
    var x = new Array(n);
    for (i = n - 1; i >= 0; i--) {
      var s2 = a[i][n];
      for (j = i + 1; j < n; j++) s2 -= a[i][j] * x[j];
      x[i] = s2 / a[i][i];
    }
    return x;
  };
  // ملاءمة كثيرة حدود بدرجة d على نقاط (x,y) بالمربعات الصغرى: نبني مصفوفة
  // فاندِرموند ونحلّ المعادلات الطبيعية. ترجع دالة توقّع.
  M.polyfit = function (pts, d) {
    var n = d + 1, A = [], y = [], i, j, k;
    for (i = 0; i < n; i++) { A.push(new Array(n).fill(0)); y.push(0); }
    for (k = 0; k < pts.length; k++) {
      var xp = pts[k].x, yp = pts[k].y, pow = 1, pw = [];
      for (j = 0; j <= 2 * d; j++) { pw.push(pow); pow *= xp; }
      for (i = 0; i < n; i++) {
        y[i] += yp * pw[i];
        for (j = 0; j < n; j++) A[i][j] += pw[i + j];
      }
    }
    var coef = M.solve(A, y);
    return {
      coef: coef,
      predict: function (x) { var s = 0, p = 1; for (var q = 0; q < coef.length; q++) { s += coef[q] * p; p *= x; } return s; }
    };
  };

  /* ---------- 7) تقسيم البيانات والقياس ---------- */
  // تقسيم عشوائي بنسب محددة: يعيد مصفوفات النقاط.
  M.split = function (pts, fracTrain, seed) {
    var rnd = M.rng(seed || 51);
    var arr = M.shuffle(pts.slice(), rnd);
    var n = Math.round(arr.length * fracTrain);
    return { train: arr.slice(0, n), test: arr.slice(n) };
  };
  // K-fold: يعيد مصفوفة الطيّات (كل طيّة اختبار مرة واحدة).
  M.kfold = function (pts, k, seed) {
    var rnd = M.rng(seed || 52), arr = M.shuffle(pts.slice(), rnd), folds = [];
    for (var i = 0; i < k; i++) folds.push([]);
    arr.forEach(function (p, i) { folds[i % k].push(p); });
    return folds;
  };
  // مصفوفة الالتباس من تنبؤات ثنائية: TP, FP, TN, FN.
  M.confusion = function (pts, predict) {
    var tp = 0, fp = 0, tn = 0, fn = 0;
    pts.forEach(function (p) {
      var yhat = predict(p) ? 1 : 0, y = p.c ? 1 : 0;
      if (yhat === 1 && y === 1) tp++; else if (yhat === 1 && y === 0) fp++;
      else if (yhat === 0 && y === 0) tn++; else fn++;
    });
    return { tp: tp, fp: fp, tn: tn, fn: fn };
  };
  M.metrics = function (cm) {
    var p = cm.tp + cm.fp ? cm.tp / (cm.tp + cm.fp) : 0;
    var r = cm.tp + cm.fn ? cm.tp / (cm.tp + cm.fn) : 0;
    return {
      precision: p, recall: r,
      f1: p + r ? 2 * p * r / (p + r) : 0,
      accuracy: (cm.tp + cm.tn) / Math.max(1, cm.tp + cm.tn + cm.fp + cm.fn),
      tpr: r, fpr: cm.fp + cm.tn ? cm.fp / (cm.fp + cm.tn) : 0
    };
  };
  // ROC: نمرّر العتبة على درجات النموذج ونجمع نقاط (FPR, TPR) ثم نحسب المساحة.
  M.roc = function (pts, score, steps) {
    var n = steps || 60, curve = [], auc = 0;
    for (var i = 0; i <= n; i++) {
      var thr = 1 - i / n;
      var cm = M.confusion(pts, function (p) { return score(p) >= thr; });
      var m = M.metrics(cm);
      curve.push({ thr: thr, fpr: m.fpr, tpr: m.tpr });
    }
    curve.sort(function (a, b) { return a.fpr - b.fpr; });
    for (var j = 1; j < curve.length; j++) auc += (curve[j].fpr - curve[j - 1].fpr) * (curve[j].tpr + curve[j - 1].tpr) / 2;
    return { curve: curve, auc: Math.abs(auc) };
  };

  /* ---------- 8) الانتباه والمحوّل ---------- */
  // انتباه بمساحة واحدة: softmax(QKᵀ/√d)·V. نرجع الأوزان حتى تُرسم.
  M.attention = function (Q, K, V, mask) {
    var d = Q[0].length, n = Q.length, m = K.length;
    var scores = [], weights = [];
    for (var i = 0; i < n; i++) {
      var row = new Array(m), mx = -Infinity;
      for (var j = 0; j < m; j++) {
        var s = 0;
        for (var k = 0; k < d; k++) s += Q[i][k] * K[j][k];
        row[j] = s / Math.sqrt(d);
        if (mask && mask[i] && mask[i][j] === false) row[j] = -1e9;
        if (row[j] > mx) mx = row[j];
      }
      var e = new Array(m), sum = 0;
      for (var j2 = 0; j2 < m; j2++) { e[j2] = Math.exp(row[j2] - mx); sum += e[j2]; }
      for (var j3 = 0; j3 < m; j3++) e[j3] /= sum;
      weights.push(e); scores.push(row);
    }
    var out = [];
    for (var i2 = 0; i2 < n; i2++) {
      var acc = M.zeros(V[0].length);
      for (var j4 = 0; j4 < m; j4++) for (var k2 = 0; k2 < acc.length; k2++) acc[k2] += weights[i2][j4] * V[j4][k2];
      out.push(acc);
    }
    return { weights: weights, scores: scores, out: out };
  };
  // LayerNorm: توحيد لكل متجه (متوسط صفر وتباين واحد) ثم مقياس وإزاحة.
  M.layernorm = function (x, g, b) {
    var mu = x.reduce(function (a, v) { return a + v; }, 0) / x.length;
    var va = x.reduce(function (a, v) { return a + (v - mu) * (v - mu); }, 0) / x.length;
    var eps = 1e-5, out = new Array(x.length);
    for (var i = 0; i < x.length; i++) out[i] = (x[i] - mu) / Math.sqrt(va + eps) * (g ? g[i] : 1) + (b ? b[i] : 0);
    return out;
  };
  // الترميز الموضعي الجيبي: كل بُعد موجة بتردد مختلف، فيعرف النموذج ترتيب الرموز.
  M.posEnc = function (len, d) {
    var out = [];
    for (var pos = 0; pos < len; pos++) {
      var row = new Array(d);
      for (var i = 0; i < d; i++) {
        var angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / d);
        row[i] = i % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
      }
      out.push(row);
    }
    return out;
  };
  // تقريب dot product بين المتجهات (يشبه الانتباه المتقاطع في التوليد).
  M.cosine = function (a, b) {
    var s = 0, na = 0, nb = 0;
    for (var i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return s / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
  };

  /* ---------- 9) التفكيك والتوليد ---------- */
  // BPE: يبدأ بالحروف ثم يدمج أكثر زوج متكرر، خطوة بخطوة. نرجع قائمة الدمجات.
  M.bpe = function (text, merges) {
    var words = text.toLowerCase().split(/\s+/).filter(Boolean);
    var vocab = {};
    words.forEach(function (w) { var k = w.split('').join(' '); vocab[k] = (vocab[k] || 0) + 1; });
    var rules = [];
    for (var m = 0; m < merges; m++) {
      var pairs = {};
      Object.keys(vocab).forEach(function (k) {
        var sym = k.split(' ');
        for (var i = 0; i < sym.length - 1; i++) {
          var p = sym[i] + '\u0000' + sym[i + 1];
          pairs[p] = (pairs[p] || 0) + vocab[k];
        }
      });
      var best = null, bv = 0;
      for (var p2 in pairs) if (pairs[p2] > bv) { bv = pairs[p2]; best = p2; }
      if (!best) break;
      var ab = best.split('\u0000');
      rules.push({ a: ab[0], b: ab[1], count: bv });
      var nv = {};
      Object.keys(vocab).forEach(function (k) {
        var sym = k.split(' ');
        var out = [];
        for (var i = 0; i < sym.length; i++) {
          if (i < sym.length - 1 && sym[i] === ab[0] && sym[i + 1] === ab[1]) { out.push(ab[0] + ab[1]); i++; }
          else out.push(sym[i]);
        }
        nv[out.join(' ')] = (nv[out.join(' ')] || 0) + vocab[k];
      });
      vocab = nv;
    }
    return { rules: rules, vocab: vocab, apply: function (word) {
      var sym = word.toLowerCase().split('');
      rules.forEach(function (r) {
        var out = [];
        for (var i = 0; i < sym.length; i++) {
          if (i < sym.length - 1 && sym[i] === r.a && sym[i + 1] === r.b) { out.push(r.a + r.b); i++; }
          else out.push(sym[i]);
        }
        sym = out;
      });
      return sym;
    } };
  };
  // نموذج لغة بسيط (bigram) بإحصاءات حقيقية من نص صغير: يعطي التوزيع التالي.
  M.bigram = function (corpus) {
    var toks = corpus.toLowerCase().match(/[a-z']+|[.,!?]/g) || [];
    var uni = {}, bi = {};
    toks.forEach(function (t, i) {
      uni[t] = (uni[t] || 0) + 1;
      if (i < toks.length - 1) { var k = t + ' ' + toks[i + 1]; bi[k] = (bi[k] || 0) + 1; }
    });
    var vocab = Object.keys(uni).sort();
    return {
      tokens: toks, vocab: vocab, uni: uni, bi: bi,
      next: function (w) {
        var out = {};
        vocab.forEach(function (v) { out[v] = bi[w + ' ' + v] || 0; });
        return out;
      },
      // احتمالية جملة كاملة (مع تجانس صغير لتفادي log(0)).
      logprob: function (words) {
        var s = 0;
        for (var i = 1; i < words.length; i++) {
          var num = bi[words[i - 1] + ' ' + words[i]] || 0;
          var den = uni[words[i - 1]] || 1;
          s += Math.log((num + 0.1) / (den + 0.1 * vocab.length));
        }
        return s;
      }
    };
  };
  // أخذ عيّنة من توزيع: درجة الحرارة ثم top-k ثم top-p (nucleus).
  M.sample = function (probs, temp, topK, topP, rnd) {
    rnd = rnd || Math.random;
    var items = probs.map(function (p, i) { return { p: p, i: i }; });
    // درجة الحرارة: نعيد ترتيب الاحتمالات قبل التطبيع لأن الأرقام هنا احتمالات لا logits.
    if (temp != null && temp !== 1) {
      items.forEach(function (o) { o.p = Math.pow(o.p, 1 / Math.max(1e-3, temp)); });
      var s0 = items.reduce(function (a, o) { return a + o.p; }, 0) || 1;
      items.forEach(function (o) { o.p /= s0; });
    }
    items.sort(function (a, b) { return b.p - a.p; });
    var kept = items;
    if (topK && topK < kept.length) kept = kept.slice(0, topK);
    if (topP && topP < 1) {
      var acc = 0, cut = [];
      for (var i = 0; i < kept.length; i++) { cut.push(kept[i]); acc += kept[i].p; if (acc >= topP) break; }
      kept = cut;
    }
    var sum = kept.reduce(function (a, o) { return a + o.p; }, 0) || 1;
    var r = rnd() * sum, run = 0;
    for (var j = 0; j < kept.length; j++) { run += kept[j].p; if (r <= run) return kept[j].i; }
    return kept[kept.length - 1].i;
  };
  // بحث شعاعي: نبقي أفضل k مسارات حسب مجموع اللوغاريتمات.
  M.beam = function (model, start, k, len) {
    var beams = [{ toks: [start], lp: 0 }];
    var steps = [];
    for (var t = 0; t < len; t++) {
      var cand = [];
      beams.forEach(function (b) {
        var nxt = model.next(b.toks[b.toks.length - 1]);
        var tot = 0;
        for (var w in nxt) tot += nxt[w];
        for (var w2 in nxt) {
          if (!nxt[w2]) continue;
          var p = nxt[w2] / (tot || 1);
          cand.push({ toks: b.toks.concat([w2]), lp: b.lp + Math.log(p) });
        }
      });
      cand.sort(function (a, b) { return b.lp - a.lp; });
      beams = cand.slice(0, k);
      steps.push(beams.map(function (b) { return { toks: b.toks.slice(), lp: b.lp }; }));
      if (!beams.length) break;
    }
    return { beams: beams, steps: steps };
  };

  /* ---------- 10) صور وتسلسلات ---------- */
  // التفاف أحادي البعد: نمرّر نواة على إشارة ونرجع الخرج (بدون حشو).
  M.conv1d = function (sig, ker, stride) {
    stride = stride || 1;
    var out = [], n = sig.length, k = ker.length;
    for (var i = 0; i + k <= n; i += stride) {
      var s = 0;
      for (var j = 0; j < k; j++) s += sig[i + j] * ker[j];
      out.push(s);
    }
    return out;
  };
  // التفاف ثنائي البعد 3×3 على صورة مصفوفة أرقام.
  M.conv2d = function (img, ker) {
    var h = img.length, w = img[0].length, kh = ker.length, kw = ker[0].length;
    var out = [];
    for (var y = 0; y + kh <= h; y++) {
      var row = [];
      for (var x = 0; x + kw <= w; x++) {
        var s = 0;
        for (var j = 0; j < kh; j++) for (var i = 0; i < kw; i++) s += img[y + j][x + i] * ker[j][i];
        row.push(s);
      }
      out.push(row);
    }
    return out;
  };
  // max pooling ثنائي البعد بحجم 2×2.
  M.pool2 = function (img) {
    var out = [];
    for (var y = 0; y + 1 < img.length; y += 2) {
      var row = [];
      for (var x = 0; x + 1 < img[0].length; x += 2)
        row.push(Math.max(img[y][x], img[y][x + 1], img[y + 1][x], img[y + 1][x + 1]));
      out.push(row);
    }
    return out;
  };
  // خلية RNN بسيطة: h' = tanh(Wx·x + Wh·h + b).
  M.rnnStep = function (x, h, Wx, Wh, b) {
    var out = new Array(h.length);
    for (var i = 0; i < h.length; i++) {
      var s = b ? b[i] : 0;
      for (var j = 0; j < x.length; j++) s += Wx[i][j] * x[j];
      for (var k = 0; k < h.length; k++) s += Wh[i][k] * h[k];
      out[i] = Math.tanh(s);
    }
    return out;
  };
  // خلية LSTM: بوابات نسيان/إدخال/خرج + حالة خلوية. الحالة الطويلة هي التي
  // تحفظ المعلومة عبر خطوات كثيرة (فرقها عن RNN العادي).
  M.lstmStep = function (x, h, c, P) {
    function lin(W, b) {
      var o = new Array(h.length);
      for (var i = 0; i < h.length; i++) {
        var s = b[i];
        for (var j = 0; j < x.length; j++) s += W[i][j] * x[j];
        for (var k = 0; k < h.length; k++) s += W[i][h.length + k] * h[k];
        o[i] = s;
      }
      return o;
    }
    var f = lin(P.Wf, P.bf).map(function (v) { return 1 / (1 + Math.exp(-v)); });
    var i2 = lin(P.Wi, P.bi).map(function (v) { return 1 / (1 + Math.exp(-v)); });
    var o2 = lin(P.Wo, P.bo).map(function (v) { return 1 / (1 + Math.exp(-v)); });
    var g = lin(P.Wg, P.bg).map(Math.tanh);
    var c2 = new Array(h.length), h2 = new Array(h.length);
    for (var t = 0; t < h.length; t++) { c2[t] = f[t] * c[t] + i2[t] * g[t]; h2[t] = o2[t] * Math.tanh(c2[t]); }
    return { h: h2, c: c2, gates: { f: f, i: i2, o: o2, g: g } };
  };

  /* ---------- 11) التكميم والمعايرة ---------- */
  // تكميم متماثل إلى int8: نجد أكبر قيمة مطلقة ثم نقرّب لكل وزن.
  M.quantize = function (W, bits) {
    bits = bits || 8;
    var q = Math.pow(2, bits - 1) - 1, mx = 0;
    W.forEach(function (r) { r.forEach(function (v) { mx = Math.max(mx, Math.abs(v)); }); });
    var scale = mx / q || 1;
    var Q = W.map(function (r) { return r.map(function (v) { return Math.round(v / scale); }); });
    var D = Q.map(function (r) { return r.map(function (v) { return v * scale; }); });
    var err = 0, tot = 0;
    W.forEach(function (r, i) { r.forEach(function (v, j) { err += (v - D[i][j]) * (v - D[i][j]); tot += v * v; }); });
    return { scale: scale, Q: Q, D: D, relErr: Math.sqrt(err / (tot || 1)) };
  };
  // معايرة: نوزّع الثقة على صناديق ونقارنها بالدقة الفعلية في كل صندوق.
  M.calibration = function (pairs, bins) {
    bins = bins || 10;
    var out = [];
    for (var b = 0; b < bins; b++) {
      var lo = b / bins, hi = (b + 1) / bins, sel = pairs.filter(function (p) { return p.conf >= lo && p.conf < hi; });
      var conf = sel.reduce(function (a, p) { return a + p.conf; }, 0) / (sel.length || 1);
      var acc = sel.reduce(function (a, p) { return a + (p.correct ? 1 : 0); }, 0) / (sel.length || 1);
      out.push({ lo: lo, hi: hi, n: sel.length, conf: conf, acc: acc });
    }
    return out;
  };
})();
