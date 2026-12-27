// ==========================================================================
// AI · ML · DL Lab — المحرّك الأساسي (core)
// مسؤول عن أربعة أشياء فقط:
//   1) تسجيل المحطات: كل محطة ملف مستقل ينادي LAB.define.
//   2) اللغة: عربي/إنجليزي مع حفظ اختيار المستخدم على جهازه.
//   3) التنقّل: الصفحة الرئيسية والمحطات عبر #/s12 في العنوان.
//   4) المكوّنات: المنزلقات والأزرار وبطاقات الأرقام ولوحة الرسم.
// كل محطة تستقبل كائن api وتبني داخله واجهتها ونموذجها بنفسها.
// ==========================================================================
(function () {
  'use strict';
  var LAB = (window.LAB = window.LAB || { stations: [] });
  // كل ملف محطة ينادي LAB.define وقت التحميل؛ الترتيب على الشاشة من s.num.
  LAB.define = function (s) { LAB.stations.push(s); };

  var LS_LANG = 'aiml.lang';
  var DEFAULT_LANG = 'ar';
  // اللغة: ?lang=ar|en في العنوان أولًا (مفيدة للعرض على بروجكتور)، ثم
  // آخر اختيار محفوظ على الجهاز، ثم العربية. أي اختيار جديد يُحفظ.
  LAB.lang = (function () {
    try {
      var forced = new URLSearchParams(location.search).get('lang');
      if (forced === 'ar' || forced === 'en') return forced;
    } catch (e) {}
    try { return localStorage.getItem(LS_LANG) || DEFAULT_LANG; } catch (e) { return DEFAULT_LANG; }
  })();
  LAB.t = function (ar, en) { return LAB.lang === 'ar' ? ar : en; };
  // اختيار النص المناسب من كائن {ar,en} حتى تبقى كل محطة ثنائية اللغة.
  LAB.pick = function (o) {
    if (o == null) return '';
    if (typeof o === 'string') return o;
    return o[LAB.lang] != null ? o[LAB.lang] : o.en;
  };
  // تنسيق الأرقام: فاصلة آلاف وعدد منازل عشرية محدد.
  LAB.fmt = function (v, d) {
    if (v == null || isNaN(v)) return '—';
    var n = Number(v);
    var s = (d == null) ? String(Math.round(n)) : n.toFixed(d);
    return s.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  };
  // أرقام صغيرة جدًا أو كبيرة جدًا تُكتب بالأس (1.2e-4) لأنها تتكرر في ML.
  LAB.sci = function (v, d) {
    if (v == null || isNaN(v)) return '—';
    if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) return Number(v).toExponential(d == null ? 2 : d);
    return LAB.fmt(v, d);
  };

  var ICON = {
    spark: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5.9 1.1.9 1.8V17h5.2v-1.3c0-.7.3-1.3.9-1.8A6 6 0 0 0 12 3z"/></svg>',
    back: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M15 18l-6-6 6-6"/></svg>',
    next: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>',
    grid: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><rect x="3.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.6"/></svg>'
  };
  LAB.ICON = ICON;

  // تصنيفات المحطات التسعة. الفهرس يستخدمها في الفلترة والعرض.
  LAB.CATS = [
    { id: 'foundations', ar: 'أساسيات',            en: 'Foundations',          color: '#37d6c2' },
    { id: 'supervised',  ar: 'تعلّم بإشراف',        en: 'Supervised learning',  color: '#5bd97a' },
    { id: 'unsupervised',ar: 'تعلّم بدون إشراف',    en: 'Unsupervised',         color: '#9a8cf8' },
    { id: 'neural',      ar: 'الشبكات العصبية',     en: 'Neural networks',      color: '#f7b23f' },
    { id: 'sequences',   ar: 'التسلسلات والانتباه', en: 'Sequences & attention',color: '#4aa8e0' },
    { id: 'llm',         ar: 'نماذج اللغة',         en: 'Language models',      color: '#ef6472' },
    { id: 'generative',  ar: 'النماذج التوليدية',   en: 'Generative models',    color: '#e07be0' },
    { id: 'rl',          ar: 'التعلّم المعزّز',     en: 'Reinforcement learning',color: '#8fd14f' },
    { id: 'responsible', ar: 'الموثوقية والعدالة',  en: 'Safety & fairness',    color: '#c9a227' }
  ];
  LAB.cat = function (id) {
    for (var i = 0; i < LAB.CATS.length; i++) if (LAB.CATS[i].id === id) return LAB.CATS[i];
    return { id: id || '', ar: '', en: '', color: '#93a6c0' };
  };

  var app = document.getElementById('app');
  var rafId = null;
  var stageRefs = [];
  var cleanupFns = [];

  // تنظيف كامل قبل الانتقال لمحطة أخرى: إيقاف حلقة الرسم وفصل ResizeObserver
  // وتنفيذ أي دالة تنظيف سجّلتها المحطة. بدونه تبقى حلقات تعمل في الخلفية.
  function stopAll() {
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    stageRefs.forEach(function (fn) { try { fn(); } catch (e) {} });
    stageRefs = [];
    cleanupFns.forEach(function (fn) { try { fn(); } catch (e) {} });
    cleanupFns = [];
  }

  /* ---------------- المكوّنات ---------------- */
  function ctl(panel, label) {
    var d = document.createElement('div');
    d.className = 'ctl';
    d.innerHTML = '<div class="ctl-head"><span class="ctl-label">' + label + '</span><span class="ctl-val"></span></div>';
    panel.appendChild(d);
    return d;
  }
  var ui = {
    // منزلق: عنوان + قيمة حالية + شريط سحب. الاتجاه LTR دائمًا حتى لا ينقلب
    // سلوك السحب في الواجهة العربية.
    slider: function (panel, o) {
      var d = ctl(panel, LAB.pick(o.label));
      var valEl = d.querySelector('.ctl-val');
      var inp = document.createElement('input');
      inp.type = 'range'; inp.className = 'range';
      inp.min = o.min; inp.max = o.max; inp.step = o.step == null ? 1 : o.step; inp.value = o.value;
      d.appendChild(inp);
      var fmt = o.format || function (v) { return LAB.fmt(v, o.digits); };
      function show() { valEl.textContent = fmt(Number(inp.value)); }
      inp.addEventListener('input', function () { show(); if (o.oninput) o.oninput(Number(inp.value)); });
      show();
      return { input: inp, set: function (v) { inp.value = v; show(); }, get value() { return Number(inp.value); } };
    },
    // أزرار اختيار: خيار واحد ظاهر كمفعّل (نوع البيانات، دالة التنشيط...).
    segmented: function (panel, o) {
      var d = ctl(panel, LAB.pick(o.label));
      var seg = document.createElement('div');
      seg.className = 'seg';
      var btns = o.options.map(function (op) {
        var b = document.createElement('button');
        b.type = 'button'; b.className = 'seg-btn'; b.textContent = LAB.pick(op.label);
        b.addEventListener('click', function () {
          btns.forEach(function (x) { x.classList.remove('on'); });
          b.classList.add('on');
          if (o.onchange) o.onchange(op.value);
        });
        seg.appendChild(b); return b;
      });
      d.appendChild(seg);
      if (o.value != null) {
        var i = o.options.map(function (x) { return x.value; }).indexOf(o.value);
        if (i >= 0) btns[i].classList.add('on');
      }
      return { select: function (v) {
        btns.forEach(function (x) { x.classList.remove('on'); });
        var i = o.options.map(function (x) { return x.value; }).indexOf(v);
        if (i >= 0) btns[i].classList.add('on');
      } };
    },
    // مفتاح تشغيل/إيقاف بنفس نمط الأزرار.
    toggle: function (panel, o) {
      var d = ctl(panel, LAB.pick(o.label));
      var seg = document.createElement('div'); seg.className = 'seg';
      var b = document.createElement('button'); b.type = 'button'; b.className = 'seg-btn' + (o.value ? ' on' : '');
      var onLabel = LAB.pick(o.onLabel || { ar: 'مفعّل', en: 'On' });
      var offLabel = LAB.pick(o.offLabel || { ar: 'متوقف', en: 'Off' });
      var state = !!o.value;
      function paint() { b.textContent = state ? onLabel : offLabel; b.classList.toggle('on', state); }
      b.addEventListener('click', function () { state = !state; paint(); if (o.onchange) o.onchange(state); });
      seg.appendChild(b); d.appendChild(seg); paint();
      return { get value() { return state; }, set: function (v) { state = !!v; paint(); } };
    },
    // حقل نص قصير (نص للهاش، جملة للتفكيك، وصف لتحويله إلى متجه).
    text: function (panel, o) {
      var d = ctl(panel, LAB.pick(o.label));
      var inp = document.createElement('input');
      inp.type = 'text'; inp.className = 'search'; inp.style.width = '100%';
      inp.value = o.value || ''; inp.maxLength = o.maxLength || 80;
      inp.addEventListener('input', function () { if (o.oninput) o.oninput(inp.value); });
      d.appendChild(inp);
      return { el: inp, get value() { return inp.value; }, set: function (v) { inp.value = v; } };
    },
    // زر تنفيذ فعل (تدرّب، خطوة، إعادة، إضافة نقطة).
    button: function (panel, o) {
      var d = document.createElement('div'); d.className = 'ctl';
      var b = document.createElement('button'); b.type = 'button';
      b.className = 'btn' + (o.ghost ? ' ghost' : ''); b.innerHTML = LAB.pick(o.label);
      b.addEventListener('click', function () { if (o.onclick) o.onclick(b); });
      d.appendChild(b); panel.appendChild(d);
      return { el: b, setLabel: function (h) { b.innerHTML = h; } };
    }
  };
  LAB.ui = ui;

  /* ---------------- لوحة الرسم ---------------- */
  // canvas بضبط devicePixelRatio حتى لا يكون ضبابيًا على شاشات retina،
  // ومراقبة تغيّر العرض بـ ResizeObserver ثم إعادة الرسم.
  function makeStage(host, o) {
    o = o || {};
    var cv = document.createElement('canvas');
    cv.className = 'cv';
    host.appendChild(cv);
    var ctx = cv.getContext('2d');
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var W = 0, H = 0;
    var ratio = o.ratio || 0.58;
    var api = {
      ctx: ctx, canvas: cv,
      get w() { return W; }, get h() { return H; },
      fit: fit, redraw: fit,
      // paint: تسجّل دالة الرسم. تغيير حجم النافذة يمسح الـ canvas،
      // فالمحرّك يعيد نداء الدالة المسجّلة بدل ما تسيب اللوحة فاضية.
      paint: function (fn) { api.onPaint = fn; }
    };
    function fit() {
      var r = host.getBoundingClientRect();
      W = Math.max(300, Math.round(r.width));
      H = Math.max(170, Math.round(W * ratio));
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cv.style.height = H + 'px';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (o.onResize) o.onResize(W, H);
      if (o.onDraw) o.onDraw(ctx, W, H);
      if (api.onPaint) { try { api.onPaint(); } catch (e) { console.error(e); } }
    }
    var ro = new ResizeObserver(function () { fit(); });
    ro.observe(host);
    stageRefs.push(function () { ro.disconnect(); });
    fit();
    return api;
  }

  // بطاقة رقم: عنوان + قيمة + وحدة، وتُعاد دالة set لتحديثها كل إطار.
  function makeMetric(host, o) {
    var tile = document.createElement('div');
    tile.className = 'metric';
    tile.innerHTML = '<div class="m-val"><span class="m-num">—</span><span class="m-unit"></span></div><div class="m-lab"></div>';
    host.appendChild(tile);
    var numEl = tile.querySelector('.m-num');
    var unitEl = tile.querySelector('.m-unit');
    tile.querySelector('.m-lab').textContent = LAB.pick(o.label);
    if (o.unit) unitEl.textContent = LAB.pick(o.unit);
    return {
      el: tile,
      // LRI/PDI يضمنان ظهور الأرقام والوحدات بترتيب صحيح داخل واجهة RTL.
      set: function (v, unit) { numEl.textContent = '\u2066' + v + '\u2069'; if (unit != null) unitEl.textContent = unit; },
      tone: function (c) { numEl.style.color = c || ''; }
    };
  }

  /* ---------------- الهيكل ---------------- */
  function headerHTML() {
    return '<header class="topbar"><div class="wrap topbar-in">' +
      '<a class="brand" href="#/" style="color:inherit"><span class="dot"></span>' +
      '<span><span class="bt">' + LAB.t('مختبر الذكاء الاصطناعي وتعلّم الآلة', 'AI · ML · DL Lab') + '</span>' +
      '<span class="bs">' + LAB.t('١٠٠ محطة · النموذج بيتدرّب قدامك', '100 STATIONS · MODELS THAT REALLY TRAIN') + '</span></span></a>' +
      '<span class="spacer"></span><div class="langswitch">' +
      '<button data-lang="ar" class="' + (LAB.lang === 'ar' ? 'on' : '') + '">عربي</button>' +
      '<button data-lang="en" class="' + (LAB.lang === 'en' ? 'on' : '') + '">EN</button>' +
      '</div></div></header>';
  }

  var indexFilter = { q: '', cat: '' };

  function cardHTML(s) {
    var c = LAB.cat(s.category);
    return '<a class="fact-card" href="#/s' + s.num + '" data-cat="' + (s.category || '') + '">' +
      '<div class="fc-top"><span class="fc-num">' + (s.num < 10 ? '00' + s.num : s.num < 100 ? '0' + s.num : s.num) + '</span>' +
      '<span class="fc-icon" style="color:' + c.color + ';background:' + c.color + '18;border-color:' + c.color + '38">' + (s.icon || ICON.spark) + '</span></div>' +
      '<h3>' + LAB.pick(s.title) + '</h3><p>' + LAB.pick(s.card) + '</p>' +
      '<span class="go"><span class="dot" style="background:' + c.color + '"></span>' + LAB.pick(c) + ' ' + ICON.next + '</span></a>';
  }

  // الفلترة تعتمد على سمة data-cat ونص بحث مخزّن على البطاقة نفسها،
  // فلا تُهيّأ أي محطة غير مفتوحة.
  function applyFilter() {
    var q = (indexFilter.q || '').trim().toLowerCase();
    var cat = indexFilter.cat || '';
    var shown = 0;
    var cards = app.querySelectorAll('.fact-card');
    for (var i = 0; i < cards.length; i++) {
      var el = cards[i];
      var okCat = !cat || el.getAttribute('data-cat') === cat;
      var okQ = !q || el.getAttribute('data-search').indexOf(q) >= 0;
      var vis = okCat && okQ;
      el.style.display = vis ? '' : 'none';
      if (vis) shown++;
    }
    var counter = document.getElementById('idxCount');
    if (counter) counter.textContent = shown + ' / ' + LAB.stations.length;
    var empty = document.getElementById('idxEmpty');
    if (empty) empty.style.display = shown ? 'none' : '';
  }

  function homeHTML() {
    var list = LAB.stations.slice().sort(function (a, b) { return a.num - b.num; });
    var cards = list.map(function (s) {
      var html = cardHTML(s);
      var search = (LAB.pick(s.title) + ' ' + LAB.pick(s.card) + ' ' + (s.title.en || '') + ' ' + (s.card.en || '')).toLowerCase();
      return html.replace('<a class="fact-card"', '<a data-search="' + search.replace(/"/g, '&quot;') + '" class="fact-card"');
    }).join('');
    var chips = '<button class="chip' + (indexFilter.cat ? '' : ' on') + '" data-cat="">' + LAB.t('الكل', 'All') + '</button>' +
      LAB.CATS.map(function (c) {
        return '<button class="chip' + (indexFilter.cat === c.id ? ' on' : '') + '" data-cat="' + c.id + '" style="--c:' + c.color + '">' + LAB.pick(c) + '</button>';
      }).join('');
    return '<main class="wrap"><section class="hero">' +
      '<span class="kicker">' + LAB.t('١٠٠ محطة · تدريب حقيقي', '100 STATIONS · REAL TRAINING') + '</span>' +
      '<h1>' + LAB.t('الذكاء الاصطناعي… <em>بتدرّبه بنفسك</em>', 'Artificial intelligence… <em>you train it yourself</em>') + '</h1>' +
      '<p class="lead">' + LAB.t(
        'كل محطة فيها نموذج حقيقي بيتدرّب جوه الصفحة: حرّك منزلق أو غيّر البيانات، وشوف الخسارة والدقة والأوزان والانتباه بيتغيّروا لحظة بلحظة. مفيش فيديو ولا وصف — الحساب نفسه شغّال قدامك.',
        'Every station holds a real model that trains inside the page: move a slider or change the data and watch loss, accuracy, weights or attention move with it. No video, no description of the idea: the arithmetic itself runs in front of you.') + '</p>' +
      '<div class="stats"><div class="stat"><b>' + LAB.stations.length + '</b><span>' + LAB.t('محطة', 'stations') + '</span></div>' +
      '<div class="stat"><b>' + LAB.CATS.length + '</b><span>' + LAB.t('تصنيفات', 'categories') + '</span></div>' +
      '<div class="stat"><b>0</b><span>' + LAB.t('طلبات شبكة', 'network calls') + '</span></div></div></section>' +
      '<section class="idxbar"><input id="idxSearch" class="search" type="search" placeholder="' + LAB.t('ابحث في المحطات…', 'Search stations…') + '" value="' + (indexFilter.q || '').replace(/"/g, '&quot;') + '">' +
      '<div class="chips">' + chips + '</div><div class="idxcount" id="idxCount">' + LAB.stations.length + ' / ' + LAB.stations.length + '</div></section>' +
      '<section class="grid">' + cards + '</section>' +
      '<p class="idxempty" id="idxEmpty" style="display:none">' + LAB.t('مفيش محطة بالاسم ده. جرّب كلمة تانية.', 'No station matches that. Try another word.') + '</p>' +
      '<footer class="footer"><div class="cols"><span><b>' + LAB.t('مختبر الذكاء الاصطناعي وتعلّم الآلة', 'AI · ML · DL Lab') + '</b> — ' +
      LAB.t('أداة تدريس، مش بديل عن الكتاب.', 'a teaching tool, not a textbook.') + '</span>' +
      '<span>' + LAB.t('كل الأرقام من الحساب داخل الصفحة · الرسومات توضيحية', 'every number computed in the page · drawings are schematics') + '</span></div></footer></main>';
  }

  function bindIndex() {
    var input = document.getElementById('idxSearch');
    if (input) {
      input.addEventListener('input', function () { indexFilter.q = input.value; applyFilter(); });
      input.addEventListener('keydown', function (e) { if (e.key === 'Escape') { input.value = ''; indexFilter.q = ''; applyFilter(); } });
    }
    app.querySelectorAll('.chip').forEach(function (b) {
      b.addEventListener('click', function () {
        indexFilter.cat = b.getAttribute('data-cat');
        app.querySelectorAll('.chip').forEach(function (x) { x.classList.remove('on'); });
        b.classList.add('on'); applyFilter();
      });
    });
    applyFilter();
  }

  function byNum(n) {
    for (var i = 0; i < LAB.stations.length; i++) if (LAB.stations[i].num === n) return LAB.stations[i];
    return null;
  }

  // بناء صفحة المحطة: الترقيم، العنوان، الجملة العلمية، لوحة الرسم،
  // بطاقات الأرقام، لوحة التحكم، الخلاصة، سطر المصدر، وأزرار التنقل.
  function stationHTML(num) {
    var s = byNum(num);
    if (!s) return '';
    var total = LAB.stations.length;
    var rail = LAB.stations.slice().sort(function (a, b) { return a.num - b.num; }).map(function (x) {
      return '<a href="#/s' + x.num + '" class="' + (x.num === num ? 'on' : '') + '" title="' + LAB.pick(x.title) + '">' + x.num + '</a>';
    }).join('');
    var c = LAB.cat(s.category);
    return '<div class="wrap"><nav class="rail">' + rail + '</nav></div>' +
      '<main class="wrap station"><div class="eyebrow"><span>' + LAB.t('المحطة', 'STATION') + ' ' + num + ' / ' + total + '</span>' +
      '<span class="pill" style="background:' + c.color + '18;border-color:' + c.color + '55;color:' + c.color + '">' + LAB.pick(c) + '</span>' +
      '<span>' + LAB.pick(s.subtitle || { ar: '', en: '' }) + '</span></div>' +
      '<h1>' + LAB.pick(s.title) + '</h1><p class="fact">' + LAB.pick(s.fact) + '</p>' +
      '<div class="station-grid"><section class="card stage-card"><div class="stage"></div>' +
      '<div class="stage-note"><span>' + LAB.t('غيّر المتغيّر وشوف النموذج بيتغيّر', 'Change the control and watch the model change') + '</span>' +
      '<span class="badge">' + LAB.t('حساب حقيقي', 'computed live') + '</span></div>' +
      '<div class="metrics"></div></section>' +
      '<aside class="card controls"><h2>' + LAB.t('لوحة التحكم', 'CONTROLS') + '</h2><div class="panel"></div>' +
      '<div class="hint">' + LAB.pick(s.tryThis || { ar: '', en: '' }) + '</div></aside></div>' +
      '<div class="takeaway"><div class="tk">' + ICON.spark + '</div><div class="tx"></div></div>' +
      '<div class="station-foot"><span>' + LAB.t('المصدر', 'Source') + ': <a href="' + s.source.url + '" target="_blank" rel="noopener">' + s.source.label + '</a></span>' +
      '<span>' + LAB.t('الأرقام من الحساب داخل الصفحة · الرسم توضيحي', 'numbers computed in the page · drawing is a schematic') + '</span></div>' +
      '<div class="navrow"><button class="navbtn" id="prevBtn"' + (num <= 1 ? ' disabled' : '') + '>' + ICON.back + LAB.t('المحطة السابقة', 'Previous') + '</button>' +
      '<button class="navbtn" id="allBtn">' + ICON.grid + LAB.t('كل المحطات', 'All stations') + '</button>' +
      '<button class="navbtn" id="nextBtn"' + (num >= total ? ' disabled' : '') + '>' + LAB.t('المحطة التالية', 'Next') + ICON.next + '</button></div></main>';
  }

  // تشغيل المحطة: تجهيز كائن api (الرسم، التحكم، البطاقات، حلقة الرسم)
  // ثم نداء s.init(api). أي خطأ داخل محطة يظهر مكان اللوحة فقط.
  function initStation(num) {
    var s = byNum(num);
    var stageEl = app.querySelector('.stage');
    var panelEl = app.querySelector('.panel');
    var metricsEl = app.querySelector('.metrics');
    var takeEl = app.querySelector('.takeaway .tx');
    var api = {
      t: LAB.t, pick: LAB.pick, fmt: LAB.fmt, sci: LAB.sci, lang: LAB.lang, num: num, station: s,
      ui: ui, panel: panelEl, LAB: LAB,
      stage: function (o) { return makeStage(stageEl, o); },
      metric: function (o) { return makeMetric(metricsEl, o); },
      setTakeaway: function (html) { takeEl.innerHTML = html; },
      // حلقة الرسم: dt بالثواني محدود بـ 0.05 حتى لا تقفز الحركة بعد تجميد التبويب.
      anim: function (fn) {
        if (rafId) cancelAnimationFrame(rafId);
        var last = 0;
        function step(ts) {
          var dt = last ? Math.min(0.05, (ts - last) / 1000) : 0.016;
          last = ts;
          try { fn(dt, ts / 1000); } catch (e) { console.error(e); cancelAnimationFrame(rafId); return; }
          rafId = requestAnimationFrame(step);
        }
        rafId = requestAnimationFrame(step);
      },
      onCleanup: function (fn) { cleanupFns.push(fn); }
    };
    try { s.init(api); } catch (err) {
      console.error('station init failed', err);
      stageEl.innerHTML = '<div style="padding:32px;color:#ef6472;font-size:14px">' +
        LAB.t('المحطة لم تُحمّل. افتح الـ console.', 'Station failed to load. Check the console.') + '</div>';
    }
  }

  // التوجيه: يقرأ #/s12، يعيد بناء الصفحة، يضبط الاتجاه، ويربط اللغة والتنقل.
  function render() {
    stopAll();
    var m = /^#\/s(\d+)$/.exec(location.hash || '');
    var num = m ? Number(m[1]) : 0;
    document.documentElement.lang = LAB.lang;
    document.documentElement.dir = LAB.lang === 'ar' ? 'rtl' : 'ltr';
    app.innerHTML = headerHTML() + (num ? stationHTML(num) : homeHTML());
    app.querySelectorAll('.langswitch button').forEach(function (b) {
      b.addEventListener('click', function () {
        var l = b.getAttribute('data-lang');
        if (l === LAB.lang) return;
        LAB.lang = l;
        try { localStorage.setItem(LS_LANG, l); } catch (e) {}
        render();
      });
    });
    if (num) {
      var s = byNum(num);
      document.title = (s ? LAB.pick(s.title) : '') + ' · ' + LAB.t('مختبر الذكاء الاصطناعي', 'AI · ML · DL Lab');
      initStation(num);
      // توسيط شريط المحطات على المحطة المفتوحة حتى تظهر في النص مع 100 محطة.
      var railEl = app.querySelector('.rail'), onEl = app.querySelector('.rail a.on');
      if (railEl && onEl) { try { onEl.scrollIntoView({ inline: 'center', block: 'nearest' }); } catch (e) {} }
      var prev = document.getElementById('prevBtn'), next = document.getElementById('nextBtn'), all = document.getElementById('allBtn');
      if (prev) prev.addEventListener('click', function () { location.hash = '#/s' + (num - 1); });
      if (next) next.addEventListener('click', function () { location.hash = '#/s' + (num + 1); });
      if (all) all.addEventListener('click', function () { location.hash = '#/'; });
    } else {
      document.title = LAB.t('مختبر الذكاء الاصطناعي وتعلّم الآلة', 'AI · ML · DL Lab');
      bindIndex();
    }
    window.scrollTo(0, 0);
  }

  window.addEventListener('hashchange', render);
  // أسهم الكيبورد للتنقل، مع تجاهلها أثناء الكتابة داخل حقل إدخال.
  window.addEventListener('keydown', function (e) {
    var m = /^#\/s(\d+)$/.exec(location.hash || '');
    if (!m) return;
    if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    var n = Number(m[1]);
    if (e.key === 'ArrowRight' && n < LAB.stations.length) location.hash = '#/s' + (n + 1);
    if (e.key === 'ArrowLeft' && n > 1) location.hash = '#/s' + (n - 1);
  });

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', render);
  else render();
})();
