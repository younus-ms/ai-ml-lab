LAB.define({
  // المحطة 42 — خريطة ميزات CNN: التفاف 3×3 على صورة 10×10 ثم max pooling.
  // النواة قابلة للتعديل، والصورة قابلة للتحريك، والخريج محسوب فعليًا.
  id: 'cnn-features', num: 42, category: 'sequences',
  icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="13" width="8" height="8" rx="1"/><path d="M11 7h4M7 11v4" opacity=".6"/></svg>',
  title: { ar: 'خريطة الميزات: صورة تتحوّل لأرقام', en: 'Feature maps: an image becomes numbers' },
  subtitle: { ar: 'التفاف ثنائي البعد', en: '2-D convolution' },
  card: { ar: 'النواة بتمشي على الصورة وتطلع خريطة: كل خلية رقم بيقول «فيه حافة هنا؟».', en: 'The kernel slides over the image and returns a map: each cell says “is there an edge here?”' },
  fact: {
    ar: 'الصورة هنا 10×10، والنواة 3×3. الالتفاف بينتج خريطة 8×8، وكل خلية مجموع مضروب. مع نواة كشف الحواف الأفقية [−1 −1 −1; 0 0 0; 1 1 1]، الخرج بيبقى كبير عند انتقال بين صف فاتح وصف غامق. الـ max pooling بعدها بياخد أكبر قيمة في كل مربع 2×2، فبيصغّر الخريطة ويحافظ على أقوى إشارة.',
    en: 'The image here is 10×10 and the kernel 3×3, so the convolution gives an 8×8 map where each cell is a weighted sum. With a horizontal edge kernel [−1 −1 −1; 0 0 0; 1 1 1] the output peaks where a light row meets a dark one. Max pooling then takes the largest value in each 2×2 block, shrinking the map while keeping the strongest response.'
  },
  tryThis: {
    ar: '<b>جرّب:</b> حرّك الشكل في الصورة — الخريطة بتتحرك معه، وده معنى «الترجمة» في CNN.',
    en: '<b>Try this:</b> shift the shape and the map moves with it: that is what translation means in a CNN.'
  },
  source: { label: 'Krizhevsky, Sutskever & Hinton, AlexNet (NIPS 2012), §3', url: 'https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html' },

  init: function (api) {
    var M = api.LAB.ml;
    var st = api.stage({ ratio: 0.6 });
    var shift = 0, kind = 'edge', img, fmap, pooled;

    var mSum = api.metric({ label: { ar: 'أقصى استجابة', en: 'Peak response' } });
    var mSize = api.metric({ label: { ar: 'أبعاد الخريطة', en: 'Map size' } });
    var mPool = api.metric({ label: { ar: 'بعد التجميع', en: 'After pooling' } });
    var mK = api.metric({ label: { ar: 'النواة', en: 'Kernel' } });

    var kernels = {
      edge: [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
      vert: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
      blur: [[0.11, 0.11, 0.11], [0.11, 0.11, 0.11], [0.11, 0.11, 0.11]]
    };
    api.ui.segmented(api.panel, { label: { ar: 'النواة', en: 'Kernel' }, value: 'edge',
      options: [{ value: 'edge', label: { ar: 'حافة أفقية', en: 'Horizontal edge' } }, { value: 'vert', label: { ar: 'حافة رأسية', en: 'Vertical edge' } }, { value: 'blur', label: { ar: 'تمويه', en: 'Blur' } }],
      onchange: function (v) { kind = v; draw(); } });
    api.ui.slider(api.panel, { label: { ar: 'إزاحة الشكل', en: 'Shape shift' }, min: 0, max: 4, step: 1, value: 0,
      oninput: function (v) { shift = v; draw(); } });

    function buildImage() {
      img = [];
      for (var y = 0; y < 10; y++) {
        var row = [];
        for (var x = 0; x < 10; x++) {
          // شكل مربع 4×4 فاتح على خلفية غامقة، مع إزاحة أفقية
          var inside = y >= 3 && y <= 6 && x >= 2 + shift && x <= 5 + shift;
          row.push(inside ? 1 : 0.05);
        }
        img.push(row);
      }
    }

    function draw() {
      buildImage();
      var ker = kernels[kind];
      fmap = M.conv2d(img, ker);
      pooled = M.pool2(fmap);
      var ctx = st.ctx, W = st.w, H = st.h;
      M.plot.bg(ctx, W, H);
      var cell = Math.min((W * 0.28) / 10, (H - 60) / 10);
      // الصورة
      for (var y = 0; y < 10; y++) for (var x = 0; x < 10; x++) {
        var v = img[y][x];
        ctx.fillStyle = 'rgba(' + Math.round(20 + 220 * v) + ',' + Math.round(30 + 200 * v) + ',' + Math.round(45 + 170 * v) + ',1)';
        ctx.fillRect(20 + x * cell, 40 + y * cell, cell - 1, cell - 1);
      }
      M.plot.label(ctx, 20, 28, api.t('الصورة 10×10', 'image 10×10'), 'rgba(180,200,220,0.9)', 'left', 10.5, 700);
      // خريطة الميزات
      var ox = 20 + 10 * cell + 26;
      var mn = Math.min.apply(null, fmap.map(function (r) { return Math.min.apply(null, r); }));
      var mx = Math.max.apply(null, fmap.map(function (r) { return Math.max.apply(null, r); }));
      fmap.forEach(function (row, y2) {
        row.forEach(function (v, x2) {
          var t = (v - mn) / (mx - mn + 1e-9);
          ctx.fillStyle = 'rgba(' + Math.round(40 + 200 * t) + ',' + Math.round(180 - 60 * t) + ',' + Math.round(200 - 140 * t) + ',1)';
          ctx.fillRect(ox + x2 * cell, 40 + y2 * cell, cell - 1, cell - 1);
        });
      });
      M.plot.label(ctx, ox, 28, api.t('خريطة الميزات 8×8', 'feature map 8×8'), 'rgba(180,200,220,0.9)', 'left', 10.5, 700);
      // بعد التجميع
      var px = ox + 8 * cell + 26;
      pooled.forEach(function (row, y3) {
        row.forEach(function (v, x3) {
          var t = (v - mn) / (mx - mn + 1e-9);
          ctx.fillStyle = 'rgba(' + Math.round(40 + 200 * t) + ',' + Math.round(180 - 60 * t) + ',' + Math.round(200 - 140 * t) + ',1)';
          ctx.fillRect(px + x3 * cell * 1.4, 40 + y3 * cell * 1.4, cell * 1.4 - 1, cell * 1.4 - 1);
        });
      });
      M.plot.label(ctx, px, 28, api.t('بعد max pooling 4×4', 'after max pooling 4×4'), 'rgba(180,200,220,0.9)', 'left', 10.5, 700);
      mSum.set(api.fmt(mx, 2)); mSize.set('8×8'); mPool.set('4×4');
      mK.set(kind === 'edge' ? '[-1..1]' : kind === 'vert' ? '[-1 0 1]' : '1/9');
    }
    st.paint(draw); draw();
    api.setTakeaway(api.t(
      '<b>الخلاصة:</b> الطبقة التلافيفية مش بتتعلم الصورة، بتتعلم النواة. الخريطة الناتجة بتقول «فين النمط»، والتجميع بيقول «أقوى مكان»، وده اللي بيخلّي الشبكة تعرف الشكل لو اتحرك.',
      '<b>Takeaway:</b> A convolutional layer does not learn the image, it learns the kernel. The map says where the pattern is and pooling keeps the strongest response, which is how the network recognises a shape that moved.'));
  }
});
