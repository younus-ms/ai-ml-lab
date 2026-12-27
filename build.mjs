// سكربت البناء: يدمج القالب + الأنماط + المحرّك + مكتبة ML + كل المحطات
// في ملف HTML واحد مستقل. التشغيل:  node build.mjs  →  AI-ML-Lab.html
// السبب: التطبيق لازم يفتح بالدبل كليك من فلاشة، بدون سيرفر وبدون إنترنت.
import fs from 'node:fs';
import path from 'node:path';
const root = path.dirname(new URL(import.meta.url).pathname);
const read = (p) => fs.readFileSync(path.join(root, p), 'utf8');

// المحطات: كل ملف stations/station-NNN-*.js محطة واحدة. الترتيب بالاسم
// حتى تبقى الأرقام (001..100) متسلسلة كما تظهر في شريط المحطات.
const dir = path.join(root, 'stations');
const stationFiles = fs.readdirSync(dir).filter(f => /^station-\d+.*\.js$/.test(f)).sort();
const stations = stationFiles.map(f => `/* ---- ${f} ---- */\n` + read(path.join('stations', f))).join('\n\n');

// الدمج: استخدام دالة بدل نص الاستبدال يمنع تفسير رموز مثل $& داخل الكود.
let html = read('template.html');
html = html.replace('/*{{STYLES}}*/', () => read('styles.css'))
           .replace('/*{{CORE}}*/', () => read('core.js'))
           .replace('/*{{ML}}*/', () => read('ml.js'))
           .replace('/*{{STATIONS}}*/', () => stations);

const out = path.join(root, 'AI-ML-Lab.html');
fs.writeFileSync(out, html);
const kb = (Buffer.byteLength(html) / 1024).toFixed(1);
console.log('stations:', stationFiles.length, '| built:', kb + ' KB', '|', out);
