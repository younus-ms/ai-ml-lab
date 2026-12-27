// أداة لقطات الشاشة: تفتح الملف المحلي في Chrome بلا واجهة وتصوّر محطة معيّنة.
// الاستخدام: node tools/shot.mjs 12 en ./shots/s12.png [عرض] [ارتفاع]
// السبب: كل محطة تُراجع بصريًا قبل تسليمها؛ اللقطة دليل على إن الرسم اشتغل فعلًا.
import { execFileSync } from 'node:child_process';
const [num, lang, out, w = '1600', h = '1100'] = process.argv.slice(2);
const html = new URL('../AI-ML-Lab.html', import.meta.url).pathname;
const url = `file://${html}?lang=${lang || 'en'}#/s${num}`;
execFileSync('google-chrome', ['--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
  '--force-device-scale-factor=1', `--window-size=${w},${h}`, '--virtual-time-budget=6000',
  `--screenshot=${out}`, url], { stdio: 'pipe' });
console.log('shot:', out, url);
