// 生成 PPT 用线性图标: 彩色圆底 + 白色字形, 256px PNG
// 运行: node tools/gen_icons.js  (pptxgenjs/react-icons 装在 %TEMP%/pptbuild)
const fs = require('fs');
const path = require('path');
const os = require('os');
const MOD = path.join(os.tmpdir(), 'pptbuild', 'node_modules');
const React = require(path.join(MOD, 'react'));
const { renderToStaticMarkup } = require(path.join(MOD, 'react-dom', 'server'));
const sharp = require(path.join(MOD, 'sharp'));
const icons = require(path.join(MOD, 'react-icons', 'fa'));

const OUT = path.join(__dirname, '..', 'ppt_assets', 'icons');
fs.mkdirSync(OUT, { recursive: true });

// [图标名, 底色] — 圆底统一; 白字形
const LIST = [
  ['FaRobot', '16324F'],
  ['FaServer', '2E7D8C'],
  ['FaBug', 'B0413E'],
  ['FaDatabase', '2E7D8C'],
  ['FaBolt', 'E8582A'],
  ['FaSearch', '16324F'],
  ['FaChartLine', '16324F'],
  ['FaForward', 'E8582A'],
  ['FaBook', '16324F'],
  ['FaCheck', '2C7A4B'],
  ['FaTimes', 'B0413E'],
  ['FaWrench', '2E7D8C'],
  ['FaSyncAlt', '2E7D8C'],
  ['FaGraduationCap', 'E8582A'],
];

async function main() {
  for (const [name, bg] of LIST) {
    const Icon = icons[name];
    if (!Icon) { console.error('missing', name); process.exit(1); }
    const svg = renderToStaticMarkup(
      React.createElement(Icon, { size: 130, color: '#FFFFFF' }));
    const circle = `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">` +
      `<circle cx="128" cy="128" r="118" fill="#${bg}"/>` +
      `<g transform="translate(0,0)">${svg}</g></svg>`;
    await sharp(Buffer.from(circle)).png().toFile(path.join(OUT, name + '.png'));
    console.log('ok', name);
  }
}
main();
