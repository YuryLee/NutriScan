// Both the inference page and the sample explorer export the visible result locally.
'use strict';

function bindMealExports(group, getMeal, onError) {
  const nutrients = [
    ['mass', '重量', 'g'],
    ['calories', '热量', 'kcal'],
    ['protein', '蛋白质', 'g'],
    ['carbs', '碳水化合物', 'g'],
    ['fat', '脂肪', 'g'],
  ];
  const fmt = n => Number.isFinite(n) ? n.toLocaleString('zh-CN', { maximumFractionDigits: 1 }) : '—';
  const clean = s => String(s).replace(/[\u0000-\u001f\u007f\u2028\u2029]/g, ' ').trim();

  function details(meal) {
    const { data } = meal;
    const items = data.dishes || [];
    const included = nutrients.filter(([key]) => items.some(d => Number.isFinite(d[key])));
    let source = '';
    if (data.regions === 'detector') {
      source = included.length ? 'YOLO 定位食物，按局部估算占比分配整餐数值。' : '仅识别到食物名称，缺少单项估重。';
    } else if (['q_items', 'lookup'].includes(data.model_id)) {
      source = '按食物克数查表计算。';
    } else if (['reference', 'annotated'].includes(data.regions)) {
      source = '本条记录含人工标注。';
    }
    if (items.some(d => d.used_train_mean)) source += '带 * 的食物采用训练集平均营养密度。';
    return { ...meal, items, included, source, model: meal.model || data.model || '模型估算' };
  }

  function textFile(meal) {
    const { title, model, stamp, data, items, included, source } = meal;
    const lines = ['NutriScan · ' + clean(title), stamp, clean(model), '', '整餐营养'];
    for (const [key, label, unit] of nutrients) lines.push(label + '  ' + fmt(data[key]) + ' ' + unit);
    if (items.length) {
      lines.push('', '逐项明细（' + items.length + ' 项）');
      if (source) lines.push(source);
      for (const [i, dish] of items.entries()) {
        lines.push((i + 1) + '. ' + clean(dish.name) + (dish.used_train_mean ? ' *' : ''));
        for (const [key, label, unit] of included) lines.push('   ' + label + '  ' + fmt(dish[key]) + ' ' + unit);
      }
    }
    lines.push('', '以上为营养估算值，仅供参考。', '');
    return new Blob(['\uFEFF', lines.join('\r\n')], { type: 'text/plain;charset=utf-8' });
  }

  async function pictureFile(meal) {
    const { title, model, stamp, data, items, included, source, photo, logo } = meal;
    await Promise.all([photo.decode(), logo.decode(), document.fonts.ready]);
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const ink = '#103a2c', green = '#266848', muted = '#536e62', lime = '#c5fb63';
    const font = 'DM, "PingFang SC", "Microsoft YaHei", Noto, system-ui, sans-serif';
    const colWidth = Math.min(236, 690 / Math.max(1, included.length));
    const nameWidth = 976 - included.length * colWidth;
    const width = 1080;
    // Measure the dish names first so long labels can wrap without hiding any values.
    ctx.font = '580 27px ' + font;
    let tableEnd = 890;
    const rows = items.map(dish => {
      const lines = [''];
      for (const char of (dish.used_train_mean ? '* ' : '') + clean(dish.name)) {
        const tail = lines.length - 1;
        if (ctx.measureText(lines[tail] + char).width > nameWidth - 8) lines.push(char);
        else lines[tail] += char;
      }
      const y = tableEnd;
      tableEnd += 68 + (lines.length - 1) * 34;
      return { dish, lines, y, bottom: tableEnd };
    });
    const footer = items.length ? tableEnd + 20 + (source ? 56 : 0) : 748;
    canvas.width = width;
    canvas.height = footer + 86;

    function text(value, x, y, size, weight, color, maxWidth, align = 'left', truncate = false) {
      let str = clean(value);
      ctx.font = weight + ' ' + size + 'px ' + font;
      ctx.textAlign = align;
      ctx.textBaseline = 'middle';
      ctx.fillStyle = color;
      if (truncate && ctx.measureText(str).width > maxWidth) {
        const chars = Array.from(str).slice(0, 100);
        while (chars.length && ctx.measureText(chars.join('') + '…').width > maxWidth) chars.pop();
        str = chars.join('') + '…';
      }
      ctx.fillText(str, x, y, maxWidth);
    }
    function box(x, y, w, h, r, color) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, r);
      ctx.fillStyle = color;
      ctx.fill();
    }
    function line(y) { box(52, y, 976, 2, 1, '#dce7dd'); }

    // Keep the entire photograph in frame, including portrait plates and tall screenshots.
    ctx.fillStyle = '#f6f9f4';
    ctx.fillRect(0, 0, width, canvas.height);
    const background = ctx.createLinearGradient(0, 0, width, 534);
    background.addColorStop(0, '#08271e');
    background.addColorStop(1, '#194c38');
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, width, 534);
    ctx.drawImage(logo, 52, 39, 54, 54);
    text('NutriScan', 121, 69, 45, 780, 'white', 330);
    text(stamp, 1028, 68, 26, 500, '#dceedd', 555, 'right');

    const photoWidth = 440, photoHeight = 352;
    const scale = Math.min(photoWidth / photo.naturalWidth, photoHeight / photo.naturalHeight);
    const w = photo.naturalWidth * scale, h = photo.naturalHeight * scale;
    ctx.save();
    box(52, 128, photoWidth, photoHeight, 26, '#081f18');
    ctx.clip();
    ctx.imageSmoothingQuality = 'high';
    if ('filter' in ctx && (w < photoWidth - 1 || h < photoHeight - 1)) {
      ctx.save();
      ctx.filter = 'blur(24px)';
      ctx.globalAlpha = 0.46;
      ctx.drawImage(photo, 28, 104, photoWidth + 48, photoHeight + 48);
      ctx.restore();
    }
    ctx.drawImage(photo, 52 + (photoWidth - w) / 2, 128 + (photoHeight - h) / 2, w, h);
    ctx.restore();

    text(title, 540, 160, 42, 730, 'white', 488, 'left', true);
    text(model, 540, 220, 24, 530, '#cae7d3', 488);
    text('整餐热量  /  kcal', 540, 291, 25, 520, '#dceedd', 485);
    text(fmt(data.calories), 534, 367, 105, 770, lime, 494);
    text('餐食重量    ' + fmt(data.mass) + ' g', 540, 460, 31, 600, 'white', 485);

    const colors = ['#89be47', '#f2a648', '#5d9ed0'];
    const macros = nutrients.slice(2);
    macros.forEach(([key, label], i) => {
      const x = 52 + 334 * i;
      box(x, 578, 308, 136, 21, '#e9f0e8');
      box(x + 25, 610, 15, 15, 8, colors[i]);
      text(label, x + 52, 619, 25, 540, muted, 249);
      text(fmt(data[key]) + ' g', x + 24, 671, 41, 710, ink, 264);
    });

    if (items.length) {
      text('逐项明细', 52, 783, 35, 700, ink, 700);
      text(items.length + ' 项食物', 1028, 785, 26, 550, green, 250, 'right');
      const colX = i => 1028 - (included.length - 1 - i) * colWidth;
      text('食物', 52, 857, 24, 550, muted, nameWidth);
      included.forEach(([, label, unit], i) => {
        text((label === '碳水化合物' ? '碳水' : label) + ' (' + unit + ')',
          colX(i), 857, 23, 550, muted, colWidth - 4, 'right');
      });
      line(890);
      rows.forEach(({ dish, lines, y, bottom }) => {
        lines.forEach((label, i) => text(label, 52, y + 35 + i * 34, 27, 580, ink, nameWidth - 8));
        included.forEach(([key], j) => {
          text(fmt(dish[key]), colX(j), y + 35, 27, 550, ink, colWidth - 5, 'right');
        });
        line(bottom);
      });
      if (source) text(source, 52, footer - 27, 23, 480, green, 976);
    }
    text('以上为营养估算值，仅供参考。', 52, footer + 33, 24, 470, muted, 820);
    text('NutriScan', 1028, footer + 33, 25, 730, ink, 184, 'right');
    return new Promise((resolve, reject) => {
      canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('PNG export failed')), 'image/png');
    });
  }

  group.addEventListener('click', async event => {
    const button = event.target.closest('[data-export]');
    if (!button || button.disabled) return;
    const selected = getMeal();
    if (!selected) return;
    const meal = details(selected);
    const format = button.dataset.export;
    button.disabled = true;
    try {
      const file = format === 'txt' ? textFile(meal) : await pictureFile(meal);
      if (selected.data !== getMeal()?.data) return;
      const stem = clean(meal.title).replace(/[\\/:*?"<>|]/g, '_').slice(0, 50);
      const link = document.createElement('a');
      link.href = URL.createObjectURL(file);
      link.download = ['NutriScan', stem, meal.data.model_id, meal.corrected ? '已修正' : ''].filter(Boolean).join('_') + '.' + format;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    } catch {
      onError(format === 'png' ? '图片导出失败，请等待餐照加载完成后重试。' : '文字导出失败，请重试。');
    } finally {
      button.disabled = false;
    }
  });
}
