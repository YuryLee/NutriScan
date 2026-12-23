const photo = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const drop = document.querySelector('#drop');
const run = document.querySelector('#run');
const modelChoice = document.querySelector('#model-choice');
const choice = document.querySelector('#example-choice');
const example = document.querySelector('#example');
const sample = document.querySelector('#sample');
const status = document.querySelector('#status');
const mode = document.querySelector('#mode');
const results = document.querySelector('#results');
const exportsGroup = results.querySelector('.meal-exports');
const note = document.querySelector('#result-note');
const fields = ['calories', 'mass', 'protein', 'carbs', 'fat'];
let image;
let previewUrl;
let busy = false;
let configured = false;
let models = {};
let benchmarkModels = {};
let benchmarks = [];
let qwenReady = false;

const ring = document.querySelector('#macro-ring');
const macroChoices = [...document.querySelectorAll('.macro-choice')];
const shareText = document.querySelector('#share-text');
const shareHelp = document.querySelector('#share-help');
const shareMethod = document.querySelector('#share-method');
const macroKeys = ['protein', 'carbs', 'fat'];
let breakdown = [];
let selectedMacro = -1;

function selectMacro(index) {
  selectedMacro = index;
  const selected = breakdown[index];
  macroChoices.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
  ring.dataset.active = selected?.key || 'all';
  ring.querySelector('span').textContent = selected ? selected.percent : '供能比';
  shareText.textContent = selected
    ? selected.name + '供能约 ' + selected.kcal + ' kcal，占 ' + selected.percent
    : '点击营养素或圆环，查看各项供能';
}

macroChoices.forEach((button, i) => {
  button.addEventListener('click', () => selectMacro(i === selectedMacro ? -1 : i));
});

ring.addEventListener('click', event => {
  const rect = ring.getBoundingClientRect();
  const x = event.clientX - rect.left - rect.width / 2;
  const y = event.clientY - rect.top - rect.height / 2;
  if (event.detail && Math.hypot(x, y) >= rect.width * .38) {
    const turn = (Math.atan2(x, -y) / (2 * Math.PI) + 1) % 1;
    selectMacro(breakdown.findIndex(item => turn < item.end));
  } else {
    selectMacro(selectedMacro === 2 ? -1 : selectedMacro + 1);
  }
});

shareHelp.addEventListener('click', () => {
  shareMethod.hidden = !shareMethod.hidden;
  shareHelp.setAttribute('aria-expanded', String(!shareMethod.hidden));
  shareHelp.textContent = shareMethod.hidden ? '如何计算？' : '收起说明';
});

function showEnergyShares(data) {
  const energy = macroKeys.map((key, i) => data?.[key] * (i === 2 ? 9 : 4));
  const total = energy.reduce((sum, value) => sum + value, 0);
  const usable = total > 0 && macroKeys.every(key => Number.isFinite(data[key]) && data[key] >= 0);
  ring.classList.remove('reveal');
  ring.hidden = document.querySelector('#energy-detail').hidden = !usable;
  let cumulative = 0;
  breakdown = macroKeys.map((key, i) => {
    cumulative += energy[i];
    const percent = usable ? (100 * energy[i] / total).toFixed(1) + '%' : '';
    const name = macroChoices[i].textContent;
    macroChoices[i].disabled = !usable;
    document.getElementById(key + '-share').textContent = percent;
    return { key, name, percent, kcal: energy[i].toFixed(1), end: usable ? cumulative / total : 0 };
  });
  selectMacro(-1);
  if (!usable) return;
  ring.style.setProperty('--protein-end', breakdown[0].end * 100 + '%');
  ring.style.setProperty('--carbs-end', breakdown[1].end * 100 + '%');
  ring.setAttribute('aria-label', '切换供能详情，' + breakdown.map(item => item.name + item.percent).join('，'));
  void ring.offsetWidth;
  ring.classList.add('reveal');
}

function render(data, demo = false) {
  exportsGroup.hidden = !data;
  exportsGroup.inert = false;
  showEnergyShares(data);
  for (const field of fields) {
    document.getElementById(field).textContent = Number.isFinite(data?.[field])
      ? data[field].toLocaleString('zh-CN', { maximumFractionDigits: 1 })
      : '—';
  }
  document.querySelector("#dishes").hidden = true;
  mode.hidden = !data;
  mode.textContent = demo ? '固定演示数据' : data?.model || '模型估算';
  note.textContent = demo
    ? '这是预设示例，用于展示五项输出格式。'
    : '单张照片仅提供估算，拍摄角度、遮挡和份量会影响结果。';
}

function selectImage(file) {
  if (!file || busy) return;
  currentRecord = undefined;
  expandDishes(false);
  sample.disabled = true;
  image = undefined;
  run.disabled = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  preview.removeAttribute('src');
  preview.hidden = true;
  document.querySelector('#upload-copy').hidden = false;
  render();
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || !file.size || file.size > 10 * 1024 * 1024) {
    status.textContent = '请选择不超过 10 MB 的 JPG、PNG 或 WebP 照片。';
    return;
  }
  image = file;
  sample.disabled = !configured;
  previewUrl = URL.createObjectURL(image);
  preview.src = previewUrl;
  preview.hidden = false;
  document.querySelector('#upload-copy').hidden = true;
  status.textContent = configured ? file.name : '照片已选中。接入推理服务后即可估算。';
  run.disabled = !configured;
}

photo.addEventListener('change', () => {
  selectImage(photo.files[0]);
  photo.value = '';
});
drop.addEventListener('click', event => { if (busy) event.preventDefault(); });
drop.addEventListener('keydown', event => {
  if (['Enter', ' '].includes(event.key)) {
    event.preventDefault();
    if (!busy) photo.click();
  }
});
drop.addEventListener('dragover', event => { event.preventDefault(); drop.classList.add('dragging'); });
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', event => {
  event.preventDefault();
  drop.classList.remove('dragging');
  selectImage(event.dataTransfer.files[0]);
});

const dishPanel = document.querySelector('#dishes');

const hint = dishPanel.querySelector('.dish-hint');
const defaultHint = hint.textContent;
let currentRecord;

function mealName(record) {
  if (record.lookup) return '苹果杏仁蔬果盘 · 逐食材查表';
  if (record.demo) return '演示餐盘';
  return record.file?.name || '餐盘照片';
}

bindMealExports(exportsGroup, () => {
  const record = currentRecord;
  if (!record || exportsGroup.hidden || exportsGroup.inert) return;
  return {
    title: mealName(record).replace(/\.(jpe?g|webp|png)$/i, '') || '餐盘照片',
    stamp: record.createdAt ? new Date(record.createdAt).toLocaleString('zh-CN', { hour12: false }) : '餐食营养记录',
    data: record.data,
    model: mode.textContent,
    corrected: record.corrected,
    photo: preview,
    logo: document.querySelector('#home img'),
  };
}, message => { status.textContent = message; });

function expandDishes(open) {
  dishPanel.hidden = !open;
  sample.textContent = open ? '收起逐菜' : '展开逐菜';
  sample.setAttribute('aria-expanded', String(open));
}

sample.addEventListener('click', async () => {
  if (!dishPanel.hidden) {
    expandDishes(false);
    return;
  }
  if (!currentRecord && image) {
    openAfterEstimate = true;
    run.click();
    return;
  }
  const record = currentRecord;
  if (!record) return;
  if (!record.data.dishes?.length && record.file && !record.data.regions && !record.corrected) {
    sample.disabled = true;
    try {
      const data = await estimateFile(record.file, record.data.model_id || 'r_author');
      if (record !== currentRecord) return;
      record.data.dishes = data.dishes;
      record.data.regions = data.regions;
      showRecord(record);
      await writeResult(record);
    } catch (error) {
      status.textContent = error.message;
      return;
    } finally {
      if (record === currentRecord) sample.disabled = false;
    }
  }
  if (record === currentRecord) openRegions(record);
});

function openRegions(record) {
  if (!record.data.dishes?.length) {
    status.textContent = '当前没有可展示的食物区域，请尝试更清晰的俯拍照片。';
    return;
  }
  expandDishes(true);
  dishPanel.scrollIntoView({ block: 'nearest' });
}

async function estimateFile(file, key) {
  const response = await fetch('/api/estimate?model=' + encodeURIComponent(key), {
    method: 'POST', headers: { 'Content-Type': file.type }, body: file,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '估算失败，请稍后重试。');
  if (data.model_id !== key) throw new Error('推理模型与所选模型不一致，请重新估算。');
  return data;
}

modelChoice.addEventListener('change', () => {
  if (busy) return;
  if (image && currentRecord?.file) {
    openAfterEstimate = modelChoice.value === 'q_items' && !dishPanel.hidden;
    run.click();
  } else {
    status.textContent = image ? '点击「估算营养」开始分析。' : models[modelChoice.value] + ' 已选中';
  }
});

let openAfterEstimate = false;
run.addEventListener('click', async () => {
  if (!image || busy || !configured) return;
  const key = modelChoice.value;
  const isQwen = key.startsWith('q_');
  busy = modelChoice.disabled = run.disabled = choice.disabled = example.disabled = sample.disabled = true;
  currentRecord = undefined;
  expandDishes(false);
  render();
  results.setAttribute('aria-busy', 'true');
  status.textContent = isQwen && !qwenReady
    ? '正在加载 Qwen 并分析餐图，首次使用可能需要 1–2 分钟。'
    : models[key] + ' 正在分析餐图…';
  const slow = setTimeout(() => {
    status.textContent = isQwen ? 'Qwen 正在加载或排队，请稍候…' : '正在处理餐图，请稍候…';
  }, 15000);
  try {
    const data = await estimateFile(image, key);
    if (isQwen) qwenReady = true;
    const record = { data, file: image, source: previewUrl };
    showRecord(record);
    saveResult(record);
    status.textContent = '估算完成。切换模型可重新估算这张照片。';
    if (openAfterEstimate) openRegions(record);
  } catch (error) {
    status.textContent = error instanceof TypeError ? '无法连接推理服务，请稍后重试。' : error.message || '估算失败，请重试。';
  } finally {
    clearTimeout(slow);
    openAfterEstimate = false;
    busy = modelChoice.disabled = run.disabled = sample.disabled = false;
    choice.disabled = example.disabled = !configured;
    if (!historyView.hidden) refreshHistory();
    results.setAttribute('aria-busy', 'false');
  }
});

const sampleDishes = [
  { name: '米饭', box: [.15, .21, .47, .57], calories: 220, mass: 165, protein: 4, carbs: 48, fat: 1, emoji: '🍚' },
  { name: '鸡肉', box: [.50, .25, .84, .62], calories: 270, mass: 145, protein: 22, carbs: 8, fat: 17, emoji: '🍗' },
  { name: '西兰花', box: [.35, .60, .68, .88], calories: 75, mass: 80, protein: 3, carbs: 9, fat: 3, emoji: '🥦' },
];
const labels = ['热量', '重量', '蛋白质', '碳水化合物', '脂肪'];
const dishImage = document.querySelector('#dish-image');
const crop = document.querySelector('#dish-crop');
const boxes = document.querySelector('#dish-boxes');
const tabs = document.querySelector('#dish-tabs');
const info = document.querySelector('#dish-info');
const analysisView = document.querySelector('#analysis-view');
const historyView = document.querySelector('#history-view');
const analysisTab = document.querySelector('#analysis-tab');
const historyTab = document.querySelector('#history-tab');
const historyList = document.querySelector('#history-list');
const historyStatus = document.querySelector('#history-status');

function samplePicture() {
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 480;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#d5e5da';
  ctx.fillRect(0, 0, 640, 480);
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  ctx.ellipse(320, 241, 270, 218, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = '116px Apple Color Emoji, Segoe UI Emoji, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const { box: [x1, y1, x2, y2], emoji } of sampleDishes) {
    ctx.fillText(emoji, (x1 + x2) * 320, (y1 + y2) * 240);
  }
  return canvas.toDataURL();
}

  function draw([x1, y1, x2, y2]) {
    const w = dishImage.naturalWidth;
    const h = dishImage.naturalHeight;
    if (!w || !h) return;
    const width = (x2 - x1) * w;
    const height = (y2 - y1) * h;
    const scale = crop.width / Math.max(width, height);
    const ctx = crop.getContext('2d');
    ctx.clearRect(0, 0, crop.width, crop.height);
    ctx.drawImage(dishImage, x1 * w, y1 * h, width, height,
      (crop.width - width * scale) / 2, (crop.height - height * scale) / 2,
      width * scale, height * scale);
  }

function showRecord(record, activeIndex = 0) {
  currentRecord = record;
  sample.disabled = !record.source;
  expandDishes(false);

  hint.textContent = defaultHint;
  const { data, source, demo = false } = record;
  const byFood = data.model_id === 'q_items';
  crop.hidden = boxes.hidden = byFood;
  info.style.gridColumn = byFood ? '1 / -1' : '';
  dishImage.alt = byFood ? 'Qwen 估重所用的整餐照片' : '标注菜品的餐盘图';
  render(data, demo);
  if (record.corrected) {
    mode.textContent = demo ? '演示 · 已修正' : (data.model || '结果') + ' · 已修正';
    note.textContent = '整餐数值已按逐菜营养变化调整。修改名称会保留原营养系数。';
  }
  if (record.lookup) {
    mode.textContent = record.corrected ? '逐食材查表 · 已修正' : data.model;
    note.textContent = '克数和热量来自仓库保存的逐食材预测，框选区域为人工标注。点击估算营养可查看所选模型的整餐预测。';
    if (record.corrected && data.protein === null) note.textContent = '已按修改后的份量重算热量和重量。逐项营养素缺少记录，已隐藏相应总值。';
  }
  if (byFood) {
    const unknown = data.dishes.filter(dish => dish.used_train_mean).length;
    const message = record.corrected
      ? '已按修改后的食物和克数重新查表并汇总。'
      : 'Qwen 识别食物并估计克数，整餐营养由逐项查表结果相加得出。';
    note.textContent = unknown
      ? message + '有 ' + unknown + ' 项未匹配，已用训练集平均营养密度估算。'
      : message + '点击「展开逐菜」查看明细。';
    hint.textContent = '点选食物查看热量和营养素。修改名称或克数后，系统会重新查表并更新整餐结果。';
  } else if (['reference', 'annotated'].includes(data.regions)) {
    hint.textContent = '历史人工标注，已手动修改。';
    note.textContent = '此记录含人工标注和修改。重新上传照片可查看模型输出。';
  } else if (data.regions === 'detector') {
    hint.textContent = '点击食物框切换详情。YOLO 定位食物，ResNet-50 估算各区域的相对占比，再按比例分配整餐数值。逐菜结果仅供参考。';
    if (!record.corrected) note.textContent = '所选模型估算整餐。展开逐菜可查看 YOLO 标注和按比例分配的营养值。';
  }
  const dishes = data.dishes || [];
  if (!dishes.length || !source) {
    if (!demo && !record.corrected) note.textContent = data.regions === 'detector'
      ? '已估算整餐，YOLO 未检测到可单独展示的食物。' : '点击「展开逐菜」识别当前图中的食物。';
    return;
  }
  document.querySelector('#dish-count').textContent = dishes.length + (byFood ? ' 项食物' : ' 道菜');
  expandDishes(Boolean(record.corrected || demo || record.lookup));
  boxes.replaceChildren();
  tabs.replaceChildren();

  function activate(dish, index) {
    for (const group of [boxes, tabs]) {
      Array.from(group.children).forEach((button, i) => button.setAttribute('aria-pressed', String(index === i)));
    }
    if (!byFood) {
      crop.setAttribute('aria-label', `${dish.name}的局部放大图`);
      dishImage.onload = () => draw(dish.box);
      draw(dish.box);
    }
    const title = document.createElement('h3');
    title.textContent = dish.name;
    const details = document.createElement('dl');
    details.className = 'dish-nutrients';
    fields.forEach((field, i) => {
      if (!Number.isFinite(dish[field])) return;
      const row = document.createElement('div');
      const label = document.createElement('dt');
      const value = document.createElement('dd');
      label.textContent = labels[i];
      value.textContent = Number.isFinite(dish[field])
        ? `${dish[field].toLocaleString('zh-CN', { maximumFractionDigits: 1 })} ${i === 0 ? 'kcal' : 'g'}` : '—';
      row.append(label, value);
      details.append(row);
    });
    const origin = document.createElement('p');
    origin.className = 'dish-hint';
    if (byFood) {
      const per100 = (100 * dish.calories / dish.mass).toLocaleString('zh-CN', { maximumFractionDigits: 1 });
      origin.textContent = (dish.used_train_mean ? '名称未匹配，采用训练集平均值' : '营养成分表') + ' · 每 100 g 含 ' + per100 + ' kcal';
    } else if (Number.isFinite(dish.confidence)) {
      origin.textContent = 'YOLO 检测置信度 ' + Math.round(dish.confidence * 100) + '%';
      if (!Number.isFinite(dish.mass)) origin.textContent += ' · 暂无单项估重';
    } else if (data.regions === 'reference') {
      origin.textContent = record.corrected ? '基于原始标注调整' : 'Nutrition5k 食材标注';
    } else if (data.regions === 'annotated') {
      origin.textContent = '逐食材估重查表';
    }
    info.replaceChildren(title, origin, details, dishEditor(record, dish, index));
  }

  dishes.forEach((dish, index) => {
    const tab = document.createElement('button');
    tab.textContent = byFood
      ? dish.name + ' · ' + dish.mass.toLocaleString('zh-CN', { maximumFractionDigits: 1 }) + ' g'
      : dish.name;
    tab.addEventListener('click', () => activate(dish, index));
    tabs.append(tab);
    if (byFood) return;
    const [x1, y1, x2, y2] = dish.box;
    const box = document.createElement('button');
    const tag = document.createElement('span');
    tag.textContent = dish.name;
    box.append(tag);
    box.className = 'dish-box';
    Object.assign(box.style, {
      left: `${x1 * 100}%`, top: `${y1 * 100}%`,
      width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`,
    });
    box.addEventListener('click', () => activate(dish, index));
    boxes.append(box);
  });
  dishImage.onload = null;
  dishImage.src = source;
  const index = Math.min(activeIndex, dishes.length - 1);
  activate(dishes[index], index);
}

let database;
function historyDatabase() {
  if (!database) {
    database = new Promise((resolve, reject) => {
      const request = indexedDB.open('nutriscan-history', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('meals', { keyPath: 'id', autoIncrement: true });
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }
  return database;
}

async function historyQuery(mode, action) {
  const db = await historyDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('meals', mode);
    const request = action(tx.objectStore('meals'));
    tx.oncomplete = () => resolve(request.result);
    tx.onabort = () => reject(tx.error);
  });
}

function saveResult(record) {
  record.createdAt = Date.now();
  record.pendingSave = writeResult(record);
}

async function writeResult(record) {
  const { source, pendingSave, ...stored } = record;
  try {
    record.id = await historyQuery('readwrite', store => store.put(stored));
    if (!historyView.hidden) refreshHistory();
  } catch {
    status.textContent += ' 当前浏览器无法保存历史记录。';
  }
}

const compareView = document.querySelector('#compare-view');
const compareTab = document.querySelector('#compare-tab');

function showView(view) {
  for (const [button, section] of [[analysisTab, analysisView], [historyTab, historyView], [compareTab, compareView]]) {
    section.hidden = section !== view;
    if (section === view) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
  if (view === historyView) refreshHistory();
}

async function refreshHistory() {
  historyStatus.textContent = '正在读取历史记录…';
  try {
    const records = await historyQuery('readonly', store => store.getAll());
    historyStatus.textContent = records.length ? '' : '暂无记录。完成一次估算或查看演示后即可回看。';
    historyList.replaceChildren();
    for (const record of records.reverse()) {
      const row = document.createElement('button');
      row.className = 'history-row';
      const label = document.createElement('span');
      label.textContent = mealName(record);
      const date = document.createElement('small');
      const model = record.data.model === 'ResNet-50' ? 'ResNet-50 · 作者权重' : record.data.model;
      date.textContent = [model, record.corrected ? '已修正' : '', new Date(record.createdAt).toLocaleString('zh-CN')].filter(Boolean).join(' · ');
      label.append(date);
      const calories = document.createElement('strong');
      calories.textContent = `${record.data.calories.toLocaleString('zh-CN', { maximumFractionDigits: 1 })} kcal`;
      if (record.file) {
        const thumbnail = new Image();
        thumbnail.alt = '';
        thumbnail.src = URL.createObjectURL(record.file);
        thumbnail.onload = thumbnail.onerror = () => URL.revokeObjectURL(thumbnail.src);
        row.append(thumbnail);
      }
      row.append(label, calories);
      row.disabled = busy;
      row.addEventListener('click', () => {
        if (busy) return;
        const key = record.data.model_id || (record.data.model === 'ResNet-50' ? 'r_author' : '');
        if (models[key]) modelChoice.value = key;
        image = record.file;
        run.disabled = !configured || !image;
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = image ? URL.createObjectURL(image) : undefined;
        const source = record.demo ? samplePicture() : previewUrl;
        preview.src = source;
        preview.hidden = false;
        document.querySelector('#upload-copy').hidden = true;
        showView(analysisView);
        showRecord({ ...record, source });
        status.textContent = image ? '正在查看历史结果。切换模型将重新上传这张照片进行估算。' : '正在查看历史结果。';
      });
      historyList.append(row);
    }
  } catch {
    historyStatus.textContent = '无法读取浏览器历史记录。';
  }
}

analysisTab.addEventListener('click', () => showView(analysisView));
historyTab.addEventListener('click', () => showView(historyView));
compareTab.addEventListener('click', () => showView(compareView));

async function updateFoods(record, index, replacement) {
  const items = record.data.dishes.map(d => [d.name, d.mass]);
  if (replacement) items[index] = [replacement.name, replacement.mass];
  else items.splice(index, 1);
  const response = await fetch('/api/recalculate', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(items),
  });
  const data = await response.json();
  if (!response.ok || data.model_id !== 'q_items') throw new Error(data.error || '查表失败，请重试。');
  return data;
}

function dishEditor(record, dish, index) {
  const form = document.createElement('form');
  form.className = 'dish-editor';
  form.innerHTML = `
    <label>菜名<input name="dishName" required maxlength="80"></label>
    <label>份量（g）<input name="mass" type="number" min="0.1" max="10000" step="any" required></label>
    <div class="edit-actions"><button class="primary">保存修改</button><button class="secondary" type="button">移除</button></div>
  `;
  const name = form.elements.dishName;
  const mass = form.elements.mass;
  const remove = form.querySelector('button[type="button"]');
  const byFood = record.data.model_id === 'q_items';
  remove.disabled = byFood && record.data.dishes.length === 1;
  name.value = dish.name;
  mass.value = Number.isFinite(dish.mass) ? Number(dish.mass.toFixed(2)) : '';
  mass.disabled = !Number.isFinite(dish.mass) || dish.mass === 0;
  if (mass.disabled) mass.placeholder = '缺少原始份量';

  async function apply(replacement) {
    if (byFood) {
      const submit = form.querySelector('.primary');
      if (submit.disabled) return;
      submit.disabled = remove.disabled = true;
      submit.textContent = '正在查表…';
      exportsGroup.inert = true;
      try {
        const updated = await updateFoods(record, index, replacement);
        if (record !== currentRecord || !form.isConnected) return;
        record.data = updated;
      } catch (error) {
        if (record !== currentRecord || !form.isConnected) return;
        submit.disabled = false;
        remove.disabled = record.data.dishes.length === 1;
        submit.textContent = '保存修改';
        name.setCustomValidity(error instanceof TypeError ? '查表服务连接失败，请重试。' : error.message);
        name.reportValidity();
        name.setCustomValidity('');
        return;
      } finally {
        if (record === currentRecord) exportsGroup.inert = false;
      }
    } else {
      for (const field of fields) {
        if (!['annotated', 'reference'].includes(record.data.regions) && Number.isFinite(dish[field])) {
          record.data[field] = Math.max(0, record.data[field] + (replacement?.[field] ?? 0) - dish[field]);
        }
      }
      record.data.dishes.splice(index, 1, ...(replacement ? [replacement] : []));
      if (record.lookup && replacement?.mass !== dish.mass) {
        for (const field of ['protein', 'carbs', 'fat']) record.data[field] = null;
      }
    }
    record.corrected = true;
    showRecord(record, index);
    status.textContent = replacement ? '已保存菜品修改。' : '已移除菜品。';
    note.scrollIntoView({ block: 'nearest' });
    record.pendingSave = Promise.resolve(record.pendingSave).then(() => writeResult(record));
  }

  name.addEventListener('input', () => name.setCustomValidity(''));
  form.addEventListener('submit', event => {
    event.preventDefault();
    const revisedName = name.value.trim();
    if (!revisedName) {
      name.setCustomValidity('请输入菜名。');
      name.reportValidity();
      return;
    }
    const revised = { ...dish, name: revisedName };
    if (byFood) {
      revised.mass = mass.valueAsNumber;
    } else if (!mass.disabled && mass.valueAsNumber !== Number(dish.mass.toFixed(2))) {
      const ratio = mass.valueAsNumber / dish.mass;
      for (const field of fields) if (Number.isFinite(dish[field])) revised[field] = dish[field] * ratio;
      revised.mass = mass.valueAsNumber;
    }
    apply(revised);
  });
  remove.addEventListener('click', () => apply(null));
  return form;
}

const compareSet = document.querySelector('#compare-set');
const compareRows = document.querySelector('#compare-rows');
const compareHint = document.querySelector('#compare-hint');
const compareHead = document.querySelector('#compare-head');
const compareCount = document.querySelector('#compare-count');

function renderComparison() {
  const { valid, total, rows } = benchmarks[compareSet.selectedIndex];
  const summary = compareSet.selectedIndex === 0;
  compareHint.textContent = summary
    ? '三列热量误差均为 MAE（kcal）。切换测试集可查看重量和三大营养素误差。各项越低越好。'
    : '前五项为平均绝对误差（MAE）。四种方法使用同一批有效餐图评分，各项越低越好。';
  const columns = summary
    ? ['第一食堂（kcal）', '第二食堂（kcal）', '中餐（kcal）', '综合 SD-NMAE']
    : ['热量（kcal）', '重量（g）', '蛋白质（g）', '碳水（g）', '脂肪（g）', 'SD-NMAE'];
  compareHead.replaceChildren(...['模型', ...columns].map(label => {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = label;
    return th;
  }));
  compareCount.textContent = '共同有效餐图 / 测试餐图  ' + valid.toLocaleString('zh-CN') + ' / ' + total.toLocaleString('zh-CN');
  const minima = columns.map((_, c) => Math.min(...Object.values(rows).map(row => row[c])));
  compareRows.replaceChildren(...Object.entries(rows).map(([key, values]) => {
    const row = document.createElement('tr');
    row.dataset.model = key;
    const name = document.createElement('th');
    name.scope = 'row';
    name.textContent = benchmarkModels[key];
    row.append(name);
    values.forEach((value, i) => {
      const cell = row.insertCell();
      cell.textContent = value.toFixed(i === values.length - 1 ? 4 : 2);
      if (value === minima[i]) {
        cell.className = 'best';
        cell.setAttribute('aria-label', cell.textContent + '，该指标最低');
      }
    });
    return row;
  }));
}
compareSet.addEventListener('change', renderComparison);

fetch('/api/status').then(response => response.json()).then(data => {
  models = data.models;
  if (!models.q_items) {
    document.querySelector('#guide-items').textContent = '点「展开逐菜」查看识别到的食物。当前服务未启用逐食材估重查表。如需更改菜名后重新查表，请使用五模型版。';
  }
  benchmarkModels = data.benchmark_models || models;
  benchmarks = data.benchmarks;
  compareSet.replaceChildren(...benchmarks.map((item, i) => new Option(item.label, i)));
  compareSet.disabled = false;
  renderComparison();
  configured = data.configured;
  qwenReady = data.qwen_ready;
  modelChoice.replaceChildren(...Object.entries(models).map(([id, label]) => new Option(label, id)));
  const current = currentRecord?.data;
  const preset = new URLSearchParams(location.search).get('model');
  const key = current?.model_id || (current?.model === 'ResNet-50' ? 'r_author' : preset);
  modelChoice.value = Object.hasOwn(models, key) ? key : data.default_model;
  modelChoice.disabled = choice.disabled = example.disabled = !configured;
  if (!image && !current) status.textContent = '可切换推理模型，或选择样例餐图试用。';
  run.disabled = !configured || !image;
  sample.disabled = !configured || !(image || current);
}).catch(() => {
  modelChoice.replaceChildren(new Option('暂时无法连接'));
  status.textContent = compareHint.textContent = '无法连接推理服务，请刷新页面重试。';
});

async function loadExample() {
  if (busy || choice.disabled) return;
  const previous = image;
  const option = choice.selectedOptions[0];
  choice.disabled = example.disabled = true;
  try {
    const response = await fetch('/' + option.value);
    if (!response.ok) throw new Error();
    const blob = await response.blob();
    if (busy || image !== previous || !historyView.hidden) return;
    const filename = option.textContent + '.' + option.value.split('.').pop();
    selectImage(new File([blob], filename, { type: blob.type }));
    run.click();
  } catch {
    status.textContent = '餐图载入失败，请重试。';
  } finally {
    choice.disabled = example.disabled = busy || !configured;
  }
}

choice.addEventListener('change', loadExample);
example.addEventListener('click', loadExample);

const welcome = document.querySelector('.welcome');
const home = document.querySelector('#home');
const guide = document.querySelector('#guide');
for (const button of document.querySelectorAll('[data-guide]')) {
  button.addEventListener('click', event => {
    event.stopPropagation();
    guide.showModal();
  });
}
if (location.hash === '#guide') guide.showModal();
// The showcase already has a welcome screen. Its call to action links straight to the uploader.
if (location.hash === '#analysis') document.body.classList.remove('at-home');
welcome.addEventListener('click', event => {
  const button = event.target.closest('button');
  const view = button?.id === 'welcome-history' ? historyView
    : button?.id === 'welcome-compare' ? compareView : analysisView;
  document.body.classList.remove('at-home');
  showView(view);
  window.scrollTo(0, 0);
  document.querySelector('.brand [aria-current]').focus({ preventScroll: true });
});
home.addEventListener('click', () => {
  if (location.hash === '#analysis') history.replaceState(null, '', location.pathname + location.search);
  document.body.classList.add('at-home');
  window.scrollTo(0, 0);
  document.querySelector('#enter').focus({ preventScroll: true });
});
