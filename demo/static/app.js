'use strict';
const $ = id => document.getElementById(id);
const sceneMode = document.body.classList.contains('scene');
const hint = $('file-meta').textContent;
let selectedFile = null;
let previewUrl = null;
let ready = false;
let pending = false;
let version = 0;
let controller = null;

function showError(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}
function updateButton() { $('predict').disabled = !ready || !selectedFile || pending; }
function clearResult() {
  if (sceneMode) {
    $('marked').hidden = true;
    $('preview').hidden = !selectedFile;
  }
  $('results').hidden = true;
  $('loading').hidden = true;
  $('empty').hidden = false;
  $('timing').textContent = '';
  document.querySelector('.result-panel').setAttribute('aria-busy', 'false');
}
function selectFile(file) {
  version++;
  controller?.abort();
  pending = false;
  showError('');
  clearResult();
  selectedFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $('preview').removeAttribute('src');
  $('preview').hidden = true;
  $('upload-prompt').hidden = false;
  $('reset').hidden = true;
  $('file-meta').textContent = hint;
  updateButton();
  if (!file) return;
  if (!['image/jpeg', 'image/png', 'image/webp', 'image/bmp'].includes(file.type)) {
    showError('Hãy chọn ảnh JPG, PNG, WebP hoặc BMP.');
    return;
  }
  if (file.size > 10 * 1024 * 1024) { showError('Ảnh vượt quá giới hạn 10 MB.'); return; }
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  $('preview').src = previewUrl;
  $('preview').hidden = false;
  $('upload-prompt').hidden = true;
  $('reset').hidden = false;
  $('file-meta').textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  updateButton();
}
$('dropzone').addEventListener('click', () => { $('file').value = ''; $('file').click(); });
$('file').addEventListener('change', event => selectFile(event.target.files[0]));
$('reset').addEventListener('click', () => selectFile(null));
for (const eventName of ['dragover', 'dragleave', 'drop']) {
  $('dropzone').addEventListener(eventName, event => {
    event.preventDefault();
    $('dropzone').classList.toggle('dragover', eventName === 'dragover');
    if (eventName === 'drop') selectFile(event.dataTransfer.files[0]);
  });
}
function renderResult(data) {
  const top = data.prediction;
  $('label').textContent = top.label;
  $('label-en').textContent = top.label_en;
  $('class-id').textContent = `Lớp ${top.class_id}`;
  $('score').textContent = `${(top.score * 100).toFixed(2)}%`;
  $('timing').textContent = `${data.inference_ms.toFixed(1)} ms · CPU`;
  $('top5').replaceChildren();
  for (const [index, item] of data.top5.entries()) {
    const li = document.createElement('li');
    const line = document.createElement('div'); line.className = 'rank-label';
    const label = document.createElement('span'); label.textContent = `${index + 1}. ${item.label}`;
    const score = document.createElement('b'); score.textContent = `${(item.score * 100).toFixed(2)}%`;
    line.append(label, score);
    const track = document.createElement('div'); track.className = 'bar-track';
    const fill = document.createElement('div'); fill.className = 'bar-fill'; fill.style.width = `${item.score * 100}%`;
    track.append(fill); li.append(line, track); $('top5').append(li);
  }
  $('empty').hidden = true;
  $('results').hidden = false;
}
$('predict').addEventListener('click', async () => {
  if (!selectedFile || pending || !ready) return;
  clearResult();
  const requestVersion = version;
  const requestController = new AbortController();
  controller = requestController;
  const timeout = setTimeout(() => requestController.abort(), 30000);
  const form = new FormData(); form.append('file', selectedFile);
  pending = true; updateButton(); showError('');
  $('empty').hidden = true; $('results').hidden = true; $('loading').hidden = false;
  document.querySelector('.result-panel').setAttribute('aria-busy', 'true');
  try {
    const endpoint = sceneMode
      ? '/api/detect?classify=' + $('classify').checked + '&conf=' + Number($('conf').value) / 100
      : '/api/predict';
    const response = await fetch(endpoint, { method: 'POST', body: form, signal: requestController.signal });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Không thể phân loại ảnh.');
    if (sceneMode) await $('preview').decode();
    if (requestVersion === version) {
      if (sceneMode) renderDetections(data);
      else renderResult(data);
    }
  } catch (error) {
    if (requestVersion === version) {
      clearResult();
      showError(error.name === 'AbortError' ? 'Yêu cầu quá thời gian. Hãy thử lại.' : error.message);
    }
  } finally {
    clearTimeout(timeout);
    if (requestVersion === version) {
      pending = false;
      $('loading').hidden = true;
      document.querySelector('.result-panel').setAttribute('aria-busy', 'false');
      updateButton();
    }
  }
});
async function initialize() {
  try {
    const response = await fetch(sceneMode ? '/api/detector' : '/api/health');
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Không nạp được mô hình.');
    ready = sceneMode || data.status === 'ready';
    $('connection').className = ready ? 'status ready' : 'status offline';
    $('connection').replaceChildren();
    const info = sceneMode ? data.model + ' · ' + data.device.toUpperCase() : 'Mô hình sẵn sàng · CPU';
    $('connection').append(document.createElement('i'), document.createTextNode(ready ? info : 'Mô hình chưa sẵn sàng'));
    updateButton();
  } catch (error) {
    $('connection').textContent = 'Mô hình chưa sẵn sàng';
    $('connection').className = 'status offline';
    showError(error.message || 'Kiểm tra server rồi tải lại trang.');
  }
  try {
    const response = await fetch(sceneMode ? '/api/samples?scene=true' : '/api/samples');
    if (!response.ok) return;
    const samples = await response.json();
    for (const sample of samples) {
      const button = document.createElement('button'); button.type = 'button'; button.title = sample.name;
      const image = document.createElement('img'); image.src = sample.url; image.alt = sample.name;
      button.append(image);
      button.addEventListener('click', async () => {
        try {
          const response = await fetch(sample.url);
          if (!response.ok) throw new Error('Không tải được ảnh mẫu.');
          selectFile(new File([await response.blob()], `mau-${sample.id + 1}.png`, {type: 'image/png'}));
        } catch (error) { showError(error.message); }
      });
      $('samples').append(button);
    }
    $('sample-section').hidden = samples.length === 0;
  } catch { /* Upload remains available without sample data. */ }
}
initialize();
