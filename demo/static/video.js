'use strict';
const $ = id => document.getElementById(id);
let file, url, job;

function error(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}

function choose(fileToLoad) {
  error('');
  if (!fileToLoad) return;
  if (!/\.(mp4|mov|avi|webm|mkv|m4v)$/i.test(fileToLoad.name)) {
    error('Hãy chọn video MP4, MOV, AVI, WebM, MKV hoặc M4V.');
    return;
  }
  if (!fileToLoad.size || fileToLoad.size > 200 * 1024 ** 2) {
    error('Video trống hoặc vượt quá 200 MB.');
    return;
  }
  file = fileToLoad;
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  $('stage').textContent = 'Video đầu vào';
  $('player').src = url;
  $('player').hidden = $('change').hidden = $('settings').hidden = $('run').disabled = false;
  $('choose').hidden = $('stats').hidden = $('downloads').hidden = true;
  $('meta').textContent = file.name + ' · ' + (file.size / 1024 ** 2).toFixed(1) + ' MB';
}

$('player').onerror = () => {
  $('meta').textContent = $('downloads').hidden
    ? 'Trình duyệt không xem trước được tệp này. Bạn vẫn có thể chạy theo dõi.'
    : 'Hãy tải video MP4 về máy để xem.';
};
$('choose').onclick = $('change').onclick = () => {
  $('file').value = '';
  $('file').click();
};
$('file').onchange = event => choose(event.target.files[0]);
for (const name of ['dragover', 'dragleave', 'drop']) {
  $('choose').addEventListener(name, event => {
    event.preventDefault();
    $('choose').classList.toggle('dragover', name === 'dragover');
    if (name === 'drop') choose(event.dataTransfer.files[0]);
  });
}

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || 'Không xử lý được yêu cầu.');
  return data;
}

$('cancel').onclick = async () => {
  $('cancel').disabled = true;
  try {
    await request(job, {method: 'DELETE'});
  } catch (err) {
    error(err.message);
    $('cancel').disabled = false;
  }
};

$('run').onclick = async () => {
  error('');
  $('player').pause();
  $('settings').hidden = $('change').hidden = true;
  $('stats').hidden = false;
  $('ids').textContent = '0';
  $('state').textContent = 'ĐANG TẢI VIDEO';
  $('processed').textContent = '';
  $('progress').removeAttribute('value');
  $('note').textContent = 'Giữ trang này mở trong khi xử lý.';
  const form = new FormData();
  form.append('file', file);
  try {
    const created = await request('/api/videos?classify=' + $('classify').checked, {method:'POST', body:form});
    job = '/api/videos/' + created.id;
    $('cancel').disabled = $('cancel').hidden = false;
    $('state').textContent = 'ĐANG THEO DÕI';
    while (true) {
      const data = await request(job);
      if (data.status === 'error') throw new Error(data.detail);
      if (data.status === 'cancelled') throw new Error('Đã hủy xử lý.');
      $('ids').textContent = data.track_count;
      if (data.status === 'done') {
        $('progress').max = $('progress').value = 1;
        $('state').textContent = 'ĐÃ HOÀN THÀNH';
        $('stage').textContent = 'Video đã theo dõi';
        $('processed').textContent = data.frames + ' khung hình · ' + data.elapsed_s + ' giây xử lý';
        $('note').textContent = data.track_count
          ? 'ID có thể thay đổi khi biển bị che lâu. Phần trăm trên khung là điểm phát hiện biển.'
          : 'Không có biển nào đủ số lần phát hiện để xác nhận ID.';
        $('meta').textContent = data.width + ' × ' + data.height + ' · ' + data.fps.toFixed(2) + ' FPS · ' + data.model;
        $('downloads').hidden = false;
        $('player').src = $('mp4').href = job + '/tracked.mp4';
        $('json').href = job + '/tracks.json';
        break;
      }
      if (data.total) {
        $('progress').max = data.total;
        $('progress').value = data.frames;
      }
      $('processed').textContent = data.frames + (data.total ? ' / ' + data.total : '') + ' khung hình';
      await new Promise(resolve => setTimeout(resolve, 700));
    }
  } catch (err) {
    $('stats').hidden = true;
    $('settings').hidden = false;
    error(err.message);
  } finally {
    $('change').hidden = false;
    $('cancel').hidden = true;
  }
};

request('/api/detector').then(data => {
  $('detector-status').textContent = data.model + ' · ' + data.device.toUpperCase();
}).catch(err => {
  $('detector-status').textContent = 'Detector chưa sẵn sàng';
  error(err.message);
});
