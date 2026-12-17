'use strict';

function renderDetections(data) {
  const canvas = $('marked');
  const preview = $('preview');
  const ctx = canvas.getContext('2d');
  canvas.width = data.image.width;
  canvas.height = data.image.height;
  ctx.drawImage(preview, 0, 0, canvas.width, canvas.height);
  const unit = Math.max(12, Math.round(canvas.width / 55));
  ctx.font = 'bold ' + Math.round(unit * 0.72) + 'px system-ui';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  $('signs').replaceChildren();
  for (const d of data.detections) {
    const [x, y, r, b] = d.bbox_xyxy;
    const width = r - x, height = b - y;
    ctx.strokeStyle = '#123430';
    ctx.lineWidth = Math.max(3, unit / 4);
    ctx.strokeRect(x, y, width, height);
    ctx.strokeStyle = d.color;
    ctx.lineWidth = Math.max(2, unit / 8);
    ctx.strokeRect(x, y, width, height);
    const tagWidth = Math.max(ctx.measureText(d.id).width + unit * 0.4, unit);
    const left = x >= tagWidth ? x - tagWidth : Math.min(r, canvas.width - tagWidth);
    const top = Math.min(canvas.height - unit, y);
    ctx.fillStyle = '#123430';
    ctx.fillRect(left, top, tagWidth, unit);
    ctx.fillStyle = 'white';
    ctx.fillText(d.id, left + tagWidth / 2, top + unit / 2);

    const li = document.createElement('li');
    const crop = document.createElement('canvas');
    crop.width = Math.round(width);
    crop.height = Math.round(height);
    crop.getContext('2d').drawImage(preview, x, y, width, height, 0, 0, crop.width, crop.height);
    const name = document.createElement('span');
    name.textContent = '#' + d.id + ' · ' + (d.classification?.label ?? d.label);
    const score = document.createElement('b');
    score.textContent = (d.confidence * 100).toFixed(1) + '%';
    li.append(crop, name, score);
    $('signs').append(li);
  }
  $('timing').textContent = data.inference_ms.toFixed(1) + ' ms · ' + data.device.toUpperCase();
  $('count').textContent = data.num_detections ? data.num_detections + ' biển báo' : 'Chưa tìm thấy biển báo';
  $('explanation').textContent = data.num_detections
    ? 'Phần trăm là điểm phát hiện. Số thứ tự trên ảnh tương ứng với danh sách bên trên.'
    : 'Thử giảm ngưỡng phát hiện hoặc chọn ảnh rõ hơn.';
  $('save-image').hidden = !data.num_detections;
  $('empty').hidden = $('preview').hidden = true;
  $('results').hidden = canvas.hidden = false;
}

$('save-image').onclick = () => {
  $('marked').toBlob(blob => {
    if (!blob) return showError('Không tạo được ảnh kết quả.');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'signlab.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
};

for (const input of [$('conf'), $('classify')]) {
  input.oninput = () => {
    $('percent').textContent = $('conf').value + '%';
    version++;
    controller?.abort();
    pending = false;
    clearResult();
    updateButton();
  };
}
