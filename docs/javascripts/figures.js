// .compare with 2 images: left | right; 3: two on top, one below; 4: quadrants
function setupCompare(box) {
  const imgs = [...box.querySelectorAll('img')];
  const n = imgs.length;
  const v = Object.assign(document.createElement('div'), { className: 'vline' });
  const h = Object.assign(document.createElement('div'), { className: 'hline' });
  box.append(v);
  if (n > 2) box.append(h);
  const labels = imgs.map(img => {
    const l = Object.assign(document.createElement('div'), { className: `label ${img.className}`, textContent: img.alt });
    box.append(l);
    return l;
  });
  const set = (x, y) => {
    const L = `${x * 100}%`, R = `${100 - x * 100}%`, T = `${y * 100}%`, B = `${100 - y * 100}%`;
    v.style.left = L;
    v.style.bottom = n === 3 ? B : '0';
    h.style.top = T;
    const clips = n === 2 ? [null, [0, 0, 0, L]]
                : n === 3 ? [[0, R, B, 0], [0, 0, B, L], [T, 0, 0, 0]]
                :           [[0, R, B, 0], [0, 0, B, L], [T, R, 0, 0], [T, 0, 0, L]];
    imgs.forEach((img, i) => img.style.clipPath = clips[i] ? `inset(${clips[i].join(' ')})` : '');
    const anchors = [{ right: R, top: '0' }, { left: L, top: '0' },
                     n === 3 ? { left: '0', top: T } : { right: R, bottom: '0' }, { left: L, bottom: '0' }];
    labels.forEach((l, i) => { l.style.left = l.style.right = ''; Object.assign(l.style, anchors[i]); });
  };
  const move = e => {
    const r = box.getBoundingClientRect();
    set(Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1),
        Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1));
  };
  box.addEventListener('pointermove', move);
  box.addEventListener('pointerdown', e => { box.setPointerCapture(e.pointerId); move(e); });

  // Start in the center, or at data-start="x y"
  const [x, y] = (box.dataset.start || '0.5 0.5').split(' ').map(Number);
  set(x, y);
}

document$.subscribe(() => {
  document.querySelectorAll('.compare').forEach(setupCompare);
});
