const playBtn = $('play'), revealBtn = $('reveal'), scrub = $('scrub'), modelSel = $('model'), segSel = $('segment');
const fmtP = new Intl.NumberFormat('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
const fmtB = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(1);
const result = $('result');
function realised() {
  const mid = BK.mid[fAt(st.t)];
  return 1e4 * (BK.mid[fAt(st.t + S.horizon_s)] - mid) / pAbs(mid);
}
function inside(q) {
  const r = realised();
  return r >= q[0] && r <= q[8];
}

const tabs = [$('B1'), $('B2')];
function setupModels() {
  modelKeys = Object.keys(S.forecasts_bp);
  modelSel.replaceChildren();
  for (const tab of tabs) {
    const key = modelKeys.find(k => k === tab.id || k.startsWith(tab.id+' '));
    tab.disabled = !key; tab.value = key || '';
    tab.onclick = () => selectModel(key);
  }
  for (const key of modelKeys) {
    if (!tabs.some(tab => tab.value === key)) modelSel.add(new Option(key,key));
  }
  $('models').hidden = !modelSel.length;
  selectModel(tabs[0].value || tabs[1].value || modelSel.value);
}
function selectModel(key) {
  model = key;
  for (const tab of tabs) tab.setAttribute('aria-pressed', !tab.disabled && tab.value === key);
  modelSel.value = key;
  $('models').classList.toggle('selected', !!modelSel.value);
  $('selected').textContent = modelSel.value;
  $('selected').dataset.short = key.split(' ')[0];
  onSettled();
}
modelSel.onchange = () => selectModel(modelSel.value);
$('speed').onchange = e => { st.speed = +e.target.value; };

let lastFrame = -1;
const stamp = new Date();
function updateHeader() {
  const f = fAt(st.t);
  if (f === lastFrame) return;
  lastFrame = f;
  stamp.setTime(S.t0_ms + f*S.frame_ms);
  $('clock').textContent = stamp.toISOString().slice(0,21).replace('T','　') + ' UTC';
  $('mid').textContent = fmtP.format(pAbs(BK.mid[f]));
  $('spread').textContent = 'spread ' + (BK.ask[f]-BK.bid[f]).toFixed(2);
  scrub.value = Math.round(st.t);
  scrub.style.setProperty('--progress', scrub.value / scrub.max * 100 + '%');
}

function onSettled() {
  const q = fc(pausedSec());
  playBtn.textContent = st.playing ? 'Pause' : 'Play';
  $('values').hidden = !q;
  $('missing').hidden = !isPaused() || !!q;
  if (q) {
    $('median').textContent = fmtB(q[4]) + ' bp';
    $('interval').textContent = fmtB(q[0]) + ' … ' + fmtB(q[8]) + ' bp';
  }
  revealBtn.disabled = !q || st.revealed;
  revealBtn.hidden = st.revealed && st.revealAnim === 1;
  result.hidden = !revealBtn.hidden;
  if (!result.hidden) result.textContent = fmtB(realised()) + ' bp' + (q ? inside(q) ? ' Inside' : ' Outside' : '');
  dirty = true;
}

function seek(to, dur = 0) {
  st.playing = false; st.revealed = false; st.revealAnim = 0;
  st.ease = dur && !reduced.matches && to !== st.t ? {from:st.t, to, dur, t0:performance.now()} : null;
  if (!st.ease) st.t = to;
  st.show = st.t;
  onSettled();
}
function setPlaying(p) {
  if (!p) return seek(Math.round(st.t), 220);
  seek(st.t >= tMax() ? 0 : st.t);
  st.playing = true; onSettled();
}
function reveal(instant) {
  if (revealBtn.disabled) return;
  st.revealed = true; st.revealAnim = instant || reduced.matches ? 1 : 0;
  st.show = st.t + S.horizon_s*st.revealAnim; onSettled();
}
playBtn.onclick = () => setPlaying(!st.playing);
revealBtn.onclick = () => reveal(false);
scrub.oninput = () => seek(+scrub.value);
addEventListener('keydown', e => {
  if (!BK || e.target.tagName === 'SELECT' || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'Space') {
    if (e.target.tagName === 'BUTTON') return;
    e.preventDefault(); if (!e.repeat) setPlaying(!st.playing);
  } else if (e.key.toLowerCase() === 'r') reveal(false);
  else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    const ds = (e.shiftKey ? 10 : 1) * (e.key === 'ArrowRight' ? 1 : -1);
    seek(Math.max(0, Math.min(tMax(), Math.round(st.ease?.to ?? st.t) + ds)), 160);
  }
});

// hooks for scripted screenshots / profiling (see viz/README.md)
function installHooks(setOrbit, stats, viewCentre) {
  window.__valley = {
    set({ t, reveal:showResult, model: m, play, speed, orbit } = {}) {
      if (m) selectModel(m);
      if (speed) { st.speed = speed; $('speed').value = speed; }
      if (t !== undefined) { seek(t); st.midS = viewCentre(fAt(t)); }
      if (orbit) setOrbit(orbit);
      if (play) setPlaying(true);
      if (showResult) reveal(true);
      dirty = true;
    },
    stats() {
      const q = (a, p) => { const s = a.slice(0, stats.frames).sort(); return s[Math.floor(p * (s.length - 1))]; };
      return { frames: stats.frames, cpu_ms_p50: q(stats.cpu, .5), cpu_ms_p95: q(stats.cpu, .95), raf_ms_p50: q(stats.gap, .5), raf_ms_p95: q(stats.gap, .95) };
    },
    resetStats() { stats.frames = 0; },
    findForecasts() {   // seconds with a forecast, with realised-vs-band info
      const out = []; for (let s = 0; s < S.length; s++) { const q = fc(s); if (!q) continue;
        const real = 1e4 * (BK.mid[fAt(s + S.horizon_s)] - BK.mid[fAt(s)]) / pAbs(BK.mid[fAt(s)]); out.push([s, q[0], q[4], q[8], real]); }
      return out;
    },
  };
}
