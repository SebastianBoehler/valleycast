const ov = $('ov'), octx = ov.getContext('2d');
const ticks = new Intl.NumberFormat('en-US');
const dash = [5, 4], solid = [];
let leftTime, timeScale, priceScale;
const xs = t => PAD.l + (t - leftTime) * timeScale;
const ys = p => PAD.t + (st.hi2 - p) * priceScale;

function draw2(dtReal, dpr) {
  const w = R2.w, h = R2.h, narrow = w < 760;
  const t = st.t, back = narrow ? 15 : BACK, tR = t + FWD;
  leftTime = t - back;
  const sec = pausedSec(), q = fc(sec), f = fAt(t), fa = fAt(leftTime);
  const mid = BK.mid[f], bp = pAbs(mid) / 1e4;
  let lo = mid, hi = mid;
  const end = fAt(st.show);
  for (let i = fa; i <= end; i++) {
    lo = Math.min(lo, BK.mid[i]); hi = Math.max(hi, BK.mid[i]);
  }
  if (sec >= 0) {
    for (const key of modelKeys) {
      const row = S.forecasts_bp[key][sec];
      if (!row?.every(Number.isFinite)) continue;
      lo = Math.min(lo, mid + row[0]*bp); hi = Math.max(hi, mid + row[8]*bp);
    }
  }
  const c = (lo + hi)/2, half = Math.max((hi - lo)*.63, bp*1.6);
  const k = isPaused() || reduced.matches ? 1 : 1 - Math.exp(-dtReal/.35);
  st.lo2 += (c - half - st.lo2)*k;
  st.hi2 += (c + half - st.hi2)*k;
  PAD.r = narrow ? 53 : 68;
  const pw = w - PAD.r, ph = h - PAD.t - PAD.b;
  timeScale = pw / (back + FWD); priceScale = ph / (st.hi2 - st.lo2);
  UH.uTL.value = leftTime; UH.uTR.value = tR; UH.uPB.value = st.lo2; UH.uPT.value = st.hi2;
  UH.uShow.value = t;
  octx.setTransform(dpr, 0, 0, dpr, 0, 0); octx.clearRect(0, 0, w, h);
  octx.font = narrow ? '11px Menlo,monospace' : '12px Menlo,monospace';
  octx.textBaseline = 'middle'; octx.textAlign = 'right'; octx.fillStyle = C.muted;
  const step = niceStep((st.hi2 - st.lo2)/5);
  for (let a = Math.ceil(pAbs(st.lo2)/step)*step; a <= pAbs(st.hi2); a += step) {
    const y = ys(a - S.book.price_base);
    rule(0, y, pw, y, '#ffffff1c', 1);
    octx.fillText(ticks.format(a), w, y);
  }
  for (let i = 3; i >= 0; i--) {
    const s = i*back/3, x = xs(t-s);
    rule(x, PAD.t, x, h-PAD.b, i ? '#ffffff19' : C.muted, 1);
    octx.textAlign = i === 3 ? 'left' : 'center';
    octx.fillText(i ? '−'+s+'s' : '0', x, h-16);
  }
  const x = xs(t + S.horizon_s);
  octx.fillStyle = q ? C.fan : C.muted;
  octx.fillText('+'+S.horizon_s+'s', x, h-16);
  octx.save(); octx.beginPath(); octx.rect(0, PAD.t, pw, ph); octx.clip();
  step2(fa, f, BK.mid, C.bg, 3.8, t);
  step2(fa, f, BK.bid, C.bid, 1, t);
  step2(fa, f, BK.ask, C.ask, 1, t);
  step2(fa, f, BK.mid, C.mid, 1.65, t);
  if (q) {
    rule(x, ys(mid+q[0]*bp), x, ys(mid+q[8]*bp), C.fan, 1.5);
    rule(x, ys(mid+q[2]*bp), x, ys(mid+q[6]*bp), C.fan, 6);
    for (let j = 0; j < 9; j++) {
      const y = ys(mid+q[j]*bp), r = j === 4 ? 12 : j === 0 || j === 8 ? 8 : 4;
      rule(x-r, y, x+r, y, C.fan, j === 4 ? 3 : 1.5);
    }
  }
  if (st.revealed) {
    octx.setLineDash(dash); step2(f, end, BK.mid, C.real, 1.8, st.show); octx.setLineDash(solid);
    if (st.revealAnim === 1) {
      const y = ys(BK.mid[end]);
      octx.beginPath();
      if (q && !inside(q)) {
        octx.moveTo(x,y-6); octx.lineTo(x+6,y); octx.lineTo(x,y+6); octx.lineTo(x-6,y); octx.closePath();
      } else octx.arc(x,y,5,0,Math.PI*2);
      octx.fillStyle = C.bg; octx.fill();
      octx.lineWidth = 5; octx.strokeStyle = C.bg; octx.stroke();
      octx.lineWidth = 2; octx.strokeStyle = C.real; octx.stroke();
    }
  }
  octx.restore();
}

function rule(x,y,u,v,color,width) {
  octx.strokeStyle = color; octx.lineWidth = width;
  octx.beginPath(); octx.moveTo(x,y); octx.lineTo(u,v); octx.stroke();
}
// step line (as-of semantics: each frame's value holds until the next frame); extended to tEnd
function step2(a, b, arr, color, wdt, tEnd) {
  octx.strokeStyle = color; octx.lineWidth = wdt; octx.lineJoin = 'round'; octx.beginPath();
  let y = ys(arr[a]); octx.moveTo(xs(a * dt), y);
  for (let i = a + 1; i <= b; i++) { const x = xs(i * dt), y2 = ys(arr[i]); if (y2 !== y) { octx.lineTo(x, y); octx.lineTo(x, y2); y = y2; } }
  octx.lineTo(xs(tEnd), y); octx.stroke();
}

