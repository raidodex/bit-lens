"""Injects a JSON profile into a standalone single-file HTML report.

The report is fully self-contained: no CDN, no network, no build step. The
profile JSON is embedded directly into the document and a small vanilla-JS
viewer renders the layer table, outlier flags, per-precision SQNR across
``W8A8``, ``W4A8``, and ``W4A4``, and the 128-bin tensor histograms with
integer quantization grids on an HTML5 canvas. 8-bit grids draw 64 evenly
strided representative levels (1:4 stride) so the canvas stays readable; the
clip zone is bounded by the p00.1 / p99.9 percentiles so post-ReLU histograms
shade only their true upper tail. A ``FP32 | FP16 | W8A8 | W4A8 | W4A4``
segmented pill bar switches the inspector mode and the first
outlier-sensitive layer (or layer 0) is auto-selected on load, so the dual
histograms are visible immediately. Drop the file on any machine (or email it
to a hardware engineer) and it just opens.
"""

from __future__ import annotations

import html as _html
from pathlib import Path

from .hardware_targets import DEFAULT_TARGET_ID, HARDWARE_TARGETS, get_target
from .schema import BitLensProfile, profile_to_json_string

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BitLens Report</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #020617; color: #e2e8f0;
         font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  header { padding: 14px 20px; border-bottom: 1px solid #1e293b; display: flex;
           flex-wrap: wrap; gap: 18px; align-items: center; }
  .brand { font-weight: 700; letter-spacing: .08em; color: #22d3ee; }
  .stat { color: #94a3b8; }
  .stat b { color: #e2e8f0; font-weight: 600; }
  .stat .em { color: #34d399; }
  .stat .warn { color: #fbbf24; }
  .stat .bad { color: #fb7185; }
  main { padding: 14px 20px; }
  table { border-collapse: collapse; width: 100%; }
  th { text-align: left; color: #64748b; font-weight: 600; padding: 4px 8px;
       border-bottom: 1px solid #1e293b; position: sticky; top: 0; background: #020617;
       cursor: pointer; user-select: none; }
  td { padding: 4px 8px; border-bottom: 1px solid #0f172a; white-space: nowrap; }
  tr:hover td { background: #0b1220; }
  tr.sel td { background: #082f49; }
  .pill { display: inline-block; padding: 0 6px; border-radius: 999px; font-size: 10px; }
  .pill.o { background: #4c1d24; color: #fb7185; }
  .pill.k { background: #3f2d08; color: #fbbf24; }
  .note { color: #64748b; max-width: 340px; overflow: hidden; text-overflow: ellipsis; }
  #inspect { display: none; margin-top: 16px; border: 1px solid #1e293b;
             border-radius: 8px; padding: 12px; background: #0f172a; }
  .i-head { display: flex; justify-content: space-between; align-items: center;
            gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  #inspect h3 { margin: 0; font-size: 12px; color: #22d3ee; font-weight: 600; }
  .pills { display: inline-flex; border: 1px solid #1e293b; border-radius: 7px;
           overflow: hidden; }
  .pills button { background: #0f172a; color: #94a3b8; border: none;
                  padding: 3px 10px; font: inherit; font-size: 10px; cursor: pointer;
                  letter-spacing: .04em; }
  .pills button + button { border-left: 1px solid #1e293b; }
  .pills button:hover { background: #1e293b; color: #e2e8f0; }
  .pills button.on { background: #082f49; color: #22d3ee; font-weight: 700; }
  .canvases { display: flex; gap: 12px; flex-wrap: wrap; }
  .canvas-box { flex: 1 1 380px; }
  .canvas-box p { margin: 0 0 6px; color: #94a3b8; }
  canvas { width: 100%; height: 180px; background: #020617; border: 1px solid #1e293b;
           border-radius: 6px; }
  .legend { color: #64748b; margin-top: 6px; font-size: 11px; }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
              margin: 0 4px 0 12px; vertical-align: -1px; }
</style>
</head>
<body>
<header>
  <span class="brand">BITLENS REPORT</span>
  <span class="stat">model <b id="m-name"></b></span>
  <span class="stat">params <b id="m-params"></b></span>
  <span class="stat">flops <b id="m-flops"></b></span>
  <span class="stat">layers <b id="m-layers"></b></span>
  <span class="stat">outlier-flagged <b id="m-out"></b></span>
  <span class="stat">target <b id="m-target"></b></span>
</header>
<main>
  <div id="tablewrap" style="max-height: 55vh; overflow: auto;">
    <table id="layers"><thead><tr>
      <th>#</th><th>layer</th><th>type</th><th>params</th><th>Omega</th><th>kurt</th>
      <th>SQNR W8A8</th><th>SQNR W4A8</th><th>SQNR W4A4</th><th>flash W8A8</th><th>verdict</th>
    </tr></thead><tbody></tbody></table>
  </div>
  <div id="inspect">
    <div class="i-head">
      <h3 id="i-title"></h3>
      <div class="pills" id="mode-pills" role="tablist" aria-label="Precision mode">
        <button type="button" data-mode="FP32">FP32</button>
        <button type="button" data-mode="FP16">FP16</button>
        <button type="button" data-mode="W8A8" class="on">W8A8</button>
        <button type="button" data-mode="W4A8">W4A8</button>
        <button type="button" data-mode="W4A4">W4A4</button>
      </div>
    </div>
    <div class="canvases">
      <div class="canvas-box"><p>weight distribution + symmetric grid</p><canvas id="c-w"></canvas><div class="legend" id="l-w"></div></div>
      <div class="canvas-box"><p>activation distribution + asymmetric grid</p><canvas id="c-a"></canvas><div class="legend" id="l-a"></div></div>
    </div>
  </div>
</main>
<script id="profile-payload" type="application/json">__BITLENS_PROFILE__</script>
<script>
(function () {
  var profile = JSON.parse(document.getElementById('profile-payload').textContent);
  var fmtInt = function (n) { return n.toLocaleString('en-US'); };
  var fmtKb = function (b) { return (b / 1024).toFixed(1) + ' KB'; };
  var fmtDb = function (d) { return d.toFixed(1) + ' dB'; };
  function cls(v, good, ok) { return v >= good ? 'em' : (v >= ok ? 'warn' : 'bad'); }

  document.getElementById('m-name').textContent = profile.modelName;
  document.getElementById('m-params').textContent = fmtInt(profile.totalParams);
  document.getElementById('m-flops').textContent =
    (profile.totalFlops / 1e6).toFixed(1) + 'M';
  document.getElementById('m-layers').textContent = profile.layers.length;
  document.getElementById('m-out').textContent =
    profile.layers.filter(function (l) { return l.isOutlierSensitive; }).length;
  var ALLOWED_TARGET_IDS = __BITLENS_ALLOWED_TARGETS__;
  var targetEl = document.getElementById('m-target');
  if (!targetEl.textContent || !ALLOWED_TARGET_IDS[targetEl.textContent]) {
    targetEl.textContent = ALLOWED_TARGET_IDS[profile.defaultHardwareTarget]
      ? profile.defaultHardwareTarget
      : '__BITLENS_DEFAULT_TARGET__';
  }

  var tbody = document.querySelector('#layers tbody');
  var autoSelectRow = null;  // first outlier-sensitive layer
  var fallbackRow = null;    // layer 0
  function appendCell(row, text, className, color) {
    var td = document.createElement('td');
    td.textContent = String(text);
    if (className) { td.className = className; }
    if (color) { td.style.color = color; }
    row.appendChild(td);
    return td;
  }
  function metricFor(layer, mode) {
    var mbp = layer.metricsByPrecision || {};
    if (mbp[mode]) return mbp[mode];
    if (mode === 'W8A8' && mbp.INT8) return mbp.INT8;
    if (mode === 'W4A4' && mbp.INT4) return mbp.INT4;
    if (mode === 'W4A8' && mbp.INT4 && mbp.INT8) {
      return {
        weightSqnrDb: mbp.INT4.weightSqnrDb,
        activationSqnrDb: mbp.INT8.activationSqnrDb,
        combinedSqnrDb: Math.min(mbp.INT4.weightSqnrDb, mbp.INT8.activationSqnrDb),
        flashBytes: mbp.INT4.flashBytes,
        workingSramBytes: mbp.INT8.workingSramBytes
      };
    }
    return mbp.FP32;
  }
  profile.layers.forEach(function (layer) {
    var m8 = metricFor(layer, 'W8A8');
    var m48 = metricFor(layer, 'W4A8');
    var m4 = metricFor(layer, 'W4A4');
    var tr = document.createElement('tr');
    appendCell(tr, layer.index);
    appendCell(tr, layer.name);
    appendCell(tr, layer.moduleType, '', '#64748b');
    appendCell(tr, fmtInt(layer.paramCount));
    appendCell(tr, layer.activationDist.outlierRatio.toFixed(1));
    appendCell(tr, layer.activationDist.kurtosis.toFixed(1));
    appendCell(tr, fmtDb(m8.combinedSqnrDb), cls(m8.combinedSqnrDb, 30, 18));
    appendCell(tr, fmtDb(m48.combinedSqnrDb), cls(m48.combinedSqnrDb, 30, 18));
    appendCell(tr, fmtDb(m4.combinedSqnrDb), cls(m4.combinedSqnrDb, 30, 18));
    appendCell(tr, fmtKb(m8.flashBytes));
    var noteTd = document.createElement('td');
    noteTd.className = 'note';
    noteTd.title = String(layer.recommendationNote || '');
    if (layer.isOutlierSensitive) {
      var pill = document.createElement('span');
      pill.className = 'pill o';
      pill.textContent = 'outlier';
      noteTd.appendChild(pill);
      noteTd.appendChild(document.createTextNode(' '));
    }
    noteTd.appendChild(document.createTextNode(String(layer.recommendationNote || '')));
    tr.appendChild(noteTd);
    tr.addEventListener('click', function () {
      document.querySelectorAll('#layers tr.sel').forEach(function (r) { r.classList.remove('sel'); });
      tr.classList.add('sel');
      inspectLayer(layer);
    });
    tbody.appendChild(tr);
    if (!fallbackRow) { fallbackRow = tr; }
    if (!autoSelectRow && layer.isOutlierSensitive) { autoSelectRow = tr; }
  });

  // Auto-select the first outlier-sensitive layer (or layer 0) so the dual
  // histograms are visible immediately without requiring a click. The click
  // is deferred to the end of the boot sequence (see the initial render block
  // after all declarations) so inspectLayer finds BITS / ACCENT assigned.

  function clipBounds(dist) {
    // Two-sided percentile clip zone. p00_1 (0.1st percentile of the signed
    // values) is used directly so shifted / right-skewed tensors shade their
    // true lower tail instead of being overwritten by the symmetric
    // -p99_9 mirror; -p99_9 only stands in for legacy profiles that predate
    // the p00_1 field. Both bounds clamp to the actual data range so widened
    // constant-tensor histograms never shade a zone the data does not occupy.
    var hasP001 = (typeof dist.p00_1 === 'number' && isFinite(dist.p00_1));
    var lo = Math.max(hasP001 ? dist.p00_1 : -dist.p99_9, dist.min);
    var hi = Math.min(dist.p99_9, dist.max);
    return [lo, hi];
  }

  function drawHistogram(canvas, dist, levels, accent) {
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth || 480, h = canvas.clientHeight || 180;
    canvas.width = w * dpr; canvas.height = h * dpr;
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    var edges = dist.histogramBins, counts = dist.histogramCounts;
    var lo = edges[0], hi = edges[edges.length - 1];
    var span = hi - lo || 1;
    var maxC = Math.max.apply(null, counts.concat([1]));
    var pad = { l: 6, r: 6, t: 8, b: 16 };
    var plotW = w - pad.l - pad.r, plotH = h - pad.t - pad.b;
    var xOf = function (v) { return pad.l + (v - lo) / span * plotW; };
    var yOf = function (c) { return pad.t + plotH - Math.log10(c + 1) / Math.log10(maxC + 1) * plotH; };
    // clip zone outside the [p00.1, p99.9] robust range; bounded by the
    // actual data range so widened constant-tensor histograms never shade
    var cb = clipBounds(dist);
    var dataLo = Math.max(lo, dist.min);
    var dataHi = Math.min(hi, dist.max);
    ctx.fillStyle = 'rgba(244,63,94,0.10)';
    if (cb[0] > dataLo) {
      ctx.fillRect(xOf(dataLo), pad.t, Math.max(0, xOf(cb[0]) - xOf(dataLo)), plotH);
    }
    if (cb[1] < dataHi) {
      ctx.fillRect(xOf(cb[1]), pad.t, Math.max(0, xOf(dataHi) - xOf(cb[1])), plotH);
    }
    // histogram bars
    var bw = plotW / counts.length;
    ctx.fillStyle = 'rgba(100,116,139,0.85)';
    for (var i = 0; i < counts.length; i++) {
      var x0 = pad.l + i * bw;
      var y = yOf(counts[i]);
      ctx.fillRect(x0 + 0.5, y, Math.max(1, bw - 1), pad.t + plotH - y);
    }
    // zero line
    ctx.strokeStyle = 'rgba(148,163,184,0.35)';
    ctx.beginPath(); ctx.moveTo(xOf(0), pad.t); ctx.lineTo(xOf(0), pad.t + plotH); ctx.stroke();
    // quantization grid
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1;
    levels.forEach(function (v) {
      var x = xOf(v);
      if (x >= pad.l && x <= pad.l + plotW) {
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + plotH); ctx.stroke();
      }
    });
    // p00.1 / p99.9 boundary ticks (only where they intersect the plot)
    ctx.strokeStyle = 'rgba(251,113,133,0.7)';
    ctx.setLineDash([3, 3]);
    cb.forEach(function (v) {
      var x = xOf(v);
      if (x >= pad.l - 0.5 && x <= pad.l + plotW + 0.5) {
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + plotH); ctx.stroke();
      }
    });
    ctx.setLineDash([]);
    // axis labels
    ctx.fillStyle = '#64748b';
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillText(lo.toFixed(3), pad.l, h - 4);
    ctx.fillText(hi.toFixed(3), pad.l + plotW - 46, h - 4);
  }

  function gridSymmetric(absMax, bits) {
    // INT8 draws 64 evenly strided representative levels (every 4th
    // quantization step) instead of all 256 lines; INT4 keeps all 16.
    var qmax = Math.pow(2, bits - 1) - 1;
    var s = absMax / (qmax + 1e-8);
    var stride = bits === 8 ? 4 : 1;
    var out = [], k;
    for (k = -(qmax + 1); k <= qmax; k += stride) out.push(k * s);
    return out;
  }

  function gridAsymmetric(min, max, bits) {
    var lo = Math.min(min, 0);
    var hi = Math.max(max, 0);
    var qmax = Math.pow(2, bits) - 1;
    var span = hi - lo;
    if (span <= 1e-12) return [0];
    var s = span / qmax;
    var z = Math.max(0, Math.min(qmax, Math.round(-lo / s)));
    var stride = bits === 8 ? 4 : 1;
    var out = [], k;
    for (k = 0; k <= qmax; k += stride) out.push((k - z) * s);
    return out;
  }

  var W_BITS = { FP32: 32, FP16: 16, W8A8: 8, W4A8: 4, W4A4: 4 };
  var A_BITS = { FP32: 32, FP16: 16, W8A8: 8, W4A8: 8, W4A4: 4 };
  var ACCENT = { FP32: 'rgba(148,163,184,0.5)', FP16: 'rgba(56,189,248,0.55)',
                 W8A8: 'rgba(52,211,153,0.6)', W4A8: 'rgba(167,139,250,0.65)',
                 W4A4: 'rgba(251,191,36,0.6)' };

  function inspectLayer(layer) {
    var panel = document.getElementById('inspect');
    panel.style.display = 'block';
    document.getElementById('i-title').textContent =
      '[' + layer.index + '] ' + layer.name + ' (' + layer.moduleType + ')';
    var mode = document.body.dataset.mode || 'W8A8';
    var wBits = W_BITS[mode] || 8;
    var aBits = A_BITS[mode] || 8;
    var wd = layer.weightDist, ad = layer.activationDist;
    var wLevels = [], aLevels = [];
    if (wBits === 8 || wBits === 4) { wLevels = gridSymmetric(wd.absMax, wBits); }
    if (aBits === 8 || aBits === 4) { aLevels = gridAsymmetric(ad.min, ad.max, aBits); }
    drawHistogram(document.getElementById('c-w'), wd, wLevels, ACCENT[mode]);
    drawHistogram(document.getElementById('c-a'), ad, aLevels, ACCENT[mode]);
    function renderLegend(elId, modeText, suffixText) {
      var el = document.getElementById(elId);
      while (el.firstChild) { el.removeChild(el.firstChild); }
      el.appendChild(document.createTextNode('mode '));
      var b = document.createElement('b');
      b.style.color = '#e2e8f0';
      b.textContent = String(modeText);
      el.appendChild(b);
      el.appendChild(document.createTextNode(suffixText));
    }
    var m = metricFor(layer, mode);
    var wNote = wBits === 8 ? ' | 256 levels, 1:4 stride shown' : wBits === 4 ? ' | 16 levels' : ' | float storage, no integer grid';
    var aNote = aBits === 8 ? ' | 256 levels, 1:4 stride shown' : aBits === 4 ? ' | 16 levels' : ' | float storage, no integer grid';
    renderLegend('l-w', mode, ' weight SQNR ' + fmtDb(m.weightSqnrDb) + wNote);
    renderLegend('l-a', mode, ' activation SQNR ' + fmtDb(m.activationSqnrDb) + aNote);
  }

  // Precision pills + column-header shortcuts all route through setMode.
  function updatePillHighlight() {
    var mode = document.body.dataset.mode || 'W8A8';
    document.querySelectorAll('#mode-pills button').forEach(function (b) {
      b.classList.toggle('on', b.dataset.mode === mode);
    });
  }

  function setMode(mode) {
    document.body.dataset.mode = mode;
    updatePillHighlight();
    var sel = document.querySelector('#layers tr.sel');
    if (sel) { sel.click(); }
  }

  document.querySelectorAll('#mode-pills button').forEach(function (b) {
    b.addEventListener('click', function () { setMode(b.dataset.mode); });
  });

  // click column headers SQNR W8A8 / SQNR W4A8 / SQNR W4A4 to switch the grid mode
  var heads = document.querySelectorAll('#layers th');
  heads[6].title = 'click to render W8A8 grids';
  heads[7].title = 'click to render W4A8 grids';
  heads[8].title = 'click to render W4A4 grids';
  heads[6].addEventListener('click', function () { setMode('W8A8'); });
  heads[7].addEventListener('click', function () { setMode('W4A8'); });
  heads[8].addEventListener('click', function () { setMode('W4A4'); });
  window.addEventListener('resize', function () {
    var sel = document.querySelector('#layers tr.sel');
    if (sel) { sel.click(); }
  });

  // Initial render: everything above is declared and wired by now.
  var initialRow = autoSelectRow || fallbackRow;
  if (initialRow) {
    initialRow.click();
    if (initialRow.scrollIntoView) { initialRow.scrollIntoView({ block: 'nearest' }); }
  }
})();
</script>
</body>
</html>
"""


def _escape_json_for_html_script(payload: str) -> str:
    """Escape characters that could terminate or alter an embedded HTML script block."""
    return (
        payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def bundle_standalone_html(profile: BitLensProfile, target_id: str | None = None) -> str:
    """Render the standalone single-file HTML report for a profile."""
    import json

    payload = _escape_json_for_html_script(profile_to_json_string(profile, indent=1))
    allowed_json = _escape_json_for_html_script(
        json.dumps({tid: 1 for tid in HARDWARE_TARGETS}, sort_keys=True)
    )
    html = (
        _TEMPLATE.replace("__BITLENS_PROFILE__", payload)
        .replace("__BITLENS_ALLOWED_TARGETS__", allowed_json)
        .replace("__BITLENS_DEFAULT_TARGET__", _html.escape(DEFAULT_TARGET_ID, quote=True))
    )
    requested_target = (
        target_id if target_id is not None else profile.default_hardware_target
    ) or DEFAULT_TARGET_ID
    target = get_target(requested_target)
    safe_target_id = _html.escape(target.id, quote=True)
    badge = _html.escape(
        f"{target.name}: flash budget {(target.max_flash_bytes / 1024):.0f} KB, "
        f"SRAM budget {(target.max_sram_bytes / 1024):.0f} KB",
        quote=True,
    )
    html = html.replace(
        'id="m-target"></b>',
        f'id="m-target" title="{badge}">{safe_target_id}</b>',
    )
    return html


def write_standalone_html(
    profile: BitLensProfile, path: str | Path, target_id: str | None = None
) -> Path:
    """Write the standalone report to ``path`` and return the resolved path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(bundle_standalone_html(profile, target_id), encoding="utf-8")
    return out
