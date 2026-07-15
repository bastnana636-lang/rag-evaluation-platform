/**
 * RAG Evaluation Platform — Dashboard
 * ====================================
 * Light precision-instrument dashboard. Vanilla JS, zero framework.
 * Views: Dashboard (overview/QA/results) + Evaluation (models/strategy/comparison)
 *        + Resources (docs/index/testset/results/system).
 */

/* ── API Helpers ──────────────────────────────────────────── */

const API = {
  async get(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  },
  async post(path, body) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `${res.status} ${res.statusText}`);
    }
    return res.json();
  },
  async del(path) {
    const res = await fetch(path, { method: 'DELETE' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `${res.status} ${res.statusText}`);
    }
    return res.json();
  },
  async upload(path, formData) {
    const res = await fetch(path, { method: 'POST', body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `${res.status} ${res.statusText}`);
    }
    return res.json();
  },
  async put(path, body) {
    const res = await fetch(path, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `${res.status} ${res.statusText}`);
    }
    return res.json();
  },
};

async function waitForJob(jobId, onProgress = () => {}) {
  while (true) {
    const job = await API.get(`/api/jobs/${encodeURIComponent(jobId)}`);
    onProgress(job);
    if (job.status === 'completed') return job.result;
    if (job.status === 'failed') throw new Error(job.error || '后台任务失败');
    if (job.status === 'cancelled' || job.status === 'interrupted') {
      throw new Error(job.message || `任务状态: ${job.status}`);
    }
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}

/* ── DOM Ref helpers ──────────────────────────────────────── */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

/* ── Global DOM Refs ────────────────────────────────────────── */

const dom = {
  sidebar: $('#sidebar'),
  sidebarToggle: $('#sidebar-toggle'),
  statusDot: $('#status-dot'),
  statusLabel: $('#status-label'),
  overview: $('#overview-grid'),
  qaForm: $('#qa-form'),
  qaInput: $('#qa-input'),
  qaReranker: $('#qa-reranker'),
  qaSubmit: $('#qa-submit'),
  qaResult: $('#qa-result'),
  qaAnswer: $('#qa-answer'),
  qaSources: $('#qa-sources'),
  qaMeta: $('#qa-meta'),
  resultsList: $('#results-list'),
  resultsRefresh: $('#results-refresh'),
  drawerBackdrop: $('#drawer-backdrop'),
  drawer: $('#drawer'),
  drawerTitle: $('#drawer-title'),
  drawerBody: $('#drawer-body'),
  drawerClose: $('#drawer-close'),
  cfgModel: $('#cfg-model'),
  cfgChunk: $('#cfg-chunk'),
  cfgTopk: $('#cfg-topk'),
  cfgReranker: $('#cfg-reranker'),
};

/* ═══════════════════════════════════════════════════════════════
   NAVIGATION
   ═══════════════════════════════════════════════════════════════ */

function initNav() {
  $$('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => {
      const view = btn.dataset.view;
      // Update nav
      $$('.nav-item').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      // Show/hide views
      $$('.view').forEach(v => { v.classList.remove('active'); v.hidden = true; });
      const panel = document.getElementById('view-' + view);
      if (panel) { panel.hidden = false; panel.classList.add('active'); }
      // Close sidebar on mobile
      dom.sidebar.classList.remove('open');
      // Load data
      if (view === 'dashboard') { loadOverview(); loadResults(); }
      if (view === 'evaluation') { loadComparisonModels(); }
      if (view === 'resources') { loadResources(); }
    });
  });

  dom.sidebarToggle.addEventListener('click', () => {
    dom.sidebar.classList.toggle('open');
  });
}

/* ── Status ────────────────────────────────────────────────── */

function setStatus(ok, label) {
  dom.statusDot.className = 'status-dot ' + (ok === true ? 'ok' : ok === false ? 'err' : 'warn');
  dom.statusLabel.textContent = label;
}

/* ═══════════════════════════════════════════════════════════════
   DRAWER
   ═══════════════════════════════════════════════════════════════ */

function openDrawer(title, html) {
  dom.drawerTitle.textContent = title;
  dom.drawerBody.innerHTML = html;
  dom.drawerBackdrop.hidden = false;
  // Store current filename for export
  dom.drawer.dataset.filename = title;
  requestAnimationFrame(() => dom.drawer.classList.add('open'));
}

function closeDrawer() {
  dom.drawer.classList.remove('open');
  setTimeout(() => { dom.drawerBackdrop.hidden = true; }, 200);
}

dom.drawerClose.addEventListener('click', closeDrawer);
dom.drawerBackdrop.addEventListener('click', closeDrawer);

// Export buttons
$('#export-pdf-btn')?.addEventListener('click', () => {
  const fn = dom.drawer.dataset.filename;
  if (fn) window.open(`/api/results/${encodeURIComponent(fn)}/export?format=pdf`, '_blank');
});
$('#export-word-btn')?.addEventListener('click', () => {
  const fn = dom.drawer.dataset.filename;
  if (fn) window.open(`/api/results/${encodeURIComponent(fn)}/export?format=word`, '_blank');
});

/* ═══════════════════════════════════════════════════════════════
   DASHBOARD VIEW
   ═══════════════════════════════════════════════════════════════ */

async function loadOverview() {
  try {
    const [health, docs, testset] = await Promise.all([
      API.get('/api/health'),
      API.get('/api/documents'),
      API.get('/api/testset'),
    ]);

    setStatus(true, '在线 · ' + health.active_config.embedding_model);

    const metrics = {
      index:   { value: health.index_count ?? 0, detail: `${health.active_config.embedding_model} · ${health.active_config.chunk_size} chunk` },
      docs:    { value: docs.count ?? 0, detail: 'agent_docs · PDF' },
      testset: { value: testset.count ?? 0, detail: 'questions.json' },
      model:   { value: health.active_config?.embedding_model ?? '—', detail: health.active_config?.use_reranker ? 'Reranker ON' : 'Reranker OFF' },
    };

    for (const [key, data] of Object.entries(metrics)) {
      const card = dom.overview.querySelector(`[data-metric="${key}"]`);
      if (!card) continue;
      card.classList.remove('skeleton');
      card.querySelector('.metric-value').textContent = typeof data.value === 'number' ? data.value.toLocaleString() : data.value;
      card.querySelector('.metric-detail').textContent = data.detail;
    }

    const cfg = health.active_config;
    dom.cfgModel.textContent    = `模型: ${cfg.embedding_model}`;
    dom.cfgChunk.textContent    = `Chunk: ${cfg.chunk_size}`;
    dom.cfgTopk.textContent     = `Top-K: ${cfg.top_k}`;
    dom.cfgReranker.textContent = `Reranker: ${cfg.use_reranker ? 'ON' : 'OFF'}`;

  } catch (e) {
    setStatus(false, '离线');
    console.error('Overview load failed:', e);
  }
}

/* ── QA ────────────────────────────────────────────────────── */

dom.qaForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const question = dom.qaInput.value.trim();
  if (!question) return;

  dom.qaSubmit.disabled = true;
  dom.qaSubmit.textContent = '请求中…';
  dom.qaResult.hidden = true;

  try {
    const data = await API.post('/api/qa', {
      question,
      top_k: 5,
      use_reranker: dom.qaReranker.checked,
    });

    dom.qaAnswer.textContent = data.answer;
    dom.qaSources.innerHTML = '';
    if (data.sources && data.sources.length) {
      for (const s of data.sources) {
        const el = document.createElement('div');
        el.className = 'qa-source';
        el.innerHTML = `
          <span class="qa-source-rank">#${s.rank}</span>
          <span class="qa-source-text">${escapeHtml(s.text).slice(0, 200)}</span>
          <span class="qa-source-score">${s.score?.toFixed(3) ?? '—'}</span>
        `;
        dom.qaSources.appendChild(el);
      }
    }

    dom.qaMeta.innerHTML = `
      <span>模型: ${escapeHtml(data.model)}</span>
      <span>耗时: ${data.elapsed_seconds?.toFixed(1) ?? '—'}s</span>
      <span>Tokens: ${data.token_usage?.total_tokens ?? '—'}</span>
    `;
    dom.qaResult.hidden = false;

  } catch (err) {
    dom.qaAnswer.textContent = '请求失败: ' + err.message;
    dom.qaSources.innerHTML = '';
    dom.qaMeta.innerHTML = '';
    dom.qaResult.hidden = false;
  } finally {
    dom.qaSubmit.disabled = false;
    dom.qaSubmit.textContent = '发送';
  }
});

/* ── Results List (Dashboard) ──────────────────────────────── */

async function loadResults() {
  try {
    const data = await API.get('/api/results');
    const results = data.results || [];
    if (!results.length) {
      dom.resultsList.innerHTML = '<div class="empty-state">暂无评测结果<br><small>运行 benchmark 或 evaluate 生成报告</small></div>';
      return;
    }
    dom.resultsList.innerHTML = '';
    for (const r of results.slice(0, 15)) {
      let kind = 'eval';
      if (r.filename.startsWith('benchmark')) kind = 'benchmark';
      else if (r.filename.startsWith('comparison')) kind = 'comparison';
      const item = document.createElement('div');
      item.className = 'result-item';
      item.innerHTML = `
        <span class="result-badge ${kind}">${kind.toUpperCase()}</span>
        <span class="result-filename">${escapeHtml(r.filename)}</span>
        <span class="result-date">${escapeHtml(r.created_at)}</span>
      `;
      item.addEventListener('click', () => loadResultDetail(r.filename));
      dom.resultsList.appendChild(item);
    }
  } catch (e) {
    dom.resultsList.innerHTML = `<div class="empty-state">加载失败: ${escapeHtml(e.message)}</div>`;
  }
}

dom.resultsRefresh.addEventListener('click', loadResults);

/* ── Result Detail ─────────────────────────────────────────── */

async function loadResultDetail(filename) {
  try {
    const data = await API.get(`/api/results/${filename}`);
    openDrawer(filename, renderReport(data, filename));
  } catch (e) {
    openDrawer(filename, `<p class="empty-state">加载失败: ${escapeHtml(e.message)}</p>`);
  }
}

/* ── Report Renderer ───────────────────────────────────────── */

function renderReport(data, filename) {
  if (data.type === 'comparison') return renderComparisonDetail(data);
  if (filename.startsWith('benchmark')) return renderBenchmarkReport(data);
  return renderEvalReport(data);
}

function renderComparisonDetail(data) {
  let html = '';
  if (data.overall_best) {
    html += `<div class="detail-section"><div class="detail-section-title">最佳配置</div>
      <div class="ranking-item"><span class="ranking-rank">🥇</span><span class="ranking-name">${escapeHtml(data.overall_best)}</span></div></div>`;
  }
  if (data.best_by_metric && Object.keys(data.best_by_metric).length) {
    html += '<div class="detail-section"><div class="detail-section-title">各指标最佳</div>';
    for (const [metric, label] of Object.entries(data.best_by_metric)) {
      html += `<div class="ranking-item"><span class="ranking-rank">${escapeHtml(metric)}</span><span class="ranking-name">${escapeHtml(label)}</span></div>`;
    }
    html += '</div>';
  }
  if (data.cells?.length) {
    html += `<div class="detail-section"><div class="detail-section-title">实验汇总</div>`;
    html += `<table class="metrics-table"><thead><tr><th>配置</th><th>模型</th><th>Chunk</th><th>Top-K</th><th>Reranker</th><th>Recall@5</th><th>F1</th><th>耗时</th></tr></thead><tbody>`;
    for (const c of data.cells) {
      html += `<tr><td>${escapeHtml(c.label)}</td><td>${escapeHtml(c.embedding_model)}</td><td>${c.chunk_size}</td><td>${c.top_k}</td><td>${c.use_reranker ? 'ON' : 'OFF'}</td><td>${fmtNum(c.metrics?.recall_at_5)}</td><td>${fmtNum(c.metrics?.f1_score)}</td><td>${c.total_time_s?.toFixed(1) ?? '—'}s</td></tr>`;
    }
    html += '</tbody></table></div>';
  }
  html += `<div class="detail-section"><span style="font-size:12px;color:var(--c-muted);font-family:var(--ff-mono)">实验数: ${data.total_experiments ?? '—'} · 总耗时: ${fmtNum(data.total_time_s)}s · 生成: ${escapeHtml(data.generated_at || '—')}</span></div>`;
  return html;
}

function renderBenchmarkReport(data) {
  let html = '';
  if (data.comparison?.ranking?.length) {
    html += '<div class="detail-section"><div class="detail-section-title">排名</div><div class="ranking-list">';
    for (const r of data.comparison.ranking) {
      html += `<div class="ranking-item"><span class="ranking-rank">#${r.rank}</span><span class="ranking-name">${escapeHtml(r.name)}</span><span class="ranking-value">Recall@5: ${fmtNum(r.recall_at_5)} &nbsp; F1: ${fmtNum(r.f1_score)}</span></div>`;
    }
    html += '</div></div>';
  }
  if (data.experiments?.length) {
    const exps = data.experiments.filter(e => e.metrics_summary && !e.error);
    if (exps.length) {
      html += '<div class="detail-section"><div class="detail-section-title">指标对比</div>';
      html += '<div class="chart-wrap"><canvas id="bench-chart"></canvas></div>';
      html += renderMetricsTable(exps);
      html += '</div>';
      requestAnimationFrame(() => renderBenchChart(exps));
    }
  }
  html += `<div class="detail-section"><span style="font-size:12px;color:var(--c-muted);font-family:var(--ff-mono)">生成时间: ${escapeHtml(data.generated_at || '—')} · 最优配置: ${escapeHtml(data.best_config || '—')}</span></div>`;
  return html;
}

function renderEvalReport(data) {
  let html = '';
  if (data.metrics_summary) {
    html += '<div class="detail-section"><div class="detail-section-title">评测指标</div>';
    html += '<table class="metrics-table"><thead><tr><th>指标</th><th>均值</th><th>中位数</th><th>标准差</th></tr></thead><tbody>';
    for (const [name, stats] of Object.entries(data.metrics_summary)) {
      html += `<tr><td>${escapeHtml(name)}</td><td>${fmtNum(stats.mean)}</td><td>${fmtNum(stats.median)}</td><td>${fmtNum(stats.std)}</td></tr>`;
    }
    html += '</tbody></table></div>';
  }
  html += `<div class="detail-section"><span style="font-size:12px;color:var(--c-muted);font-family:var(--ff-mono)">问题: ${data.answered_questions ?? '—'}/${data.total_questions ?? '—'} · 耗时: ${fmtNum(data.elapsed_seconds)}s</span></div>`;
  return html;
}

function renderMetricsTable(exps) {
  const metricNames = new Set();
  for (const e of exps) Object.keys(e.metrics_summary || {}).forEach(k => metricNames.add(k));
  let html = '<table class="metrics-table"><thead><tr><th>实验</th>';
  for (const m of metricNames) html += `<th>${escapeHtml(m)}</th>`;
  html += '</tr></thead><tbody>';
  const bests = {};
  for (const m of metricNames) {
    let best = -Infinity;
    for (const e of exps) { const v = e.metrics_summary?.[m]?.mean; if (v != null && v > best) best = v; }
    bests[m] = best;
  }
  for (const e of exps) {
    html += `<tr><td>${escapeHtml(e.name || e.config?.name || '—')}</td>`;
    for (const m of metricNames) {
      const v = e.metrics_summary?.[m]?.mean;
      const isBest = v != null && v === bests[m] && bests[m] > 0;
      html += `<td class="${isBest ? 'best' : ''}">${fmtNum(v)}</td>`;
    }
    html += '</tr>';
  }
  html += '</tbody></table>';
  return html;
}

/* ── Chart Rendering ───────────────────────────────────────── */

let _activeChart = null;

const CHART_COLORS = [
  'oklch(0.48 0.18 260)',
  'oklch(0.52 0.16 155)',
  'oklch(0.60 0.16 75)',
  'oklch(0.50 0.18 25)',
  'oklch(0.48 0.14 310)',
  'oklch(0.45 0.12 195)',
];

const CHART_BASE_OPTIONS = {
  responsive: true,
  maintainAspectRatio: false,
  interaction: { mode: 'index', intersect: false },
  plugins: {
    legend: {
      position: 'bottom',
      labels: { color: 'oklch(0.40 0.02 260)', font: { size: 11, family: 'Inter, sans-serif' }, padding: 16, usePointStyle: true, pointStyleWidth: 8 },
    },
    tooltip: {
      backgroundColor: 'oklch(0.97 0.004 255)',
      titleColor: 'oklch(0.20 0.02 260)',
      bodyColor: 'oklch(0.38 0.02 260)',
      borderColor: 'oklch(0.88 0.008 255)',
      borderWidth: 1,
      cornerRadius: 6,
    },
  },
  scales: {
    x: {
      ticks: { color: 'oklch(0.45 0.015 260)', font: { size: 11, family: 'JetBrains Mono, monospace' } },
      grid: { color: 'oklch(0.92 0.005 255)' },
      border: { color: 'oklch(0.88 0.008 255)' },
    },
    y: {
      min: 0, max: 1,
      ticks: { color: 'oklch(0.45 0.015 260)', font: { size: 11, family: 'JetBrains Mono, monospace' }, stepSize: 0.1 },
      grid: { color: 'oklch(0.92 0.005 255)' },
      border: { color: 'oklch(0.88 0.008 255)' },
    },
  },
};

function renderBenchChart(exps) {
  const canvas = document.getElementById('bench-chart');
  if (!canvas) return;
  if (_activeChart) _activeChart.destroy();
  _activeChart = null;

  const namesSet = new Set();
  for (const e of exps) Object.keys(e.metrics_summary || {}).forEach(k => namesSet.add(k));
  const priority = ['recall_at_5', 'recall_at_k', 'f1_score', 'mrr', 'exact_match'];
  const metricNames = [];
  for (const p of priority) { if (namesSet.has(p)) { metricNames.push(p); namesSet.delete(p); } }
  metricNames.push(...namesSet);

  const labels = exps.map(e => e.name || e.config?.name || '—');
  const datasets = metricNames.map((m, i) => ({
    label: m,
    data: exps.map(e => e.metrics_summary?.[m]?.mean ?? null),
    borderColor: CHART_COLORS[i % CHART_COLORS.length],
    backgroundColor: CHART_COLORS[i % CHART_COLORS.length] + '20',
    borderWidth: 2,
    pointRadius: 4,
    pointBackgroundColor: CHART_COLORS[i % CHART_COLORS.length],
    tension: 0.2,
  }));

  _activeChart = new Chart(canvas, { type: 'bar', data: { labels, datasets }, options: { ...CHART_BASE_OPTIONS } });
}

/* ═══════════════════════════════════════════════════════════════
   EVALUATION VIEW
   ═══════════════════════════════════════════════════════════════ */

const ModelManager = {
  models: [],
  selected: new Set(),

  async load() {
    try {
      const data = await API.get('/api/models');
      this.models = data.models || [];
    } catch (e) {
      console.error('Failed to load models:', e);
      this.models = [];
    }
    this.render();
  },

  render() {
    const grid = $('#cmp-model-grid');
    if (!this.models.length) {
      grid.innerHTML = '<div class="empty-state">没有已注册的模型</div>';
      return;
    }
    grid.innerHTML = '';
    for (const m of this.models) {
      const card = document.createElement('div');
      card.className = 'model-card' + (this.selected.has(m.name) ? ' selected' : '');
      card.dataset.model = m.name;
      card.innerHTML = `
        <span class="model-card-name">${escapeHtml(m.name)}</span>
        <span class="model-card-dim">${m.dimension}d</span>
        <span class="model-card-meta">${escapeHtml(m.hf_model_id || '')}</span>
        <span class="${m.builtin ? 'badge-builtin' : 'badge-custom'}">${m.builtin ? '内置' : '自定义'}</span>
        ${m.builtin ? '' : `<button class="model-card-del" data-action="del" data-model="${escapeHtml(m.name)}">删除</button>`}
      `;
      card.addEventListener('click', (e) => {
        if (e.target.dataset.action === 'del') { e.stopPropagation(); this.remove(m.name); return; }
        this.toggle(m.name);
      });
      grid.appendChild(card);
    }
  },

  toggle(name) {
    if (this.selected.has(name)) this.selected.delete(name); else this.selected.add(name);
    const card = document.querySelector(`.model-card[data-model="${CSS.escape(name)}"]`);
    if (card) card.classList.toggle('selected', this.selected.has(name));
    ComparisonBuilder.update();
  },

  async register(name, hfId, dim, trustRemote) {
    const msgEl = $('#new-model-msg');
    msgEl.hidden = true;
    try {
      const data = await API.post('/api/models', { name, hf_model_id: hfId, dimension: parseInt(dim), trust_remote_code: trustRemote, batch_size: 32 });
      msgEl.className = 'inline-form-msg ok';
      msgEl.textContent = `✅ 模型 "${name}" 注册成功 (${data.model?.dimension}d)`;
      msgEl.hidden = false;
      await this.load();
      this.selected.add(name);
      this.render();
      ComparisonBuilder.update();
    } catch (e) {
      msgEl.className = 'inline-form-msg err';
      msgEl.textContent = `❌ 注册失败: ${e.message}`;
      msgEl.hidden = false;
    }
  },

  async remove(name) {
    if (!confirm(`确定要删除模型 "${name}" 吗？`)) return;
    try {
      await API.del(`/api/models/${encodeURIComponent(name)}`);
      this.selected.delete(name);
      await this.load();
      ComparisonBuilder.update();
    } catch (e) { alert(`删除失败: ${e.message}`); }
  },
};

const ComparisonBuilder = {
  async run() {
    if (ModelManager.selected.size === 0) { alert('请至少选择一个模型'); return; }
    const embeddingModels = [...ModelManager.selected];
    const chunkSizes = getCheckedValues('cmp-chunks');
    const topKValues = getCheckedValues('cmp-topk');
    const rerankerOptions = getCheckedValues('cmp-reranker').map(v => v === 'true');
    const computeRagas = getCheckedValues('cmp-ragas').some(v => v === 'true');
    const strategy = document.querySelector('#cmp-strategy input[name="strategy"]:checked')?.value || 'grid';
    if (!chunkSizes.length || !topKValues.length || !rerankerOptions.length) { alert('请至少选择一项策略配置'); return; }
    const total = embeddingModels.length * chunkSizes.length * topKValues.length * rerankerOptions.length;
    if (strategy === 'grid' && !confirm(`将运行 ${total} 个实验，预计需要几分钟到十几分钟。确定继续？`)) return;
    if (strategy === 'bayesian' && !confirm(`将使用 Bayesian 优化搜索 ${total} 种组合空间，预计需要几分钟。确定继续？`)) return;

    const runBtn = $('#cmp-run');
    runBtn.disabled = true;
    runBtn.textContent = '运行中…';
    $('#cmp-progress').hidden = false;
    $('#cmp-progress-fill').style.width = '10%';
    $('#cmp-progress-text').textContent = `正在运行 ${total} 个实验…`;
    $('#cmp-results-panel').hidden = true;

    try {
      const queued = await API.post('/api/comparison', {
        embedding_models: embeddingModels,
        chunk_sizes: chunkSizes.map(Number),
        top_k_values: topKValues.map(Number),
        use_reranker_options: rerankerOptions,
        compute_ragas: computeRagas,
        strategy: strategy,
      });
      const data = await waitForJob(queued.job_id, job => {
        const percent = Math.max(10, Math.round((job.progress || 0) * 100));
        $('#cmp-progress-fill').style.width = `${percent}%`;
        $('#cmp-progress-text').textContent = job.message || '后台评测中…';
      });
      $('#cmp-progress-fill').style.width = '100%';
      $('#cmp-progress-text').textContent = `完成！${total} 个实验，耗时 ${data.total_time_s?.toFixed(1)}s`;
      ComparisonResults.render(data);
      loadResults();
    } catch (e) {
      $('#cmp-progress-text').textContent = `运行失败: ${e.message}`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = '运行对比';
    }
  },

  update() {
    const nModels = ModelManager.selected.size;
    const nChunks = countChecked('cmp-chunks');
    const nTopk = countChecked('cmp-topk');
    const nReranker = countChecked('cmp-reranker');
    const total = nModels * nChunks * nTopk * nReranker;
    const counter = $('#cmp-exp-count');
    const strategy = document.querySelector('#cmp-strategy input[name="strategy"]:checked')?.value || 'grid';
    if (strategy === 'bayesian') {
      counter.textContent = total > 0
        ? `Bayesian 优化: 搜索空间 ${total} 组合 (约 10-20 次评估)`
        : '预计实验数: 0 (请选择模型和策略)';
    } else {
      counter.textContent = total > 0
        ? `预计实验数: ${total} (${nModels} 模型 × ${nChunks} chunk × ${nTopk} top-k × ${nReranker} reranker)`
        : '预计实验数: 0 (请选择模型和策略)';
    }
    const runBtn = $('#cmp-run');
    runBtn.disabled = total === 0;
    if (strategy === 'grid' && total > 72) { counter.style.color = 'var(--c-err)'; runBtn.disabled = true; }
    else { counter.style.color = ''; }
  },

  reset() {
    ModelManager.selected.clear();
    ModelManager.render();
    uncheckAll('cmp-chunks'); uncheckAll('cmp-topk'); uncheckAll('cmp-reranker');
    checkByValue('cmp-chunks', ['512', '1024']);
    checkByValue('cmp-topk', ['5']);
    checkByValue('cmp-reranker', ['true', 'false']);
    this.update();
  },
};

let _cmpChart = null;

const ComparisonResults = {
  currentData: null,
  currentView: 'bar',

  render(data) {
    this.currentData = data;
    $('#cmp-results-panel').hidden = false;
    const badge = $('#cmp-best-badge');
    badge.textContent = data.overall_best ? `🥇 ${data.overall_best}` : '';
    this.switchView('bar');
  },

  switchView(view) {
    this.currentView = view;
    $$('#cmp-result-tabs .subtab-btn').forEach(b => b.classList.toggle('active', b.dataset.view === view));
    $('#cmp-chart-wrap').hidden = view !== 'bar' && view !== 'radar';
    $('#cmp-heatmap').hidden = view !== 'heatmap';
    $('#cmp-table-wrap').hidden = view !== 'table';
    if (_cmpChart) { _cmpChart.destroy(); _cmpChart = null; }
    if (view === 'bar') this.renderBarChart();
    else if (view === 'radar') this.renderRadarChart();
    else if (view === 'heatmap') this.renderHeatmap();
    else if (view === 'table') this.renderRankingTable();
  },

  renderBarChart() {
    const data = this.currentData;
    if (!data?.cells?.length) return;
    const cells = data.cells.filter(c => !c.error);
    if (!cells.length) return;
    const metricNames = new Set();
    cells.forEach(c => Object.keys(c.metrics || {}).forEach(k => metricNames.add(k)));
    const ordered = ['recall_at_5', 'f1_score', 'mrr', 'exact_match'].filter(m => metricNames.has(m));
    ordered.push(...[...metricNames].filter(m => !ordered.includes(m)));
    const labels = cells.map(c => c.label.replace(/\/chunk=/,'/c=').replace(/\/topk=/,'/k=').replace(/\/reranker=/,'/r='));
    const datasets = ordered.map((m, i) => ({
      label: m,
      data: cells.map(c => c.metrics?.[m] ?? null),
      backgroundColor: CHART_COLORS[i % CHART_COLORS.length] + 'AA',
      borderColor: CHART_COLORS[i % CHART_COLORS.length],
      borderWidth: 1,
      borderRadius: 2,
    }));
    _cmpChart = new Chart($('#cmp-chart'), { type: 'bar', data: { labels, datasets }, options: { ...CHART_BASE_OPTIONS } });
  },

  renderRadarChart() {
    const data = this.currentData;
    if (!data?.cells?.length) return;
    const cells = data.cells.filter(c => !c.error);
    if (!cells.length) return;
    const sorted = [...cells].sort((a, b) => (b.metrics?.recall_at_5 || 0) - (a.metrics?.recall_at_5 || 0));
    const top5 = sorted.slice(0, 5);
    const metricNames = new Set();
    top5.forEach(c => Object.keys(c.metrics || {}).forEach(k => metricNames.add(k)));
    const ordered = [...metricNames];
    const datasets = top5.map((c, i) => ({
      label: c.label.replace(/\/chunk=/,'/c=').replace(/\/topk=/,'/k=').replace(/\/reranker=/,'/r='),
      data: ordered.map(m => c.metrics?.[m] ?? 0),
      borderColor: CHART_COLORS[i % CHART_COLORS.length],
      backgroundColor: CHART_COLORS[i % CHART_COLORS.length] + '20',
      borderWidth: 2,
      pointRadius: 3,
    }));
    _cmpChart = new Chart($('#cmp-chart'), {
      type: 'radar',
      data: { labels: ordered, datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { position: 'bottom', labels: { color: 'oklch(0.40 0.02 260)', font: { size: 10, family: 'Inter, sans-serif' }, padding: 10, usePointStyle: true } } },
        scales: { r: { min: 0, max: 1, ticks: { color: 'oklch(0.50 0.015 260)', backdropColor: 'transparent', font: { size: 9 } }, grid: { color: 'oklch(0.88 0.008 255)' }, pointLabels: { color: 'oklch(0.38 0.02 260)', font: { size: 10, family: 'JetBrains Mono, monospace' } } } },
      },
    });
  },

  renderHeatmap() {
    const data = this.currentData;
    if (!data?.cells?.length) return;
    const cells = data.cells.filter(c => !c.error);
    if (!cells.length) return;
    const metricNames = new Set();
    cells.forEach(c => Object.keys(c.metrics || {}).forEach(k => metricNames.add(k)));
    const ordered = ['recall_at_5', 'f1_score', 'mrr', 'exact_match'].filter(m => metricNames.has(m));
    ordered.push(...[...metricNames].filter(m => !ordered.includes(m)));
    const ranges = {}, bests = {};
    for (const m of ordered) {
      const vals = cells.map(c => c.metrics?.[m] ?? 0).filter(v => !isNaN(v));
      ranges[m] = { min: Math.min(...vals), max: Math.max(...vals) };
      let best = -Infinity; cells.forEach(c => { const v = c.metrics?.[m] ?? 0; if (v > best) best = v; }); bests[m] = best;
    }
    let html = '<div class="heatmap-grid" style="grid-template-columns: 180px ' + '1fr '.repeat(ordered.length) + '">';
    html += '<div class="heatmap-header"></div>';
    for (const m of ordered) html += `<div class="heatmap-header">${escapeHtml(m)}</div>`;
    for (const cell of cells) {
      html += `<div class="heatmap-row-label">${escapeHtml(cell.label)}</div>`;
      for (const m of ordered) {
        const val = cell.metrics?.[m] ?? 0;
        const isBest = val === bests[m] && val > 0;
        const { min, max } = ranges[m];
        const pct = max > min ? (val - min) / (max - min) : 0.5;
        const l = 0.92 + pct * 0.04;
        const c = 0.01 + pct * 0.10;
        const bg = `oklch(${l.toFixed(2)} ${c.toFixed(2)} ${155 + pct * 50})`;
        const fg = pct > 0.6 ? 'oklch(0.20 0.02 260)' : 'oklch(0.38 0.02 260)';
        html += `<div class="heatmap-cell${isBest ? ' best' : ''}" style="background:${bg};color:${fg}" data-label="${escapeHtml(cell.label)}" data-metric="${escapeHtml(m)}">${val.toFixed(3)}</div>`;
      }
    }
    html += '</div>';
    $('#cmp-heatmap').innerHTML = html;
    $$('#cmp-heatmap .heatmap-cell').forEach(el => {
      el.addEventListener('click', () => {
        const label = el.dataset.label;
        const cellData = cells.find(c => c.label === label);
        if (cellData) openDrawer(cellData.label, renderCellDetail(cellData));
      });
    });
  },

  renderRankingTable() {
    const data = this.currentData;
    if (!data?.cells?.length) return;
    const cells = [...data.cells].sort((a, b) => (b.metrics?.recall_at_5 || 0) - (a.metrics?.recall_at_5 || 0));
    const metricNames = new Set();
    cells.forEach(c => Object.keys(c.metrics || {}).forEach(k => metricNames.add(k)));
    const ordered = ['recall_at_5', 'f1_score', 'mrr', 'exact_match'].filter(m => metricNames.has(m));
    ordered.push(...[...metricNames].filter(m => !ordered.includes(m)));
    const bests = {};
    for (const m of ordered) { let best = -Infinity; cells.forEach(c => { const v = c.metrics?.[m] ?? 0; if (v > best && !c.error) best = v; }); bests[m] = best; }
    let html = '<table class="cmp-table"><thead><tr><th>配置</th><th>模型</th><th>Chunk</th><th>Top-K</th><th>Reranker</th>';
    for (const m of ordered) html += `<th>${escapeHtml(m)}</th>`;
    html += '<th>耗时</th></tr></thead><tbody>';
    for (const c of cells) {
      const hasErr = !!c.error;
      html += `<tr class="${hasErr ? 'error-cell' : ''}" data-label="${escapeHtml(c.label)}">`;
      html += `<td>${escapeHtml(c.label)}</td><td>${escapeHtml(c.embedding_model)}</td><td>${c.chunk_size}</td><td>${c.top_k}</td><td>${c.use_reranker ? 'ON' : 'OFF'}</td>`;
      for (const m of ordered) {
        const val = c.metrics?.[m];
        const isBest = val != null && val === bests[m] && val > 0;
        html += `<td class="${isBest ? 'best-cell' : ''}${hasErr ? ' error-cell' : ''}">${hasErr ? 'ERR' : val?.toFixed(3) ?? '—'}</td>`;
      }
      html += `<td>${hasErr ? '—' : (c.total_time_s?.toFixed(1) ?? '—') + 's'}</td></tr>`;
    }
    html += '</tbody></table>';
    $('#cmp-table-wrap').innerHTML = html;
    $$('#cmp-table-wrap .cmp-table tr').forEach(row => {
      row.addEventListener('click', () => {
        const label = row.dataset.label;
        if (!label) return;
        const cellData = cells.find(c => c.label === label);
        if (cellData) openDrawer(cellData.label, renderCellDetail(cellData));
      });
    });
  },
};

function renderCellDetail(cell) {
  let html = '';
  html += '<div class="detail-section"><div class="detail-section-title">配置</div>';
  html += `<table class="metrics-table"><tbody><tr><td>Embedding 模型</td><td>${escapeHtml(cell.embedding_model)}</td></tr><tr><td>Chunk Size</td><td>${cell.chunk_size}</td></tr><tr><td>Top-K</td><td>${cell.top_k}</td></tr><tr><td>Reranker</td><td>${cell.use_reranker ? 'ON' : 'OFF'}</td></tr><tr><td>索引向量</td><td>${cell.index_count ?? '—'}</td></tr></tbody></table></div>`;
  if (!cell.error && cell.metrics) {
    html += '<div class="detail-section"><div class="detail-section-title">指标</div><table class="metrics-table"><tbody>';
    for (const [k, v] of Object.entries(cell.metrics)) html += `<tr><td>${escapeHtml(k)}</td><td>${v?.toFixed(4) ?? '—'}</td></tr>`;
    html += '</tbody></table></div>';
  }
  if (cell.error) html += `<div class="detail-section"><p style="color:var(--c-err);font-size:12px;font-family:var(--ff-mono)">${escapeHtml(cell.error)}</p></div>`;
  html += `<div class="detail-section"><span style="font-size:12px;color:var(--c-muted);font-family:var(--ff-mono)">检索耗时: ${cell.indexing_time_s?.toFixed(1) ?? '—'}s · 总耗时: ${cell.total_time_s?.toFixed(1) ?? '—'}s</span></div>`;
  return html;
}

/* ── Evaluation Event Handlers ─────────────────────────────── */

document.addEventListener('click', (e) => {
  const subtab = e.target.closest('#cmp-result-tabs .subtab-btn');
  if (subtab) ComparisonResults.switchView(subtab.dataset.view);
});

$('#cmp-add-model-btn').addEventListener('click', () => {
  const form = $('#cmp-add-model-form');
  form.hidden = !form.hidden;
  if (!form.hidden) { $('#new-model-name').focus(); $('#new-model-msg').hidden = true; }
});
$('#new-model-cancel').addEventListener('click', () => { $('#cmp-add-model-form').hidden = true; $('#new-model-msg').hidden = true; });
$('#new-model-submit').addEventListener('click', async () => {
  const name = $('#new-model-name').value.trim();
  const hfId = $('#new-model-hfid').value.trim();
  const dim = $('#new-model-dim').value;
  const trust = $('#new-model-trust').checked;
  if (!name || !hfId || !dim) { const m = $('#new-model-msg'); m.className = 'inline-form-msg err'; m.textContent = '请填写所有必填字段'; m.hidden = false; return; }
  $('#new-model-submit').disabled = true; $('#new-model-submit').textContent = '验证中…';
  await ModelManager.register(name, hfId, dim, trust);
  $('#new-model-submit').disabled = false; $('#new-model-submit').textContent = '注册并验证';
});

$('#cmp-run').addEventListener('click', () => ComparisonBuilder.run());
$('#cmp-reset').addEventListener('click', () => ComparisonBuilder.reset());
['cmp-chunks', 'cmp-topk', 'cmp-reranker'].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener('change', () => ComparisonBuilder.update());
});
// Strategy radios
document.querySelectorAll('#cmp-strategy input[name="strategy"]').forEach(radio => {
  radio.addEventListener('change', () => ComparisonBuilder.update());
});

async function loadComparisonModels() {
  await ModelManager.load();
  if (ModelManager.selected.size === 0 && ModelManager.models.length > 0) {
    const defaultModel = ModelManager.models.find(m => m.name === 'bge-m3') || ModelManager.models[0];
    ModelManager.selected.add(defaultModel.name);
    ModelManager.render();
  }
  ComparisonBuilder.update();
}

/* ═══════════════════════════════════════════════════════════════
   PIPELINE (One-Click Optimization)
   ═══════════════════════════════════════════════════════════════ */

let _pipelineSessionId = null;
let _pipelineModelsInfo = null;

// ── Helper: safe DOM access ────────────────────────────────

function _safePipelineEl(id) {
  const el = document.getElementById(id);
  if (!el) console.warn('[Pipeline] element not found:', id);
  return el;
}

// ── Initialize ─────────────────────────────────────────────

(function initPipeline() {
  const zone = _safePipelineEl('pipeline-upload-zone');
  const input = _safePipelineEl('pipeline-upload-input');

  if (!zone || !input) return;

  // Click on zone → open file picker (unless clicking the label/button inside)
  zone.addEventListener('click', (e) => {
    if (e.target.closest('label') || e.target.closest('button')) return;
    input.click();
  });

  // Drag and drop
  ['dragenter', 'dragover'].forEach(evt => {
    zone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); });
  });
  zone.addEventListener('dragenter', () => zone.classList.add('dragover'));
  zone.addEventListener('dragleave', (e) => {
    if (!zone.contains(e.relatedTarget)) zone.classList.remove('dragover');
  });
  zone.addEventListener('drop', (e) => {
    e.preventDefault(); e.stopPropagation();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      doUpload(Array.from(e.dataTransfer.files));
    }
  });

  // File input change
  input.addEventListener('change', () => {
    if (input.files && input.files.length) {
      doUpload(Array.from(input.files));
    }
  });

  // Reset button
  const resetBtn = _safePipelineEl('pipeline-files-reset');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      _pipelineSessionId = null;
      const zoneEl = _safePipelineEl('pipeline-upload-zone');
      const filesEl = _safePipelineEl('pipeline-files');
      const configEl = _safePipelineEl('pipeline-config');
      const stepsEl = _safePipelineEl('pipeline-steps');
      const resultEl = _safePipelineEl('pipeline-result');
      const msgEl = _safePipelineEl('pipeline-msg');
      if (zoneEl) zoneEl.hidden = false;
      if (filesEl) filesEl.hidden = true;
      if (configEl) configEl.hidden = true;
      if (stepsEl) stepsEl.hidden = true;
      if (resultEl) resultEl.hidden = true;
      if (msgEl) msgEl.hidden = true;
      if (input) input.value = '';
    });
  }

  // Start button
  const startBtn = _safePipelineEl('pipeline-start');
  if (startBtn) {
    startBtn.addEventListener('click', async () => {
      if (!_pipelineSessionId) { alert('请先上传文件'); return; }

      const countEl = _safePipelineEl('pipeline-testgen-count');
      const stratEl = _safePipelineEl('pipeline-strategy');
      const ragasEl = _safePipelineEl('pipeline-ragas');
      const count = parseInt(countEl?.value) || 20;
      const strategy = stratEl?.value || 'bayesian';
      const ragas = ragasEl?.checked || false;

      const configEl = _safePipelineEl('pipeline-config');
      const msgEl = _safePipelineEl('pipeline-msg');
      const stepsEl = _safePipelineEl('pipeline-steps');
      const resultEl = _safePipelineEl('pipeline-result');
      if (configEl) configEl.hidden = true;
      if (msgEl) msgEl.hidden = true;
      if (stepsEl) stepsEl.hidden = false;
      if (resultEl) resultEl.hidden = true;

      if (startBtn) { startBtn.disabled = true; startBtn.textContent = '运行中…'; }

      for (let i = 0; i < 4; i++) {
        const icon = document.getElementById(`step-${i}-icon`);
        const msg = document.getElementById(`step-${i}-msg`);
        if (icon) icon.textContent = '○';
        if (msg) msg.textContent = '';
      }

      try {
        const startData = await API.post('/api/pipeline/run', {
          upload_session_id: _pipelineSessionId,
          testgen_count: count,
          compute_ragas: ragas,
          strategy: strategy,
        });
        if (startData.status !== 'started') throw new Error('启动失败');

        let done = false, attempts = 0;
        while (!done && attempts < 600) {
          await new Promise(r => setTimeout(r, 2000));
          try {
            const status = await API.get('/api/pipeline/status');
            (status.steps || []).forEach((step, i) => {
              const icon = document.getElementById(`step-${i}-icon`);
              const msg = document.getElementById(`step-${i}-msg`);
              if (!icon || !msg) return;
              if (step.status === 'completed') { icon.textContent = '✅'; msg.textContent = step.message; }
              else if (step.status === 'running') { icon.textContent = '🔄'; msg.textContent = step.message; }
              else if (step.status === 'failed') { icon.textContent = '❌'; msg.textContent = step.message; }
            });

            if (status.status === 'completed') {
              done = true;
              const resultE = _safePipelineEl('pipeline-result');
              const bestE = _safePipelineEl('pipeline-best');
              if (resultE) resultE.hidden = false;
              if (bestE) {
                const bc = status.best_config || {};
                bestE.innerHTML = `<div class="pipeline-best-card">
                  <span class="pipeline-best-label">🥇 最优配置</span>
                  <span class="pipeline-best-value">${escapeHtml(bc.overall_best || '—')}</span>
                  <span class="pipeline-best-detail">${bc.documents_used || 0} 文档 · ${bc.questions_generated || 0} 问题 · ${bc.total_experiments || 0} 实验 · ${(bc.total_time_s || 0).toFixed(1)}s</span>
                </div>`;
              }
              loadOverview(); loadResults();
            } else if (status.status === 'failed') {
              done = true;
              const me = _safePipelineEl('pipeline-msg');
              if (me) { me.className = 'inline-form-msg err'; me.textContent = '❌ 流水线运行失败，请重试'; me.hidden = false; }
            }
          } catch(e) { /* poll errors ignored */ }
          attempts++;
        }
        if (!done) {
          const me = _safePipelineEl('pipeline-msg');
          if (me) { me.className = 'inline-form-msg err'; me.textContent = '❌ 运行超时，请刷新'; me.hidden = false; }
        }
      } catch (e) {
        const me = _safePipelineEl('pipeline-msg');
        if (me) { me.className = 'inline-form-msg err'; me.textContent = '❌ ' + e.message; me.hidden = false; }
      } finally {
        if (startBtn) { startBtn.disabled = false; startBtn.textContent = '开始一键优化'; }
        const configE = _safePipelineEl('pipeline-config');
        if (configE) configE.hidden = false;
      }
    });
  }
})();

// ── Upload handler ─────────────────────────────────────────

async function doUpload(fileArray) {
  if (!fileArray || !fileArray.length) return;

  const allowedExts = ['.pdf', '.txt', '.md'];
  const valid = fileArray.filter(f => {
    const ext = (f.name || '').toLowerCase();
    return allowedExts.some(ae => ext.endsWith(ae));
  });
  if (!valid.length) {
    alert('请上传 PDF / TXT / Markdown 文件');
    return;
  }

  const msgEl = _safePipelineEl('pipeline-msg');
  if (msgEl) {
    msgEl.className = 'inline-form-msg ok';
    msgEl.textContent = '⏳ 正在上传 ' + valid.length + ' 个文件…';
    msgEl.hidden = false;
  }

  const fd = new FormData();
  // NOTE: Do NOT pass an explicit 3rd filename argument — let the browser
  // derive it from the File object.  In some browser / fetch combinations
  // an explicit filename can produce a Content-Disposition that Starlette's
  // multipart parser handles differently from the implicit one, causing
  // the field to be interpreted as a regular form field instead of a file.
  valid.forEach(f => fd.append('files', f));

  console.log('[Pipeline] Uploading', valid.length, 'file(s):', valid.map(f => f.name).join(', '));

  try {
    const result = await API.upload('/api/pipeline/upload', fd);
    console.log('[Pipeline] Upload response:', result);
    _pipelineSessionId = result.session_id;

    // Show uploaded files
    const zoneEl = _safePipelineEl('pipeline-upload-zone');
    const filesEl = _safePipelineEl('pipeline-files');
    const countEl = _safePipelineEl('pipeline-files-count');
    const listEl = _safePipelineEl('pipeline-files-list');
    if (zoneEl) zoneEl.hidden = true;
    if (filesEl) filesEl.hidden = false;
    if (countEl) countEl.textContent = result.file_count + ' 个文件';
    if (listEl) {
      listEl.innerHTML = (result.files || []).map(f => {
        const e = f.toLowerCase();
        const icon = e.endsWith('.pdf') ? '📄' : e.endsWith('.md') ? '📑' : '📝';
        return '<span class="pipeline-file-item">' + icon + ' ' + escapeHtml(f) + '</span>';
      }).join('');
    }

    await loadPipelineModelsInfo();
    const configEl = _safePipelineEl('pipeline-config');
    if (configEl) configEl.hidden = false;
    if (msgEl) msgEl.hidden = true;

  } catch (e) {
    console.error('[Pipeline] Upload failed:', e);
    if (msgEl) {
      msgEl.className = 'inline-form-msg err';
      msgEl.textContent = '❌ 上传失败: ' + (e.message || '未知错误');
      msgEl.hidden = false;
    }
  }
}

async function loadPipelineModelsInfo() {
  try {
    const data = await API.get('/api/models');
    _pipelineModelsInfo = data.models || [];
    const summaryEl = _safePipelineEl('pipeline-models-summary');
    if (!summaryEl) return;
    const n = _pipelineModelsInfo.length;
    const names = _pipelineModelsInfo.map(m => m.name).join(', ');
    summaryEl.innerHTML =
      '<div class="pipeline-models-text">' +
      '将评测 <strong>' + n + '</strong> 个模型: ' +
      '<span class="pipeline-models-list">' + escapeHtml(names) + '</span>' +
      '<br>Chunk: 256·512·1024·2048 · Top-K: 3·5·10·20 · Reranker: ON·OFF' +
      '<br>总组合: <strong>' + (n * 4 * 4 * 2) + '</strong>' +
      '</div>';
  } catch (e) {
    const se = _safePipelineEl('pipeline-models-summary');
    if (se) se.innerHTML = '';
  }
}


/* ═══════════════════════════════════════════════════════════════
   RESOURCES VIEW
   ═══════════════════════════════════════════════════════════════ */

async function loadResources() {
  loadDocList();
  loadIndexStatus();
  loadTestsetInfo();
  loadResultsMgmt();
  loadSystemInfo();
}

/* ── Documents ────────────────────────────────────────────── */

async function loadDocList() {
  try {
    const data = await API.get('/api/documents');
    const docs = data.documents || [];
    const list = $('#doc-list');
    if (!docs.length) { list.innerHTML = '<div class="empty-state">暂无文档，上传 PDF / TXT / Markdown 开始</div>'; return; }
    list.innerHTML = '';
    for (const d of docs) {
      const item = document.createElement('div');
      item.className = 'doc-item';
      const sizeKB = (d.size_bytes / 1024).toFixed(0);
      const ext = d.filename.substring(d.filename.lastIndexOf('.')).toLowerCase();
      const icon = ext === '.pdf' ? '📄' : ext === '.md' ? '📑' : '📝';
      item.innerHTML = `
        <span class="doc-name">${icon} ${escapeHtml(d.filename)}</span>
        <span class="doc-size">${sizeKB} KB</span>
        <button class="btn btn-danger btn-sm" data-filename="${escapeHtml(d.filename)}">删除</button>
      `;
      item.querySelector('button').addEventListener('click', async (e) => {
        const fn = e.target.dataset.filename;
        if (!confirm(`确定要删除 "${fn}" 吗？`)) return;
        try { await API.del(`/api/documents/${encodeURIComponent(fn)}`); loadDocList(); }
        catch (e) { alert(`删除失败: ${e.message}`); }
      });
      list.appendChild(item);
    }
  } catch (e) { $('#doc-list').innerHTML = `<div class="empty-state">加载失败</div>`; }
}

// Upload zone
const uploadZone = $('#doc-upload-zone');
const uploadInput = $('#doc-upload-input');

if (uploadZone) {
  uploadZone.addEventListener('click', () => uploadInput.click());
  uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.classList.add('dragover'); });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    handleDocUpload(e.dataTransfer.files);
  });
}
if (uploadInput) uploadInput.addEventListener('change', (e) => handleDocUpload(e.target.files));

async function handleDocUpload(files) {
  const msgEl = $('#doc-upload-msg');
  const allowedExts = ['.pdf', '.txt', '.md'];
  for (const file of files) {
    const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
    if (!allowedExts.includes(ext)) continue;
    const fd = new FormData();
    fd.append('file', file);
    try {
      await API.upload('/api/documents/upload', fd);
      msgEl.className = 'inline-form-msg ok';
      msgEl.textContent = `✅ ${file.name} 上传成功`;
      msgEl.hidden = false;
    } catch (e) {
      msgEl.className = 'inline-form-msg err';
      msgEl.textContent = `❌ ${file.name} 上传失败: ${e.message}`;
      msgEl.hidden = false;
    }
  }
  loadDocList();
  uploadInput.value = '';
}

/* ── Index ────────────────────────────────────────────────── */

async function loadIndexStatus() {
  try {
    const [idx, models] = await Promise.all([API.get('/api/index'), API.get('/api/models')]);
    const s = $('#index-status');
    s.innerHTML = `
      <div class="index-stat"><span class="index-stat-label">索引状态</span><span class="index-stat-value">${idx.has_index ? '✅ 已构建' : '未构建'}</span></div>
      <div class="index-stat"><span class="index-stat-label">向量数量</span><span class="index-stat-value">${idx.vector_count?.toLocaleString() ?? 0}</span></div>
      <div class="index-stat"><span class="index-stat-label">向量维度</span><span class="index-stat-value">${idx.dimension || '—'}</span></div>
      <div class="index-stat"><span class="index-stat-label">索引类型</span><span class="index-stat-value">${idx.index_type || 'flat'}</span></div>
      <div class="index-stat"><span class="index-stat-label">当前模型</span><span class="index-stat-value">${idx.config?.embedding_model || '—'}</span></div>
      <div class="index-stat"><span class="index-stat-label">Chunk Size</span><span class="index-stat-value">${idx.config?.chunk_size || '—'}</span></div>
    `;
    // Populate model select
    const sel = $('#index-model-select');
    sel.innerHTML = '';
    for (const m of (models.models || [])) {
      sel.innerHTML += `<option value="${escapeHtml(m.name)}">${escapeHtml(m.name)} (${m.dimension}d)</option>`;
    }
    sel.value = idx.config?.embedding_model || 'bge-m3';
    $('#index-chunk-size').value = idx.config?.chunk_size || 512;
  } catch (e) { $('#index-status').innerHTML = '<div class="empty-state">加载失败</div>'; }
}

$('#index-build-btn').addEventListener('click', () => {
  $('#index-build-form').hidden = false;
});
$('#index-build-cancel').addEventListener('click', () => { $('#index-build-form').hidden = true; });
$('#index-build-submit').addEventListener('click', async () => {
  const model = $('#index-model-select').value;
  const chunkSize = parseInt($('#index-chunk-size').value);
  const indexType = $('#index-type-select')?.value || 'flat';
  const msgEl = $('#index-build-msg');
  msgEl.hidden = true;
  try {
    msgEl.className = 'inline-form-msg ok';
    msgEl.textContent = '⏳ 正在构建索引…';
    msgEl.hidden = false;
    const result = await API.post('/api/index/build', { embedding_model: model, chunk_size: chunkSize, index_type: indexType });
    msgEl.textContent = `✅ 索引构建成功: ${result.vector_count} 向量 (${result.index_type || 'flat'})`;
    loadIndexStatus();
    loadOverview();
  } catch (e) {
    msgEl.className = 'inline-form-msg err';
    msgEl.textContent = `❌ 构建失败: ${e.message}`;
  }
  $('#index-build-form').hidden = true;
});

/* ── Test Set ─────────────────────────────────────────────── */

async function loadTestsetInfo() {
  try {
    const data = await API.get('/api/testset');
    const info = $('#testset-info');
    const questions = data.questions || [];
    const categories = {};
    questions.forEach(q => { categories[q.category] = (categories[q.category] || 0) + 1; });
    info.innerHTML = `
      <div class="index-stat"><span class="index-stat-label">问题总数</span><span class="index-stat-value">${data.count}</span></div>
      ${Object.entries(categories).map(([cat, cnt]) => `<div class="index-stat"><span class="index-stat-label">${escapeHtml(cat)}</span><span class="index-stat-value">${cnt}</span></div>`).join('')}
    `;
  } catch (e) { $('#testset-info').innerHTML = '<div class="empty-state">加载失败</div>'; }
}

const testsetInput = $('#testset-upload-input');
if (testsetInput) testsetInput.addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  try {
    const result = await API.upload('/api/testset/upload', fd);
    alert(`上传成功: ${result.count} 个问题`);
    loadTestsetInfo();
  } catch (e) { alert(`上传失败: ${e.message}`); }
  testsetInput.value = '';
});

/* ── Test Generation ─────────────────────────────────────── */

$('#testgen-btn').addEventListener('click', () => {
  $('#testgen-form').hidden = false;
  $('#testgen-msg').hidden = true;
  $('#testgen-progress').hidden = true;
});

$('#testgen-cancel').addEventListener('click', () => {
  $('#testgen-form').hidden = true;
});

$('#testgen-start').addEventListener('click', async () => {
  const count = parseInt($('#testgen-count').value) || 20;
  const types = getCheckedValues('testgen-types');
  if (!types.length) { alert('请至少选择一种问题类型'); return; }

  const btn = $('#testgen-start');
  btn.disabled = true;
  btn.textContent = '生成中…';
  $('#testgen-progress').hidden = false;
  $('#testgen-progress-fill').style.width = '5%';
  $('#testgen-progress-text').textContent = '正在启动…';
  $('#testgen-msg').hidden = true;

  try {
    const startData = await API.post('/api/testset/generate', {
      count,
      question_types: types,
      difficulty_distribution: { easy: 0.3, medium: 0.5, hard: 0.2 },
    });
    const taskId = startData.task_id;

    // Poll for completion
    let done = false;
    let attempts = 0;
    while (!done && attempts < 300) {
      await new Promise(r => setTimeout(r, 2000));
      const status = await API.get(`/api/testset/generate/${taskId}`);
      const pct = status.total > 0 ? (status.completed || 0) / status.total * 100 : 5;
      $('#testgen-progress-fill').style.width = pct + '%';
      $('#testgen-progress-text').textContent =
        status.status === 'completed' ? `生成完成: ${status.completed || 0} 个问题` :
        status.status === 'failed' ? `生成失败: ${status.error || '未知错误'}` :
        `正在生成… ${status.completed || 0}/${status.total}`;
      if (status.status === 'completed') {
        // Show apply button
        const msg = $('#testgen-msg');
        msg.className = 'inline-form-msg ok';
        msg.innerHTML = `✅ 生成了 ${status.completed} 个问题 <button class="btn btn-primary btn-sm" id="testgen-apply">应用测试集</button>`;
        msg.hidden = false;
        msg.querySelector('#testgen-apply').addEventListener('click', async () => {
          try {
            const applyResult = await API.post(`/api/testset/generate/${taskId}/apply`);
            alert(`已应用! 新增 ${applyResult.added} 个问题 (总数: ${applyResult.total})`);
            loadTestsetInfo();
            $('#testgen-form').hidden = true;
          } catch (e) { alert(`应用失败: ${e.message}`); }
        });
        done = true;
      }
      if (status.status === 'failed') {
        const msg = $('#testgen-msg');
        msg.className = 'inline-form-msg err';
        msg.textContent = '❌ ' + (status.error || '未知错误');
        msg.hidden = false;
        done = true;
      }
      attempts++;
    }
    if (!done) {
      const msg = $('#testgen-msg');
      msg.className = 'inline-form-msg err';
      msg.textContent = '❌ 生成超时，请重试';
      msg.hidden = false;
    }
  } catch (e) {
    $('#testgen-msg').className = 'inline-form-msg err';
    $('#testgen-msg').textContent = `❌ ${e.message}`;
    $('#testgen-msg').hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = '开始生成';
  }
});

/* ── Results Management ───────────────────────────────────── */

async function loadResultsMgmt() {
  try {
    const data = await API.get('/api/results');
    const results = data.results || [];
    const list = $('#results-mgmt-list');
    if (!results.length) { list.innerHTML = '<div class="empty-state">暂无评测结果</div>'; return; }
    list.innerHTML = '';
    for (const r of results) {
      let kind = 'eval';
      if (r.filename.startsWith('benchmark')) kind = 'benchmark';
      else if (r.filename.startsWith('comparison')) kind = 'comparison';
      const item = document.createElement('div');
      item.className = 'result-item';
      item.innerHTML = `
        <span class="result-badge ${kind}">${kind.toUpperCase()}</span>
        <span class="result-filename">${escapeHtml(r.filename)}</span>
        <span class="result-date">${escapeHtml(r.created_at)}</span>
        <button class="result-del-btn" data-filename="${escapeHtml(r.filename)}" title="删除">✕</button>
      `;
      item.querySelector('.result-del-btn').addEventListener('click', async (e) => {
        e.stopPropagation();
        const fn = e.target.dataset.filename;
        if (!confirm(`确定要删除 "${fn}" 吗？`)) return;
        try { await API.del(`/api/results/${encodeURIComponent(fn)}`); loadResultsMgmt(); loadResults(); }
        catch (e) { alert(`删除失败: ${e.message}`); }
      });
      item.addEventListener('click', (e) => {
        if (e.target.closest('.result-del-btn')) return;
        loadResultDetail(r.filename);
      });
      list.appendChild(item);
    }
  } catch (e) { $('#results-mgmt-list').innerHTML = '<div class="empty-state">加载失败</div>'; }
}

$('#res-refresh').addEventListener('click', loadResultsMgmt);

/* ── System Info ──────────────────────────────────────────── */

async function loadSystemInfo() {
  try {
    const data = await API.get('/api/system/info');
    const info = $('#sys-info');
    info.innerHTML = `
      <div class="sys-info-item"><span class="sys-info-label">Python</span><span class="sys-info-value">${data.python_version}</span></div>
      <div class="sys-info-item"><span class="sys-info-label">GPU</span><span class="sys-info-value">${data.gpu?.available ? data.gpu.device_name : '不可用'}</span></div>
      ${data.gpu?.available ? `<div class="sys-info-item"><span class="sys-info-label">VRAM</span><span class="sys-info-value">${data.gpu.vram_total_gb} GB</span></div>` : ''}
      <div class="sys-info-item"><span class="sys-info-label">磁盘可用</span><span class="sys-info-value">${data.disk_free_gb} GB</span></div>
      <div class="sys-info-item"><span class="sys-info-label">已加载模型</span><span class="sys-info-value">${data.models_loaded}</span></div>
    `;
  } catch (e) { $('#sys-info').innerHTML = '<div class="empty-state">加载失败</div>'; }
}

/* ═══════════════════════════════════════════════════════════════
   HELPERS
   ═══════════════════════════════════════════════════════════════ */

function getCheckedValues(containerId) {
  const container = document.getElementById(containerId);
  if (!container) return [];
  return [...container.querySelectorAll('input[type="checkbox"]:checked')].map(cb => cb.value);
}
function countChecked(containerId) { return getCheckedValues(containerId).length; }
function uncheckAll(containerId) {
  const c = document.getElementById(containerId);
  if (c) c.querySelectorAll('input[type="checkbox"]').forEach(cb => cb.checked = false);
}
function checkByValue(containerId, values) {
  const c = document.getElementById(containerId);
  if (c) c.querySelectorAll('input[type="checkbox"]').forEach(cb => { if (values.includes(cb.value)) cb.checked = true; });
}
function fmtNum(v) { if (v == null || isNaN(v)) return '—'; return Number(v).toFixed(3); }
function escapeHtml(s) { if (!s) return ''; const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

/* ═══════════════════════════════════════════════════════════════
   INIT
   ═══════════════════════════════════════════════════════════════ */

function init() {
  initNav();
  loadOverview();
  loadResults();
}

setInterval(loadOverview, 30_000);
init();
