/* global MODEL_DATA, calcWeight, WEIGHT_BAR_HEX_MAP, WEIGHT_LEGEND_LABEL_MAP */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var modelSelect = $('modelSelect');
  var precisionSelect = $('precisionSelect');
  var tpSelect = $('tpSelect');
  var ppSelect = $('ppSelect');
  var epSelect = $('epSelect');
  var COLORS = {
    attn: '#4263eb', 'ffn-dense': '#f59e0b', 'ffn-shared': '#e67700',
    'ffn-expert': '#e03131', embed: '#9c36b5', vision: '#495057', engram: '#0f9d8a'
  };
  var LABELS = {
    attn: 'Attention', 'ffn-dense': 'Dense FFN', 'ffn-shared': 'Shared Expert',
    'ffn-expert': 'Routed Experts', embed: 'Embedding / LM Head', vision: 'Vision Tower', engram: 'Engram（CPU Offload）'
  };
  var currentModel = null;

  function fmt(n, digits) { return Number(n || 0).toLocaleString('en-US', { maximumFractionDigits: digits == null ? 2 : digits }); }
  function gb(bytes) { return (bytes / 1e9).toFixed(3); }
  function shortParams(n) {
    if (n >= 1e12) return (n / 1e12).toFixed(2) + 'T';
    if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    return fmt(n, 0);
  }
  function addOption(select, value, label) {
    var option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    select.appendChild(option);
  }
  function initSelectors() {
    var families = {};
    MODEL_DATA.models.forEach(function (m) {
      if (!families[m.family]) families[m.family] = [];
      families[m.family].push(m);
    });
    Object.keys(families).forEach(function (family) {
      var group = document.createElement('optgroup');
      group.label = family;
      families[family].forEach(function (m) {
        var option = document.createElement('option');
        option.value = m.id;
        option.textContent = m.label;
        group.appendChild(option);
      });
      modelSelect.appendChild(group);
    });
    var defaultModel = MODEL_DATA.models.find(function (m) { return m.id === 'deepseek-v4-pro'; }) || MODEL_DATA.models[0];
    modelSelect.value = defaultModel.id;
    updatePrecisionOptions(defaultModel, true);
  }
  function updatePrecisionOptions(model, resetIfUnavailable) {
    var old = precisionSelect.value;
    precisionSelect.innerHTML = '';
    var supported = model && model.modelscope_precision_support;
    (MODEL_DATA.weight_precision_options || []).forEach(function (p) {
      var variant = supported ? supported[p.id] : null;
      var label = variant ? variant.label : p.label + ' (' + p.bytes_per_element + ' B/param)';
      var option = document.createElement('option');
      option.value = p.id;
      option.textContent = label + (supported && !variant ? ' · ModelScope 未找到，暂不可选' : '');
      option.disabled = !!supported && !variant;
      precisionSelect.appendChild(option);
    });
    if (supported) {
      var available = (MODEL_DATA.weight_precision_options || []).filter(function (p) { return !!supported[p.id]; });
      precisionSelect.value = (!resetIfUnavailable && supported[old]) ? old : (available[0] ? available[0].id : '');
    } else {
      precisionSelect.value = (MODEL_DATA.weight_precision_options || []).some(function (p) { return p.id === old; }) ? old : 'fp8_int8';
    }
  }
  function selectedModel() {
    return MODEL_DATA.models.find(function (m) { return m.id === modelSelect.value; }) || null;
  }
  function precisionBytes() {
    var model = selectedModel();
    var p = MODEL_DATA.weight_precision_options.find(function (x) { return x.id === precisionSelect.value; });
    return p ? p.bytes_per_element : 1;
  }
  function renderModelScopeInfo(model, result, bytesPerParam) {
    var host = $('modelScopeInfo');
    if (!host) return;
    var variants = model.modelscope_precision_support;
    var variant = variants && variants[precisionSelect.value];
    if (!variant) {
      host.innerHTML = '<div class="composition-empty">当前模型 / 精度组合尚未核实 ModelScope checkpoint，因此不提供下载链接。</div>';
      return;
    }
    var externalBytes = externalWeightModules(model, result).reduce(function (sum, module) { return sum + externalModuleBytes(module, bytesPerParam); }, 0);
    var estimated = (result.totalParams || 0) * bytesPerParam + externalBytes;
    var actual = variant.actual_bytes;
    var delta = estimated > 0 ? (actual - estimated) / estimated * 100 : 0;
    var sizeText = actual >= 1e12 ? (actual / 1e12).toFixed(2) + ' TB' : (actual / 1e9).toFixed(2) + ' GB';
    var compareText = estimated > 0 ? (delta > 0 ? '+' : '') + delta.toFixed(1) + '%' : '—';
    host.innerHTML =
      '<div class="modelscope-summary">' +
        '<div><span>ModelScope checkpoint</span><strong>' + sizeText + '</strong></div>' +
        '<div><span>结构估算（含 Engram）</span><strong>' + gb(estimated) + ' GB</strong></div>' +
        '<div><span>实际 vs 估算</span><strong>' + compareText + '</strong></div>' +
      '</div>' +
      '<div class="modelscope-meta"><span>实际张量类型：' + variant.format + '</span><span>' + variant.note + '</span></div>' +
      '<a class="modelscope-link" href="' + variant.repo_url + '" target="_blank" rel="noopener">打开对应 ModelScope 权重仓库 ↗</a>' +
      '<p class="modelscope-caveat">对比口径：结构估算按当前选项的统一 bytes/parameter 近似，并将 Engram 纳入；ModelScope 为真实混合量化 checkpoint 文件体积。两者差异还会受到分组 Scale、未建模的 MTP / 辅助张量、对齐与元数据影响，不能把差值直接解释为计算错误。</p>';
  }
  function getParam(model, key) {
    var wf = model.weight_fields || {}, f = model.fields || {};
    return wf[key] != null ? wf[key] : (f[key] != null ? f[key] : 0);
  }
  function countLayers(model) { return Number((model.fields || {}).num_hidden_layers || 0); }
  function architectureItems(model) {
    var f = model.fields || {}, w = model.weight_fields || {};
    var formulaNames = {
      standard_gqa: 'Standard GQA', mla: 'MLA', dsa_mla: 'DSA + MLA',
      deepseek_v4_hybrid: 'Hybrid Attention', deepseek_v41: 'DeepSeek V4.1',
      qwen_qsa_gdn_hybrid: 'QSA + GDN', kda_gated_mla: 'KDA + Gated MLA',
      kda_gated_dsa: 'KDA + Gated DSA'
    };
    var items = [
      ['模型架构', formulaNames[model.formula] || model.formula || '—'],
      ['Transformer 层数', countLayers(model)],
      ['Hidden Size', getParam(model, 'hidden_size')],
      ['Attention Heads', getParam(model, 'num_attention_heads')],
      ['KV Heads', f.num_key_value_heads || '—'],
      ['Head Dim', f.head_dim || f.qk_head_dim || f.qk_nope_head_dim || '—'],
      ['Vocabulary Size', getParam(model, 'vocab_size')],
      ['Intermediate Size', w.intermediate_size || '—'],
      ['MoE Routed Experts', w.n_routed_experts || '—'],
      ['Shared Experts', w.n_shared_experts || '—'],
      ['Expert Top-K', w.num_experts_per_tok || '—'],
      ['Embedding Tied', w.tie_word_embeddings == null ? '—' : (w.tie_word_embeddings ? 'Yes' : 'No')]
    ];
    if (f.engram_num_embeddings && f.engram_head_dim) { items.push(['Engram Tables', f.engram_num_embeddings.length]); items.push(['Engram Table Shape', f.engram_num_embeddings.map(function (n) { return fmt(n, 0); }).join(' × ') + ' × ' + f.engram_head_dim]); items.push(['Engram Placement', f.engram_offload_default ? 'CPU RAM / SSD（默认卸载）' : 'GPU / 未指定']); }
    if (f.kv_lora_rank) items.push(['KV LoRA Rank', f.kv_lora_rank]);
    if (w.q_lora_rank) items.push(['Q LoRA Rank', w.q_lora_rank]);
    if (f.index_n_heads) items.push(['Indexer Heads', f.index_n_heads]);
    if (f.index_head_dim) items.push(['Indexer Head Dim', f.index_head_dim]);
    if (f.full_attention_layers != null) items.push(['Full Attention Layers', f.full_attention_layers]);
    if (f.linear_attention_layers != null) items.push(['Linear Attention Layers', f.linear_attention_layers]);
    if (model.vision_fields && model.vision_fields.params) items.push(['Vision Params', shortParams(model.vision_fields.params)]);
    return items;
  }
  function renderArchitecture(model) {
    var host = $('architectureGrid');
    host.innerHTML = '';
    architectureItems(model).forEach(function (item) {
      var card = document.createElement('div');
      card.className = 'arch-item';
      card.innerHTML = '<div class="arch-label"></div><div class="arch-value"></div>';
      card.querySelector('.arch-label').textContent = item[0];
      card.querySelector('.arch-value').textContent = typeof item[1] === 'number' ? fmt(item[1], 0) : item[1];
      host.appendChild(card);
    });
    $('architectureTag').textContent = model.family + ' · ' + model.formula;
  }
  function categoryValues(result, bytesPerParam) {
    return [
      { type: 'attn', params: result.attnParams },
      { type: 'ffn-dense', params: result.ffnDenseParams },
      { type: 'ffn-shared', params: result.ffnSharedParams },
      { type: 'ffn-expert', params: result.ffnExpertParams },
      { type: 'embed', params: result.embedParams },
      { type: 'vision', params: result.visionParams }
    ].map(function (x) { return { type: x.type, bytes: x.params * bytesPerParam }; });
  }
  // External weight modules are model metadata, not architecture-specific UI cases.
  // A module can declare params, parameter_count, or table_shapes [{ rows, dim }].
  function externalWeightModules(model, result) {
    var configured = (model.external_weight_modules || []).map(function (m) {
      var params = Number(m.params || m.parameter_count || 0);
      if (!params && Array.isArray(m.table_shapes)) params = m.table_shapes.reduce(function (sum, x) { return sum + Number(x.rows || 0) * Number(x.dim || 0); }, 0);
      return Object.assign({}, m, { params: params });
    });
    // Backward compatibility: legacy Engram model fields are normalized to the generic contract.
    var hasEngram = configured.some(function (m) { return m.id === 'engram'; });
    var fields = model.fields || {};
    if (!hasEngram && result.engramParams) configured.push({
      id: 'engram', name: 'Engram', type: 'N-gram lookup tables', params: result.engramParams,
      placement: fields.engram_offload_default === false ? 'GPU / 未指定' : 'CPU RAM / 本地 NVMe',
      offload_target: fields.engram_offload_default === false ? 'unspecified' : 'host',
      table_shapes: (fields.engram_num_embeddings || []).map(function (rows) { return { rows: rows, dim: fields.engram_head_dim || 0 }; }),
      note: '独立查找表，不属于逐层 Transformer 权重。'
    });
    return configured.filter(function (m) { return m.params > 0; });
  }
  function externalModuleBytes(module, bytesPerParam) {
    return module.bytes_per_param ? module.params * module.bytes_per_param : module.params * bytesPerParam;
  }
  function renderComposition(values, totalBytes) {
    var host = $('weightComposition');
    host.innerHTML = '';
    values.filter(function (x) { return x.bytes > 0; }).forEach(function (x) {
      var row = document.createElement('div');
      row.className = 'composition-row';
      var pct = totalBytes > 0 ? x.bytes / totalBytes * 100 : 0;
      row.innerHTML = '<div class="composition-name"></div><div class="composition-track"><div class="composition-fill"></div></div><div class="composition-value"></div>';
      row.querySelector('.composition-name').textContent = LABELS[x.type];
      row.querySelector('.composition-fill').style.width = pct + '%';
      row.querySelector('.composition-fill').style.background = COLORS[x.type];
      row.querySelector('.composition-value').textContent = gb(x.bytes) + ' GB';
      host.appendChild(row);
    });
    if (!host.children.length) host.innerHTML = '<div class="composition-empty">No weight breakdown available.</div>';
  }
  function renderPatterns(patterns, legendTypes) {
    var host = $('layerPatterns');
    host.innerHTML = '';
    (patterns || []).filter(function (p) { return p.count > 0; }).forEach(function (p) {
      var row = document.createElement('div');
      row.className = 'layer-pattern';
      var total = p.bytes || 0;
      var head = document.createElement('div');
      head.className = 'layer-pattern-head';
      var name = document.createElement('span');
      name.className = 'layer-pattern-name';
      name.textContent = p.label + ' × ' + p.count + ' layers';
      var meta = document.createElement('span');
      meta.className = 'layer-pattern-meta';
      meta.textContent = gb(total) + ' GB / layer';
      head.appendChild(name); head.appendChild(meta);
      row.appendChild(head);
      var stack = document.createElement('div');
      stack.className = 'layer-stack';
      p.segs.forEach(function (seg) {
        var part = document.createElement('span');
        part.style.width = Math.max(0, seg.ratio * 100) + '%';
        part.style.background = COLORS[seg.type] || '#888';
        part.title = (LABELS[seg.type] || seg.type) + ': ' + (seg.ratio * 100).toFixed(1) + '%';
        stack.appendChild(part);
      });
      row.appendChild(stack);
      var sub = document.createElement('div');
      sub.className = 'layer-legend';
      p.segs.forEach(function (seg) {
        var item = document.createElement('span');
        item.className = 'layer-legend-item';
        var dot = document.createElement('i');
        dot.className = 'layer-legend-dot';
        dot.style.background = COLORS[seg.type] || '#888';
        item.appendChild(dot);
        item.appendChild(document.createTextNode((LABELS[seg.type] || seg.type) + ' ' + (seg.ratio * 100).toFixed(1) + '%'));
        sub.appendChild(item);
      });
      row.appendChild(sub);
      host.appendChild(row);
    });
    if (!host.children.length) host.textContent = '当前架构未提供可展示的逐层模式。';
  }
  function allocate(model, result, bytesPerParam) {
    var tp = Math.max(1, Number(tpSelect.value));
    var pp = Math.max(1, Number(ppSelect.value));
    var ep = Math.max(1, Number(epSelect.value));
    var layers = countLayers(model);
    var stageCounts = [];
    for (var s = 0; s < pp; s++) stageCounts.push(Math.floor(layers / pp) + (s < layers % pp ? 1 : 0));
    var gpuRows = [];
    var max = 0, sum = 0;
    for (var stage = 0; stage < pp; stage++) {
      var layerRatio = layers > 0 ? stageCounts[stage] / layers : (stage === 0 ? 1 : 0);
      for (var e = 0; e < ep; e++) {
        for (var t = 0; t < tp; t++) {
          var first = stage === 0, last = stage === pp - 1;
          var row = {
            id: 'PP' + stage + '-EP' + e + '-TP' + t, stage: stage,
            attn: result.attnParams * bytesPerParam * layerRatio / tp,
            dense: result.ffnDenseParams * bytesPerParam * layerRatio / tp,
            shared: result.ffnSharedParams * bytesPerParam * layerRatio / tp,
            expert: result.ffnExpertParams * bytesPerParam * layerRatio / (ep * tp),
            embed: 0,
            vision: first ? result.visionParams * bytesPerParam / tp : 0
          };
          var tied = !!((model.weight_fields || {}).tie_word_embeddings);
          if (tied && first) row.embed = result.embedParams * bytesPerParam / tp;
          else if (!tied && (first || last)) row.embed = result.embedParams * bytesPerParam / (2 * tp);
          row.total = row.attn + row.dense + row.shared + row.expert + row.embed + row.vision;
          max = Math.max(max, row.total); sum += row.total;
          gpuRows.push(row);
        }
      }
    }
    return { rows: gpuRows, max: max, avg: gpuRows.length ? sum / gpuRows.length : 0, count: gpuRows.length, stageCounts: stageCounts, tp: tp, pp: pp, ep: ep };
  }
  function renderAllocation(model, result, bytesPerParam) {
    var alloc = allocate(model, result, bytesPerParam);
    $('gpuCountTag').textContent = alloc.count + ' GPUs (TP×PP×EP)';
    $('allocationSummary').innerHTML =
      '<span class="allocation-chip">GPU 总数<strong>' + alloc.count + '</strong></span>' +
      '<span class="allocation-chip">平均单卡<strong>' + gb(alloc.avg) + ' GB</strong></span>' +
      '<span class="allocation-chip">最大单卡<strong>' + gb(alloc.max) + ' GB</strong></span>' +
      '<span class="allocation-chip">PP 层数<strong>' + alloc.stageCounts.join(' / ') + '</strong></span>';
    var tbody = $('gpuRows');
    tbody.innerHTML = '';
    alloc.rows.forEach(function (r) {
      var tr = document.createElement('tr');
      var cells = [
        ['gpu-id', r.id], ['stage-label', 'Stage ' + r.stage],
        ['', gb(r.attn)], ['', gb(r.dense)], ['', gb(r.shared)], ['', gb(r.expert)],
        ['', gb(r.embed)], ['', gb(r.vision)], ['total-cell', gb(r.total) + ' GB']
      ];
      cells.forEach(function (cell) {
        var td = document.createElement('td');
        if (cell[0]) td.className = cell[0];
        td.textContent = cell[1];
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    $('allocationNote').textContent = 'GPU 数量 = TP × PP × EP。表格采用均分估算；Routed Experts 按 EP×TP 切分，其余 Transformer 权重按 TP 切分。当前模型层数为 ' + countLayers(model) + '，各 PP 阶段层数为 ' + alloc.stageCounts.join(' / ') + '。';
  }
  function renderExternalWeightModules(model, result, bytesPerParam) {
    var host = $('engramDetails');
    if (!host) return;
    var modules = externalWeightModules(model, result);
    if (!modules.length) { host.innerHTML = '<div class="composition-empty">当前模型未配置独立外置权重模块。</div>'; return; }
    host.innerHTML = modules.map(function (module) {
      var bytes = externalModuleBytes(module, bytesPerParam);
      var shapes = (module.table_shapes || []).map(function (shape, i) {
        var count = Number(shape.rows || 0) * Number(shape.dim || 0);
        return '<div class="engram-table-row"><span>' + (shape.name || ('Table ' + (i + 1))) + ' · ' + fmt(shape.rows, 0) + ' × ' + fmt(shape.dim, 0) + '</span><strong>' + gb(count * (module.bytes_per_param || bytesPerParam)) + ' GB</strong></div>';
      }).join('');
      var target = module.placement || (module.offload_target === 'host' ? 'CPU RAM / 本地 NVMe' : '外置存储 / 待确认');
      return '<article class="external-weight-module"><div class="engram-kpis">' +
        '<div><span>模块</span><strong>' + (module.name || module.id || 'External weights') + '</strong></div>' +
        '<div><span>参数量</span><strong>' + shortParams(module.params) + '</strong></div>' +
        '<div><span>当前精度估算</span><strong>' + gb(bytes) + ' GB</strong></div>' +
        '<div><span>BF16 / FP16 等效</span><strong>' + gb(module.params * 2) + ' GB</strong></div>' +
      '</div>' + (shapes ? '<div class="engram-table-list">' + shapes + '</div>' : '') +
      '<div class="engram-placement"><strong>放置位置：' + target + '</strong><p>' + (module.note || '该模块独立于 Transformer 逐层权重统计，不计入 GPU Rank 权重分配。实际能否卸载及运行时驻留策略取决于推理后端实现。') + '</p></div></article>';
    }).join('');
  }
  function render() {
    var model = selectedModel();
    if (!model) return;
    currentModel = model;
    updatePrecisionOptions(model, false);
    var bytesPerParam = precisionBytes();
    var result = calcWeight(model, bytesPerParam);
    var totalParams = result.totalParams || 0;
    var modules = externalWeightModules(model, result);
    var externalParams = modules.reduce(function (sum, m) { return sum + m.params; }, 0);
    var externalBytes = modules.reduce(function (sum, m) { return sum + externalModuleBytes(m, bytesPerParam); }, 0);
    var alloc = allocate(model, result, bytesPerParam);
    var gpuCount = alloc.count;
    var totalWeightBytes = result.totalBytes + externalBytes;
    var offloadNames = modules.map(function (m) { return m.name || m.id || 'External module'; }).join('、');
    var categories = categoryValues(result, bytesPerParam);
    $('kpiGrid').innerHTML = '';
    [
      ['总参数量（含外置模块）', shortParams(totalParams + externalParams), fmt(totalParams + externalParams, 0) + ' parameters'],
      ['总权重大小（GPU + CPU）', gb(totalWeightBytes) + ' GB', 'GPU 驻留 ' + gb(result.totalBytes) + ' GB + 外置模块 ' + gb(externalBytes) + ' GB'],
      ['GPU 驻留权重', gb(result.totalBytes) + ' GB', '不含独立外置权重模块'],
      ['GPU 数量', fmt(gpuCount, 0), 'TP ' + tpSelect.value + ' × PP ' + ppSelect.value + ' × EP ' + epSelect.value],
      ['平均单 GPU 权重', gb(alloc.avg) + ' GB', '按 TP × PP × EP 分配'],
      ['最大单 GPU 权重', gb(alloc.max) + ' GB', '考虑 PP 阶段层数差异'],
      ['CPU Offload 模块', gb(externalBytes) + ' GB', modules.length ? offloadNames + ' · 估算容量，需后端支持' : '当前模型未配置外置模块']
    ].forEach(function (item) {
      var card = document.createElement('div');
      card.className = 'structure-kpi';
      card.innerHTML = '<div class="kpi-label"></div><div class="kpi-value"></div><div class="kpi-sub"></div>';
      card.querySelector('.kpi-label').textContent = item[0];
      card.querySelector('.kpi-value').textContent = item[1];
      card.querySelector('.kpi-sub').textContent = item[2];
      $('kpiGrid').appendChild(card);
    });
    $('modelSource').href = model.source_url || '#';
    $('modelSource').textContent = model.source_url ? 'Model config source ↗' : 'No source URL';
    renderArchitecture(model);
    var compositionBytes = categories.reduce(function (sum, x) { return sum + x.bytes; }, 0);
    renderComposition(categories, compositionBytes);
    renderExternalWeightModules(model, result, bytesPerParam);
    renderModelScopeInfo(model, result, bytesPerParam);
    renderPatterns(result.patterns, result.legendTypes);
    renderAllocation(model, result, bytesPerParam);
  }
  modelSelect.addEventListener('change', function () { updatePrecisionOptions(selectedModel(), true); render(); });
  [precisionSelect, tpSelect, ppSelect, epSelect].forEach(function (el) { el.addEventListener('change', render); });
  var themeToggle = $('themeToggle');
  if (themeToggle) {
    themeToggle.addEventListener('click', function () {
      var current = document.documentElement.getAttribute('data-theme');
      var next = current === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('kv-theme', next); } catch (e) {}
    });
  }
  try {
    var stored = localStorage.getItem('kv-theme');
    if (stored === 'dark' || stored === 'light') document.documentElement.setAttribute('data-theme', stored);
  } catch (e) {}
  initSelectors();
  render();
})();