'use strict';

(function () {

  /* ---------- 常量与配置 ---------- */

  var CAMERAS = ['橱窗模特', '挂装正面', '挂装近景', '侧挂区', '叠装中岛', '鞋包配件', '价签近景', '通道与消防', '全景', '未指定'];

  var CAMERA_GUIDE = [
    {
      name: '橱窗模特', brief: '拍完整模特，含底座',
      what: '橱窗内整套着装的模特，画面里要能同时看到上下装、鞋子、模特底座与身后背景。',
      how: '站在橱窗外 2–3 米，镜头与模特胸口齐平，正面平拍；避开玻璃反光，别只拍半身。',
      finds: '上下装是否完整、露脚时鞋是否成双、衣物是否平整、吊牌是否外露、模特与底座是否稳固、橱窗内是否堆放杂物。'
    },
    {
      name: '挂装正面', brief: '一排挂装的正视全貌',
      what: '一整排挂装商品的正视全貌，让挂杆水平充满画面。',
      how: '正对挂杆，距离约 1.5–2 米，手机保持水平，不要斜拍或俯拍，尽量让整排都进画面。',
      finds: '衣架方向／材质／颜色是否一致、间距是否均匀、衣物是否自然垂直、是否大面积空挂、是否按品类与色序分组。'
    },
    {
      name: '挂装近景', brief: '单组 3–5 件的细节',
      what: '单组 3–5 件挂装的近距离细节，衣架钩与衣身都要清楚。',
      how: '靠近到能看清衣架与衣物垂坠状态，保持水平正拍，避免手指或机身遮挡。',
      finds: '衣架方向是否一致、衣物是否自然垂直、是否前后遮挡、吊牌是否外露、同组材质与颜色是否统一。'
    },
    {
      name: '侧挂区', brief: '侧向挂装区整体',
      what: '侧挂杆／侧挂墙的整体视觉，让挂装的层次与间距可见。',
      how: '站在通道一侧，斜 30–45 度拍摄，把整面侧挂拍全，注意别让前景挡住主体。',
      finds: '侧挂间距是否均匀、是否大面积空挂、按品类分组是否清晰、衣物是否相互挤压变形。'
    },
    {
      name: '叠装中岛', brief: '每一堆叠装的件数与对齐',
      what: '叠装中岛的每一堆衣物，能看清堆的件数、前沿与层板边缘。',
      how: '从上向下约 45 度俯拍中岛，让每一堆的侧面与前立面同时可见，别贴在某一堆上拍。',
      finds: '每堆是否 3–6 件、折叠宽度与前沿是否对齐、堆放是否平稳、商品是否落地或悬出层板。'
    },
    {
      name: '鞋包配件', brief: '鞋包配件层板',
      what: '鞋、包、配件的陈列层板，左右两端都要入画面。',
      how: '正对层板平拍，镜头高度略高于层板，让鞋头方向与间距可辨。',
      finds: '鞋是否成双且方向一致、商品是否等距对齐、是否悬出层板、是否遮挡价签。'
    },
    {
      name: '价签近景', brief: '价签特写，文字清晰',
      what: '单个陈列组的价签特写，价签要占画面足够大。',
      how: '靠近拍摄，让价签文字占画面三分之一以上，尽量正对价签、避开反光与手指遮挡。',
      finds: '价签是否缺失、是否直立正向、是否被商品遮挡、文字能否辨认（看不清时只会判「内容无法判断」）。'
    },
    {
      name: '通道与消防', brief: '通道走向 + 消防设备',
      what: '主通道、疏散通道、消防设备（灭火器、消火栓、卷帘门）周边。',
      how: '站在通道口向内拍，让通道纵深与消防设备同时入画面，别只拍地面。',
      finds: '通道与疏散区域是否被占用、消防设备是否被遮挡或围挡、是否有纸箱、补货袋等杂物。'
    },
    {
      name: '全景', brief: '店内整体环境',
      what: '门店整体环境，含货架、层板、地面与纵深。',
      how: '站在入口或对角位置拍摄，尽量拍全店内纵深，光线不足时开灯再拍。',
      finds: '整体整洁度、货架／层板／挂杆是否松脱倾斜、地面是否有商品落地、是否有垃圾与污渍。'
    },
    {
      name: '未指定', brief: '不确定机位时使用',
      what: '确实分不清机位时使用；照片本身清晰、光线充足即可。',
      how: '正常拍摄即可，但请注意：多数检查项需要明确机位才能判定。',
      finds: '不指定机位时可判定的检查项会明显变少，会有更多项进入「无法判断」。'
    }
  ];

  var SEVERITY_CLASS = { '高': 'sev-high', '中': 'sev-mid', '低': 'sev-low' };
  var SEVERITY_TAG_CLASS = { '高': 'sev-tag-high', '中': 'sev-tag-mid', '低': 'sev-tag-low' };
  var SEVERITY_ORDER = { '高': 0, '中': 1, '低': 2 };
  var RESULT_CLASS = { '合规': 'conclusion-ok', '不合规': 'conclusion-bad', '无法判断': 'conclusion-unknown' };
  var TILE_CLASS = { ok: 'tile-ok', warn: 'tile-warn', fail: 'tile-fail' };
  var TILE_TEXT = { ok: '正常', warn: '警告', fail: '不达标' };
  var QUALITY_BADGE = { ok: 'q-ok', warn: 'q-warn', fail: 'q-fail' };
  var QUALITY_TEXT = { ok: '质量正常', warn: '质量警告', fail: '质量不达标' };

  var MAX_PHOTOS = 12;
  var MAX_BYTES = 8 * 1024 * 1024;
  var TILE_COLS = 6;
  var TILE_ROWS = 4;
  var DEFAULT_DISCLAIMER = '本结论由 AI 辅助生成，不直接作为奖惩依据；高严重度项须人工确认。';
  var DEMO_LOCAL_PHOTOS = ['../../.research/store1.jpg', '../../.research/store2.jpg', '../../.research/store3.jpg', '../../.research/store4.jpg'];

  var API = {
    health: '/api/health',
    inspect: '/api/inspect',
    reportHtml: function (id) { return '/api/inspections/' + encodeURIComponent(id) + '/report.html'; },
    media: function (inspectionId, filename) {
      return '/media/' + encodeURIComponent(inspectionId) + '/' + encodeURIComponent(filename);
    },
    inspections: function (limit) { return '/api/inspections?limit=' + encodeURIComponent(limit || 50); },
    compare: function (beforeId, afterId) {
      return '/api/inspections/' + encodeURIComponent(beforeId) + '/compare/' + encodeURIComponent(afterId);
    }
  };

  /* ---------- 角色视图（P1：门店端 / 督导端） ---------- */

  var ROLE_INTRO = '这是本次陈列检查的结果：下面列出需要您整改的问题、对应的检查标准，' +
    '以及需要补拍的照片。按提示整改并重拍后重新提交即可。';
  var P2_NOTICE = '该动作需后端工单状态支持（P2，需业务输入）。' +
    '本期只做界面占位：不会改动这份结论，也不会写回任何数据。';
  var REVIEW_LABEL = { confirm: '确认问题', reject: '驳回（选原因）' };

  // compare 的状态枚举 → 中文（前端只做翻译，不做判定）
  var STATE_CN = {
    finding: '问题',
    suspect: '疑似',
    clear: '无问题',
    cannot_retake: '判不了（需补拍）',
    cannot_human: '判不了（需人工）',
    not_covered: '本轮未覆盖'
  };

  var COMPARE_GROUPS = [
    { key: 'resolved', label: '已整改', tone: 'ok',
      hint: '前一轮判为问题、复拍未再报出该问题。机位对不上时不会算作已整改。' },
    { key: 'still_open', label: '未整改', tone: 'bad',
      hint: '复拍仍报出同一问题（未整改或复发）；逾期项标红并显示逾期天数。' },
    { key: 'newly_judged', label: '补拍后新可判', tone: 'info',
      hint: '前一轮因照片问题／需人工而判不了，补拍后终于给出确定结论。' },
    { key: 'new_issues', label: '新增问题', tone: 'bad',
      hint: '上一轮未见、本轮新报出的问题。' },
    { key: 'still_unknown', label: '仍判不了', tone: 'unknown',
      hint: '复拍后仍然判不了（照片问题需继续补拍，或仍需人工确认）。' },
    { key: 'suspect_involved', label: '疑似（未确认，不计入）', tone: 'unknown',
      hint: '任一环节为疑似即归此类：督导确认前不算门店问题，也不进整改率分母。' },
    { key: 'not_comparable', label: '不可比', tone: 'unknown',
      hint: '机位对不上、规则不在当前规则库、或判定表未覆盖的组合；不计入整改率。' }
  ];

  var state = {
    slots: [], report: null, demo: false, submitting: false, uid: 0, tick: null, t0: 0,
    role: '',
    compare: { watching: null, items: [], selected: '', data: null, status: 'idle', error: '' }
  };
  var el = {};

  /* ---------- 渲染工具（容错：任何字段缺失都不抛异常） ---------- */

  function arr(v) { return Array.isArray(v) ? v : []; }

  function txt(v, fallback) {
    if (v === null || v === undefined) return fallback === undefined ? '—' : fallback;
    var s = String(v);
    if (!s.trim()) return fallback === undefined ? '—' : fallback;
    return s;
  }

  function num(v) {
    // null / 空串一律视为"没有这个数"，不能落到 Number(null)=0（否则 null 率会显示成 0%）
    if (v === null || v === undefined || v === '') return null;
    var n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function esc(v) {
    return String(v === null || v === undefined ? '' : v)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function safeUrl(u) {
    var s = String(u === null || u === undefined ? '' : u).trim();
    if (!s) return '';
    if (/^\/(?!\/)/.test(s)) return s;
    if (/^\.{1,2}\//.test(s)) return s;
    if (/^https?:\/\//i.test(s)) return s;
    if (/^data:image\//i.test(s)) return s;
    return '';
  }

  function fmtSize(bytes) {
    var n = num(bytes);
    if (n === null) return '大小未知';
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + ' KB';
    return (n / 1024 / 1024).toFixed(1) + ' MB';
  }

  function fmtDateTime(v) {
    var s = txt(v, '');
    if (!s) return '未提供';
    return s.replace('T', ' ').replace(/([+-]\d\d:?\d\d|Z)$/, '');
  }

  function aspectOf(size) {
    var a = arr(size).map(Number);
    if (a.length >= 2 && a[0] > 0 && a[1] > 0) return a[0] + ' / ' + a[1];
    return '3 / 2';
  }

  function sizeText(size) {
    var a = arr(size).map(Number);
    if (a.length >= 2 && a[0] > 0 && a[1] > 0) return Math.round(a[0]) + ' × ' + Math.round(a[1]);
    return '';
  }

  function bboxStyle(bbox, size) {
    var b = arr(bbox).map(Number);
    var s = arr(size).map(Number);
    if (b.length < 4 || s.length < 2) return '';
    if (!b.slice(0, 4).concat(s.slice(0, 2)).every(Number.isFinite)) return '';
    if (s[0] <= 0 || s[1] <= 0) return '';
    var clamp = function (v) { return Math.max(0, Math.min(100, v)); };
    return 'left:' + clamp(b[0] / s[0] * 100).toFixed(2) + '%;top:' + clamp(b[1] / s[1] * 100).toFixed(2) +
      '%;width:' + clamp(b[2] / s[0] * 100).toFixed(2) + '%;height:' + clamp(b[3] / s[1] * 100).toFixed(2) + '%;';
  }

  function regionText(camera, region) {
    var c = txt(camera, '');
    var rg = txt(region, '');
    if (c && rg) return rg.indexOf(c) === 0 ? rg : c + ' · ' + rg;
    return rg || c || '未标注区域';
  }

  // quality_gate 的 tile.key 是 0 基（r0c0…r3c5，见《模块接口与实现约定》§5），
  // 而 CSS 网格线从 1 开始，故行列各 +1。key 缺失、格式不符或超出 6×4 网格时返回空串，
  // 由网格自动流按 DOM（索引）顺序排布，不抛异常。
  function tilePlacement(key) {
    var m = /^r(\d+)c(\d+)$/i.exec(txt(key, ''));
    if (!m) return '';
    var row = Number(m[1]) + 1;
    var col = Number(m[2]) + 1;
    if (!(row >= 1 && row <= TILE_ROWS && col >= 1 && col <= TILE_COLS)) return '';
    return ' style="grid-row:' + row + ';grid-column:' + col + '"';
  }

  function providerText(p) {
    var v = txt(p, '');
    if (v === 'mock') return '演示模式（未接入视觉模型）';
    if (v === 'openai_compat') return '视觉模型 openai_compat';
    return v || '未提供';
  }

  function placeholderUri(label, aspect) {
    var w = 1600, h = 1067;
    var m = /^(\d+)\s*\/\s*(\d+)$/.exec(String(aspect || ''));
    if (m) {
      w = Math.min(2400, Math.max(320, Number(m[1]) || 1600));
      h = Math.min(2400, Math.max(240, Number(m[2]) || 1067));
    }
    var parts = [];
    parts.push('<rect width="' + w + '" height="' + h + '" fill="#eef1f4"/>');
    parts.push('<rect x="0" y="0" width="' + w + '" height="' + (h * 0.66).toFixed(0) + '" fill="#e3e7eb"/>');
    parts.push('<rect x="0" y="' + (h * 0.66).toFixed(0) + '" width="' + w + '" height="' + (h * 0.34).toFixed(0) + '" fill="#d7dce1"/>');
    var shelves = ['#c9d0d7', '#cdd4da', '#c5cdd4'];
    for (var row = 0; row < 3; row++) {
      var y = 0.16 + row * 0.16;
      parts.push('<rect x="' + (w * 0.05).toFixed(0) + '" y="' + (h * y).toFixed(0) + '" width="' + (w * 0.9).toFixed(0) +
        '" height="' + (h * 0.012).toFixed(0) + '" fill="#b3bbc3"/>');
      for (var col = 0; col < 5; col++) {
        var x = 0.09 + col * 0.172;
        var hh = 0.05 + ((row + col) % 3) * 0.012;
        parts.push('<rect x="' + (w * x).toFixed(0) + '" y="' + (h * (y - hh)).toFixed(0) + '" width="' + (w * 0.12).toFixed(0) +
          '" height="' + (h * hh).toFixed(0) + '" rx="' + (h * 0.006).toFixed(0) + '" fill="' + shelves[(row + col) % 3] + '"/>');
      }
    }
    parts.push('<text x="' + (w * 0.5).toFixed(0) + '" y="' + (h * 0.52).toFixed(0) +
      '" text-anchor="middle" font-family="sans-serif" font-size="' + Math.round(h * 0.045) +
      '" fill="#8b9299">示例占位图</text>');
    parts.push('<rect x="0" y="' + (h * 0.885).toFixed(0) + '" width="' + w + '" height="' + (h * 0.115).toFixed(0) + '" fill="rgba(32,33,36,.66)"/>');
    parts.push('<text x="' + (w * 0.03).toFixed(0) + '" y="' + (h * 0.955).toFixed(0) +
      '" font-family="sans-serif" font-size="' + Math.round(h * 0.045) + '" fill="#ffffff">' +
      esc(label || '图片暂不可用') + '</text>');
    return 'data:image/svg+xml;charset=utf-8,' +
      encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + w + ' ' + h + '">' + parts.join('') + '</svg>');
  }

  function imgHtml(src, opts) {
    var o = opts || {};
    var primary = safeUrl(src);
    var chain = arr(o.chain).map(safeUrl).filter(Boolean);
    var aspect = aspectOf(o.size);
    var alt = esc(o.alt || '照片');
    if (!primary && !chain.length) {
      return '<img alt="' + alt + '" src="' + esc(placeholderUri(o.fallbackLabel, aspect)) + '" />';
    }
    if (!primary) primary = chain.shift();
    return '<img alt="' + alt + '" src="' + esc(primary) + '"' +
      (chain.length ? ' data-chain="' + esc(JSON.stringify(chain)) + '"' : '') +
      ' data-fallback-label="' + esc(o.fallbackLabel || '图片暂不可用') + '"' +
      ' data-aspect="' + esc(aspect) + '" loading="lazy" decoding="async" />';
  }

  function bindImageFallback(root) {
    Array.prototype.forEach.call(root.querySelectorAll('img[data-chain]'), function (img) {
      if (img.dataset.bound === '1') return;
      img.dataset.bound = '1';
      var chain = [];
      try { chain = JSON.parse(img.getAttribute('data-chain') || '[]'); } catch (e) { chain = []; }
      if (!Array.isArray(chain)) chain = [];
      img.addEventListener('error', function () {
        var next = chain.shift();
        if (next) {
          img.setAttribute('data-chain', JSON.stringify(chain));
          img.src = next;
          return;
        }
        img.removeAttribute('data-chain');
        img.src = placeholderUri(img.dataset.fallbackLabel, img.dataset.aspect);
      });
    });
  }

  /* ---------- 视图切换 ---------- */

  function showView(name) {
    el.viewUpload.hidden = name !== 'upload';
    el.viewResult.hidden = name !== 'result';
    try { window.scrollTo(0, 0); } catch (e) { /* 忽略 */ }
  }

  function showBanner(on) {
    el.demoBanner.hidden = !on;
  }

  function showBootError(msg) {
    el.bootError.textContent = txt(msg, '页面出现异常');
    el.bootError.hidden = false;
  }

  function showUploadErrors(list) {
    var items = arr(list).filter(Boolean);
    if (!items.length) {
      el.uploadErrors.hidden = true;
      el.uploadErrors.innerHTML = '';
      return;
    }
    el.uploadErrors.hidden = false;
    el.uploadErrors.innerHTML = '<strong>请先处理以下问题</strong><ul>' +
      items.map(function (m) { return '<li>' + esc(m) + '</li>'; }).join('') + '</ul>';
  }

  function showSubmitError(msg) {
    el.submitError.hidden = false;
    el.submitError.innerHTML = '<strong>提交失败</strong>' + esc(msg);
  }

  function clearSubmitError() {
    el.submitError.hidden = true;
    el.submitError.innerHTML = '';
  }

  function showBusy(msg) {
    var node = document.getElementById('busy-bar');
    if (!node) {
      node = document.createElement('p');
      node.id = 'busy-bar';
      node.className = 'submit-status busy-bar';
      node.setAttribute('role', 'status');
      node.innerHTML = '<span class="spinner" aria-hidden="true"></span><span class="busy-text"></span>';
      document.body.appendChild(node);
    }
    node.querySelector('.busy-text').textContent = txt(msg, '处理中…');
    node.hidden = false;
  }

  function hideBusy() {
    var node = document.getElementById('busy-bar');
    if (node) node.hidden = true;
  }

  /* ---------- 角色切换（?role=store | ?role=supervisor，可与 ?inspection= 组合） ---------- */

  function normalizeRole(role) {
    return (role === 'store' || role === 'supervisor') ? role : '';
  }

  function currentQuery(overrides) {
    var params = new URLSearchParams(window.location.search);
    Object.keys(overrides || {}).forEach(function (key) {
      var value = overrides[key];
      if (value === null || value === undefined || value === '') params.delete(key);
      else params.set(key, value);
    });
    var query = params.toString();
    return query ? '?' + query : '';
  }

  function syncRoleLinks() {
    Array.prototype.forEach.call(document.querySelectorAll('#role-switch .role-link'), function (link) {
      var role = normalizeRole(link.getAttribute('data-role'));
      link.setAttribute('href', currentQuery({ role: role }) || window.location.pathname);
      link.classList.toggle('is-active', role === state.role);
      if (role === state.role) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    });
    el.btnDemo.hidden = state.role === 'store';
    el.roleIntro.hidden = state.role !== 'store';
    el.roleIntro.textContent = state.role === 'store' ? ROLE_INTRO : '';
  }

  function setRole(role, opts) {
    state.role = normalizeRole(role);
    document.body.classList.toggle('role-store', state.role === 'store');
    document.body.classList.toggle('role-supervisor', state.role === 'supervisor');
    if (!(opts && opts.skipUrl)) {
      try { history.replaceState(null, '', currentQuery({ role: state.role }) || window.location.pathname); } catch (e) { /* 忽略 */ }
    }
    syncRoleLinks();
    if (!(opts && opts.skipRender) && state.report) {
      try {
        renderReport(state.report);
      } catch (err) {
        if (window.console) window.console.error(err);
        showBootError('切换角色后重新渲染出现异常：' + ((err && err.message) || '未知错误'));
      }
    }
  }

  function openModal(title, text) {
    el.modalTitle.textContent = txt(title, '提示');
    el.modalText.textContent = txt(text, '');
    el.modal.hidden = false;
    el.modalClose.focus();
  }

  function closeModal() {
    el.modal.hidden = true;
  }

  /* ---------- 视图 A：拍摄引导 / 上传 ---------- */

  function renderGuide() {
    el.cameraGuide.innerHTML = CAMERA_GUIDE.map(function (g) {
      return '<details class="guide-item">' +
        '<summary><span class="guide-name">' + esc(g.name) + '</span><span class="guide-brief">' + esc(g.brief) + '</span></summary>' +
        '<dl class="guide-body">' +
        '<div class="guide-row"><dt>拍什么</dt><dd>' + esc(g.what) + '</dd></div>' +
        '<div class="guide-row"><dt>怎么拍</dt><dd>' + esc(g.how) + '</dd></div>' +
        '<div class="guide-row"><dt>能查出什么</dt><dd>' + esc(g.finds) + '</dd></div>' +
        '</dl></details>';
    }).join('');
  }

  function renderSlots() {
    el.photoCounter.textContent = state.slots.length + ' / ' + MAX_PHOTOS;
    el.slotList.innerHTML = state.slots.map(function (slot, i) {
      return '<li class="slot' + (slot.error ? ' is-invalid' : '') + '" data-slot="' + esc(slot.id) + '">' +
        '<div class="slot-thumb"><img src="' + esc(slot.url) + '" alt="' + esc(slot.name) + ' 缩略图" /></div>' +
        '<div class="slot-body">' +
        '<div class="slot-head">' +
        '<span class="slot-name">' + esc(slot.name) + '</span>' +
        '<button type="button" class="btn btn-icon" data-remove="' + esc(slot.id) + '" title="删除这张照片" aria-label="删除 ' + esc(slot.name) + '">×</button>' +
        '</div>' +
        '<span class="slot-meta">第 ' + (i + 1) + ' 张 · ' + esc(fmtSize(slot.size)) + '</span>' +
        '<div class="slot-row">' +
        '<label class="visually-hidden" for="camera-' + esc(slot.id) + '">这张照片的机位</label>' +
        '<select class="select" id="camera-' + esc(slot.id) + '" data-camera="' + esc(slot.id) + '">' +
        CAMERAS.map(function (c) {
          return '<option value="' + esc(c) + '"' + (c === slot.camera ? ' selected' : '') + '>机位：' + esc(c) + '</option>';
        }).join('') +
        '</select>' +
        '</div>' +
        (slot.error ? '<p class="slot-error">' + esc(slot.error) + '</p>' : '') +
        '</div></li>';
    }).join('');
  }

  function addFiles(fileList) {
    var files = Array.prototype.slice.call(fileList || []);
    var problems = [];
    files.forEach(function (file) {
      if (!file || !file.name) return;
      if (state.slots.length >= MAX_PHOTOS) {
        problems.push('最多 ' + MAX_PHOTOS + ' 张照片，「' + file.name + '」未添加');
        return;
      }
      var isImage = /^image\//.test(file.type || '') || /\.(jpe?g|png|webp|bmp|gif|heic|heif)$/i.test(file.name);
      if (!isImage) {
        problems.push('「' + file.name + '」不是图片文件，已跳过');
        return;
      }
      if (file.size > MAX_BYTES) {
        problems.push('「' + file.name + '」' + fmtSize(file.size) + ' 超过单张 8MB 上限，已跳过');
        return;
      }
      state.uid += 1;
      state.slots.push({
        id: 'slot-' + state.uid,
        file: file,
        name: file.name,
        size: file.size,
        camera: '未指定',
        url: URL.createObjectURL(file),
        error: ''
      });
    });
    if (state.slots.length >= MAX_PHOTOS && files.length) {
      problems.push('已达到 ' + MAX_PHOTOS + ' 张上限，如需添加请先删除已有照片');
    }
    renderSlots();
    showUploadErrors(problems);
  }

  function removeSlot(id) {
    var idx = state.slots.findIndex(function (s) { return s.id === id; });
    if (idx < 0) return;
    var slot = state.slots[idx];
    try { URL.revokeObjectURL(slot.url); } catch (e) { /* 忽略 */ }
    state.slots.splice(idx, 1);
    renderSlots();
    showUploadErrors([]);
  }

  function setSubmitting(on) {
    state.submitting = !!on;
    el.btnSubmit.disabled = !!on;
    el.btnSubmit.textContent = on ? '正在提交…' : '提交检查';
    el.submitStatus.hidden = !on;
    if (on) {
      state.t0 = Date.now();
      tickStatus();
      state.tick = window.setInterval(tickStatus, 1000);
    } else if (state.tick) {
      window.clearInterval(state.tick);
      state.tick = null;
      el.submitStatusText.textContent = '正在识别…';
    }
  }

  function tickStatus() {
    var sec = Math.round((Date.now() - state.t0) / 1000);
    el.submitStatusText.textContent = sec < 3
      ? '正在识别…'
      : '正在识别…（已用 ' + sec + ' 秒，共 ' + state.slots.length + ' 张照片）';
  }

  function readBase64(file) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onload = function () {
        var raw = String(reader.result || '');
        var comma = raw.indexOf(',');
        resolve(comma >= 0 ? raw.slice(comma + 1) : raw);
      };
      reader.onerror = function () { reject(new Error('读取文件失败')); };
      reader.readAsDataURL(file);
    });
  }

  function errorMessage(res) {
    return res.text().then(function (raw) {
      if (raw) {
        try {
          var j = JSON.parse(raw);
          var d = j && j.detail;
          if (typeof d === 'string' && d) return d;
          if (d && typeof d === 'object') {
            return [
              d.code ? '【' + d.code + '】' : '',
              d.message || '后端未提供错误说明',
              d.field ? '（字段：' + d.field + '）' : ''
            ].join('');
          }
          if (j && typeof j.message === 'string' && j.message) return j.message;
        } catch (e) {
          return '后端返回 HTTP ' + res.status + '：' + raw.replace(/\s+/g, ' ').slice(0, 200);
        }
      }
      return '后端返回 HTTP ' + res.status;
    }).catch(function () {
      return '后端返回 HTTP ' + res.status;
    });
  }

  function submit() {
    if (state.submitting) return;
    clearSubmitError();
    var storeId = (el.storeId.value || '').trim();
    var storeName = (el.storeName.value || '').trim();
    var problems = [];
    el.storeId.classList.toggle('is-invalid', !storeId);
    if (!storeId) problems.push('请填写门店 ID');
    if (!state.slots.length) problems.push('请至少添加 1 张照片');
    if (state.slots.some(function (s) { return !!s.error; })) problems.push('有照片未通过校验，请先删除或替换');
    if (problems.length) {
      showUploadErrors(problems);
      window.scrollTo(0, 0);
      return;
    }
    showUploadErrors([]);
    setSubmitting(true);

    var photos = [];
    var chain = Promise.resolve();
    state.slots.forEach(function (slot) {
      chain = chain.then(function () {
        return readBase64(slot.file).then(function (data) {
          photos.push({ filename: slot.name, camera: slot.camera || '未指定', data_base64: data });
        });
      });
    });

    chain
      .then(function () {
        var payload = { store_id: storeId, store_name: storeName, photos: photos };
        return fetch(API.inspect, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
          body: JSON.stringify(payload)
        });
      })
      .then(function (res) {
        if (!res.ok) return errorMessage(res).then(function (msg) { throw new Error(msg); });
        return res.json();
      })
      .then(function (report) {
        setSubmitting(false);
        openReport(report);
      })
      .catch(function (err) {
        setSubmitting(false);
        var msg = (err && err.message) ? err.message : '未知错误';
        if (err instanceof TypeError) msg = '无法连接后端服务（' + API.inspect + '）。请确认服务已启动；若只想看界面，可点右上角「演示数据」离线查看。';
        showSubmitError(msg);
      });
  }

  /* ---------- 视图 B：结果 ---------- */

  function openReport(report) {
    state.report = (report && typeof report === 'object') ? report : {};
    try {
      renderReport(state.report);
    } catch (err) {
      if (window.console) window.console.error(err);
      showBootError('报告渲染过程中出现异常，以下为已能显示的内容：' + ((err && err.message) || '未知错误'));
    }
    showView('result');
  }

  function renderReport(r) {
    var photos = arr(r.photos);
    var ctx = {
      report: r,
      photos: photos,
      demo: state.demo,
      photoById: new Map()
    };
    photos.forEach(function (p) { if (p && p.id !== undefined && p.id !== null) ctx.photoById.set(String(p.id), p); });

    if (txt(r.provider, '') === 'mock') showBanner(true);

    renderSubmitNotice(r);
    renderHead(ctx);
    renderConclusion(ctx);
    renderIssueSection(ctx, 'findings');
    renderIssueSection(ctx, 'suspects');
    renderSuspectReview(ctx);
    renderCannotJudge(ctx);
    renderQuality(ctx);
    renderDisclaimer(ctx);
    syncActions();
    syncRoleLinks();
    ensureCompare(ctx);
    bindImageFallback(el.viewResult);
  }

  /* F11：提交元信息提示条（幂等复用 / 疑似复用旧图或跨店照片） */

  function renderSubmitNotice(r) {
    var dup = txt(r.duplicate_of, '');
    var reuse = txt(r.photo_reuse_of, '');
    if (!dup && !reuse) {
      el.submitNotice.hidden = true;
      el.submitNotice.className = 'submit-notice';
      el.submitNotice.innerHTML = '';
      return;
    }
    el.submitNotice.hidden = false;
    if (dup) {
      el.submitNotice.className = 'submit-notice notice-muted';
      el.submitNotice.innerHTML = '<b>重复提交</b>本次提交与 ' + esc(dup) +
        ' 内容相同，已复用该记录，未重复消耗模型调用。';
    } else {
      el.submitNotice.className = 'submit-notice notice-warn';
      el.submitNotice.innerHTML = '<b>疑似复用照片</b>本批照片与 ' + esc(reuse) +
        ' 完全相同：疑似复用旧图或跨店复用照片，请督导核实。';
    }
  }

  function renderHead(ctx) {
    var r = ctx.report;
    var rows = [
      ['门店', [txt(r.store_id, ''), txt(r.store_name, '')].filter(Boolean).join(' · ') || '未提供'],
      ['提交时间', fmtDateTime(r.submitted_at)],
      ['报告号', txt(r.inspection_id, '未提供')],
      ['判定来源', providerText(r.provider)],
      ['规则版本', txt(r.rules_version, '未提供')],
      ['引擎版本', txt(r.engine_version, '未提供')]
    ];
    el.resultHead.innerHTML = rows.map(function (row) {
      return '<div class="head-row"><span class="head-key">' + esc(row[0]) + '</span>' +
        '<span class="head-val">' + esc(row[1]) + '</span></div>';
    }).join('');
  }

  function renderConclusion(ctx) {
    var r = ctx.report;
    var result = txt(r.result, '');
    var cls = RESULT_CLASS[result] || 'conclusion-unknown';
    var verdict = result || '未给出结论';
    var suff = num(r.evidence_sufficiency);
    var suffPct = suff === null ? null : Math.round(Math.max(0, Math.min(1, suff)) * 100);
    var summary = (r.summary && typeof r.summary === 'object') ? r.summary : {};
    var cells = [
      ['高', 'high', 'sev-high-text'],
      ['中', 'medium', 'sev-mid-text'],
      ['低', 'low', 'sev-low-text'],
      ['疑似', 'suspects', 'cannot-text'],
      ['无法判断', 'cannot_judge', 'cannot-text']
    ];
    if (state.role === 'store') cells = cells.filter(function (c) { return c[1] !== 'suspects'; });
    var judged = num(summary.judged_rules);
    var total = num(summary.total_rules);

    el.resultConclusion.innerHTML =
      '<article class="conclusion ' + cls + '">' +
      '<div class="verdict-row"><span class="verdict">' + esc(verdict) + '</span>' +
      '<span class="verdict-tag">是否合规</span></div>' +
      '<p class="result-reason">' + esc(txt(r.result_reason, '后端未提供结论说明')) + '</p>' +
      '<div class="sufficiency">' +
      '<div class="sufficiency-head">' +
      '<span class="sufficiency-label">证据充分度</span>' +
      '<span class="sufficiency-value">' + (suffPct === null ? '未提供' : suffPct + '%') + '</span>' +
      (judged !== null || total !== null
        ? '<span class="sufficiency-hint">已判 ' + (judged === null ? '—' : judged) + ' 项 / 规则库 ' + (total === null ? '—' : total) + ' 项</span>'
        : '') +
      '</div>' +
      '<div class="sufficiency-bar"><i style="width:' + (suffPct === null ? 0 : suffPct) + '%"></i></div>' +
      '</div>' +
      '<ul class="summary-grid">' +
      cells.map(function (c) {
        var v = num(summary[c[1]]);
        return '<li><span class="summary-num ' + c[2] + '">' + (v === null ? '—' : v) + '</span>' +
          '<span class="summary-label">' + esc(c[0]) + '</span></li>';
      }).join('') +
      '</ul></article>';
  }

  function photoOriginalUrl(report, photo) {
    if (report && report.inspection_id && photo && photo.filename) {
      return safeUrl(API.media(report.inspection_id, photo.filename));
    }
    return safeUrl(photo && photo.quality && photo.quality.annotated_url);
  }

  function demoChainFor(ctx, photo) {
    if (!ctx.demo || !photo) return [];
    var target = photo;
    if (photo.duplicate_of !== null && photo.duplicate_of !== undefined) {
      var dup = ctx.photoById.get(String(photo.duplicate_of));
      if (dup) target = dup;
    }
    var idx = ctx.photos.indexOf(target);
    if (idx < 0) idx = 0;
    var local = DEMO_LOCAL_PHOTOS[idx % DEMO_LOCAL_PHOTOS.length];
    return local ? [local] : [];
  }

  function evidenceBlock(ctx, item) {
    var photo = ctx.photoById.get(String(item && item.photo_id)) || null;
    var crop = safeUrl(item && item.evidence_url);
    var orig = photoOriginalUrl(ctx.report, photo);
    var chain = demoChainFor(ctx, photo);
    var aspect = aspectOf(photo && photo.size);
    var box = bboxStyle(item && item.bbox, photo && photo.size);
    var cropAlt = '证据裁剪图：' + txt(item && item.title, '问题证据');

    return '<div class="evidence">' +
      '<figure><div class="evidence-frame">' +
      imgHtml(crop, { alt: cropAlt, chain: chain, size: photo && photo.size, fallbackLabel: '证据裁剪图（后端媒体不可用）' }) +
      '</div><figcaption>证据裁剪图</figcaption></figure>' +
      '<figure><div class="evidence-frame" style="aspect-ratio:' + esc(aspect) + '">' +
      imgHtml(orig, { alt: '原图定位：' + txt(item && item.region, '问题位置'), chain: chain, size: photo && photo.size, fallbackLabel: '原图（后端媒体不可用）' }) +
      (box ? '<span class="bbox" style="' + box + '"></span>' : '') +
      '</div><figcaption>原图定位' + (box ? '（红框为问题区域）' : '（缺少 bbox，无法标注）') + '</figcaption></figure>' +
      '</div>';
  }

  function issueCard(ctx, item, kind) {
    var o = (item && typeof item === 'object') ? item : {};
    var sev = txt(o.severity, '');
    var sevCls = SEVERITY_CLASS[sev] || 'sev-unknown';
    var tagCls = SEVERITY_TAG_CLASS[sev] || 'sev-tag-unknown';
    var region = regionText(o.camera, o.region);
    var conf = num(o.confidence);
    var photo = ctx.photoById.get(String(o.photo_id)) || null;
    var photoName = photo ? txt(photo.filename, txt(photo.id, '未命名')) : '';

    var meta = [];
    meta.push('<div class="meta-item"><span class="meta-key">对应标准</span><span class="meta-val">' +
      esc(txt(o.standard, '后端未提供标准原文')) +
      (o.rule_id ? '<span class="rule-id">' + esc(o.rule_id) + '</span>' : '') +
      '</span></div>');
    if (o.source && state.role !== 'store') {
      meta.push('<div class="meta-item"><span class="meta-key">标准溯源</span><span class="meta-val">' + esc(o.source) + '</span></div>');
    }
    meta.push('<div class="meta-item"><span class="meta-key">问题区域</span><span class="meta-val">' +
      esc(region) +
      (photoName ? '（照片 ' + esc(photoName) + '）' : '') +
      '</span></div>');
    meta.push('<div class="meta-item"><span class="meta-key">整改建议</span><span class="meta-val remediation">' +
      esc(txt(o.remediation, '后端未提供整改建议')) + '</span></div>');
    meta.push('<div class="meta-item"><span class="meta-key">建议期限</span><span class="meta-val">' +
      esc(txt(o.suggested_deadline, '后端未给出期限')) + '</span></div>');
    if ((conf !== null || o.method) && state.role !== 'store') {
      meta.push('<div class="meta-item"><span class="meta-key">判定依据</span><span class="meta-val">' +
        [conf !== null ? '置信度 ' + Math.round(conf * 100) + '%' : '', o.method ? '方式 ' + esc(o.method) : '']
          .filter(Boolean).join(' · ') + '</span></div>');
    }

    var review = '';
    if (kind === 'suspect' && state.role === 'supervisor') {
      review = '<div class="review-actions">' +
        '<button type="button" class="btn btn-sm" data-review="confirm" data-rule="' + esc(txt(o.rule_id, '')) + '">' +
        esc(REVIEW_LABEL.confirm) + '</button>' +
        '<button type="button" class="btn btn-sm" data-review="reject" data-rule="' + esc(txt(o.rule_id, '')) + '">' +
        esc(REVIEW_LABEL.reject) + '</button>' +
        '<span class="review-hint">处置需后端工单支持，本期为界面占位</span>' +
        '</div>';
    }

    return '<article class="issue-card ' + sevCls + (kind === 'suspect' ? ' is-suspect' : '') + '">' +
      '<div class="issue-head">' +
      '<span class="sev-tag ' + tagCls + '">' + esc(sev || '严重度未标注') + '</span>' +
      (o.category ? '<span class="badge badge-cat">' + esc(o.category) + '</span>' : '') +
      (kind === 'suspect' ? '<span class="badge badge-suspect">待督导确认</span>' : '') +
      (o.requires_human === true ? '<span class="badge badge-human">需人工确认</span>' : '') +
      '<h3 class="issue-title">' + esc(txt(o.title, '未命名检查项')) + '</h3>' +
      '</div>' +
      '<p class="issue-issue">' + esc(txt(o.issue, '后端未提供问题描述')) + '</p>' +
      evidenceBlock(ctx, o) +
      '<div class="meta-list">' + meta.join('') + '</div>' +
      review +
      '</article>';
  }

  function renderSuspectReview(ctx) {
    var list = arr(ctx.report.suspects);
    if (state.role !== 'supervisor') {
      el.suspectReview.hidden = true;
      el.suspectReview.textContent = '';
      return;
    }
    el.suspectReview.hidden = false;
    el.suspectReview.textContent = list.length
      ? '待督导确认 ' + list.length + ' 条，确认前不计入门店问题（也不进整改率分母）。'
      : '本批次没有疑似项，无需复核。';
  }

  function renderIssueSection(ctx, key) {
    var isFindings = key === 'findings';
    var list = arr(ctx.report[key]);
    var section = isFindings ? el.secFindings : el.secSuspects;
    var container = isFindings ? el.listFindings : el.listSuspects;
    var counter = isFindings ? el.countFindings : el.countSuspects;

    // 门店端不显示疑似：督导确认前不算门店问题（F10「疑似不计分」）
    if (!isFindings && state.role === 'store') {
      section.hidden = true;
      container.innerHTML = '';
      return;
    }

    if (!list.length) {
      container.innerHTML = '';
      if (!isFindings) {
        section.hidden = true;
        return;
      }
      section.hidden = false;
      counter.textContent = '0 条';
      container.innerHTML = '<p class="empty">本批次未判定出问题项。这不代表门店完全合规，请结合下方「无法判断」与「照片质量」一起看。</p>';
      return;
    }

    section.hidden = false;
    counter.textContent = list.length + ' 条';
    var sorted = list.slice().sort(function (a, b) {
      var oa = SEVERITY_ORDER[a && a.severity];
      var ob = SEVERITY_ORDER[b && b.severity];
      return (oa === undefined ? 9 : oa) - (ob === undefined ? 9 : ob);
    });
    container.innerHTML = sorted.map(function (item) {
      return issueCard(ctx, item, isFindings ? 'finding' : 'suspect');
    }).join('');
  }

  function cannotCard(ctx, item, action) {
    var o = (item && typeof item === 'object') ? item : {};
    var photo = ctx.photoById.get(String(o.photo_id)) || null;
    var where = [];
    if (o.camera) where.push('机位：' + o.camera);
    if (photo) where.push('照片：' + txt(photo.filename, txt(photo.id, '')));
    var hint = action === 'retake'
      ? (where.length ? where.join(' · ') + ' · 按上述指引补拍后可重新提交' : '按上述指引补拍对应机位后重新提交')
      : (where.length ? where.join(' · ') + ' · 请现场核实' : '需由督导或门店现场确认');

    return '<article class="cannot-card">' +
      '<div class="cannot-head">' +
      (o.reason_type ? '<span class="type-tag">' + esc(o.reason_type) + '</span>' : '') +
      (o.rule_id ? '<span class="rule-id">' + esc(o.rule_id) + '</span>' : '') +
      (o.category ? '<span class="badge badge-cat">' + esc(o.category) + '</span>' : '') +
      '<span class="cannot-title">' + esc(txt(o.title, '未命名检查项')) + '</span>' +
      '</div>' +
      '<p class="cannot-reason">' + esc(txt(o.reason, '后端未提供无法判断的原因')) + '</p>' +
      '<p class="cannot-extra">' + esc(hint) + '</p>' +
      '</article>';
  }

  function renderCannotJudge(ctx) {
    var list = arr(ctx.report.cannot_judge);
    if (!list.length) {
      el.secCannot.hidden = true;
      el.listCannot.innerHTML = '';
      return;
    }
    el.secCannot.hidden = false;
    el.countCannot.textContent = list.length + ' 条';

    var groups = [
      {
        action: 'retake',
        title: '请补拍',
        hint: '照片质量或机位不足，导致这些检查项无法判定；按指引补拍后可重新提交。',
        items: list.filter(function (x) { return x && x.action === 'retake'; })
      },
      {
        action: 'human',
        title: '需人工 / 现场确认',
        hint: '这些信息在照片里根本不存在，只能由督导或门店现场确认；系统不会猜测结论。',
        items: list.filter(function (x) { return !x || x.action !== 'retake'; })
      }
    ];

    el.listCannot.innerHTML = groups.map(function (g) {
      if (!g.items.length) return '';
      return '<div class="cannot-group">' +
        '<h3 class="cannot-group-title"><span class="dot" aria-hidden="true"></span>' + esc(g.title) +
        '<span class="section-count">' + g.items.length + ' 条</span></h3>' +
        '<p class="section-note">' + esc(g.hint) + '</p>' +
        '<div class="cannot-list">' +
        g.items.map(function (item) { return cannotCard(ctx, item, g.action); }).join('') +
        '</div></div>';
    }).join('');
  }

  function renderQuality(ctx) {
    var photos = ctx.photos;
    if (!photos.length) {
      el.secPhotos.hidden = true;
      el.listPhotos.innerHTML = '';
      return;
    }
    el.secPhotos.hidden = false;
    el.countPhotos.textContent = photos.length + ' 张';

    el.listPhotos.innerHTML = photos.map(function (p, i) {
      var photo = (p && typeof p === 'object') ? p : {};
      var q = (photo.quality && typeof photo.quality === 'object') ? photo.quality : {};
      var status = txt(q.status, '');
      var badgeCls = QUALITY_BADGE[status] || 'q-unknown';
      var badgeText = QUALITY_TEXT[status] || '质量未标注';
      var tiles = arr(q.tiles);
      var chain = demoChainFor(ctx, photo);
      var dup = photo.duplicate_of;
      var dupPhoto = dup ? ctx.photoById.get(String(dup)) : null;
      var dupName = dupPhoto ? txt(dupPhoto.filename, txt(dupPhoto.id, String(dup))) : String(dup === null || dup === undefined ? '' : dup);
      var counts = ['正常 ' + txt(q.ok, '—'), '警告 ' + txt(q.warn, '—'), '不达标 ' + txt(q.fail, '—')].join(' · ');
      var sizeInfo = sizeText(photo.size);

      var heat = tiles.map(function (tile) {
        var t = (tile && typeof tile === 'object') ? tile : {};
        var cls = TILE_CLASS[t.status] || 'tile-unknown';
        var title = [txt(t.region, '区域未标注'), TILE_TEXT[t.status] || '状态未标注', arr(t.reasons).join('、')]
          .filter(Boolean).join(' · ');
        return '<i class="tile ' + cls + '"' + tilePlacement(t.key) + ' title="' + esc(title) + '"></i>';
      }).join('');

      var notices = [];
      if (dup) {
        notices.push('<p class="quality-warn">与同批次「' + esc(dupName) + '」重复，疑似重复提交；重复照片可能影响判定可信度。</p>');
      }
      if (status === 'fail') {
        notices.push('<p class="quality-fail">该照片质量不达标，依赖它的检查项会被列为「无法判断」，建议补拍后重新提交。</p>');
      } else if (status === 'warn') {
        notices.push('<p class="quality-warn">该照片存在质量警告区域，部分检查项可能转为「无法判断」。</p>');
      }

      return '<article class="photo-card">' +
        '<div class="photo-head">' +
        '<span class="badge ' + badgeCls + '">' + esc(badgeText) + '</span>' +
        '<span class="photo-name">' + esc(txt(photo.filename, '照片 ' + (i + 1))) + '</span>' +
        '</div>' +
        '<p class="photo-sub">机位：' + esc(txt(photo.camera, '未指定')) +
        (sizeInfo ? ' · 尺寸 ' + esc(sizeInfo) : '') + ' · ' + esc(counts) + '</p>' +
        '<div class="photo-body">' +
        '<div>' +
        '<div class="heatmap" role="img" aria-label="区域质量分布">' + heat + '</div>' +
        '<div class="heat-legend">' +
        '<span><i class="tile-ok"></i>正常</span><span><i class="tile-warn"></i>警告</span>' +
        '<span><i class="tile-fail"></i>不达标</span><span><i class="tile-unknown"></i>未标注</span>' +
        '</div>' +
        '</div>' +
        '<figure><div class="evidence-frame" style="aspect-ratio:' + esc(aspectOf(photo.size)) + '">' +
        imgHtml(safeUrl(q.annotated_url), {
          alt: '区域质量标注图', chain: chain, size: photo.size,
          fallbackLabel: '质量标注图（后端媒体不可用）'
        }) +
        '</div><figcaption>区域质量标注图</figcaption></figure>' +
        '</div>' +
        notices.join('') +
        '</article>';
    }).join('');
  }

  function renderDisclaimer(ctx) {
    el.resultDisclaimer.textContent = txt(ctx.report.disclaimer, DEFAULT_DISCLAIMER);
  }

  function syncActions() {
    var id = txt(state.report && state.report.inspection_id, '');
    el.btnReport.disabled = state.demo || !id;
    el.btnReport.title = state.demo
      ? '离线演示模式没有后端，HTML 报告由服务端生成'
      : (id ? '在服务端生成的 HTML 报告中查看' : '报告缺少 inspection_id，无法打开 HTML 报告');
  }

  function downloadJson() {
    if (!state.report) return;
    var id = txt(state.report.inspection_id, 'inspection');
    var name = id.replace(/[^\w.-]+/g, '_') + '.json';
    var blob = new Blob([JSON.stringify(state.report, null, 2)], { type: 'application/json' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }

  function openHtmlReport() {
    var id = txt(state.report && state.report.inspection_id, '');
    if (!id) {
      showBootError('这份报告缺少 inspection_id，无法打开服务端 HTML 报告。');
      return;
    }
    window.open(API.reportHtml(id), '_blank', 'noopener');
  }

  function restart() {
    state.slots.forEach(function (slot) {
      try { URL.revokeObjectURL(slot.url); } catch (e) { /* 忽略 */ }
    });
    state.slots = [];
    state.report = null;
    renderSlots();
    showUploadErrors([]);
    clearSubmitError();
    el.bootError.hidden = true;
    showView('upload');
  }

  /* ---------- 督导端：整改对照面板（F10，只读渲染 compare 的 JSON） ---------- */

  function tsValue(v) {
    var s = txt(v, '');
    if (!s) return null;
    var t = Date.parse(s);
    return Number.isFinite(t) ? t : null;
  }

  function stateText(value) {
    return STATE_CN[value] || txt(value, '未标注');
  }

  function ensureCompare(ctx) {
    var currentId = txt(ctx.report.inspection_id, '');

    if (state.role !== 'supervisor') {
      el.secCompare.hidden = true;
      return;
    }
    el.secCompare.hidden = false;

    if (state.compare.watching === currentId && state.compare.status !== 'idle') {
      renderCompare(ctx);
      return;
    }
    state.compare = { watching: currentId, items: [], selected: '', data: null, status: 'idle', error: '' };

    if (state.demo) {
      state.compare.status = 'demo';
      renderCompare(ctx);
      return;
    }
    if (!currentId) {
      state.compare.status = 'error';
      state.compare.error = '这份报告缺少 inspection_id，无法筛选同门店的复拍记录。';
      renderCompare(ctx);
      return;
    }

    state.compare.status = 'loading-list';
    renderCompare(ctx);

    fetch(API.inspections(50), { cache: 'no-store', headers: { 'Accept': 'application/json' } })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (data) {
        var storeId = txt(ctx.report.store_id, '');
        var base = tsValue(ctx.report.submitted_at);
        var candidates = arr(data && data.items).filter(function (item) {
          if (!item) return false;
          if (txt(item.inspection_id, '') === currentId) return false;
          if (txt(item.store_id, '') !== storeId) return false;
          var stamp = tsValue(item.submitted_at);
          if (base === null || stamp === null) return true;   // 时间解析不了就不过滤，顺序问题交给后端 warning
          return stamp > base;
        }).sort(function (a, b) {
          return (tsValue(b.submitted_at) || 0) - (tsValue(a.submitted_at) || 0);   // 最近一次复拍排在最前
        });

        state.compare.items = candidates;
        if (!candidates.length) {
          state.compare.status = 'empty';
          renderCompare(ctx);
          return;
        }
        state.compare.selected = txt(candidates[0].inspection_id, '');
        loadCompare({ report: ctx.report });
      })
      .catch(function (err) {
        state.compare.status = 'error';
        state.compare.error = '读取同门店历史记录失败：' + ((err && err.message) || '未知错误');
        renderCompare(ctx);
      });
  }

  function loadCompare(ctx) {
    var before = txt(ctx.report && ctx.report.inspection_id, '');
    var after = state.compare.selected;
    if (!before || !after) return;

    state.compare.status = 'loading-compare';
    state.compare.data = null;
    state.compare.error = '';
    renderCompare(ctx);

    fetch(API.compare(before, after), { cache: 'no-store', headers: { 'Accept': 'application/json' } })
      .then(function (res) {
        if (!res.ok) return errorMessage(res).then(function (msg) { throw new Error(msg); });
        return res.json();
      })
      .then(function (data) {
        state.compare.data = (data && typeof data === 'object') ? data : {};
        state.compare.status = 'ready';
        renderCompare(ctx);
      })
      .catch(function (err) {
        state.compare.status = 'error';
        state.compare.error = '对照失败：' + ((err && err.message) || '未知错误');
        renderCompare(ctx);
      });
  }

  function renderCompare(ctx) {
    var c = state.compare;

    if (c.items.length) {
      el.compareControls.innerHTML =
        '<label class="visually-hidden" for="compare-after">选择复拍记录</label>' +
        '<select class="select" id="compare-after">' +
        c.items.map(function (item) {
          var id = txt(item.inspection_id, '');
          var label = fmtDateTime(item.submitted_at) + ' · ' + txt(item.result, '未给出结论') + ' · ' + id;
          return '<option value="' + esc(id) + '"' + (id === c.selected ? ' selected' : '') + '>' + esc(label) + '</option>';
        }).join('') +
        '</select>' +
        '<span class="compare-hint">同门店可选复拍 ' + c.items.length + ' 条（默认取最近一次）</span>';
    } else {
      el.compareControls.innerHTML = '';
    }

    if (c.status === 'demo') {
      el.countCompare.textContent = '';
      el.compareBody.innerHTML = '<p class="compare-status">离线演示模式无法对照（需要后端）：' +
        '整改对照要读同一门店的历史检查记录，演示数据里只有一份报告。' +
        '启动后端后访问 <code>?inspection=&lt;编号&gt;&amp;role=supervisor</code> 即可对照。</p>';
      return;
    }
    if (c.status === 'loading-list' || c.status === 'loading-compare') {
      el.countCompare.textContent = '';
      el.compareBody.innerHTML = '<p class="compare-status is-loading">' +
        (c.status === 'loading-list' ? '正在读取同门店的历史记录…' : '正在对照两份报告…') + '</p>';
      return;
    }
    if (c.status === 'empty') {
      el.countCompare.textContent = '';
      el.compareBody.innerHTML = '<p class="compare-status">该门店暂无复拍记录；先按「请补拍」提交一次再来对照。</p>';
      return;
    }
    if (c.status === 'error') {
      el.countCompare.textContent = '';
      el.compareBody.innerHTML = '<p class="compare-status is-error">' + esc(c.error || '对照失败') + '</p>';
      return;
    }
    if (c.status !== 'ready' || !c.data) {
      el.countCompare.textContent = '';
      el.compareBody.innerHTML = '<p class="compare-status">尚未对照：选择一条复拍记录后查看结果。</p>';
      return;
    }

    var cmp = c.data;
    el.countCompare.textContent = txt(cmp.store_id, '') ? '门店 ' + txt(cmp.store_id, '') : '';
    el.compareBody.innerHTML = compareOverviewHtml(cmp) + compareMetricsHtml(cmp) +
      compareWarningsHtml(cmp) + compareGroupsHtml(cmp);
  }

  function compareNum3(summary, key) {
    return txt(summary && summary[key], '—');
  }

  function compareOverviewHtml(cmp) {
    var before = (cmp.before && typeof cmp.before === 'object') ? cmp.before : {};
    var after = (cmp.after && typeof cmp.after === 'object') ? cmp.after : {};
    var bs = (before.summary && typeof before.summary === 'object') ? before.summary : {};
    var as = (after.summary && typeof after.summary === 'object') ? after.summary : {};

    function verdict(side) {
      var result = txt(side.result, '');
      var cls = result === '合规' ? 'cmp-ok' : (result === '不合规' ? 'cmp-bad' : 'cmp-unknown');
      return '<span class="cmp-verdict ' + cls + '">' + esc(result || '未给出结论') + '</span>';
    }
    function sufficiency(side) {
      var value = num(side.evidence_sufficiency);
      return value === null ? '未提供' : Math.round(Math.max(0, Math.min(1, value)) * 100) + '%';
    }
    function levels(summary) {
      return compareNum3(summary, 'high') + ' / ' + compareNum3(summary, 'medium') + ' / ' + compareNum3(summary, 'low');
    }

    var rows = [
      ['检查编号', '<span class="rule-id">' + esc(txt(before.inspection_id, '未提供')) + '</span>',
        '<span class="rule-id">' + esc(txt(after.inspection_id, '未提供')) + '</span>'],
      ['提交时间', esc(fmtDateTime(before.submitted_at)), esc(fmtDateTime(after.submitted_at))],
      ['结论', verdict(before), verdict(after)],
      ['高 / 中 / 低', esc(levels(bs)), esc(levels(as))],
      ['疑似', esc(compareNum3(bs, 'suspects')), esc(compareNum3(as, 'suspects'))],
      ['无法判断', esc(compareNum3(bs, 'cannot_judge')), esc(compareNum3(as, 'cannot_judge'))],
      ['证据充分度', esc(sufficiency(before)), esc(sufficiency(after))],
      ['机位', esc(arr(before.cameras).join('、') || '—'), esc(arr(after.cameras).join('、') || '—')],
      ['判定来源', esc(providerText(before.provider)), esc(providerText(after.provider))],
      ['规则库版本', esc(txt(before.rules_version, '未提供')), esc(txt(after.rules_version, '未提供'))]
    ];

    return '<table class="compare-overview"><thead><tr><th>项</th><th>整改前</th><th>复拍后</th></tr></thead><tbody>' +
      rows.map(function (row) {
        return '<tr><td>' + esc(row[0]) + '</td><td>' + row[1] + '</td><td>' + row[2] + '</td></tr>';
      }).join('') + '</tbody></table>';
  }

  function compareRateRow(label, numerator, denominator, rate, zeroHint, flag, crossStore) {
    var total = num(denominator);
    var part = num(numerator);
    var value = num(rate);
    var body;
    if (value === null) {
      var why = crossStore ? '跨门店不计算' : (total ? '率未计算' : zeroHint);
      body = '<span class="metric-none">无对照样本</span>' +
        '<span class="metric-formula">（' + esc(why) + '）</span>';
    } else {
      body = '<span class="metric-value">' + esc(part === null ? '—' : part) + ' / ' +
        esc(total === null ? '—' : total) + ' = ' + Math.round(value * 100) + '%</span>';
    }
    return '<div class="metric-row"><span class="metric-label">' + esc(label) + '</span>' + body + flag + '</div>';
  }

  function compareMetricsHtml(cmp) {
    var metrics = (cmp.closure_metrics && typeof cmp.closure_metrics === 'object') ? cmp.closure_metrics : {};
    var counts = (cmp.counts && typeof cmp.counts === 'object') ? cmp.counts : {};
    var crossStore = cmp.same_store === false;
    var reliable = metrics.metrics_reliable === false;
    var flag = reliable ? '<span class="metric-flag">⚠ 不可作为结论</span>' : '';

    var resolutionRate = num(metrics.resolution_rate);
    if (resolutionRate === null) resolutionRate = num(counts.resolution_rate);

    var rows = [
      compareRateRow('整改率', counts.resolved, metrics.resolution_denominator, resolutionRate,
        '前一轮没有可对照的问题项', flag, crossStore),
      compareRateRow('补拍后新可判率', counts.newly_judged, metrics.newly_judged_denominator, metrics.newly_judged_rate,
        '前一轮没有判不了的项', flag, crossStore)
    ];

    return '<div class="metric-card">' + rows.join('') +
      '<p class="metric-formula">整改率 = resolved / (resolved + still_open)；' +
      '补拍后新可判率 = newly_judged / 前一轮 cannot_*（不能当准确率看）。' +
      '逾期未整改 ' + esc(txt(metrics.overdue_count, '0')) + ' 条。</p>' +
      '</div>';
  }

  function compareWarningsHtml(cmp) {
    var warnings = arr(cmp.warnings);
    if (!warnings.length) return '';
    return '<div class="compare-warnings">' + warnings.map(function (warning) {
      return '<p class="compare-warning">⚠ ' + esc(txt(warning, '')) + '</p>';
    }).join('') + '</div>';
  }

  function compareItemHtml(item, tone) {
    var o = (item && typeof item === 'object') ? item : {};
    var sev = txt(o.severity, '');
    var tagCls = SEVERITY_TAG_CLASS[sev] || 'sev-tag-unknown';
    var overdue = o.overdue === true;
    var overdueDays = num(o.overdue_days);

    var meta = ['<span>' + esc(stateText(o.before_state)) + ' → ' + esc(stateText(o.after_state)) + '</span>'];
    if (o.region_before || o.region_after) {
      meta.push('<span>区域 ' + esc(txt(o.region_before, '—')) + ' → ' + esc(txt(o.region_after, '—')) + '</span>');
    }
    if (o.deadline) meta.push('<span>期限 ' + esc(o.deadline) + '</span>');

    return '<article class="cmp-item is-' + esc(tone) + (overdue ? ' is-overdue' : '') + '">' +
      '<div class="cmp-head">' +
      (sev ? '<span class="sev-tag ' + tagCls + '">' + esc(sev) + '</span>' : '') +
      (o.rule_id ? '<span class="rule-id">' + esc(o.rule_id) + '</span>' : '') +
      (o.category ? '<span class="badge badge-cat">' + esc(o.category) + '</span>' : '') +
      (overdue ? '<span class="cmp-overdue-tag">逾期' + (overdueDays === null ? '' : ' ' + overdueDays + ' 天') + '</span>' : '') +
      '<span class="cmp-title">' + esc(txt(o.title, txt(o.rule_id, '未命名检查项'))) + '</span>' +
      '</div>' +
      '<div class="cmp-meta">' + meta.join('') + '</div>' +
      '<p class="cmp-note">' + esc(txt(o.note, '—')) + '</p>' +
      '</article>';
  }

  function compareGroupsHtml(cmp) {
    return COMPARE_GROUPS.map(function (group) {
      var items = arr(cmp[group.key]);
      var body = items.length
        ? '<div class="cmp-list">' + items.map(function (item) { return compareItemHtml(item, group.tone); }).join('') + '</div>'
        : '<p class="compare-status">（无）</p>';
      return '<div class="cmp-group">' +
        '<h3 class="cmp-group-title"><span class="cmp-group-dot dot-' + esc(group.tone) + '" aria-hidden="true"></span>' +
        esc(group.label) + '<span class="section-count">' + items.length + ' 条</span></h3>' +
        '<p class="cmp-group-hint">' + esc(group.hint) + '</p>' + body +
        '</div>';
    }).join('');
  }

  /* ---------- 演示模式（离线自检） ---------- */

  function loadDemoReport() {
    showBusy('正在载入演示数据…');
    state.demo = true;
    return fetch('sample_report.json', { cache: 'no-store', headers: { 'Accept': 'application/json' } })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (data) {
        hideBusy();
        document.body.classList.add('is-demo');
        openReport(data);
      })
      .catch(function (err) {
        hideBusy();
        state.demo = false;
        var msg = (err && err.message) ? err.message : '未知错误';
        showBootError('离线自检失败：读不到 sample_report.json（' + msg + '）。' +
          '浏览器默认禁止 file:// 页面读取本地文件，请在项目根目录执行 ' +
          'python -m http.server 8899，再访问 http://127.0.0.1:8899/agent/web/index.html?demo=1');
        showView('upload');
      });
  }

  function checkHealth() {
    fetch(API.health, { headers: { 'Accept': 'application/json' } })
      .then(function (res) { return res.ok ? res.json() : null; })
      .then(function (data) {
        if (data && data.provider === 'mock') showBanner(true);
      })
      .catch(function () { /* 后端未启动：静默，不打扰离线使用 */ });
  }

  /* ---------- 启动 ---------- */

  function cacheElements() {
    el.uploadForm = document.getElementById('upload-form');
    el.guideExpand = document.getElementById('btn-guide-expand');
    el.guideCollapse = document.getElementById('btn-guide-collapse');
    el.storeId = document.getElementById('store-id');
    el.storeName = document.getElementById('store-name');
    el.demoBanner = document.getElementById('demo-banner');
    el.bootError = document.getElementById('boot-error');
    el.viewUpload = document.getElementById('view-upload');
    el.viewResult = document.getElementById('view-result');
    el.cameraGuide = document.getElementById('camera-guide');
    el.dropzone = document.getElementById('dropzone');
    el.fileInput = document.getElementById('file-input');
    el.slotList = document.getElementById('slot-list');
    el.photoCounter = document.getElementById('photo-counter');
    el.uploadErrors = document.getElementById('upload-errors');
    el.btnSubmit = document.getElementById('btn-submit');
    el.submitStatus = document.getElementById('submit-status');
    el.submitStatusText = document.getElementById('submit-status-text');
    el.submitError = document.getElementById('submit-error');
    el.btnDemo = document.getElementById('btn-demo');
    el.btnRestartTop = document.getElementById('btn-restart-top');
    el.btnRestartBottom = document.getElementById('btn-restart-bottom');
    el.btnReport = document.getElementById('btn-report');
    el.btnDownload = document.getElementById('btn-download');
    el.resultHead = document.getElementById('result-head');
    el.resultConclusion = document.getElementById('result-conclusion');
    el.resultDisclaimer = document.getElementById('result-disclaimer');
    el.secFindings = document.getElementById('sec-findings');
    el.countFindings = document.getElementById('count-findings');
    el.listFindings = document.getElementById('list-findings');
    el.secSuspects = document.getElementById('sec-suspects');
    el.countSuspects = document.getElementById('count-suspects');
    el.listSuspects = document.getElementById('list-suspects');
    el.secCannot = document.getElementById('sec-cannot');
    el.countCannot = document.getElementById('count-cannot');
    el.listCannot = document.getElementById('list-cannot');
    el.secPhotos = document.getElementById('sec-photos');
    el.countPhotos = document.getElementById('count-photos');
    el.listPhotos = document.getElementById('list-photos');
    el.roleIntro = document.getElementById('role-intro');
    el.submitNotice = document.getElementById('submit-notice');
    el.suspectReview = document.getElementById('suspect-review');
    el.secCompare = document.getElementById('sec-compare');
    el.countCompare = document.getElementById('count-compare');
    el.compareControls = document.getElementById('compare-controls');
    el.compareBody = document.getElementById('compare-body');
    el.modal = document.getElementById('modal');
    el.modalTitle = document.getElementById('modal-title');
    el.modalText = document.getElementById('modal-text');
    el.modalClose = document.getElementById('modal-close');
  }

  function bindEvents() {
    el.uploadForm.addEventListener('submit', function (e) {
      e.preventDefault();
      submit();
    });
    el.btnSubmit.addEventListener('click', function (e) {
      e.preventDefault();
      submit();
    });

    el.dropzone.addEventListener('click', function () { el.fileInput.click(); });
    el.dropzone.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        el.fileInput.click();
      }
    });
    el.fileInput.addEventListener('change', function () {
      addFiles(el.fileInput.files);
      el.fileInput.value = '';
    });
    ['dragenter', 'dragover'].forEach(function (type) {
      el.dropzone.addEventListener(type, function (e) {
        e.preventDefault();
        el.dropzone.classList.add('is-over');
      });
    });
    ['dragleave', 'drop'].forEach(function (type) {
      el.dropzone.addEventListener(type, function (e) {
        e.preventDefault();
        el.dropzone.classList.remove('is-over');
      });
    });
    el.dropzone.addEventListener('drop', function (e) {
      var dt = e.dataTransfer;
      if (dt && dt.files && dt.files.length) addFiles(dt.files);
    });

    el.slotList.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-remove]');
      if (btn) removeSlot(btn.getAttribute('data-remove'));
    });
    el.slotList.addEventListener('change', function (e) {
      var sel = e.target.closest('[data-camera]');
      if (!sel) return;
      var slot = state.slots.find(function (s) { return s.id === sel.getAttribute('data-camera'); });
      if (slot) slot.camera = sel.value;
    });

    el.storeId.addEventListener('input', function () {
      if (el.storeId.value.trim()) el.storeId.classList.remove('is-invalid');
    });

    el.guideExpand.addEventListener('click', function () {
      Array.prototype.forEach.call(el.cameraGuide.querySelectorAll('details'), function (d) { d.open = true; });
    });
    el.guideCollapse.addEventListener('click', function () {
      Array.prototype.forEach.call(el.cameraGuide.querySelectorAll('details'), function (d) { d.open = false; });
    });

    el.btnDemo.addEventListener('click', function () {
      clearSubmitError();
      loadDemoReport();
    });
    el.btnRestartTop.addEventListener('click', restart);
    el.btnRestartBottom.addEventListener('click', restart);
    el.btnDownload.addEventListener('click', downloadJson);
    el.btnReport.addEventListener('click', openHtmlReport);

    Array.prototype.forEach.call(document.querySelectorAll('#role-switch .role-link'), function (link) {
      link.addEventListener('click', function (e) {
        e.preventDefault();
        setRole(link.getAttribute('data-role'));
      });
    });

    // 疑似处置入口：本期只弹说明，不改任何状态、不写回数据
    el.viewResult.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-review]');
      if (!btn) return;
      var kind = btn.getAttribute('data-review');
      var ruleId = txt(btn.getAttribute('data-rule'), '');
      openModal('处置入口（P2 占位）',
        '「' + txt(REVIEW_LABEL[kind], '处置') + '」' + (ruleId ? '（' + ruleId + '）' : '') + '：' + P2_NOTICE);
    });

    el.compareControls.addEventListener('change', function (e) {
      var select = e.target.closest('#compare-after');
      if (!select) return;
      state.compare.selected = select.value;
      loadCompare({ report: state.report });
    });

    el.modalClose.addEventListener('click', closeModal);
    el.modal.addEventListener('click', function (e) {
      if (e.target === el.modal) closeModal();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !el.modal.hidden) closeModal();
    });

    window.addEventListener('error', function (e) {
      showBootError('页面出现异常：' + ((e && e.message) || '未知错误'));
    });
    window.addEventListener('unhandledrejection', function (e) {
      var reason = e && e.reason;
      showBootError('操作失败：' + ((reason && reason.message) || String(reason || '未知错误')));
    });
  }

  /* ---------- 深链：按检查编号直接打开结果（便于分享、留档与截图） ---------- */

  function loadInspection(id) {
    showBusy('正在载入检查记录 ' + id + '…');
    return fetch('/api/inspections/' + encodeURIComponent(id), {
      cache: 'no-store', headers: { 'Accept': 'application/json' }
    })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (data) {
        hideBusy();
        openReport(data);
      })
      .catch(function (err) {
        hideBusy();
        var msg = (err && err.message) ? err.message : '未知错误';
        showBootError('打不开检查记录 ' + id + '（' + msg + '）。请确认编号正确、且后端正在运行。');
        showView('upload');
      });
  }

  function boot() {
    cacheElements();
    renderGuide();
    renderSlots();
    bindEvents();

    var params = new URLSearchParams(window.location.search);
    var inspection = params.get('inspection');
    // 角色先落地再渲染，避免先按默认视角画一遍
    setRole(params.get('role'), { skipUrl: true, skipRender: true });
    checkHealth();

    if (params.get('demo') === '1') {
      loadDemoReport();
    } else if (inspection) {
      loadInspection(inspection);
    } else {
      showView('upload');
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }

})();
