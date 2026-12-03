(() => {
  const state = {
    sessionId: null,
    datasetName: null,
    tableNames: [],
    activeTable: null,
    tablesMeta: {},
    overrides: {}, // {table: {col: {action}}}
    evaluation: null,
    previewMode: "synth",
  };

  const els = {
    ingestSection: document.getElementById("ingestSection"),
    workspaceSection: document.getElementById("workspaceSection"),
    resultsSection: document.getElementById("resultsSection"),
    btnResetView: document.getElementById("btnResetView"),
    dropZone: document.getElementById("dropZone"),
    fileInput: document.getElementById("fileInput"),
    btnBrowse: document.getElementById("btnBrowse"),
    sampleCards: document.getElementById("sampleCards"),
    datasetTitle: document.getElementById("datasetTitle"),
    datasetMeta: document.getElementById("datasetMeta"),
    tableTabs: document.getElementById("tableTabs"),
    piiCountBadges: document.getElementById("piiCountBadges"),
    schemaBody: document.getElementById("schemaBody"),
    scaleSelect: document.getElementById("scaleSelect"),
    noiseRange: document.getElementById("noiseRange"),
    noiseValue: document.getElementById("noiseValue"),
    corrToggle: document.getElementById("corrToggle"),
    seedInput: document.getElementById("seedInput"),
    btnSynthesize: document.getElementById("btnSynthesize"),
    fkNotice: document.getElementById("fkNotice"),
    kpiPrivacy: document.getElementById("kpiPrivacy"),
    kpiPrivacySub: document.getElementById("kpiPrivacySub"),
    kpiFidelity: document.getElementById("kpiFidelity"),
    kpiFidelitySub: document.getElementById("kpiFidelitySub"),
    kpiLeak: document.getElementById("kpiLeak"),
    kpiLeakSub: document.getElementById("kpiLeakSub"),
    kpiDcr: document.getElementById("kpiDcr"),
    kpiDcrSub: document.getElementById("kpiDcrSub"),
    distCharts: document.getElementById("distCharts"),
    corrMatrices: document.getElementById("corrMatrices"),
    piiAuditBody: document.getElementById("piiAuditBody"),
    previewTable: document.getElementById("previewTable"),
    tabShowSynth: document.getElementById("tabShowSynth"),
    tabShowReal: document.getElementById("tabShowReal"),
    btnDownloadReport: document.getElementById("btnDownloadReport"),
    toast: document.getElementById("toast"),
  };

  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => els.toast.classList.add("hidden"), 3400);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function fetchSamples() {
    const res = await fetch("/api/samples");
    const data = await res.json();
    els.sampleCards.innerHTML = data.samples
      .map(
        (s) => `
      <div class="sample-card">
        <div>
          <h4>${escapeHtml(s.name)}</h4>
          <p>${escapeHtml(s.description)}</p>
        </div>
        <div>
          <div class="tag-row" style="margin-bottom:0.65rem;">
            <span class="tag">${escapeHtml(s.rows_hint)}</span>
            ${s.tags.map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}
          </div>
          <button class="btn btn-secondary btn-full sample-load-btn" data-id="${escapeHtml(s.id)}">
            Load Sample into Vault
          </button>
        </div>
      </div>`
      )
      .join("");

    document.querySelectorAll(".sample-load-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadSample(btn.dataset.id));
    });
  }

  async function loadSample(sampleId) {
    showToast("Profiling sample dataset...");
    const res = await fetch("/api/load-sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sampleId }),
    });
    if (!res.ok) {
      const err = await res.json();
      showToast(err.detail || "Failed to load sample");
      return;
    }
    const payload = await res.json();
    enterWorkspace(payload);
  }

  async function uploadFile(file) {
    if (!file) return;
    showToast(`Scanning ${file.name} locally...`);
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/upload", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json();
      showToast(err.detail || "Could not parse uploaded file");
      return;
    }
    const payload = await res.json();
    enterWorkspace(payload);
  }

  function enterWorkspace(payload) {
    state.sessionId = payload.session_id;
    state.datasetName = payload.dataset_name;
    state.tableNames = payload.table_names;
    state.tablesMeta = payload.tables;
    state.activeTable = payload.table_names[0];
    state.overrides = {};
    state.evaluation = null;

    els.ingestSection.classList.add("hidden");
    els.workspaceSection.classList.remove("hidden");
    els.resultsSection.classList.add("hidden");
    els.btnResetView.classList.remove("hidden");

    els.datasetTitle.textContent = payload.dataset_name;
    const totalRows = state.tableNames.reduce((acc, t) => acc + state.tablesMeta[t].row_count, 0);
    els.datasetMeta.textContent = `${state.tableNames.length} table(s) · ${totalRows.toLocaleString()} real rows profiled locally`;

    renderTableTabs();
    renderActiveTableSchema();
    showToast("PII & schema scan complete. Ready to synthesize twin!");
  }

  function renderTableTabs() {
    els.tableTabs.innerHTML = state.tableNames
      .map(
        (t) => `<button class="tab-btn ${t === state.activeTable ? "active" : ""}" data-table="${escapeHtml(t)}">
          ${escapeHtml(t)} (${state.tablesMeta[t].row_count})
        </button>`
      )
      .join("");

    els.tableTabs.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTable = btn.dataset.table;
        renderTableTabs();
        renderActiveTableSchema();
        if (state.evaluation) renderResults();
      });
    });
  }

  function renderActiveTableSchema() {
    const meta = state.tablesMeta[state.activeTable];
    const tblOverrides = state.overrides[state.activeTable] || {};

    els.piiCountBadges.innerHTML = `
      <span class="risk-badge risk-HIGH">${meta.high_pii_count} High PII</span>
      <span class="risk-badge risk-MEDIUM">${meta.medium_pii_count} Medium PII</span>
    `;

    if (meta.foreign_keys && meta.foreign_keys.length > 0) {
      els.fkNotice.classList.remove("hidden");
      els.fkNotice.innerHTML = `<strong>Referential Integrity Active:</strong> ${meta.foreign_keys
        .map((fk) => `<code>${escapeHtml(fk.column)}</code> → <code>${escapeHtml(fk.ref_table)}.${escapeHtml(fk.ref_column)}</code>`)
        .join(", ")}`;
    } else {
      els.fkNotice.classList.add("hidden");
    }

    const actions = [
      { value: "synthesize_pii", label: "Synthesize Fake PII" },
      { value: "preserve_distribution", label: "Preserve Distribution" },
      { value: "synthesize_id", label: "Synthesize Unique ID" },
      { value: "foreign_key", label: "Link Foreign Key" },
      { value: "mask_redact", label: "Mask / Redact" },
      { value: "drop", label: "Drop Column" },
    ];

    els.schemaBody.innerHTML = meta.columns
      .map((col) => {
        const selectedAction = (tblOverrides[col.name] && tblOverrides[col.name].action) || col.recommended_action;
        const preview = col.sample_masked && col.sample_masked.length ? col.sample_masked[0] : "—";
        const uniqPct = Math.round((col.unique_ratio || 0) * 100);
        const nullPct = Math.round((col.null_rate || 0) * 100);
        return `
        <tr>
          <td><strong>${escapeHtml(col.name)}</strong>${col.is_foreign_key ? ' <span class="tag">FK</span>' : ""}</td>
          <td><span class="mono">${escapeHtml(col.semantic_type)}</span></td>
          <td><span class="risk-badge risk-${escapeHtml(col.pii_risk)}">${escapeHtml(col.pii_risk)}</span></td>
          <td class="muted">${uniqPct}% uniq · ${nullPct}% null</td>
          <td class="mono muted">${escapeHtml(preview)}</td>
          <td>
            <select class="rule-select" data-col="${escapeHtml(col.name)}">
              ${actions
                .map(
                  (a) =>
                    `<option value="${a.value}" ${a.value === selectedAction ? "selected" : ""}>${a.label}</option>`
                )
                .join("")}
            </select>
          </td>
        </tr>`;
      })
      .join("");

    els.schemaBody.querySelectorAll(".rule-select").forEach((sel) => {
      sel.addEventListener("change", () => {
        if (!state.overrides[state.activeTable]) state.overrides[state.activeTable] = {};
        state.overrides[state.activeTable][sel.dataset.col] = { action: sel.value };
      });
    });
  }

  async function runSynthesis() {
    if (!state.sessionId) return;
    els.btnSynthesize.disabled = true;
    els.btnSynthesize.textContent = "Synthesizing Twin & Auditing...";

    try {
      const res = await fetch("/api/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          scale_factor: parseFloat(els.scaleSelect.value),
          privacy_noise: parseFloat(els.noiseRange.value),
          preserve_correlations: els.corrToggle.checked,
          seed: parseInt(els.seedInput.value || "42", 10),
          column_overrides: state.overrides,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        showToast(err.detail || "Synthesis failed");
        return;
      }
      const data = await res.json();
      state.evaluation = data.evaluation;
      els.resultsSection.classList.remove("hidden");
      renderResults();
      showToast("Synthetic Twin generated and privacy-verified!");
      els.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } finally {
      els.btnSynthesize.disabled = false;
      els.btnSynthesize.textContent = "Generate Synthetic Twin";
    }
  }

  function renderResults() {
    const ev = state.evaluation;
    const tblEval = ev.tables[state.activeTable];
    const sum = tblEval.summary;

    els.kpiPrivacy.textContent = `${ev.overall_privacy_score}%`;
    els.kpiPrivacySub.textContent = sum.pii_zero_leak ? "0 leaked PII records" : `${sum.leaked_pii_count} overlap(s) detected`;

    els.kpiFidelity.textContent = `${ev.overall_fidelity_score}%`;
    els.kpiFidelitySub.textContent = `Marginals ${sum.marginal_similarity}% · Corr ${sum.correlation_similarity}%`;

    els.kpiLeak.textContent = sum.pii_zero_leak ? "PASS (0 Leaks)" : `WARN (${sum.leaked_pii_count})`;
    els.kpiLeak.style.color = sum.pii_zero_leak ? "#34d399" : "#fda4af";
    els.kpiLeakSub.textContent = `${tblEval.pii_audit.checked_columns.length} sensitive column(s) audited`;

    els.kpiDcr.textContent = `${tblEval.dcr_metrics.median_dcr}`;
    els.kpiDcrSub.textContent = `${tblEval.dcr_metrics.exact_clone_pct}% exact clones (lower is safer)`;

    renderDistributionCharts(tblEval);
    renderCorrelationMatrices(tblEval.correlation_comparison);
    renderPiiAudit(tblEval.pii_audit.checked_columns);
    renderPreviewTable(tblEval);
  }

  function renderDistributionCharts(tblEval) {
    const cards = [];

    tblEval.numeric_comparisons.forEach((nc) => {
      const rowsHtml = nc.bins
        .map((label, i) => {
          const rPct = nc.real_pcts[i] || 0;
          const sPct = nc.synth_pcts[i] || 0;
          return `
          <div class="bar-row">
            <span class="bar-label" title="${escapeHtml(label)}">${escapeHtml(label)}</span>
            <div class="bar-tracks">
              <div class="bar-track"><div class="bar-fill-real" style="width:${Math.min(100, rPct * 2)}%"></div></div>
              <div class="bar-track"><div class="bar-fill-synth" style="width:${Math.min(100, sPct * 2)}%"></div></div>
            </div>
            <span class="bar-vals">${rPct}% / ${sPct}%</span>
          </div>`;
        })
        .join("");

      cards.push(`
        <div class="chart-card">
          <div class="chart-header">
            <span class="chart-title">${escapeHtml(nc.column)} <span class="muted">(μ: ${nc.real_mean} → ${nc.synth_mean})</span></span>
            <span class="chart-score">${nc.similarity_score}% match</span>
          </div>
          <div class="legend-row">
            <span><span class="legend-swatch swatch-real"></span>Real</span>
            <span><span class="legend-swatch swatch-synth"></span>Synthetic Twin</span>
          </div>
          ${rowsHtml}
        </div>
      `);
    });

    tblEval.categorical_comparisons.forEach((cc) => {
      const rowsHtml = cc.categories
        .map((cat, i) => {
          const rPct = cc.real_pcts[i] || 0;
          const sPct = cc.synth_pcts[i] || 0;
          return `
          <div class="bar-row">
            <span class="bar-label" title="${escapeHtml(cat)}">${escapeHtml(cat)}</span>
            <div class="bar-tracks">
              <div class="bar-track"><div class="bar-fill-real" style="width:${Math.min(100, rPct)}%"></div></div>
              <div class="bar-track"><div class="bar-fill-synth" style="width:${Math.min(100, sPct)}%"></div></div>
            </div>
            <span class="bar-vals">${rPct}% / ${sPct}%</span>
          </div>`;
        })
        .join("");

      cards.push(`
        <div class="chart-card">
          <div class="chart-header">
            <span class="chart-title">${escapeHtml(cc.column)} <span class="muted">(Categorical)</span></span>
            <span class="chart-score">${cc.similarity_score}% match</span>
          </div>
          <div class="legend-row">
            <span><span class="legend-swatch swatch-real"></span>Real</span>
            <span><span class="legend-swatch swatch-synth"></span>Synthetic Twin</span>
          </div>
          ${rowsHtml}
        </div>
      `);
    });

    els.distCharts.innerHTML = cards.length
      ? cards.join("")
      : `<p class="muted">No numeric or categorical columns selected for distribution comparison.</p>`;
  }

  function renderCorrelationMatrices(corr) {
    if (!corr.columns || corr.columns.length < 2) {
      els.corrMatrices.innerHTML = `<p class="muted">At least 2 numeric columns are required to compute a correlation matrix.</p>`;
      return;
    }

    const buildMatrixCard = (title, mat) => {
      const header = `<tr><th></th>${corr.columns.map((c) => `<th title="${escapeHtml(c)}">${escapeHtml(c.slice(0, 8))}</th>`).join("")}</tr>`;
      const rows = mat
        .map((row, i) => {
          const cells = row
            .map((val) => {
              const alpha = Math.min(0.65, Math.abs(val) * 0.65);
              const bg = val >= 0 ? `rgba(16,185,129,${alpha})` : `rgba(244,63,94,${alpha})`;
              return `<td style="background:${bg}">${val.toFixed(2)}</td>`;
            })
            .join("");
          return `<tr><th title="${escapeHtml(corr.columns[i])}">${escapeHtml(corr.columns[i].slice(0, 8))}</th>${cells}</tr>`;
        })
        .join("");

      return `
        <div class="corr-card">
          <h4>${escapeHtml(title)}</h4>
          <table class="heatmap-table">
            <thead>${header}</thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
    };

    els.corrMatrices.innerHTML =
      buildMatrixCard("Real Dataset (Spearman)", corr.real_matrix) +
      buildMatrixCard(`Synthetic Twin (${corr.similarity_score}% Match)`, corr.synth_matrix);
  }

  function renderPiiAudit(checkedCols) {
    if (!checkedCols.length) {
      els.piiAuditBody.innerHTML = `<tr><td colspan="6" class="muted">No direct HIGH/MEDIUM PII columns present.</td></tr>`;
      return;
    }
    els.piiAuditBody.innerHTML = checkedCols
      .map(
        (c) => `
      <tr>
        <td><strong>${escapeHtml(c.column)}</strong></td>
        <td class="mono">${escapeHtml(c.semantic_type)}</td>
        <td>${c.real_unique}</td>
        <td>${c.synth_unique}</td>
        <td>${c.exact_overlap_count}</td>
        <td><span class="risk-badge status-${c.status}">${c.status}</span></td>
      </tr>`
      )
      .join("");
  }

  function renderPreviewTable(tblEval) {
    const rows = state.previewMode === "synth" ? tblEval.synth_preview : tblEval.real_masked_preview;
    if (!rows || !rows.length) {
      els.previewTable.innerHTML = `<tbody><tr><td class="muted">No rows to preview.</td></tr></tbody>`;
      return;
    }
    const cols = Object.keys(rows[0]);
    const head = `<thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>`;
    const body = `<tbody>${rows
      .map((r) => `<tr>${cols.map((c) => `<td class="mono">${escapeHtml(r[c])}</td>`).join("")}</tr>`)
      .join("")}</tbody>`;
    els.previewTable.innerHTML = head + body;
  }

  // Event wiring
  els.btnBrowse.addEventListener("click", (e) => {
    e.stopPropagation();
    els.fileInput.click();
  });
  els.dropZone.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => uploadFile(els.fileInput.files[0]));

  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("drag-over");
  });
  els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("drag-over"));
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
  });

  els.noiseRange.addEventListener("input", () => {
    const v = parseFloat(els.noiseRange.value);
    const label = v <= 0.15 ? "Low" : v <= 0.45 ? "Balanced" : v <= 0.75 ? "High" : "Strict";
    els.noiseValue.textContent = `${v.toFixed(2)} (${label})`;
  });

  els.btnSynthesize.addEventListener("click", runSynthesis);

  els.tabShowSynth.addEventListener("click", () => {
    state.previewMode = "synth";
    els.tabShowSynth.classList.add("active");
    els.tabShowReal.classList.remove("active");
    if (state.evaluation) renderPreviewTable(state.evaluation.tables[state.activeTable]);
  });

  els.tabShowReal.addEventListener("click", () => {
    state.previewMode = "real";
    els.tabShowReal.classList.add("active");
    els.tabShowSynth.classList.remove("active");
    if (state.evaluation) renderPreviewTable(state.evaluation.tables[state.activeTable]);
  });

  document.querySelectorAll(".export-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.sessionId) return;
      const fmt = btn.dataset.fmt;
      const url = `/api/export/${state.sessionId}/${fmt}?table=${encodeURIComponent(state.activeTable)}`;
      window.location.href = url;
    });
  });

  els.btnDownloadReport.addEventListener("click", () => {
    if (!state.sessionId) return;
    window.location.href = `/api/report/${state.sessionId}`;
  });

  els.btnResetView.addEventListener("click", () => {
    els.workspaceSection.classList.add("hidden");
    els.ingestSection.classList.remove("hidden");
    els.btnResetView.classList.add("hidden");
    els.fileInput.value = "";
  });

  fetchSamples();
})();
