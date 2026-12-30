const DEPT_CLUSTERS = {
  "Card Services": 0,
  "Transfers & Deposits": 1,
  "Disputes, Fees & Refunds": 2,
  "Account & Security": 3,
  "Foreign Exchange": 4,
  "Cash & ATM": 5
};

window.__constellationScene = {
  targetX: 0,
  targetY: 0,
  scrollProgress: 0,
  pulseEnergy: 0,
  activeCluster: -1,
  triggerPulse(clusterIdx = -1, intensity = 1.0) {
    if (typeof clusterIdx === "number" && clusterIdx >= 0 && clusterIdx <= 5) {
      this.activeCluster = clusterIdx;
    }
    this.pulseEnergy = Math.min(1.5, Math.max(this.pulseEnergy, Number(intensity) || 1.0));
  }
};

function _updateSceneScroll() {
  const maxScroll = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
  window.__constellationScene.scrollProgress = Math.min(Math.max(window.scrollY / maxScroll, 0), 1);
}

window.addEventListener("scroll", _updateSceneScroll, { passive: true });
window.addEventListener("resize", _updateSceneScroll, { passive: true });
window.addEventListener("pointermove", (e) => {
  window.__constellationScene.targetX = (e.clientX / Math.max(window.innerWidth, 1) - 0.5) * 2.0;
  window.__constellationScene.targetY = (e.clientY / Math.max(window.innerHeight, 1) - 0.5) * 2.0;
}, { passive: true });
_updateSceneScroll();

const CLASSIFY_EXAMPLES = {
  dispute: "I was charged twice on my card statement for the same online purchase and would like a refund.",
  card: "My replacement debit card has not arrived yet and I cannot activate it in the app.",
  deposit: "My bank transfer deposit still has not shown up in my account balance after two days.",
  atm: "The ATM swallowed my card and did not dispense the full amount of cash I requested.",
  fx: "What exchange rate and fees apply when converting GBP to EUR on my account?",
  security: "I forgot my app passcode and need help verifying my identity to sign back in."
};

const DEPT_DEFAULT_QUERIES = {
  "Card Services": "card delivery activation",
  "Transfers & Deposits": "deposit balance transfer",
  "Disputes, Fees & Refunds": "charged twice refund fee",
  "Account & Security": "verify identity passcode",
  "Foreign Exchange": "exchange rate currency fee",
  "Cash & ATM": "atm cash withdrawal"
};

const SEARCH_EXAMPLES = {
  travel: { query: "currency fee while traveling abroad", department: "" },
  deposit: { query: "unable to deposit paycheck into my balance", department: "Transfers & Deposits" },
  stolen: { query: "money stolen and card taken", department: "" },
  atm: { query: "machine gave me the wrong cash amount", department: "Cash & ATM" }
};

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function loadDepartments() {
  try {
    const res = await fetch("/categories");
    if (!res.ok) return;
    const data = await res.json();
    if (!data || !Array.isArray(data.categories) || data.categories.length === 0) return;

    const select = document.getElementById("searchDept");
    const previous = select.value;
    select.innerHTML = '<option value="">All Departments</option>';
    data.categories.forEach(item => {
      const opt = document.createElement("option");
      opt.value = item.department;
      opt.textContent = item.department;
      select.appendChild(opt);
    });
    if (data.categories.some(c => c.department === previous)) {
      select.value = previous;
    }

    // Hydrate live counts & proportional queue load bars on the 6 desk cards
    const maxCount = Math.max(...data.categories.map(c => Number(c.ticket_count || 0)), 1);
    data.categories.forEach(item => {
      const dept = item.department;
      document.querySelectorAll("[data-dept-count]").forEach(el => {
        if (el.getAttribute("data-dept-count") === dept) {
          el.textContent = `${Number(item.ticket_count).toLocaleString()} cases`;
        }
      });
      document.querySelectorAll("[data-dept-share]").forEach(el => {
        if (el.getAttribute("data-dept-share") === dept) {
          el.textContent = `${Number(item.share_pct).toFixed(1)}%`;
        }
      });
      document.querySelectorAll("[data-dept-bar]").forEach(el => {
        if (el.getAttribute("data-dept-bar") === dept) {
          const pct = Math.max(12, Math.round((Number(item.ticket_count) / maxCount) * 100));
          el.style.width = `${pct}%`;
        }
      });
    });
  } catch (_) {
    // Keep built-in fallback department options if opened offline
  }
}

function browseDepartmentQueue(department) {
  openWorkspace("search");
  document.getElementById("searchDept").value = department;
  document.getElementById("searchQuery").value = DEPT_DEFAULT_QUERIES[department] || "help";
  submitSearch();
}

function switchTab(tab) {
  const isClassify = tab === "classify";
  document.getElementById("tabBtnClassify").classList.toggle("active", isClassify);
  document.getElementById("tabBtnClassify").setAttribute("aria-selected", String(isClassify));
  document.getElementById("panelClassify").classList.toggle("active", isClassify);

  document.getElementById("tabBtnSearch").classList.toggle("active", !isClassify);
  document.getElementById("tabBtnSearch").setAttribute("aria-selected", String(!isClassify));
  document.getElementById("panelSearch").classList.toggle("active", !isClassify);
}

function openWorkspace(tab = "classify", exampleKey = null) {
  switchTab(tab);
  document.getElementById("workspaceModal").classList.add("open");
  document.body.classList.add("modal-open");
  if (tab === "classify" && exampleKey) {
    runClassifyExample(exampleKey);
  } else if (tab === "search" && exampleKey) {
    runSearchExample(exampleKey);
  }
}

function closeWorkspace() {
  document.getElementById("workspaceModal").classList.remove("open");
  document.body.classList.remove("modal-open");
}

document.getElementById("workspaceModal").addEventListener("click", (e) => {
  if (e.target.id === "workspaceModal") closeWorkspace();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeWorkspace();
});

let lastClassificationSummary = "";

function updateCharCount() {
  const input = document.getElementById("ticketText");
  const counter = document.getElementById("charCount");
  if (input && counter) {
    counter.textContent = `${input.value.length} / 5000`;
  }
}

function clearTicketForm() {
  const input = document.getElementById("ticketText");
  if (input) input.value = "";
  updateCharCount();
  lastClassificationSummary = "";
  const target = document.getElementById("classifyResult");
  target.className = "placeholder";
  target.textContent = "Enter a customer message or pick a quick example to see the recommended department, key phrases, and similar past cases.";
  if (input) input.focus();
}

function clearSearchForm() {
  const query = document.getElementById("searchQuery");
  if (query) query.value = "";
  document.getElementById("searchDept").value = "";
  document.getElementById("searchTopK").value = "5";
  const target = document.getElementById("searchResult");
  target.className = "placeholder";
  target.textContent = "Enter a plain-English question or choose a sample search to find matching customer cases.";
  if (query) query.focus();
}

function copyRoutingSummary(btn) {
  if (!lastClassificationSummary) return;
  const done = () => {
    if (!btn) return;
    const orig = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = orig; }, 1800);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(lastClassificationSummary).then(done).catch(() => {});
    return;
  }
  const helper = document.createElement("textarea");
  helper.value = lastClassificationSummary;
  document.body.appendChild(helper);
  helper.select();
  try { document.execCommand("copy"); done(); } catch (_) {}
  document.body.removeChild(helper);
}

function runClassifyExample(key) {
  const text = CLASSIFY_EXAMPLES[key];
  if (!text) return;
  document.getElementById("ticketText").value = text;
  updateCharCount();
  submitClassification();
}

function runSearchExample(key) {
  const ex = SEARCH_EXAMPLES[key];
  if (!ex) return;
  document.getElementById("searchQuery").value = ex.query;
  document.getElementById("searchDept").value = ex.department;
  submitSearch();
}

function showError(targetId, message) {
  const el = document.getElementById(targetId);
  el.className = "";
  el.innerHTML = "";
  const box = document.createElement("div");
  box.className = "error-box";
  box.textContent = message;
  el.appendChild(box);
}

function buildCasesHtml(items) {
  if (!items || items.length === 0) {
    return '<div class="placeholder" style="padding:10px 0;">No closely matching past cases found. Try broader everyday wording.</div>';
  }
  return `<div class="case-list">${items.map(item => {
    const pct = Math.min(100, Math.max(0, Math.round(Number(item.similarity_score) * 100)));
    return `
      <div class="case-item">
        <div class="case-text">${escapeHtml(item.text)}</div>
        <div class="case-meta">
          <div class="case-tags">
            <strong style="color:var(--brand);">${escapeHtml(item.department)}</strong>
            <span>&middot;</span>
            <span>${escapeHtml(item.topic)}</span>
          </div>
          <span class="match-wrap">
            <span class="match-bar"><span class="match-bar-fill" style="width:${pct}%;"></span></span>
            ${pct}% match
          </span>
        </div>
      </div>
    `;
  }).join("")}</div>`;
}

function renderClassification(data) {
  const confPct = Math.round(Number(data.confidence) * 100);
  const level = String(data.confidence_level || "Low");
  const badgeClass = level === "High" ? "badge-high" : level === "Medium" ? "badge-medium" : "badge-low";

  const phraseHtml = Array.isArray(data.key_terms) && data.key_terms.length > 0
    ? `<div class="phrase-list">${data.key_terms.map(t => `<span class="phrase-pill">${escapeHtml(t.term)}</span>`).join("")}</div>`
    : '<div class="placeholder" style="padding:4px 0;">No standout keywords identified.</div>';

  const topProbs = (data.all_probabilities || []).slice(0, 4);
  const probsHtml = topProbs.map((row, idx) => {
    const pct = Math.min(100, Math.max(0, Math.round(Number(row.probability) * 100)));
    return `
      <div class="prob-row">
        <span class="prob-name">${escapeHtml(row.department)}</span>
        <span class="prob-track"><span class="prob-fill ${idx === 0 ? "" : "muted"}" style="width:${pct}%; display:block;"></span></span>
        <span class="prob-pct">${pct}%</span>
      </div>
    `;
  }).join("");

  const termsText = Array.isArray(data.key_terms) && data.key_terms.length > 0
    ? data.key_terms.map(t => t.term).join(", ")
    : "None";
  lastClassificationSummary = `Department: ${data.department} | Confidence: ${level} (${confPct}%) | Key Phrases: ${termsText}`;

  const target = document.getElementById("classifyResult");
  target.className = "";
  target.innerHTML = `
    <div class="output-header">
      <div>
        <div class="output-kicker">Recommended Department</div>
        <div class="output-title">${escapeHtml(data.department)}</div>
      </div>
      <div class="output-actions">
        <span class="badge ${badgeClass}">${escapeHtml(level)} Confidence (${confPct}%)</span>
        <button type="button" class="btn-copy" onclick="copyRoutingSummary(this)">Copy Summary</button>
      </div>
    </div>

    <div class="sub-heading">Key Phrases Matched</div>
    ${phraseHtml}

    <div class="sub-heading">Department Match Breakdown</div>
    <div class="prob-list">${probsHtml}</div>

    <div class="sub-heading">Similar Past Cases</div>
    ${buildCasesHtml(data.similar_tickets)}
  `;

  const clusterIdx = Object.prototype.hasOwnProperty.call(DEPT_CLUSTERS, data.department)
    ? DEPT_CLUSTERS[data.department]
    : -1;
  window.__constellationScene.triggerPulse(clusterIdx, 1.0);
}

function renderSearchResults(data) {
  const count = Number(data.count || 0);
  const filterText = data.department_filter ? ` in ${escapeHtml(data.department_filter)}` : "";
  const summary = count === 0
    ? `No matching cases found${filterText}`
    : `${count} matching ${count === 1 ? "case" : "cases"} found${filterText}`;

  const target = document.getElementById("searchResult");
  target.className = "";
  target.innerHTML = `
    <div class="output-header">
      <div>
        <div class="output-kicker">Search Results</div>
        <div class="output-title">${summary}</div>
      </div>
    </div>
    ${buildCasesHtml(data.results)}
  `;

  const clusterIdx = data.department_filter && Object.prototype.hasOwnProperty.call(DEPT_CLUSTERS, data.department_filter)
    ? DEPT_CLUSTERS[data.department_filter]
    : (data.results && data.results.length > 0 && Object.prototype.hasOwnProperty.call(DEPT_CLUSTERS, data.results[0].department)
      ? DEPT_CLUSTERS[data.results[0].department]
      : -1);
  window.__constellationScene.triggerPulse(clusterIdx, 1.0);
}

async function submitClassification() {
  const text = document.getElementById("ticketText").value.trim();
  if (text.length < 3) {
    showError("classifyResult", "Please enter at least a few words describing the customer issue.");
    return;
  }

  const btn = document.getElementById("classifyBtn");
  btn.disabled = true;
  btn.textContent = "Routing...";

  try {
    const res = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, top_k_similar: 3, top_k_terms: 5 })
    });
    if (!res.ok) {
      throw new Error("We could not route that message right now. Please enter a short customer message and try again.");
    }
    const data = await res.json();
    renderClassification(data);
  } catch (err) {
    showError(
      "classifyResult",
      err && err.message ? err.message : "Could not connect to the service. Please make sure the app is running."
    );
  } finally {
    btn.disabled = false;
    btn.textContent = "Route Ticket";
  }
}

async function submitSearch() {
  const query = document.getElementById("searchQuery").value.trim();
  if (query.length < 2) {
    showError("searchResult", "Please enter a short question or phrase to search.");
    return;
  }

  const department = document.getElementById("searchDept").value || null;
  const top_k = Number(document.getElementById("searchTopK").value);
  const btn = document.getElementById("searchBtn");
  btn.disabled = true;
  btn.textContent = "Searching...";

  try {
    const res = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k, department })
    });
    if (!res.ok) {
      throw new Error("We could not run that search right now. Please check your search wording and try again.");
    }
    const data = await res.json();
    renderSearchResults(data);
  } catch (err) {
    showError(
      "searchResult",
      err && err.message ? err.message : "Could not connect to the service. Please make sure the app is running."
    );
  } finally {
    btn.disabled = false;
    btn.textContent = "Search Cases";
  }
}

document.getElementById("ticketText").addEventListener("input", updateCharCount);
updateCharCount();

document.getElementById("classifyForm").addEventListener("submit", (e) => {
  e.preventDefault();
  submitClassification();
});

document.getElementById("searchForm").addEventListener("submit", (e) => {
  e.preventDefault();
  submitSearch();
});

const heroQuickSearchForm = document.getElementById("heroQuickSearchForm");
if (heroQuickSearchForm) {
  heroQuickSearchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = document.getElementById("heroQuickSearch").value.trim();
    openWorkspace("search");
    if (!q) {
      document.getElementById("searchQuery").focus();
      return;
    }
    document.getElementById("searchQuery").value = q;
    document.getElementById("searchDept").value = "";
    submitSearch();
  });
}

loadDepartments();
