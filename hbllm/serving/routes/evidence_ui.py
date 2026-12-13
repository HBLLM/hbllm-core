"""Customer-Facing HBLLM Evidence Explorer & Conflict Triage UI (Phase 3C).

Serves a static HTML workspace at ``GET /evidence`` requiring a Bearer JWT in the browser
(`sessionStorage`) to interact with fail-closed ``/v1/evidence/*`` and ``/v1/interventions/*`` APIs.
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["evidence-ui"])

_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
}

_EVIDENCE_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HBLLM Evidence — Verified Knowledge &amp; Conflict Triage</title>
<style>
  :root {
    --bg: #f6f8fb;
    --surface: #ffffff;
    --border: #dce2ec;
    --text: #142033;
    --muted: #5a6a82;
    --accent: #1d4ed8;
    --accent-soft: #eff4ff;
    --danger: #b91c1c;
    --danger-bg: #fef2f2;
    --warn: #b45309;
    --warn-bg: #fffbeb;
    --ok: #15803d;
    --ok-bg: #f0fdf4;
    --info: #475569;
    --info-bg: #f1f5f9;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.45;
  }
  header {
    background: #0f172a; color: #f8fafc; padding: 12px 20px;
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
  }
  header .brand { font-weight: 700; font-size: 16px; letter-spacing: -0.01em; }
  header .tagline { font-size: 12px; color: #94a3b8; margin-left: 10px; }
  .auth-bar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  }
  .auth-bar input, .auth-bar select {
    padding: 6px 10px; border-radius: 6px; border: 1px solid #334155;
    background: #1e293b; color: #f8fafc; font-size: 13px;
  }
  .auth-bar button, .btn {
    padding: 6px 12px; border-radius: 6px; border: 1px solid var(--accent);
    background: var(--accent); color: #ffffff; cursor: pointer; font-weight: 500; font-size: 13px;
  }
  .btn-secondary {
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
  }
  .btn-danger {
    background: var(--danger); border-color: var(--danger); color: #fff;
  }
  .btn-ok {
    background: var(--ok); border-color: var(--ok); color: #fff;
  }
  .grid {
    display: grid; grid-template-columns: 310px 1fr 350px; gap: 14px;
    padding: 14px; max-width: 1680px; margin: 0 auto; align-items: start;
  }
  @media (max-width: 1120px) {
    .grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  h2 { margin: 0 0 10px 0; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }
  h3 { margin: 12px 0 6px 0; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  label { display: block; font-size: 12px; color: var(--muted); margin-top: 8px; margin-bottom: 3px; }
  input[type="text"], input[type="password"], input[type="date"], select, textarea {
    width: 100%; padding: 7px 10px; border: 1px solid var(--border);
    border-radius: 6px; font-size: 13px; font-family: inherit;
  }
  textarea { resize: vertical; min-height: 70px; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 600; text-transform: uppercase;
  }
  .b-ok { background: var(--ok-bg); color: var(--ok); }
  .b-warn { background: var(--warn-bg); color: var(--warn); }
  .b-danger { background: var(--danger-bg); color: var(--danger); }
  .b-info { background: var(--info-bg); color: var(--info); }
  .list-item {
    border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    margin-bottom: 8px; background: #fbfcfe;
  }
  .meta-line { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .excerpt {
    margin: 6px 0; padding: 8px 10px; background: var(--accent-soft);
    border-left: 3px solid var(--accent); border-radius: 4px; white-space: pre-wrap; font-size: 13px;
  }
  .abstain-banner {
    background: var(--warn-bg); border: 1px solid #f59e0b; color: #92400e;
    border-radius: 8px; padding: 10px 12px; margin: 10px 0; font-weight: 500;
  }
  .row { display: flex; gap: 8px; align-items: center; margin-top: 8px; }
  .status-msg { font-size: 12px; color: var(--muted); margin-top: 6px; min-height: 16px; }
  pre.replay-box {
    background: #0f172a; color: #e2e8f0; padding: 10px; border-radius: 8px;
    overflow: auto; max-height: 240px; font-size: 12px;
  }
</style>
</head>
<body>
<header>
  <div>
    <span class="brand">HBLLM Evidence</span>
    <span class="tagline">Every answer connected to its evidence</span>
  </div>
  <div class="auth-bar">
    <input id="jwtToken" type="password" placeholder="Paste Bearer JWT..." style="width:220px">
    <button type="button" id="btnConnect">Connect</button>
    <select id="collectionSelect" aria-label="Collection Switcher" style="min-width:190px">
      <option value="">-- Select collection --</option>
    </select>
    <input id="newProject" type="text" placeholder="Project (default)" value="default" style="width:120px">
    <input id="newCollection" type="text" placeholder="New collection ID" style="width:140px">
    <button type="button" id="btnNewCollection" class="btn-secondary">Create Collection</button>
  </div>
</header>

<main class="grid">
  <!-- LEFT PANE: DOCUMENTS & UPLOAD -->
  <section class="card" aria-label="Project Documents">
    <h2>
      <span>Project Documents</span>
      <button type="button" id="btnRefreshDocs" class="btn btn-secondary">Refresh</button>
    </h2>
    <div class="row">
      <div style="flex:1">
        <label for="asOfDate">As-Of Date</label>
        <input id="asOfDate" type="date">
      </div>
      <div style="flex:1">
        <label for="includeSuperseded">Revisions</label>
        <select id="includeSuperseded">
          <option value="true" selected>Include Superseded</option>
          <option value="false">Active Only</option>
        </select>
      </div>
    </div>
    <div id="docList" style="margin-top:10px"></div>

    <h3>Upload Document</h3>
    <form id="uploadForm">
      <label for="uploadFile">File (.pdf, .docx, .xlsx, .csv, .md, .txt)</label>
      <input id="uploadFile" type="file" required>
      <label for="uploadDocId">Document ID</label>
      <input id="uploadDocId" type="text" placeholder="e.g. SPEC-033000" required>
      <div class="row">
        <div style="flex:1">
          <label for="uploadRev">Revision</label>
          <input id="uploadRev" type="text" value="rev-1">
        </div>
        <div style="flex:1">
          <label for="uploadStatus">Status</label>
          <select id="uploadStatus">
            <option value="approved" selected>Approved</option>
            <option value="draft">Draft</option>
            <option value="superseded">Superseded</option>
          </select>
        </div>
      </div>
      <label for="uploadSupersedes">Supersedes Document ID (optional)</label>
      <input id="uploadSupersedes" type="text" placeholder="Predecessor document ID">
      <div class="row">
        <button type="submit" class="btn">Upload &amp; Index</button>
      </div>
      <div id="uploadMsg" class="status-msg"></div>
    </form>
  </section>

  <!-- CENTER PANE: TRACEABLE QUERY & CITATIONS -->
  <section class="card" aria-label="Verified Query Workspace">
    <h2><span>Query &amp; Verified Evidence</span></h2>
    <label for="queryText">Ask a question across project documents</label>
    <textarea id="queryText" placeholder="e.g. Which active specs or drawings conflict with CR-014-Approved?"></textarea>
    <div class="row">
      <select id="queryMode" style="max-width:210px">
        <option value="local" selected>Ask (Focused Answer)</option>
        <option value="multi_hop">Trace Dependencies</option>
        <option value="global_enumeration">Enumerate Clauses</option>
        <option value="global_audit">Full Conflict Audit</option>
      </select>
      <button type="button" id="btnRunQuery" class="btn">Run Query</button>
      <button type="button" id="btnReplay" class="btn btn-secondary" disabled>Audit Replay</button>
    </div>
    <div id="queryStatus" class="status-msg"></div>
    <div id="abstainBox" class="abstain-banner" style="display:none"></div>
    <div id="answerSummary" class="list-item" style="display:none"></div>
    <div id="citationsArea"></div>
    <div id="pathsArea"></div>
    <pre id="replayArea" class="replay-box" style="display:none"></pre>
  </section>

  <!-- RIGHT PANE: CONFLICT TRIAGE & SIGN-OFFS -->
  <section class="card" aria-label="Conflict Triage and Sign-Offs">
    <h2>
      <span>Conflict Triage</span>
      <button type="button" id="btnRefreshConflicts" class="btn btn-secondary">Scan</button>
    </h2>
    <select id="conflictFilter">
      <option value="">All Classifications</option>
      <option value="genuine_contradiction">Contradictions</option>
      <option value="stale_reference_conflict">Stale References</option>
      <option value="indeterminate">Needs Scope Clarification</option>
      <option value="legitimate_supersession">Approved Revisions</option>
      <option value="scoped_difference">Scoped Differences</option>
    </select>
    <div id="conflictList" style="margin-top:10px"></div>

    <h3>Pending Human Sign-Offs</h3>
    <div class="row">
      <button type="button" id="btnRefreshSignoffs" class="btn btn-secondary">Refresh Sign-Offs</button>
    </div>
    <div id="signoffList" style="margin-top:8px"></div>
  </section>
</main>

<script>
(function() {
  const qs = (id) => document.getElementById(id);
  const escapeHtml = (val) => String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

  let lastExecutionId = "";
  const storedTok = window.sessionStorage.getItem("hbllm_evidence_jwt") || "";
  if (storedTok) qs("jwtToken").value = storedTok;

  const getToken = () => {
    const t = qs("jwtToken").value.trim();
    if (t) window.sessionStorage.setItem("hbllm_evidence_jwt", t);
    return t;
  };

  const selectedScope = () => {
    const raw = qs("collectionSelect").value;
    if (!raw) return { project_id: qs("newProject").value.trim() || "default", collection_id: "default" };
    const idx = raw.indexOf("::");
    return idx === -1
      ? { project_id: "default", collection_id: raw }
      : { project_id: raw.slice(0, idx), collection_id: raw.slice(idx + 2) };
  };

  async function apiFetch(path, opts = {}) {
    const token = getToken();
    const headers = Object.assign({}, opts.headers || {});
    if (token) headers["Authorization"] = "Bearer " + token;
    const resp = await fetch(path, Object.assign({}, opts, { headers }));
    const data = await resp.json().catch(() => ({ detail: resp.statusText }));
    if (!resp.ok) throw new Error(data.detail || ("HTTP " + resp.status));
    return data;
  }

  function badgeClass(status) {
    const s = String(status || "").toLowerCase();
    if (s === "approved" || s === "legitimate_supersession" || s === "scoped_difference") return "b-ok";
    if (s === "genuine_contradiction" || s === "stale_reference_conflict" || s === "denied") return "b-danger";
    if (s === "indeterminate" || s === "pending" || s === "draft") return "b-warn";
    return "b-info";
  }

  function friendlyConflictLabel(cls) {
    const map = {
      genuine_contradiction: "Contradiction",
      stale_reference_conflict: "Stale Reference",
      indeterminate: "Needs Clarification",
      legitimate_supersession: "Approved Revision",
      scoped_difference: "Scoped Difference",
    };
    return map[cls] || cls;
  }

  async function loadCollections() {
    const data = await apiFetch("/v1/evidence/collections");
    const sel = qs("collectionSelect");
    const prev = sel.value;
    sel.innerHTML = "";
    if (!data.collections || !data.collections.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "-- No collections yet --";
      sel.appendChild(opt);
      return;
    }
    for (const c of data.collections) {
      const opt = document.createElement("option");
      opt.value = c.project_id + "::" + c.collection_id;
      opt.textContent = c.project_id + " / " + c.collection_id + " (" + c.document_count + " docs)";
      sel.appendChild(opt);
    }
    if (prev) sel.value = prev;
  }

  async function loadDocuments() {
    const { project_id, collection_id } = selectedScope();
    const asOf = qs("asOfDate").value.trim();
    const incSup = qs("includeSuperseded").value;
    const params = new URLSearchParams({ project_id, include_superseded: incSup });
    if (asOf) params.set("as_of_date", asOf);
    const data = await apiFetch("/v1/evidence/collections/" + encodeURIComponent(collection_id) + "/documents?" + params.toString());
    const box = qs("docList");
    if (!data.documents || !data.documents.length) {
      box.innerHTML = '<div class="meta-line">No documents match current filters.</div>';
      return;
    }
    box.innerHTML = data.documents.map((d) => `
      <div class="list-item">
        <div><strong>${escapeHtml(d.doc_id)}</strong> <span class="badge ${badgeClass(d.approval_status)}">${escapeHtml(d.approval_status)}</span></div>
        <div class="meta-line">Rev: ${escapeHtml(d.revision_id)} &middot; Spans: ${escapeHtml(d.span_count)} &middot; Effective: ${escapeHtml(d.effective_from || "open")}</div>
        ${d.supersedes_doc_id ? `<div class="meta-line">Supersedes: ${escapeHtml(d.supersedes_doc_id)}</div>` : ""}
      </div>
    `).join("");
  }

  async function loadConflicts() {
    const { project_id, collection_id } = selectedScope();
    const cls = qs("conflictFilter").value;
    const params = new URLSearchParams({ project_id });
    if (cls) params.set("conflict_class", cls);
    const data = await apiFetch("/v1/evidence/collections/" + encodeURIComponent(collection_id) + "/conflicts?" + params.toString());
    const box = qs("conflictList");
    if (!data.conflicts || !data.conflicts.length) {
      box.innerHTML = '<div class="meta-line">No conflicts found for current filter.</div>';
      return;
    }
    box.innerHTML = data.conflicts.map((cf) => `
      <div class="list-item">
        <div>
          <span class="badge ${badgeClass(cf.conflict_class)}">${escapeHtml(friendlyConflictLabel(cf.conflict_class))}</span>
          <strong style="margin-left:6px">${escapeHtml(cf.doc_a)} &harr; ${escapeHtml(cf.doc_b)}</strong>
        </div>
        <div class="meta-line">${escapeHtml(cf.lineage_explanation)}</div>
        ${cf.requires_human_review ? `<div class="row"><button type="button" class="btn btn-danger btn-escalate" data-cf="${escapeHtml(cf.conflict_id)}">Escalate for Sign-Off</button></div>` : ""}
      </div>
    `).join("");
    for (const btn of box.querySelectorAll(".btn-escalate")) {
      btn.addEventListener("click", async () => {
        try {
          const cfId = btn.getAttribute("data-cf");
          await apiFetch("/v1/evidence/conflicts/" + encodeURIComponent(cfId) + "/escalate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reason: "Escalated from Evidence Explorer" }),
          });
          await loadSignoffs();
        } catch (err) {
          qs("queryStatus").textContent = "Escalation error: " + err.message;
        }
      });
    }
  }

  async function loadSignoffs() {
    const data = await apiFetch("/v1/interventions?status=pending");
    const box = qs("signoffList");
    if (!data.interventions || !data.interventions.length) {
      box.innerHTML = '<div class="meta-line">No pending sign-off tickets.</div>';
      return;
    }
    box.innerHTML = data.interventions.map((it) => `
      <div class="list-item">
        <div><strong>${escapeHtml(it.target || it.intervention_id)}</strong> <span class="badge b-warn">${escapeHtml(it.status)}</span></div>
        <div class="meta-line">${escapeHtml(it.reason)}</div>
        <div class="row">
          <button type="button" class="btn btn-ok btn-resolve" data-id="${escapeHtml(it.intervention_id)}" data-dec="approve">Approve</button>
          <button type="button" class="btn btn-danger btn-resolve" data-id="${escapeHtml(it.intervention_id)}" data-dec="deny">Deny</button>
        </div>
      </div>
    `).join("");
    for (const btn of box.querySelectorAll(".btn-resolve")) {
      btn.addEventListener("click", async () => {
        try {
          const id = btn.getAttribute("data-id");
          const decision = btn.getAttribute("data-dec");
          await apiFetch("/v1/interventions/" + encodeURIComponent(id) + "/resolve", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision, comment: "Resolved in Evidence Explorer" }),
          });
          await loadSignoffs();
        } catch (err) {
          qs("queryStatus").textContent = "Sign-off error: " + err.message;
        }
      });
    }
  }

  async function refreshAll() {
    try {
      await loadCollections();
      await Promise.all([loadDocuments(), loadConflicts(), loadSignoffs()]);
      qs("queryStatus").textContent = "Connected.";
    } catch (err) {
      qs("queryStatus").textContent = "Connection note: " + err.message;
    }
  }

  qs("btnConnect").addEventListener("click", refreshAll);
  qs("collectionSelect").addEventListener("change", () => { loadDocuments(); loadConflicts(); });
  qs("btnRefreshDocs").addEventListener("click", loadDocuments);
  qs("btnRefreshConflicts").addEventListener("click", loadConflicts);
  qs("conflictFilter").addEventListener("change", loadConflicts);
  qs("btnRefreshSignoffs").addEventListener("click", loadSignoffs);

  qs("btnNewCollection").addEventListener("click", async () => {
    try {
      const project_id = qs("newProject").value.trim() || "default";
      const collection_id = qs("newCollection").value.trim();
      if (!collection_id) throw new Error("Enter a new collection ID");
      await apiFetch("/v1/evidence/collections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id, collection_id, name: collection_id }),
      });
      await loadCollections();
      qs("collectionSelect").value = project_id + "::" + collection_id;
      await Promise.all([loadDocuments(), loadConflicts()]);
    } catch (err) {
      qs("queryStatus").textContent = "Create collection error: " + err.message;
    }
  });

  qs("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const { project_id, collection_id } = selectedScope();
      const fileInput = qs("uploadFile");
      if (!fileInput.files || !fileInput.files.length) throw new Error("Select a file");
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("project_id", project_id);
      fd.append("doc_id", qs("uploadDocId").value.trim());
      fd.append("revision_id", qs("uploadRev").value.trim() || "rev-1");
      fd.append("approval_status", qs("uploadStatus").value);
      const sup = qs("uploadSupersedes").value.trim();
      if (sup) fd.append("supersedes_doc_id", sup);
      await apiFetch("/v1/evidence/collections/" + encodeURIComponent(collection_id) + "/documents/upload", {
        method: "POST",
        body: fd,
      });
      qs("uploadMsg").textContent = "Document uploaded and indexed.";
      await Promise.all([loadCollections(), loadDocuments(), loadConflicts()]);
    } catch (err) {
      qs("uploadMsg").textContent = "Upload error: " + err.message;
    }
  });

  qs("btnRunQuery").addEventListener("click", async () => {
    try {
      const { project_id, collection_id } = selectedScope();
      const query = qs("queryText").value.trim();
      if (!query) throw new Error("Enter a query first");
      const asOf = qs("asOfDate").value.trim() || null;
      const includeSup = qs("includeSuperseded").value === "true";
      const mode = qs("queryMode").value;
      const data = await apiFetch("/v1/evidence/collections/" + encodeURIComponent(collection_id) + "/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id, query, mode, as_of_date: asOf, include_superseded: includeSup }),
      });
      lastExecutionId = data.execution_id || "";
      qs("btnReplay").disabled = !lastExecutionId;
      qs("replayArea").style.display = "none";
      qs("queryStatus").textContent = `Execution ${lastExecutionId} · ${data.metrics.latency_ms} ms · ${data.metrics.llm_tokens_used} LLM tokens`;

      if (data.abstained) {
        qs("abstainBox").style.display = "block";
        qs("abstainBox").textContent = "Insufficient verified evidence to answer reliably: " + (data.abstention_reason || "");
        qs("answerSummary").style.display = "none";
      } else {
        qs("abstainBox").style.display = "none";
        qs("answerSummary").style.display = "block";
        qs("answerSummary").innerHTML = `<strong>Verified Answer Summary</strong><div class="excerpt">${escapeHtml(data.answer)}</div>`;
      }

      qs("citationsArea").innerHTML = (data.evidence || []).map((ev) => `
        <div class="list-item">
          <div>
            <strong>${escapeHtml(ev.doc_id)}</strong> @ ${escapeHtml(ev.revision_id || "rev-1")}
            ${ev.page_number ? `<span class="badge b-info">Page ${escapeHtml(ev.page_number)}</span>` : ""}
            ${ev.clause_ref ? `<span class="badge b-info">Clause ${escapeHtml(ev.clause_ref)}</span>` : ""}
          </div>
          <div class="excerpt">${escapeHtml(ev.excerpt)}</div>
          <div class="meta-line">Bytes ${escapeHtml(ev.localized_byte_start ?? ev.byte_start)}..${escapeHtml(ev.localized_byte_end ?? ev.byte_end)} &middot; Hash ${escapeHtml((ev.content_hash || "").slice(0, 12))}</div>
        </div>
      `).join("");

      const paths = data.reasoning_paths || [];
      qs("pathsArea").innerHTML = paths.length
        ? `<h3>Document Relationship Paths</h3>` + paths.map((p) => `<div class="meta-line">${escapeHtml(p.map((e) => e.join(" ")).join("  |  "))}</div>`).join("")
        : "";
    } catch (err) {
      qs("queryStatus").textContent = "Query error: " + err.message;
    }
  });

  qs("btnReplay").addEventListener("click", async () => {
    if (!lastExecutionId) return;
    try {
      const rec = await apiFetch("/v1/evidence/executions/" + encodeURIComponent(lastExecutionId));
      const box = qs("replayArea");
      box.style.display = "block";
      box.textContent = JSON.stringify(rec, null, 2);
    } catch (err) {
      qs("queryStatus").textContent = "Replay error: " + err.message;
    }
  });
})();
</script>
</body>
</html>
"""


@router.get("/evidence", response_class=HTMLResponse)
async def evidence_explorer_ui() -> HTMLResponse:
    """Serve the static customer-facing HBLLM Evidence Explorer UI shell."""
    return HTMLResponse(content=_EVIDENCE_UI_HTML, headers=dict(_SECURITY_HEADERS))
