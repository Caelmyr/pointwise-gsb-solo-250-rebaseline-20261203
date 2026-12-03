"use strict";

const $ = (key) => document.getElementById(key);
const state = {
  catalog: {captures:[],saved:[],samples:[],operations:[],diagnostics:[]},
  capture: null, finding: null, view: "original", category: "Capture",
  pendingFinding: null, archive: null
};

const familyNames = {
  camera: "Camera frames", dark: "Dark reference", flat: "Flat illumination",
  calibration: "Point-spread sweep", fiducials: "Stationary marks"
};

const fields = {
  candidates: [["signal_sigma","Signal threshold",4,"0.1"],["max_spots","Maximum spots",26,"1"]],
  precision: [["signal_sigma","Signal threshold",4,"0.1"],["fit_radius","Fit radius (px)",4,"1"]],
  split: [["first_column","First column","","0.01"],["first_row","First row","","0.01"],
          ["second_column","Second column","","0.01"],["second_row","Second row","","0.01"],
          ["evidence_bic","Required evidence margin",8,"0.1"]],
  drift: [["drift_model","Motion model","affine",["translation","rigid","affine"]],
          ["maximum_drift_gap_s","Largest gap (s)",0.32,"0.01"]],
  "reference-footprint": [["furthest_mark_px","Maximum mark distance (px)",23,"0.1"],
                          ["reference_witness_error_px","Witness limit (px)",0.26,"0.01"],
                          ["minimum_reference_marks","Contributing marks",3,"1"]],
  identities: [["link_dark_s","Dark gap (s)",0.7,"0.01"],["link_distance_px","Link distance (px)",0.60,"0.01"],
               ["minimum_reobservations","Reobservations",2,"1"]],
  resolution: [["frc_threshold","Correlation threshold",0.5,"0.001"],
               ["minimum_ring_pairs","Ring sample pairs",5,"1"]],
  depth: [["axial_max_residual","Axial residual limit",4,"0.1"]],
  "aperture-trace": [["aperture_column","Reference column","","0.01"],["aperture_row","Reference row","","0.01"],
                     ["aperture_radius","Radius (px)",2.8,"0.1"]]
};

function notify(node, text, failed = false) {
  $(node).textContent = text;
  $(node).classList.toggle("error", failed);
}

const status = (text, bad) => notify("status", text, bad);
const findingStatus = (text, bad) => notify("finding-state", text, bad);

async function api(url, init) {
  const reply = await fetch(url, init);
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || "The local request could not be completed.");
  return data;
}

function post(url, data) {
  return api(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
}

function upload(url, file) {
  const form = new FormData();
  form.append("file", file);
  return api(url, {method:"POST", body:form});
}

function choose(label, key) {
  const node = document.createElement("option");
  node.textContent = label;
  node.value = key;
  return node;
}

function format(number) {
  if (number === null || number === undefined) return "Unavailable";
  if (typeof number === "boolean") return number ? "Yes" : "No";
  if (typeof number !== "number") return String(number);
  const abs = Math.abs(number);
  return abs && (abs < 0.001 || abs > 9e6) ? number.toExponential(3)
    : number.toLocaleString(undefined, {maximumFractionDigits:5});
}

function title(key) {
  const words = key.replaceAll("_", " ");
  return words[0].toUpperCase() + words.slice(1);
}

function element(tag, text, css) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}

function selectedOperation() {
  return state.catalog.operations.find((item) => item.id === $("operation").value);
}

function frame() {
  return Math.max(0, Number($("frame-index").value) || 0);
}

function keepResultAccess() {
  $("view-result").disabled = !state.finding;
  if (!state.finding && state.view === "result") state.view = "original";
}

function refreshSourceOptions() {
  const pick = $("family");
  const former = pick.value || "camera";
  pick.replaceChildren();
  const available = state.capture?.family_counts || {camera:0};
  for (const family of Object.keys(available)) pick.append(choose(familyNames[family],family));
  pick.value = former in available ? former : "camera";
  $("frame-index").max = Math.max(0, (available[pick.value] || 1) - 1);
  if (frame() > Number($("frame-index").max)) $("frame-index").value = 0;
}

function freezeControls() {
  const spec = selectedOperation();
  const cameraOperation = ["detector-calibration","candidates","precision","split","depth","reference-footprint"].includes(spec?.id);
  $("family").disabled = cameraOperation;
  if (cameraOperation && $("family").value !== "camera") {
    $("family").value = "camera";
    $("frame-index").value = 0;
    refreshSourceOptions();
    if (state.view !== "result") renderImage();
  }
  const required = spec?.second === "required";
  const optional = spec?.second === "optional";
  const before = $("comparison").value;
  $("compare-wrap").hidden = !(required || optional);
  $("comparison").replaceChildren(choose(required ? "Choose independent source" : "Use current source references",""));
  for (const pick of state.catalog.captures) {
    if (pick.id !== state.capture?.id) $("comparison").append(choose(pick.title,pick.id));
  }
  if (sibling(before)) $("comparison").value = before;
  const target = $("operation-controls");
  target.replaceChildren();
  const controls = fields[spec?.id] || [];
  for (const [id, caption, value, choices] of controls) {
    const div = element("div");
    const name = element("label",caption);
    name.htmlFor = "param-" + id;
    const input = element(Array.isArray(choices) ? "select" : "input");
    input.id = name.htmlFor;
    input.dataset.parameter = id;
    if (Array.isArray(choices)) {
      for (const path of choices) input.append(choose(title(path),path));
    } else {
      input.type = "number";
      input.step = choices;
    }
    input.value = value;
    div.append(name,input);
    target.append(div);
  }
  if (spec?.id === "diagnostics") {
    const label = element("label","Diagnostic");
    label.htmlFor = "param-diagnostic";
    const menu = element("select");
    menu.id = label.htmlFor;
    menu.dataset.parameter = "diagnostic";
    for (const area of state.catalog.diagnostics) menu.append(choose(area.title,area.id));
    target.append(label,menu);
  }
  if (spec?.id === "local-anchor-footprint") buildAnchorControls(target);
  $("measure").disabled = !state.capture || !spec || (required && !$("comparison").value);
}

function sibling(id) {
  return state.catalog.captures.some((source) => source.id === id && id !== state.capture?.id);
}

function category(name, operation) {
  state.category = name;
  for (const tab of document.querySelectorAll("[data-category]")) {
    tab.setAttribute("aria-pressed",tab.dataset.category === name);
  }
  $("operation").replaceChildren();
  for (const item of state.catalog.operations) {
    if (item.category === name) $("operation").append(choose(item.name,item.id));
  }
  if (operation) $("operation").value = operation;
  freezeControls();
}

function tile(name, description, active) {
  const node = element("button",name,"tile" + (active ? " active" : ""));
  node.append(element("small",description));
  return node;
}

function library() {
  $("capture-list").replaceChildren();
  $("finding-list").replaceChildren();
  for (const record of state.catalog.captures) {
    const label = record.provenance.startsWith("Procedural") ? "Teaching" :
      record.provenance.startsWith("Instrument") ? "Instrument" : "Imported";
    const node = tile(record.title,label + " · " + record.camera_frames + " frames",state.capture?.id === record.id);
    node.dataset.captureId = record.id;
    node.addEventListener("click",() => openCapture(record));
    $("capture-list").append(node);
  }
  for (const record of state.catalog.saved) {
    const op = state.catalog.operations.find((item) => item.id === record.operation);
    const node = tile(record.label,op?.name || record.operation,state.finding?.id === record.id);
    node.dataset.findingId = record.id;
    node.addEventListener("click",() => openFinding(record.id));
    $("finding-list").append(node);
  }
  if (!$("capture-list").children.length) $("capture-list").append(element("p","No detector observations open.","hint"));
  if (!$("finding-list").children.length) $("finding-list").append(element("p","Saved measurements appear here.","hint"));
}

function clearFinding() {
  state.finding = null;
  $("finding-empty").hidden = false;
  $("finding-content").hidden = true;
  keepResultAccess();
}

function renderImage() {
  const viewingResult = state.finding && state.view === "result";
  const viewingMask = state.view === "mask";
  const pending = $("optical-image");
  $("view-raw").classList.toggle("selected",state.view === "original");
  $("view-result").classList.toggle("selected",!!viewingResult);
  $("toggle-mask").classList.toggle("selected",viewingMask);
  $("view-raw").setAttribute("aria-pressed",state.view === "original");
  $("view-result").setAttribute("aria-pressed",!!viewingResult);
  $("toggle-mask").setAttribute("aria-pressed",viewingMask);
  $("layer").hidden = !viewingResult;
  $("layer").disabled = !viewingResult;
  $("crosshair").hidden = true;
  $("window-export").hidden = true;
  $("trace-export").hidden = true;
  const show = (source,alt) => {
    if (pending.getAttribute("src") !== source) pending.src = source;
    pending.alt = alt;
  };
  if (viewingResult) {
    const layer = state.finding.result.layers.find((row) => row.id === $("layer").value);
    show("/api/results/" + state.finding.id + "/image/" + layer.id,layer.title);
    $("point-readout").textContent = layer.title + " · " + format(layer.pixels_supported) + " supported pixels";
  } else if (state.capture) {
    const family = $("family").value;
    const query = new URLSearchParams({family,frame:frame(),mask:viewingMask ? 1 : 0});
    show("/api/captures/" + state.capture.id + "/preview.png?" + query,
      viewingMask ? "Independent detector support" : familyNames[family]);
    $("point-readout").textContent = familyNames[family] + " · Frame " + frame() + " · click to read an original pixel";
  }
}

function openCapture(record, preserve = false) {
  if (!preserve) {
    state.pendingFinding = null;
    clearFinding();
  }
  state.capture = record;
  state.view = "original";
  $("source-title").textContent = record.title;
  $("source-kind").textContent = record.provenance;
  $("source-note").textContent = record.source_note;
  $("original-export").hidden = false;
  $("original-export").href = "/api/captures/" + record.id + "/original";
  $("toggle-mask").disabled = false;
  $("frame-index").value = 0;
  refreshSourceOptions();
  freezeControls();
  library();
  renderImage();
  if (!preserve) status("Observation opened.");
}

function anchorBadge(decision) {
  const map = {
    confirmed: ["Confirmed", "ok"],
    rejected_over_limit: ["Over limit · returned", "bad"],
    pending_supplement: ["Pending supplement", "warn"],
    pending_pulse_evidence: ["Pending pulse evidence", "warn"],
    pulse_gate_failed: ["Pulse gate failed", "bad"]
  };
  const [text, cls] = map[decision] || [String(decision), "warn"];
  return element("span", text, "anchor-badge " + cls);
}

function anchorTable(columns, rows) {
  const table = element("table", "anchor-table");
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const col of columns) {
    const th = document.createElement("th");
    th.textContent = col;
    headRow.append(th);
  }
  head.append(headRow);
  table.append(head);
  const body = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const cell of row) {
      const td = document.createElement("td");
      if (cell instanceof Node) td.append(cell);
      else td.textContent = cell === null || cell === undefined || cell === "" ? "—" : String(cell);
      tr.append(td);
    }
    body.append(tr);
  }
  table.append(body);
  return table;
}

function anchorCaptureSelect(select, prefix, selectedId) {
  select.replaceChildren();
  const hinted = state.catalog.captures.filter((record) => record.title.startsWith(prefix));
  const records = hinted.length ? hinted : state.catalog.captures;
  for (const record of records) {
    select.append(choose(record.title + " · " + record.camera_frames + " camera frame(s)", record.id));
  }
  if (selectedId && records.some((record) => record.id === selectedId)) select.value = selectedId;
}

function buildAnchorControls(target) {
  const box = element("div", "anchor-panel");
  const cardLabel = element("label", "Rig work card JSON (mount profile, drives, limits, ruler roles)");
  cardLabel.htmlFor = "anchor-card";
  const card = element("textarea");
  card.id = "anchor-card";
  card.rows = 9;
  card.spellcheck = false;
  card.placeholder = "Paste the work-card.json, or load the teaching card from data/local-anchor-inputs.";
  card.value = state.anchorCardText || "";
  const load = element("button", "outline block", "Load teaching work card");
  load.type = "button";
  load.addEventListener("click", loadAnchorCard);
  card.addEventListener("change", () => { state.anchorCardText = card.value; });

  const grid = element("div", "control-grid");
  const zoneDiv = element("div");
  const zoneLabel = element("label", "Zone to sign for spacing");
  zoneLabel.htmlFor = "anchor-zone";
  const zone = element("select");
  zone.id = "anchor-zone";
  zone.append(choose("Left zone · pulse-81 installable at ratio 0.8", "left"),
              choose("Right zone · pulse-82 installable at ratio 0.2", "right"));
  zone.value = state.anchorSelection?.zone || "left";
  zoneDiv.append(zoneLabel, zone);

  const ratioDiv = element("div");
  const ratioLabel = element("label", "Splitter ratio (left share, optional)");
  ratioLabel.htmlFor = "anchor-ratio";
  const ratio = element("input");
  ratio.id = "anchor-ratio";
  ratio.type = "number";
  ratio.step = "0.01";
  ratio.min = "0";
  ratio.max = "1";
  ratio.placeholder = "auto from pulse";
  ratio.value = state.anchorSelection?.ratio ?? "";
  ratioDiv.append(ratioLabel, ratio);
  grid.append(zoneDiv, ratioDiv);

  const pulseLabel = element("label", "Independent split-pulse original (local witness)");
  pulseLabel.htmlFor = "anchor-pulse";
  const pulse = element("select");
  pulse.id = "anchor-pulse";
  const returnLabel = element("label", "Independent return original (film points + zone ruler)");
  returnLabel.htmlFor = "anchor-return";
  const ret = element("select");
  ret.id = "anchor-return";

  box.append(cardLabel, card, load, grid, pulseLabel, pulse, returnLabel, ret);
  target.append(box);
  anchorCaptureSelect(pulse, "pulse-", state.anchorSelection?.pulse);
  anchorCaptureSelect(ret, "return-", state.anchorSelection?.ret);
  const remember = () => {
    state.anchorSelection = {zone: zone.value, ratio: ratio.value, pulse: pulse.value, ret: ret.value};
  };
  for (const node of [zone, ratio, pulse, ret]) node.addEventListener("change", remember);
  remember();
}

async function loadAnchorCard() {
  try {
    const data = await api("/api/local-anchor/work-card");
    const text = JSON.stringify(data.card, null, 2);
    const card = $("anchor-card");
    if (card) card.value = text;
    state.anchorCardText = text;
    status("Teaching work card loaded into the order options.");
  } catch (error) {
    status(error.message, true);
  }
}

function restoreAnchorControls(record) {
  if (record.operation !== "local-anchor-footprint") return;
  const opt = record.options || {};
  state.anchorCardText = opt.work_card ? JSON.stringify(opt.work_card, null, 2) : "";
  state.anchorSelection = {
    zone: opt.adopted_zone || "left",
    ratio: opt.split_ratio ?? "",
    pulse: opt.pulse_capture_id || (record.source_ids || [])[1] || "",
    ret: opt.return_capture_id || (record.source_ids || [])[2] || ""
  };
  queueMicrotask(() => {
    if ($("anchor-card")) $("anchor-card").value = state.anchorCardText;
    if ($("anchor-zone")) $("anchor-zone").value = state.anchorSelection.zone;
    if ($("anchor-ratio")) $("anchor-ratio").value = state.anchorSelection.ratio;
    if ($("anchor-pulse") && state.anchorSelection.pulse) $("anchor-pulse").value = state.anchorSelection.pulse;
    if ($("anchor-return") && state.anchorSelection.ret) $("anchor-return").value = state.anchorSelection.ret;
  });
}

function drawAnchorSummary(s) {
  const target = $("finding-summary");
  const ad = s.adoption || {};
  const banner = element("div", "anchor-banner " + (
    ad.decision === "confirmed" ? "is-ok" :
    ad.decision === "rejected_over_limit" ? "is-bad" : "is-warn"));
  const head = element("div", "anchor-banner-head");
  head.append(element("strong", "Actual adopted order decision"), anchorBadge(ad.decision));
  banner.append(head);
  const line = element("p");
  line.textContent = `Signed ${ad.adopted_zone} zone · pulse ${ad.pulse_original || "—"}` +
    ` (left ratio ${format(ad.split_ratio_left)}) · return ${ad.return_original || "—"} · ` +
    `spacing ${format(ad.signed_spacing_nm)} nm vs limit ${format(ad.spacing_limit_nm)} nm` +
    (ad.signed_spacing_uncertainty_nm ? ` ± ${format(ad.signed_spacing_uncertainty_nm)} nm (fit propagation)` : "");
  banner.append(line);
  for (const reason of ad.reasons || []) banner.append(element("p", "· " + reason, "anchor-reason"));
  if (ad.other_zone_still_missing) {
    banner.append(element("p", ad.other_zone_still_missing, "anchor-reason"));
  }
  banner.append(element("p", ad.audit_note || "", "hint"));
  target.append(banner);

  const cal = s.calibration || {};
  const calBox = element("details");
  calBox.open = true;
  calBox.append(element("summary",
    `Two-original amplitude calibration · aL=${format(cal.amplitudes_left_right_px?.[0])} px ` +
    `(σ ${format(cal.amplitude_sigma_px?.[0])}), aR=${format(cal.amplitudes_left_right_px?.[1])} px ` +
    `(σ ${format(cal.amplitude_sigma_px?.[1])}) · max residual ${format(cal.max_calibration_model_residual_px)} ` +
    `px / tolerance ${format(cal.tolerance_px)}`));
  const timeRows = (cal.time_points || []).map((tp) => [
    tp.counter, tp.family + " frame " + tp.frame_index, format(tp.exposure_mid_s),
    (tp.drives_left_right || []).join(","), (tp.roles || []).join(" + ")]);
  calBox.append(anchorTable(["Original counter", "Channel frame", "Mid time (s)", "Drives L,R", "Evidence"], timeRows));
  const shiftRows = Object.entries(cal.translations_by_counter || {}).map(([ctr, row]) => [
    ctr, format(row.x), format(row.y), format(row.rms_x_px), row.corners_read]);
  if (cal.working_translation) {
    shiftRows.push([cal.working_counter + " working", format(cal.working_translation.x),
      format(cal.working_translation.y), format(cal.working_translation.rms_x_px),
      cal.working_translation.corners_read]);
  }
  calBox.append(anchorTable(["Time point", "Corner shift x (px)", "Corner shift y (px)", "Corner RMS x", "Corners"], shiftRows));
  target.append(calBox);

  const budget = s.budget || {};
  const budgetBox = element("details");
  budgetBox.open = true;
  budgetBox.append(element("summary",
    `One-pulse budget · both zones co-signable: ${budget.both_zones_co_signable_from_one_pulse ? "YES" : "NO"} ` +
    `(left needs r≥${format(budget.left_ratio_required_for_gate)}; right needs r≤${format(budget.right_ratio_required_for_gate)})`));
  const budgetRows = (budget.installed_configurations || []).map((item) => [
    item.pulse_original, format(item.declared_left_ratio), format(item.expected_left_signal_e),
    format(item.expected_right_signal_e), item.left_signal_gate_pass_by_budget ? "left ≥ gate" : "left below gate",
    item.right_signal_gate_pass_by_budget ? "right ≥ gate" : "right below gate", item.budget_signable_zone]);
  budgetBox.append(anchorTable(["Pulse original", "Declared r(left)", "Expected L signal e", "Expected R signal e",
    "Left budget", "Right budget", "Budget-signable"], budgetRows));
  target.append(budgetBox);

  if (s.pulse) {
    const pulse = s.pulse;
    const pulseBox = element("details");
    pulseBox.open = true;
    const ratio = pulse.ratio_check;
    pulseBox.append(element("summary",
      `Independent pulse ${pulse.capture_title} · fitted left split ${format(pulse.measured_fitted_left_ratio)} ` +
      `vs declared ${format(pulse.declared_left_ratio)}${ratio ? " · read check " + (ratio.pass ? "PASS" : "DIFF") : ""} ` +
      `· local witness only (amplitudes not refit)`));
    const pulseRows = Object.entries(pulse.zones || {}).map(([zone, z]) => [
      zone, format(z.fitted_signal_e), format(z.signal_gate_limit_e),
      z.signal_gate_pass ? "PASS" : "FAIL", format(z.position_deviation_px),
      format(z.position_gate_limit_px), z.position_gate_pass ? "PASS" : "FAIL"]);
    pulseBox.append(anchorTable(["Zone", "Fitted signal (e)", "Signal limit (e)", "Signal gate",
      "Position deviation (px)", "Position tol (px)", "Position gate"], pulseRows));
    target.append(pulseBox);
  }

  if (s["return"]) {
    const ret = s["return"];
    const returnBox = element("details");
    returnBox.open = true;
    const specClock = ret.specimen_frame?.original_clock || {};
    const rulerClock = ret.ruler_frame?.original_clock || {};
    returnBox.append(element("summary",
      `Independent return ${ret.capture_title} · specimen counter ${specClock.frame_id ?? "?"} / ` +
      `ruler counter ${rulerClock.frame_id ?? "?"} · each signed zone uses its own 1000 nm ruler pair`));
    const returnRows = Object.entries(ret.zones || {}).map(([zone, z]) => [
      zone,
      z.specimen_pair?.complete ? format(z.specimen_pair.restored_separation_x_px) : "incomplete",
      z.ruler_pair?.complete ? format(z.ruler_pair.restored_separation_x_px) : "masked/missing",
      format(z.zone_scale_nm_per_reference_px),
      z.spacing_nm === null || z.spacing_nm === undefined ? "—" : format(z.spacing_nm),
      format(z.limit_nm),
      anchorBadge(z.verdict)]);
    returnBox.append(anchorTable(["Zone", "Specimen pair (ref px)", "Ruler pair (ref px)",
      "Scale (nm/ref px)", "Spacing (nm)", "Limit (nm)", "Verdict"], returnRows));
    for (const [zone, z] of Object.entries(ret.zones || {})) {
      for (const reason of z.reasons || []) {
        returnBox.append(element("p", `${zone}: ${reason}`, "anchor-reason"));
      }
    }
    target.append(returnBox);
  }

  const audit = element("details");
  audit.append(element("summary", "Full audit JSON — original time points, origins, every read and residual"));
  audit.append(element("pre", JSON.stringify(s, null, 2)));
  target.append(audit);
}

function drawSummary(summary) {
  const target = $("finding-summary");
  target.replaceChildren();
  if (summary.kind === "local-anchor-footprint") {
    drawAnchorSummary(summary);
    return;
  }
  if (summary.independent_rings) {
    const x = summary.independent_rings.map((row) => row.frequency_cycles_per_unit);
    const curve = summary.independent_rings.map((row) => row.correlation);
    target.append(dataChart("Independent ring correlation",x,[curve],[-1,1],summary.threshold));
  } else if (summary.spatial_fraction_history) {
    const history = summary.spatial_fraction_history;
    target.append(dataChart("Geometric support (violet) and independently accepted area (orange)",
      history.actual_centres_s,[history.geometric_fraction,history.qualified_fraction],[0,1],undefined,false));
  } else if (summary.curve) {
    const curve = summary.curve;
    target.append(dataChart("Point-spread widths across calibrated depth",curve.z_nm,
      [curve.calibrated_x_sigma_px,curve.calibrated_y_sigma_px]));
  }
  let numbers = 0;
  let groups = 0;
  for (const [key,value] of Object.entries(summary)) {
    if (["title","primary_metric","acquisition_provenance"].includes(key)) continue;
    if (value === null || typeof value !== "object") {
      if (numbers++ > 7) continue;
      const row = element("div",undefined,"summary-line");
      row.append(element("span",title(key)),element("span",format(value)));
      target.append(row);
    } else if (groups++ < 7) {
      const details = element("details");
      const caption = Array.isArray(value) ? title(key)+" · "+value.length : title(key);
      const trimmed = Array.isArray(value) ? value.slice(0,12) : value;
      details.append(element("summary",caption),element("pre",JSON.stringify(trimmed,null,2)));
      target.append(details);
    }
  }
}

function dataChart(name,x,lines,range,mark,axisLegend=true) {
  const canvas = element("canvas",undefined,"metric-chart");
  canvas.width = 520;
  canvas.height = 170;
  canvas.setAttribute("aria-label",name);
  canvas.role = "img";
  const plot = canvas.getContext("2d");
  const all = lines.flat().filter(Number.isFinite);
  const [low,high] = range || [Math.min(...all),Math.max(...all)];
  const sx = (value) => 35 + 470*(value-x[0])/(x[x.length-1]-x[0] || 1);
  const sy = (value) => 130 - 110*(value-low)/(high-low || 1);
  plot.fillStyle = "#f4eef9";
  plot.fillRect(0,0,520,170);
  plot.strokeStyle = "#c5b6d3";
  plot.beginPath();
  plot.moveTo(35,20);
  plot.lineTo(35,130);
  plot.lineTo(505,130);
  plot.stroke();
  plot.font = "18px system-ui";
  plot.fillStyle = "#514662";
  plot.fillText(format(low),5,133);
  plot.fillText(format(high),5,22);
  plot.fillText(format(x[0]),36,155);
  plot.textAlign = "right";
  plot.fillText(format(x[x.length-1]),506,155);
  if (mark !== undefined) {
    plot.setLineDash([6,5]);
    plot.beginPath();
    plot.moveTo(35,sy(mark));
    plot.lineTo(505,sy(mark));
    plot.stroke();
    plot.setLineDash([]);
  }
  for (const [series,number] of lines.map((line,i) => [line,i])) {
    plot.strokeStyle = number ? "#bc6c54" : "#572e89";
    plot.lineWidth = 3;
    plot.beginPath();
    let connected = false;
    for (const [i,value] of series.entries()) {
      if (!Number.isFinite(value)) { connected = false; continue; }
      if (connected) plot.lineTo(sx(x[i]),sy(value));
      else plot.moveTo(sx(x[i]),sy(value));
      connected = true;
    }
    plot.stroke();
  }
  const figure = element("figure",undefined,"finding-curve");
  const caption = element("figcaption",name + (axisLegend && lines.length > 1 ? " · X in violet, Y in orange" : ""));
  figure.append(canvas,caption);
  return figure;
}

function showFinding(record) {
  state.finding = record;
  const owner = state.catalog.captures.find((source) => source.id === record.capture_id);
  if (owner && owner.id !== state.capture?.id) openCapture(owner, true);
  state.view = "result";
  $("layer").replaceChildren();
  for (const layer of record.result.layers) $("layer").append(choose(layer.title,layer.id));
  const reading = record.result.summary.primary_metric;
  $("primary-value").textContent = format(reading.value);
  $("primary-unit").textContent = reading.unit || "";
  $("primary-label").textContent = reading.label;
  drawSummary(record.result.summary);
  restoreAnchorControls(record);
  $("finding-empty").hidden = true;
  $("finding-content").hidden = false;
  const base = "/api/results/" + record.id;
  $("report-export").href = base + "/report.csv";
  $("numeric-export").href = base + "/values.zip";
  $("evidence-export").href = base + "/evidence.zip";
  const saved = record.status === "saved";
  $("finding-name").value = record.label || record.result.summary.title;
  $("finding-name").readOnly = saved;
  $("save-finding").disabled = saved;
  $("evidence-export").hidden = !saved;
  $("reproduce").disabled = false;
  findingStatus(saved ? "Saved with the original sources." : "Measurement ready to save.");
  keepResultAccess();
  library();
  renderImage();
}

async function openFinding(id) {
  const pending = api("/api/results/" + id);
  state.pendingFinding = pending;
  $("reproduce").disabled = true;
  status("Opening saved finding…");
  try {
    const record = await pending;
    if (state.pendingFinding !== pending) return;
    const spec = state.catalog.operations.find((item) => item.id === record.operation);
    if (spec) category(spec.category,spec.id);
    showFinding(record);
    if (sibling(record.repeat_capture_id)) $("comparison").value = record.repeat_capture_id;
    status("Saved finding opened.");
  } catch (error) {
    if (state.pendingFinding === pending) status(error.message,true);
  } finally {
    if (state.pendingFinding === pending) {
      state.pendingFinding = null;
      $("reproduce").disabled = false;
    }
  }
}

function prepare(spec) {
  const values = {};
  if (["original","detector-calibration","candidates","precision","split","depth","reference-footprint"].includes(spec.id)) values.frame = frame();
  if (spec.id === "original") values.family = $("family").value;
  if (spec.id === "diagnostics") {
    values.frame = frame();
    values.diagnostic_family = $("family").value;
  }
  for (const input of $("operation-controls").querySelectorAll("[data-parameter]")) {
    if (input.value !== "") values[input.dataset.parameter] = input.type === "number" ? Number(input.value) : input.value;
  }
  if (spec.id === "split") {
    const first = [values.first_column,values.first_row];
    const second = [values.second_column,values.second_row];
    for (const [which,seed] of [["first",first],["second",second]]) {
      if (seed.some(Number.isFinite) && !seed.every(Number.isFinite)) {
        throw new Error("Enter both row and column for the " + which + " source.");
      }
    }
    if (first.every(Number.isFinite)) values.seed_position = first;
    if (second.every(Number.isFinite)) values.second_seed = second;
    for (const key of ["first_column","first_row","second_column","second_row"]) delete values[key];
  }
  if (spec.id === "local-anchor-footprint") {
    const cardText = $("anchor-card")?.value?.trim();
    if (cardText) values.work_card = JSON.parse(cardText);
    values.adopted_zone = $("anchor-zone")?.value || "left";
    const pulseId = $("anchor-pulse")?.value;
    const returnId = $("anchor-return")?.value;
    if (pulseId) values.pulse_capture_id = pulseId;
    if (returnId) values.return_capture_id = returnId;
    const ratio = $("anchor-ratio")?.value;
    if (ratio !== undefined && ratio !== "") values.split_ratio = Number(ratio);
  }
  const advanced = JSON.parse($("options").value || "{}");
  if (!advanced || Array.isArray(advanced) || typeof advanced !== "object") throw new Error("Advanced parameters need a JSON object.");
  return Object.assign(values, advanced);
}

async function run() {
  const source = state.capture;
  const spec = selectedOperation();
  if (!spec || !source) return;
  $("measure").disabled = true;
  status("Measuring the original detector data…");
  try {
    const result = await post("/api/measure",{operation:spec.id,capture_id:source.id,options:prepare(spec),
      repeat_capture_id:spec.second === "none" ? undefined : $("comparison").value || undefined});
    if (state.capture?.id !== source.id) return;
    showFinding(result);
    status(spec.name + " complete.");
  } catch (error) {
    status(error.message,true);
  } finally {
    const current = selectedOperation();
    $("measure").disabled = !state.capture || (current?.second === "required" && !$("comparison").value);
  }
}

async function readPixel(event) {
  const picture = $("optical-image");
  if (!state.capture || !picture.naturalWidth) return;
  const rect = picture.getBoundingClientRect();
  const scale = Math.min(rect.width/picture.naturalWidth,rect.height/picture.naturalHeight);
  const width = picture.naturalWidth*scale;
  const height = picture.naturalHeight*scale;
  const x = Math.floor((event.clientX-rect.left-(rect.width-width)/2)/scale);
  const y = Math.floor((event.clientY-rect.top-(rect.height-height)/2)/scale);
  if (x < 0 || y < 0 || x >= picture.naturalWidth || y >= picture.naturalHeight) return;
  const marker = $("crosshair");
  const overlay = marker.parentElement.getBoundingClientRect();
  marker.style.left = (event.clientX-overlay.left)+"px";
  marker.style.top = (event.clientY-overlay.top)+"px";
  marker.hidden = false;
  const result = state.view === "result" && state.finding;
  const query = new URLSearchParams({column:x,row:y,frame:frame(),family:$("family").value});
  try {
    if (result) {
      const layer = $("layer").value;
      const value = await api("/api/results/" + state.finding.id + "/point/" + layer + "?" + query);
      $("point-readout").textContent = "(" + x + ", " + y + ") · " + format(value.value) + " " + value.unit;
    } else {
      const base = "/api/captures/" + state.capture.id;
      const value = await api(base + "/point?" + query);
      $("point-readout").textContent = "(" + x + ", " + y + ") · " + format(value.adu) +
        " ADU · original " + (value.clock.frame_id ?? "page " + value.clock.index);
      $("window-export").href = base + "/window.zip?" + query;
      $("trace-export").href = base + "/trace?" + query + "&export=csv";
      $("window-export").hidden = false;
      $("trace-export").hidden = false;
      if (selectedOperation()?.id === "split" && $("family").value === "camera") {
        const seed = $("param-first_column").value === "" ? "first" : "second";
        $("param-" + seed + "_column").value = x;
        $("param-" + seed + "_row").value = y;
      }
    }
  } catch (error) {
    status(error.message,true);
  }
}

async function refresh() {
  state.catalog = await api("/api/library");
  library();
}

$("category-nav").addEventListener("click",(event) => {
  if (event.target.dataset.category) category(event.target.dataset.category);
});
$("operation").addEventListener("change",freezeControls);
$("family").addEventListener("change",() => {
  $("frame-index").value = 0;
  refreshSourceOptions();
  state.view = "original";
  renderImage();
});
$("frame-index").addEventListener("change",() => {
  state.view = "original";
  renderImage();
});
$("comparison").addEventListener("change",() => {
  $("measure").disabled = !state.capture || (selectedOperation()?.second === "required" && !$("comparison").value);
});
$("load-sample").addEventListener("click",async () => {
  $("load-sample").disabled = true;
  try {
    const record = await post("/api/samples",{id:$("sample").value});
    await refresh();
    openCapture(record.capture);
  } catch (error) { status(error.message,true); }
  finally { $("load-sample").disabled = false; }
});
$("upload-file").addEventListener("change",() => {
  $("import-capture").disabled = !$("upload-file").files.length;
});
$("upload-form").addEventListener("submit",async (event) => {
  event.preventDefault();
  const raw = $("upload-file").files[0];
  if (!raw) return;
  $("import-capture").disabled = true;
  try {
    const record = await upload("/api/captures",raw);
    await refresh();
    openCapture(record.capture);
    $("upload-file").value = "";
  } catch (error) { status(error.message,true); }
  finally { $("import-capture").disabled = !$("upload-file").files.length; }
});
$("view-raw").addEventListener("click",() => { state.view = "original"; renderImage(); });
$("view-result").addEventListener("click",() => { state.view = "result"; renderImage(); });
$("toggle-mask").addEventListener("click",() => {
  state.view = state.view === "mask" ? "original" : "mask";
  renderImage();
});
$("layer").addEventListener("change",renderImage);
$("optical-image").addEventListener("click",readPixel);
$("measure").addEventListener("click",run);
$("save-form").addEventListener("submit",async (event) => {
  event.preventDefault();
  if (!state.finding || state.pendingFinding) return;
  $("save-finding").disabled = true;
  const active = state.finding;
  try {
    const saved = await post("/api/results/" + active.id + "/save",{label:$("finding-name").value});
    state.catalog.saved = saved.library.saved;
    if (state.finding === active) showFinding(saved);
    else library();
  } catch (error) {
    if (state.finding === active) {
      findingStatus(error.message,true);
      $("save-finding").disabled = false;
    }
  }
});
$("reproduce").addEventListener("click",async () => {
  if (!state.finding || state.pendingFinding) return;
  const active = state.finding;
  $("reproduce").disabled = true;
  findingStatus("Recomputing from original captures…");
  try {
    const reply = await post("/api/results/" + active.id + "/reproduce",{});
    if (state.finding === active) {
      findingStatus(reply.ok ? "Reproduced values and support from the originals." : "Reproduction differs from the saved result.",!reply.ok);
    }
  } catch (error) { if (state.finding === active) findingStatus(error.message,true); }
  finally { if (state.finding === active && !state.pendingFinding) $("reproduce").disabled = false; }
});
$("open-exchange").addEventListener("click",() => $("exchange-dialog").showModal());
$("exchange-file").addEventListener("change",() => {
  state.archive = null;
  $("restore-archive").disabled = true;
  notify("exchange-result","");
});
$("inspect-archive").addEventListener("click",async () => {
  const file = $("exchange-file").files[0];
  if (!file) { notify("exchange-result","Choose an evidence ZIP.",true); return; }
  try {
    const record = await upload("/api/exchange/inspect",file);
    state.archive = file;
    $("restore-archive").disabled = !record.replay.ok;
    notify("exchange-result",record.label + " · Verified original bytes and numerical replay.");
  } catch (error) { notify("exchange-result",error.message,true); }
});
$("restore-archive").addEventListener("click",async () => {
  if (!state.archive) return;
  try {
    const reply = await upload("/api/exchange/restore",state.archive);
    await refresh();
    $("exchange-dialog").close();
    await openFinding(reply.result.id);
  } catch (error) { notify("exchange-result",error.message,true); }
});
refresh().then(() => {
  for (const sample of state.catalog.samples) $("sample").append(choose(sample.title,sample.id));
  category("Capture");
}).catch((error) => status(error.message,true));
