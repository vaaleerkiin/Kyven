import {createViewer} from "./viewer.js";

const $ = id => document.getElementById(id);
const field = key => $("controls").elements.namedItem(key);
const token = location.hash.slice(1) || sessionStorage.getItem("session");
if (location.hash) {
  history.replaceState(null, "", "/");
  if (sessionStorage.getItem("session") !== token) {
    sessionStorage.removeItem("batch");
    sessionStorage.removeItem("project");
  }
  sessionStorage.setItem("session", token);
}
async function api(path, body = {}, signal) {
  const response = await fetch("/api/" + path, {
    method: "POST", headers: {"Content-Type":"application/json", Authorization:"Bearer " + token},
    body: JSON.stringify(body), signal
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}
function alertUser(message = "") {
  $("alert").hidden = !message;
  $("alert").querySelector("span").textContent = message;
}
$("alert").querySelector("button").onclick = () => alertUser();

let rows = [], selected = null, master = null, defaults, presets, spaces;
let busy = false, importBusy = false, planId = 0, colorId = 0;
let colorsReady = false;
const viewer = createViewer(api, roi => {
  if (locked(selected) || busy) return;
  setRoi(roi);
  change("roi");
}, save, updateSingle);
const active = row => ["queued","running","cancelling"].includes(row?.job?.status);
const complete = row => row.job?.status === "succeeded" && row.job.action === "render" && !row.single;
const pending = row => !!row && !active(row) && !complete(row);
const ready = () => rows.filter(pending);
const follows = row => !!master && row !== master && pending(row);
const locked = row => active(row) || (!!master && row !== master);
const numeric = ["fps","first_frame","last_frame","long_edge","overlap_percent","frame_hold","context_padding"];
const text = ["color_space","ocio_config","name","version","crop_mode","mask_pattern","source_pattern","seed"];
const edges = ["left","top","right","bottom"];
const splitFields = ["split_frames","split_overlap"];
const sampling = ["fps","long_edge","frame_hold","window","overlap_percent","seed","split_enabled",...splitFields];
const shared = [...sampling, "color_space","ocio_config","crop_mode","context_padding"];
const sharedControls = [...shared, ...edges, "custom"];
const clean = value => value.trim().replace(/^"(.*)"$/, "$1");
const pathFields = ["source_pattern", "mask_pattern", "ocio_config", "override"];
function cleanPath(value) {
  const path = value.trim();
  const quoted = path.length >= 2 && ['""', "''", "“”"].includes(path[0] + path.at(-1));
  return quoted ? path.slice(1, -1).trim() : path;
}
const pathLines = value => value.split(/\r\n?|\n/).map(cleanPath).filter(Boolean);
let projects, outputFolder = "";
const root = () => outputFolder;
const overnight = $("overnight"), stallMinutes = $("stallMinutes");

// On narrower desktops the two side panels share the available space.
const onePanel = matchMedia("(800px <= width < 1160px) and (min-height: 500px)");
const stacked = matchMedia("(width < 800px), (height < 500px)");
function setPanel(id, visible) {
  $(id).hidden = !visible;
  $(id + "Toggle").setAttribute("aria-pressed", String(visible));
}
function openPanel(id) {
  if (document.body.classList.contains("expanded")) expandViewer(false);
  if (onePanel.matches) setPanel(id === "shots" ? "inspector" : "shots", false);
  setPanel(id, true);
}
function resetPanels() {
  setPanel("shots", true);
  setPanel("inspector", !onePanel.matches);
}
for (const id of ["shots", "inspector"]) {
  $(id + "Toggle").onclick = () => $(id).hidden ? openPanel(id) : setPanel(id, false);
}
onePanel.onchange = stacked.onchange = resetPanels;
resetPanels();

for (const divider of document.querySelectorAll(".divider")) {
  const id = divider.dataset.panel;
  const panel = $(id), sign = id === "shots" ? 1 : -1;
  const update = width => {
    const min = id === "shots" ? 248 : 310;
    const limit = onePanel.matches ? innerWidth - 465 : (innerWidth - 460) / 2;
    const max = Math.min(540, Math.floor(limit));
    const size = Math.min(max, Math.max(min, width));
    panel.style.flexBasis = width == null ? "" : size + "px";
    divider.setAttribute("aria-valuemin", min);
    divider.setAttribute("aria-valuemax", max);
    divider.setAttribute("aria-valuenow", panel.offsetWidth || size);
  };
  let start, width;
  divider.onpointerdown = event => {
    if (event.button) return;
    start = event.clientX;
    width = panel.offsetWidth;
    divider.setPointerCapture(event.pointerId);
  };
  divider.onpointermove = event => {
    if (divider.hasPointerCapture(event.pointerId)) update(width + sign * (event.clientX - start));
  };
  divider.ondblclick = () => update();
  divider.onkeydown = event => {
    if (event.key === "Enter") update();
    else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      update(panel.offsetWidth + sign * (event.key === "ArrowRight" ? 16 : -16));
    } else return;
    event.preventDefault();
  };
  const fit = () => { if (!stacked.matches) update(parseInt(panel.style.flexBasis) || undefined); };
  window.addEventListener("resize", fit);
  fit();
}

function expandViewer(expand) {
  document.body.classList.toggle("expanded", expand);
  const button = $("maximize");
  button.setAttribute("aria-pressed", String(expand));
  button.title = expand ? "Restore workspace (Esc)" : "Expand viewer (F)";
  button.querySelector("use").setAttribute("href", expand ? "#restore" : "#expand");
  $("screen").focus({preventScroll:true});
}
$("maximize").onclick = () => expandViewer(!document.body.classList.contains("expanded"));
document.addEventListener("keydown", event => {
  if (event.repeat || event.ctrlKey || event.altKey || event.metaKey) return;
  if (event.key === "Escape" && document.body.classList.contains("expanded")) expandViewer(false);
  else if (event.key.toLowerCase() === "f" &&
           !event.target.matches("input:not([type=range]), textarea, select, [contenteditable]")) $("maximize").click();
});

for (const input of [$("paths"), $("root"), ...pathFields.map(field)]) {
  const multiple = input === $("paths");
  input.addEventListener("paste", event => {
    const raw = event.clipboardData?.getData("text/plain");
    if (!raw || input.matches(":disabled") || input.readOnly) return;
    const paths = pathLines(raw);
    if (!multiple && paths.length > 1) {
      event.preventDefault();
      alertUser("Paste one path here. Use Sequence Paths to add multiple shots.");
      return;
    }
    const value = paths.join("\n");
    if (value === raw) return;
    event.preventDefault();
    input.setRangeText(value, input.selectionStart, input.selectionEnd, "end");
    input.dispatchEvent(new Event("input", {bubbles:true}));
    input.dispatchEvent(new Event("change", {bubbles:true}));
  });
  input.addEventListener("change", () => {
    const value = multiple ? pathLines(input.value).join("\n") : cleanPath(input.value);
    if (input.value !== value) input.value = value;
  });
}

function snapshot(portable = false) {
  const items = rows.map(r => {
    const spec = {...r.spec};
    if (portable) {
      if (spec.output_root && spec.output_root !== root()) spec.override = spec.output_root;
      delete spec.output_root;
    }
    return {spec, frame:r.frame, single:r.single, renderFrame:r.renderFrame,
            id:r.job?.id, done:complete(r) || undefined};
  });
  return {items, current:rows.indexOf(selected), master:rows.indexOf(master),
          overnight:overnight.checked, stall_minutes:stallMinutes.valueAsNumber};
}
function save() {
  sessionStorage.setItem("batch", JSON.stringify({...snapshot(), root:root()}));
  projects?.changed();
}
function restore(data, jobs, portable = false) {
  overnight.checked = !overnight.disabled && data.overnight === true;
  const mins = data.stall_minutes;
  stallMinutes.value = Number.isInteger(mins) && mins >= 1 && mins <= 1440 ? mins : 60;
  showOvernight();
  const byId = new Map(jobs.map(j => [j.id, j]));
  rows = data.items.map(item => {
    const spec = {...defaults, ...item.spec};
    if (portable) spec.output_root = item.spec.override || root();
    let job = byId.get(item.id);
    if (portable && job && (job.spec.web_id !== spec.web_id ||
        job.spec.source_pattern !== spec.source_pattern || job.spec.output_root !== spec.output_root)) job = null;
    if (!job && item.done) job = {id:item.id, status:"succeeded", action:"render",
      message:"Marked done in the saved project. EXRs have not been rechecked."};
    return {spec, job, frame:item.frame, single:item.single, renderFrame:item.renderFrame};
  });
  master = rows[data.master] || null;
  syncMaster();
  $("importer").hidden = !!rows.length;
  select(rows[data.current] || rows[0] || null);
  selected?.element.scrollIntoView({block:"nearest"});
}
function showOvernight() {
  $("overnightHelp").hidden = !overnight.checked;
  stallMinutes.disabled = !overnight.checked;
}
overnight.onchange = () => { showOvernight(); save(); };
stallMinutes.oninput = save;
function setRoi(box) {
  edges.forEach((name, i) => field(name).value = box?.[i] ?? (i < 2 ? 0 : ""));
}
function read() {
  const spec = {};
  for (const name of numeric) spec[name] = Number(field(name).value);
  for (const name of text) {
    spec[name] = pathFields.includes(name) ? cleanPath(field(name).value) : clean(field(name).value);
  }
  spec.window = Number(field("window").value === "custom" ? field("custom").value : field("window").value);
  spec.roi = edges.every(k => field(k).value !== "") ? edges.map(k => Number(field(k).value)) : null;
  spec.overwrite = field("overwrite").checked;
  if (!$("splitSettings").hidden) {
    spec.split_enabled = field("split_enabled").checked;
    for (const name of splitFields) spec[name] = Number(field(name).value);
  }
  spec.override = cleanPath(field("override").value);
  spec.output_root = spec.override || root();
  return spec;
}
function updateSingle() {
  $("single").disabled = busy || active(selected) || !viewer.hasFrame();
}
function clearResult(row) {
  row.job = null;
  row.single = false;
  row.renderFrame = undefined;
}
function validArea({crop_mode, roi}) {
  return crop_mode !== "manual" || (roi?.every(Number.isInteger) && roi[0] < roi[2] && roi[1] < roi[3]);
}
function copySettings(source, row, keys) {
  const spec = source.spec;
  for (const key of keys) {
    const value = spec[key];
    if (row.spec[key] === value || (key === "roi" && value.every((v,i) => v === row.spec.roi?.[i]))) continue;
    row.spec[key] = key === "roi" ? [...value] : value;
    // Keep errors and single-frame results visible. Only a cached processing area is stale.
    if (row.job?.status === "succeeded" && row.job.action !== "render") clearResult(row);
  }
}
function followMaster(row) {
  if (!follows(row) || !validArea(master.spec) || !master.spec.color_space) return;
  copySettings(master, row, master.spec.crop_mode === "manual" ? [...shared, "roi"] : shared);
}
function syncMaster() {
  if (master) rows.forEach(followMaster);
}
function showSharing() {
  const linked = follows(selected), readOnly = locked(selected);
  const isMaster = !!master && selected === master;
  $("sharing").hidden = !selected;
  $("sharing").classList.toggle("linked", isMaster || linked);
  $("master").checked = isMaster;
  $("master").disabled = busy || importBusy || !selected || (!isMaster && (!pending(selected) || !colorsReady));
  $("pendingCount").hidden = !!master && !isMaster;
  $("pendingCount").textContent = ready().length + " pending";
  $("editMaster").hidden = !master || isMaster;
  const hint = $("masterHint");
  if (linked) hint.textContent = "Color, FPS, size, crop and sampling follow " + master.spec.name + ".";
  else if (isMaster) hint.textContent = "Color, FPS, size, crop and sampling sync to all pending and new shots.";
  else if (!pending(selected)) hint.textContent = "Submitted and completed shots keep their settings.";
  else hint.textContent = "Share color, FPS, size, crop and sampling with all pending and new shots.";
  for (const name of sharedControls) field(name).disabled = readOnly;
  for (const name of splitFields) field(name).disabled = readOnly || $("splitOptions").hidden;
  field("custom").disabled = readOnly || $("customField").hidden;
  $("findColor").disabled = readOnly || !colorsReady;
  $("apply").hidden = !!master || rows.length < 2;
  $("apply").disabled = busy || importBusy || active(selected);
}
function showFields() {
  const crop = field("crop_mode").value;
  $("manual").hidden = crop !== "manual";
  $("maskField").hidden = crop !== "auto";
  $("padding").hidden = crop === "full";
  $("customField").hidden = field("window").value !== "custom";
  $("splitOptions").hidden = !field("split_enabled").checked;
  field("split_overlap").max = Math.floor(Number(field("split_frames").value) / 3);
  for (const name of ["name","first_frame","last_frame","source_pattern"]) field(name).disabled = !selected;
  for (const id of ["sourceField","overrideField","actions"]) $(id).hidden = !selected;
  $("settings").disabled = busy || active(selected);
  for (const id of ["prepare","refresh","render"]) $(id).disabled = busy || active(selected);
  updateSingle();
  showSharing();
  $("inspectorTitle").textContent = selected?.spec.name || "";
  $("inspectorTitle").title = $("inspectorTitle").textContent;
  const spec = selected?.spec || defaults;
  $("outPath").textContent = outputPath(spec, "alpha.####.exr");
  $("copyPath").hidden = !(spec.output_root && spec.name);
}
function outputPath(spec, file) {
  const separator = spec.output_root?.startsWith("/") ? "/" : "\\";
  return [(spec.output_root || "…").replace(/[\\/]+$/, ""), spec.name || "shot",
          spec.version || "…", file].join(separator);
}
function options(control, choices) {
  control.replaceChildren(...choices.map(value => new Option(value, value)));
}

const spaceSelect = field("color_space"), query = $("colorQuery"), results = $("colorResults");
// Older adapters also return just the two native spaces if the OCIO import fails.
const missingOcio = () => spaces.length === 2 && spaces.includes("sRGB") && spaces.includes("Linear Rec.709");
const normalize = text => text.toLowerCase().replace(/[-._/()\s]/g, "");
function searchColors() {
  const words = query.value.trim().split(/\s+/).map(normalize);
  const items = [];
  for (const option of spaceSelect.options) {
    let key = normalize(option.text);
    if (key.includes("slog") || key.includes("sgamut")) key += "sony";
    if (!option.value || !words.every(word => key.includes(word))) continue;
    const button = label("button", option.text);
    button.type = "button";
    button.onclick = () => {
      spaceSelect.value = option.value;
      toggleSearch(false);
      spaceSelect.focus();
      change("color_space");
    };
    items.push(button);
  }
  const empty = missingOcio() ? "Only sRGB and Linear Rec.709 are available."
                              : "No matches in this OCIO configuration.";
  results.replaceChildren(...(items.length ? items : [label("small", empty)]));
  results.scrollTop = 0;
}
function toggleSearch(open) {
  $("findColor").setAttribute("aria-expanded", String(open));
  spaceSelect.hidden = open;
  results.hidden = query.hidden = !open;
  query.value = "";
  if (open) {
    searchColors();
    query.focus();
  }
}
$("findColor").onclick = () => toggleSearch(query.hidden);
query.oninput = searchColors;
$("colors").onkeydown = event => {
  if (query.hidden) return;
  if (event.key === "Escape") {
    toggleSearch(false);
    spaceSelect.focus();
  } else if (event.key === "Enter" && event.target === query) {
    if (results.childElementCount === 1) results.querySelector("button")?.click();
    else results.querySelector("button")?.focus();
  } else if (event.key === "ArrowDown") {
    (event.target === query ? results.querySelector("button") : event.target.nextElementSibling)?.focus();
  } else if (event.key === "ArrowUp") {
    (event.target.previousElementSibling || query).focus();
  } else return;
  event.preventDefault();
};
$("colors").onfocusout = event => {
  if (!query.hidden && !$("colors").contains(event.relatedTarget)) toggleSearch(false);
};
async function setColors(spec) {
  const id = ++colorId;
  const config = spec.ocio_config;
  const space = spec.color_space;
  $("colorWarning").hidden = !missingOcio();
  toggleSearch(false);
  // Keep the new shot's value while its project configuration loads.
  options(spaceSelect, [space]);
  colorsReady = false;
  $("findColor").disabled = true;
  try {
    const choices = config ? (await api("colors", {config})).spaces : [...spaces];
    if (id !== colorId) return;
    if (!selected) choices.unshift("auto");
    const groups = new Map();
    for (const name of choices) {
      const group = ["auto", "sRGB", "Linear Rec.709", "ACEScg"].includes(name) ? "Common"
        : /s-log/i.test(name) ? "Sony Log" : /log|bmdfilm|davinci intermediate/i.test(name) ? "Camera Log"
        : "Other spaces";
      if (!groups.has(group)) groups.set(group, []);
      groups.get(group).push(name);
    }
    spaceSelect.replaceChildren();
    if (missingOcio() && space && !choices.includes(space)) {
      // Preserve the artist's saved profile until the dependency is available again.
      spaceSelect.append(new Option(space + " (unavailable)", space));
    } else if (!choices.includes(space)) {
      spaceSelect.append(new Option("Select a color space", ""));
      if (!selected || (pending(selected) && !follows(selected))) {
        spec.color_space = "";
        drawRows();
        save();
      }
      if (space) alertUser("The selected config does not include “" + space + "”. Choose another space.");
    }
    for (const title of ["Common","Sony Log","Camera Log","Other spaces"]) {
      if (!groups.has(title)) continue;
      const group = document.createElement("optgroup");
      group.label = title;
      options(group, groups.get(title));
      spaceSelect.append(group);
    }
    const auto = spaceSelect.querySelector('[value="auto"]');
    if (auto) auto.text = "Auto · Linear Rec.709 for EXR, sRGB for other files";
    spaceSelect.value = spec.color_space;
    colorsReady = true;
    showSharing();
  } catch (error) {
    if (id === colorId) alertUser(error.message);
  }
}
$("reloadColors").onclick = async () => {
  $("reloadColors").disabled = true;
  try {
    spaces = (await api("colors", {config:""})).spaces;
    if (missingOcio()) {
      alertUser("OpenColorIO is still unavailable. Check the alpha-web.cmd window for installation errors.");
      return;
    }
    alertUser();
    await setColors(selected?.spec || defaults);
    viewer.update(selected, locked(selected));
  } catch (error) {
    alertUser(error.message);
  } finally {
    $("reloadColors").disabled = false;
  }
};
function select(row) {
  selected = row;
  const spec = row?.spec || defaults;
  for (const name of [...text, ...numeric, "override"]) {
    if (name !== "color_space") field(name).value = spec[name] ?? "";
  }
  $("config").open = !!spec.ocio_config;
  setColors(spec);
  field("window").value = presets.includes(spec.window) ? spec.window : "custom";
  field("custom").value = spec.window;
  field("overwrite").checked = spec.overwrite;
  field("split_enabled").checked = !!spec.split_enabled;
  for (const name of splitFields) field(name).value = spec[name] ?? field(name).defaultValue;
  setRoi(spec.roi);
  showFields();
  drawRows();
  workload();
  viewer.update(row, locked(row));
  save();
}
$("master").onchange = () => {
  if ($("master").checked && (!$("controls").reportValidity() || !validArea(selected.spec))) {
    $("master").checked = false;
    if (!validArea(selected.spec)) alertUser("Draw a valid Manual ROI before sharing this shot’s settings.");
    return;
  }
  master = $("master").checked ? selected : null;
  syncMaster();
  select(selected);
};
$("editMaster").onclick = () => {
  select(master);
  master.element.scrollIntoView({block:"nearest"});
};
function change(name) {
  if (busy || active(selected)) return;
  if (locked(selected) && (sharedControls.includes(name) || name === "roi")) return;
  if (name === "color_space" || name === "ocio_config") alertUser();
  if (name === "custom") {
    const input = field("custom");
    input.value = Math.max(9, Math.min(993, Math.round((Number(input.value) - 1) / 8) * 8 + 1));
  }
  if (name === "crop_mode" && field(name).value === "manual" && !field("right").value) {
    const size = viewer.size();
    if (size) setRoi([0,0,...size]);
  }
  const spec = selected?.spec || defaults;
  const values = read();
  const key = name === "custom" ? "window" : edges.includes(name) ? "roi" : name;
  spec[key] = values[key];
  if (key === "crop_mode" && spec.crop_mode === "manual") spec.roi = values.roi;
  if (key === "override") spec.output_root = values.output_root;
  if (name === "ocio_config") setColors(spec);
  if (selected) {
    const rejoining = master && selected !== master && complete(selected);
    clearResult(selected);
    if (rejoining) {
      followMaster(selected);
      return select(selected);
    }
    if (selected === master) syncMaster();
    viewer.update(selected, locked(selected), 150);
  }
  showFields();
  drawRows();
  workload();
  save();
}
$("controls").onchange = e => { if (e.target.name) change(e.target.name); };
$("controls").onsubmit = e => e.preventDefault();
function applyFolder(path, project, jobs) {
  if (!defaults) return;
  $("root").value = defaults.output_root = outputFolder = path;
  if (project) {
    $("paths").value = "";
    if (jobs.length) receivedJobs();
    return restore(project, jobs, true);
  }
  rows.forEach(row => {
    if (active(row) || row.spec.override) return;
    if (row.spec.output_root !== root() && (row.job || row.single)) clearResult(row);
    row.spec.output_root = root();
  });
  syncMaster();
  select(selected);
}
$("root").onchange = () => applyFolder(cleanPath($("root").value));
const projectOptions = {
  api, cleanPath, alertUser, root, snapshot:() => snapshot(true), apply:applyFolder,
  locked:() => busy || importBusy || rows.some(active),
  lock(value) {
    if (value) viewer.pause();
    busy = value;
    $("add").disabled = value || importBusy;
    showFields();
    drawRows();
  }
};
function showSplitPlan(plan, count, limit) {
  const {sections, blends} = plan;
  if (!sections) {
    $("splitSummary").textContent = "Full shot · " + count + " frames fit in one section.";
    return;
  }
  const length = blends[0][1] - blends[0][0] + 1;
  const prefix = limit !== selected.spec.split_frames ? "Recovery · Max " + limit + " · " : "";
  $("splitSummary").textContent = prefix + sections.length + " sections · " + blends.length
    + (blends.length === 1 ? " join" : " joins") + " · " + length + "-frame blend";
  $("splitPlan").hidden = $("splitRisk").hidden = false;
  const nodes = ["#", "Section", "View blend"].map(v => label("small", v));
  const range = ([a,b]) => a + "–" + b;
  sections.forEach((section, i) => {
    nodes.push(label("small", i + 1), label("small", range(section)));
    if (!i) return nodes.push(label("small", "—"));
    const blend = blends[i - 1], button = label("button", range(blend));
    button.type = "button";
    button.title = "View the center of this blend";
    button.onclick = () => viewer.seek(Math.floor((blend[0] + blend[1]) / 2));
    nodes.push(button);
  });
  $("splitRanges").replaceChildren(...nodes);
}
async function workload() {
  const id = ++planId;
  const info = $("workload");
  $("splitPlan").hidden = $("splitRisk").hidden = true;
  $("splitSummary").textContent = "";
  if (!selected) {
    info.textContent = "New shots will use these settings.";
    return;
  }
  const s = selected.spec;
  const count = s.last_frame - s.first_frame + 1;
  if (count < 1) {
    info.textContent = "Last frame must be at least the first frame.";
    return;
  }
  try {
    const limit = (!pending(selected) && selected.job?.split_limit) || s.split_frames;
    const w = await api("workload", {count, first_frame:s.first_frame, window:s.window,
      hold:s.frame_hold, overlap:s.overlap_percent, split_enabled:s.split_enabled,
      split_frames:limit, split_overlap:s.split_overlap});
    if (id !== planId) return;
    if (s.split_enabled) showSplitPlan(w, count, limit);
    info.textContent = count + " frames · " + w.held + (w.sections ? " held incl. overlap" : " held")
      + " · Padding +" + (w.padded-w.held)
      + "\n" + w.windows + " windows · " + w.frames_per_step + " frames/step";
  } catch (error) { if (id === planId) info.textContent = error.message; }
}

function label(tag, value, className = "") {
  const el = document.createElement(tag);
  el.textContent = value;
  el.className = className;
  return el;
}
function statusText(row) {
  const j = row.job;
  if (!j) return row.spec.missing ? "Missing · " + row.spec.missing : "Ready";
  return {queued:"Queued", running:Math.round(100*j.progress) + " %", cancelling:"Cancelling…",
          cancelled:"Cancelled", failed:"Failed",
          succeeded:j.action !== "render" ? "Cached" : row.single
            ? "Frame " + (row.renderFrame ?? j.result?.first_frame ?? row.frame) + " ready" : "Done"}[j.status];
}
function verifiedText(row) {
  const count = row.single ? 1 : row.spec.last_frame - row.spec.first_frame + 1;
  return (row.job.verified ?? 0) + "/" + count + " verified";
}
// Existing queues store plain server errors. Keep the original text for diagnostics.
function failureInfo({job, spec, single}) {
  const error = job.error?.trim() || "The server did not report a reason.";
  const file = error.match(/^(?:[^\n]*[\\/])?(alpha\.-?\d+\.exr) already exists\./i)?.[1];
  const missing = error.match(/^Missing frame (-?\d+)\b/);
  let reason = error.split("\n", 1)[0], hint = "";
  if (file) {
    reason = file + " already exists in " + spec.version + ".";
    hint = "Render Current Frame writes to this sequence. To keep the file, leave Overwrite Existing EXRs off. Click Show shot, choose an unused Version with +, then click " +
      (single ? "Render Current Frame." : "Render Shot.");
  } else if (missing) {
    reason = "Missing input frame " + missing[1] + ".";
    hint = "Check the source and mask paths, the frame range and the connection to the drive.";
  }
  const details = [error, hint, file && outputPath(spec, file),
    job.message && "Last stage · " + job.message].filter(Boolean).join("\n\n");
  return {reason, details, file};
}
function showFailure(failures) {
  const row = selected?.job?.status === "failed" ? selected : failures.at(-1);
  const button = $("failure");
  button.hidden = !row;
  if (!row) return;
  const {reason, details, file} = failureInfo(row);
  const title = "Failed · " + row.spec.name;
  if ($("failureShot").textContent !== title) $("failureShot").textContent = title;
  if ($("failureSummary").textContent !== reason) $("failureSummary").textContent = reason;
  button.title = title + "\n" + reason;
  button.onclick = () => {
    const dialog = $("failureDialog");
    $("failureTitle").textContent = title;
    $("failureMessage").textContent = details;
    $("failureMessage").scrollTop = 0;
    $("copyFailure").textContent = "Copy error";
    $("showFailedShot").onclick = () => {
      dialog.close();
      select(row);
      if (file) {
        openPanel("inspector");
        field("version").closest("details").open = true;
        field("version").focus();
      } else {
        openPanel("shots");
        row.element.querySelector(".pick").focus();
      }
    };
    dialog.showModal();
  };
}
$("closeFailure").onclick = () => $("failureDialog").close();
$("copyFailure").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("failureTitle").textContent + "\n" + $("failureMessage").textContent);
    $("copyFailure").textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren($("failureMessage"));
    $("copyFailure").textContent = "Press Ctrl+C";
  }
};
// A reply from the web adapter, a queue report and a change of stage are independent.
let observed, lastReply = 0, pollError = "";
function receivedJobs() {
  lastReply = performance.now();
  pollError = "";
  if ($("connection").className === "online") return;
  $("connection").textContent = "Kyven Server · Local";
  $("connection").className = "online";
}
function duration(seconds) {
  const mins = Math.floor(seconds / 60);
  const pad = n => String(n).padStart(2, "0");
  return (mins >= 60 ? Math.floor(mins / 60) + ":" : "") + pad(mins % 60) + ":" + pad(seconds % 60);
}
function showActivity() {
  const panel = $("activity");
  const row = rows.find(r => ["running","cancelling"].includes(r.job?.status)) || rows.find(active);
  panel.hidden = !row;
  if (!row) {
    observed = null;
    return;
  }
  const job = row.job, now = performance.now();
  const signature = JSON.stringify([job.status, job.progress, job.message, job.verified]);
  if (observed?.id !== job.id) observed = {id:job.id, start:now};
  if (observed.signature !== signature) Object.assign(observed, {signature, changed:now});
  const since = stamp => Math.floor((now - stamp) / 1000);
  const age = since(lastReply), stale = !!pollError || age >= 6;
  const waiting = job.status === "queued";
  const stage = job.status === "running"
    ? (job.message || "Starting…").replace("Temporal fusion step", "Sampler · Temporal fusion step")
        .replace(/Decoding alpha|Encoding temporal guides/, "VAE · $&")
    : statusText(row);
  $("activeShot").textContent = $("activeShot").title = row.spec.name;
  $("activeProgress").textContent = waiting ? "" : Math.round(job.progress * 100) + "%";
  if ($("activeStage").textContent !== stage) $("activeStage").textContent = stage;
  const unchanged = job.unchanged_seconds == null ? since(observed.changed) : job.unchanged_seconds;
  const clocks = [];
  if (!waiting) {
    clocks.push(job.elapsed_seconds == null ? "Watching " + duration(since(observed.start))
                                           : "Elapsed " + duration(job.elapsed_seconds));
    clocks.push("Unchanged " + duration(unchanged));
    if (job.report_seconds != null) clocks.push("Queue report " + (job.report_seconds + age) + "s ago");
  }
  clocks.push("Web reply " + age + "s ago", rows.filter(r => r.job?.status === "queued").length + " queued");
  $("activityTimes").replaceChildren(...clocks.map(s => label("span", s)));
  panel.classList.toggle("stale", stale);
  let note = "";
  if (stale) {
    $("connection").textContent = "Reconnecting…";
    $("connection").className = "offline";
    note = "Showing the last known stage. Waiting for Alpha Web to respond. " + pollError;
  } else if (!waiting && unchanged >= Math.min(300, (job.stall_minutes || 60) * 30)) {
    note = "No new progress reported. " + (job.overnight ? "Overnight stall limit " + job.stall_minutes + " min. " : "")
      + "A long step can still be working.";
  }
  $("activityNotice").hidden = !note;
  if ($("activityNotice").textContent !== note) $("activityNotice").textContent = note;
}
setInterval(() => { if (observed) showActivity(); }, 1000);
function drawRows() {
  showActivity();
  const list = $("rows"), running = rows.filter(active), pendingCount = ready().length;
  $("total").textContent = rows.length;
  const failures = rows.filter(row => row.job?.status === "failed");
  showFailure(failures);
  const summary = rows.length ? rows.filter(complete).length + " of " + rows.length
    + " completed · " + failures.length + " failed" : "";
  if ($("summary").textContent !== summary) $("summary").textContent = summary;
  $("start").disabled = busy || !pendingCount;
  $("start").querySelector("span").textContent = "Run Queue" + (pendingCount ? " · " + pendingCount : "");
  $("stop").hidden = !running.length;
  $("more").hidden = !rows.length;
  $("root").disabled = $("loadProject").disabled = busy || importBusy || running.length > 0;
  // Chromium can leave a long path scrolled beyond its ellipsis when disabled.
  if ($("root").disabled) $("root").scrollLeft = 0;
  $("saveProject").disabled = busy || importBusy || !root();
  $("root").title = root();
  if (!rows.length) $("importer").hidden = false;
  const nodes = rows.map((row, i) => {
    const s = row.spec, job = row.job;
    // Keep focus and pointer targets intact when the selected shot changes on blur.
    const div = row.element ||= label("div", "", "row");
    div.classList.toggle("selected", row === selected);
    const pick = div.firstElementChild || label("button", "", "pick");
    pick.title = [s.name, s.source_pattern, s.color_space].join("\n");
    pick.setAttribute("aria-pressed", String(row === selected));
    pick.onclick = event => {
      select(row);
      if (event.detail) $("screen").focus({preventScroll:true});
    };
    const name = label("span", s.name || "Shot " + (i+1), "shotName");
    const planned = s.split_enabled && s.last_frame - s.first_frame + 1 > s.split_frames;
    const range = label("span", s.first_frame + " – " + s.last_frame
      + (planned && (pending(row) || job?.status === "queued") ? " · Split" : ""), "range");
    const space = label("span", s.color_space, "shotColor");
    const state = label("span", statusText(row), "status " + (job?.status || ""));
    if ((job?.overnight || job?.split) && job.status !== "queued") {
      state.classList.add("overnightJob");
      if (job.split) state.prepend("Split · ");
      const verifying = job.verified || job.status !== "running" || /verifying/i.test(job.message);
      state.append(label("small", verifying ? verifiedText(row) : "EXR check pending", "verified"));
    }
    if (active(row) && job.status !== "queued") {
      const meter = document.createElement("progress");
      meter.value = job.progress;
      meter.setAttribute("aria-label", "Progress for " + s.name);
      state.append(meter);
    }
    pick.replaceChildren(name, range, space, state);
    if (job?.status === "failed") {
      const {reason} = failureInfo(row);
      pick.append(label("span", reason, "failureReason"));
      pick.title += "\n" + reason;
    }
    if (row === master) pick.append(label("span", "Master", "masterBadge"));
    const remove = div.lastElementChild || label("button", "", "remove");
    remove.textContent = active(row) ? "■" : "×";
    remove.title = (active(row) ? "Cancel " : "Remove ") + s.name;
    remove.setAttribute("aria-label", remove.title);
    remove.disabled = busy || job?.status === "cancelling";
    remove.onclick = () => {
      if (active(row)) return cancel([row]);
      if (row === master) master = null;
      rows.splice(i,1);
      select(selected === row ? rows[i] || rows.at(-1) || null : selected);
    };
    if (!div.firstElementChild) div.append(pick, remove);
    return div;
  });
  if (nodes.length !== list.children.length || nodes.some((n,i) => n !== list.children[i])) {
    list.replaceChildren(...nodes);
  }
  const job = selected?.job;
  $("jobInfo").hidden = !job;
  $("jobInfo").classList.toggle("live", active(selected));
  if (job) {
    $("jobInfo").classList.toggle("error", !!job.error);
    const number = selected.renderFrame ?? job.result?.first_frame ?? job.spec?.first_frame ?? selected.frame;
    const prefix = selected.single ? "Frame " + number + " · " : "";
    let path = job.result?.output_pattern;
    if (path && selected.single) {
      const digits = number < 0 ? "-" + String(-number).padStart(3,"0") : String(number).padStart(4,"0");
      path = path.replace("%04d", digits);
    }
    const message = ["cancelled","queued","cancelling"].includes(job.status)
      ? statusText(selected) : job.message + (path ? " · " + path : "");
    $("jobInfo").textContent = prefix + (job.error || (job.status === "running" ? "" : message));
    $("jobInfo").hidden = !job.overnight && !job.split && !$("jobInfo").textContent;
    if (job.overnight || job.split) {
      const range = job.split ? "Split · Soft blend" : selected.single ? "Single frame" : "Full range";
      const details = [range, verifiedText(selected), (job.split ? "Submissions " : "Attempts ") + job.attempts];
      if (job.overnight) {
        details.unshift("Overnight");
        details.push("Stall timeout " + job.stall_minutes + " min");
      }
      $("jobInfo").prepend(label("small", details.join(" · "), "verified"));
    }
  }
}
async function add() {
  if (importBusy || busy) return;
  const paths = pathLines($("paths").value);
  if (!paths.length) return $("paths").focus();
  importBusy = $("add").disabled = true;
  drawRows();
  showSharing();
  $("add").textContent = "Scanning…";
  alertUser();
  const failures = [], errors = [], added = [];
  const base = selected?.spec || defaults;
  const names = new Set(rows.map(r => r.spec.name.toLowerCase()));
  for (const path of paths) {
    try {
      const result = await api("discover", {path});
      for (const shot of result.shots) {
        if (rows.some(r => r.spec.source_pattern === shot.source_pattern)) continue;
        const spec = {...base, ...shot, web_id:crypto.randomUUID(), override:"", output_root:root(),
                      overwrite:false, mask_pattern:"", roi:null, ocio_config:defaults.ocio_config};
        if (!selected) Object.assign(spec, {mask_pattern:base.mask_pattern, roi:base.roi});
        spec.color_space = defaults.color_space !== "auto" ? defaults.color_space :
          /\.exr$/i.test(shot.source_pattern) ? "Linear Rec.709" : "sRGB";
        for (let n=2; names.has(spec.name.toLowerCase()); n++) spec.name = shot.name + "_" + n;
        names.add(spec.name.toLowerCase());
        const row = {spec, frame:spec.first_frame};
        followMaster(row);
        rows.push(row);
        added.push(row);
      }
    } catch (error) {
      failures.push(path);
      errors.push(path + " — " + error.message);
    }
  }
  $("paths").value = failures.join("\n");
  $("importer").hidden = !failures.length && rows.length > 0;
  if (added.length) {
    select(added[0]);
    $("rows").querySelector(".selected")?.scrollIntoView({block:"nearest"});
  }
  if (errors.length) alertUser(errors.join(" · "));
  else if (!added.length) alertUser("These sequences are already in the queue.");
  importBusy = $("add").disabled = false;
  drawRows();
  showSharing();
  $("add").textContent = "Add Shots";
}
$("more").onclick = () => {
  $("importer").hidden = !$("importer").hidden;
  if (!$("importer").hidden) $("paths").focus();
};
$("paths").onkeydown = event => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) add();
};
$("add").onclick = add;
$("apply").onclick = () => {
  for (const row of ready()) {
    if (row !== selected) copySettings(selected, row, sampling);
  }
  drawRows();
  save();
  $("apply").textContent = "Applied";
  setTimeout(() => $("apply").textContent = "Copy Sampling to All", 1400);
};
$("bump").onclick = () => {
  const control = field("version");
  control.value = control.value.replace(/\d*$/, value => String(Number(value)+1).padStart(value.length || 3,"0"));
  change("version");
};
$("copyPath").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("outPath").textContent.replaceAll("\\","/"));
    $("copyPath").textContent = "✓";
  } catch { alertUser("Could not copy the path. Select the EXR path and copy it manually."); }
};

async function submit(batch, action = "render", single = false) {
  if (busy || !batch.length) return;
  if (master && (!validArea(master.spec) || !master.spec.color_space)) {
    if (selected !== master) select(master);
    openPanel("inspector");
    return alertUser("Check the master shot’s Color Space and Manual ROI before submitting.");
  }
  const protect = action === "render" && !overnight.disabled && overnight.checked;
  if ($("splitSettings").hidden && batch.some(row => row.spec.split_enabled)) {
    return alertUser("Restart alpha-web.cmd to render with Split Long Shots.");
  }
  if (protect && !stallMinutes.checkValidity()) {
    openPanel("shots");
    return stallMinutes.reportValidity();
  }
  if (batch.includes(selected)) viewer.pause();
  if (single && !viewer.hasFrame()) return;
  if (batch.includes(selected) && !$("controls").checkValidity()) {
    openPanel("inspector");
    return $("controls").reportValidity();
  }
  if (batch.some(r => !r.spec.output_root)) {
    openPanel("shots");
    $("root").focus();
    return alertUser("Choose an output folder for the batch or set a folder for each shot.");
  }
  alertUser();
  busy = true;
  showFields();
  drawRows();
  try {
    const shots = batch.map(row => single
      ? {...row.spec, web_range:[row.spec.first_frame, row.spec.last_frame],
         first_frame:row.frame, last_frame:row.frame}
      : row.spec);
    const request = {shots, action};
    if (protect) Object.assign(request, {overnight:true, stall_minutes:stallMinutes.valueAsNumber});
    const {jobs} = await api("submit", request);
    receivedJobs();
    batch.forEach((row,i) => {
      row.job = jobs[i];
      row.single = single;
      row.renderFrame = single ? shots[i].first_frame : undefined;
    });
    save();
  } catch (error) { alertUser(error.message); }
  finally {
    busy = false;
    showFields();
    drawRows();
    viewer.update(selected, locked(selected));
  }
}
async function cancel(items) {
  try { await Promise.all(items.map(r => api("cancel", {id:r.job.id}))); }
  catch (error) { alertUser(error.message); }
}
$("start").onclick = () => submit(ready());
$("prepare").onclick = () => submit([selected], "prepare");
$("refresh").onclick = () => submit([selected], "refresh");
$("render").onclick = () => submit([selected]);
$("single").onpointerdown = event => { if (!event.button) viewer.pause(); };
$("single").onclick = () => submit([selected], "render", true);
$("stop").onclick = () => cancel(rows.filter(active));

async function poll() {
  try {
    const submitted = rows.filter(active);
    if (!submitted.length) return;
    const {jobs} = await api("jobs", {}, AbortSignal.timeout(10000));
    receivedJobs();
    const map = new Map(jobs.map(j => [j.id,j]));
    let refresh = false, finished = false;
    for (const row of submitted) {
      const previousLimit = row.job.split_limit;
      row.job = map.get(row.job.id) || {...row.job, status:"failed", error:"Job not found."};
      if (row === selected && row.job.split_limit !== previousLimit) workload();
      followMaster(row);
      if (!active(row)) {
        finished = true;
        if (row === selected) refresh = true;
      }
    }
    if (refresh) return select(selected);
    drawRows();
    showFields();
    // Live progress stays in the queue. Persist only final changes to the shot list.
    if (finished) save();
  } catch (error) {
    pollError = error.message || "Couldn't refresh the queue.";
    showActivity();
  }
  finally { setTimeout(poll, 950); }
}

async function init() {
  try {
    const info = await api("init");
    const projectModule = info.project_supported ? await import("./project.js") : null;
    receivedJobs();
    presets = info.windows;
    spaces = info.spaces;
    options(field("color_space"), spaces);
    options(field("window"), presets);
    field("window").append(new Option("Custom","custom"));
    field("window").value = "57";
    field("frame_hold").replaceChildren(...info.holds.map(v => new Option("×" + v, v)));
    $("splitSettings").hidden = !info.split_supported;
    defaults = read();
    defaults.color_space = "auto";
    defaults.name = defaults.first_frame = defaults.last_frame = "";
    const stored = JSON.parse(sessionStorage.getItem("batch") || "null");
    overnight.disabled = info.overnight_supported !== true;
    overnight.setAttribute("aria-describedby", overnight.disabled ? "overnightUnavailable" : "overnightHint");
    $("overnightUnavailable").hidden = !overnight.disabled;
    $("root").value = defaults.output_root = outputFolder = stored?.root ?? info.jobs.at(-1)?.spec.output_root ?? "";
    showOvernight();
    if (stored) {
      restore(stored, info.jobs);
    } else {
      const latest = new Map(info.jobs.map(j => [j.spec.web_id || j.id, j]));
      rows = [...latest.values()].map(job => {
        const {web_range, ...spec} = job.spec;
        const frame = spec.first_frame;
        if (web_range) [spec.first_frame, spec.last_frame] = web_range;
        return {spec:{...defaults, ...spec}, frame, job, single:!!web_range,
                renderFrame:web_range ? frame : undefined};
      });
      $("importer").hidden = rows.length > 0;
      select(rows[0] || null);
    }
    if (projectModule) {
      // The server may have completed renders while the tab was reloading.
      const jobsChanged = stored?.items.some((item, i) => !!item.done !== !!complete(rows[i]));
      projects = projectModule.createProject(projectOptions, jobsChanged);
    } else {
      $("projectUnavailable").hidden = false;
    }
    $("add").disabled = false;
    poll();
  } catch (error) {
    $("connection").textContent = "Disconnected";
    alertUser(error.message + " Run alpha-web.cmd to connect.");
  }
}
init();
