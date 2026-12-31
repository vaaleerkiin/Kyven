import {createViewer} from "./viewer.js";

const $ = id => document.getElementById(id);
const field = key => $("controls").elements.namedItem(key);
const token = location.hash.slice(1) || sessionStorage.getItem("session");
if (location.hash) {
  history.replaceState(null, "", "/");
  if (sessionStorage.getItem("session") !== token) sessionStorage.removeItem("batch");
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
const sampling = ["fps","long_edge","frame_hold","window","overlap_percent","seed"];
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
const root = () => cleanPath($("root").value);
const overnight = $("overnight"), stallMinutes = $("stallMinutes");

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

function save() {
  const items = rows.map(r => ({spec:r.spec, frame:r.frame, single:r.single,
                               renderFrame:r.renderFrame, id:r.job?.id}));
  sessionStorage.setItem("batch", JSON.stringify({
    items, root:root(), current:rows.indexOf(selected), master:rows.indexOf(master),
    overnight:overnight.checked, stall_minutes:stallMinutes.valueAsNumber
  }));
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
  for (const name of ["name","first_frame","last_frame","source_pattern"]) field(name).disabled = !selected;
  for (const id of ["sourceField","overrideField","actions"]) $(id).hidden = !selected;
  $("settings").disabled = busy || active(selected);
  for (const id of ["prepare","refresh","render"]) $(id).disabled = busy || active(selected);
  updateSingle();
  showSharing();
  $("inspectorTitle").textContent = selected ? selected.spec.name || "Shot Settings" : "Settings";
  const spec = selected?.spec || defaults;
  const separator = spec.output_root?.startsWith("/") ? "/" : "\\";
  $("outPath").textContent = [(spec.output_root || "…").replace(/[\\/]+$/, ""), spec.name || "shot",
                             spec.version || "…", "alpha.####.exr"].join(separator);
  $("copyPath").hidden = !(spec.output_root && spec.name);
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
$("root").onchange = () => {
  if (!defaults) return;
  defaults.output_root = root();
  rows.forEach(row => {
    if (!pending(row) || row.spec.override) return;
    if (row.spec.output_root !== root()) clearResult(row);
    row.spec.output_root = root();
  });
  viewer.update(selected, locked(selected));
  showFields();
  drawRows();
  save();
};
async function workload() {
  const id = ++planId;
  const info = $("workload");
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
    const w = await api("workload", {count, window:s.window, hold:s.frame_hold, overlap:s.overlap_percent});
    if (id !== planId) return;
    info.textContent = "Frames " + count + " · Hold " + w.held + " · Padding +" + (w.padded-w.held)
      + " · Windows " + w.windows + " · " + w.frames_per_step + " frames/step";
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
function drawRows() {
  const list = $("rows"), running = rows.filter(active), pending = ready();
  $("total").textContent = rows.length;
  const failed = rows.filter(row => row.job?.status === "failed").length;
  const summary = rows.length ? "Completed " + rows.filter(complete).length + " of " + rows.length
    + " · Failed " + failed : "";
  if ($("summary").textContent !== summary) $("summary").textContent = summary;
  $("start").disabled = busy || !pending.length;
  $("start").querySelector("span").textContent = "Run Queue" + (pending.length ? " · " + pending.length : "");
  $("stop").hidden = !running.length;
  $("more").hidden = !rows.length;
  $("root").disabled = busy || running.length > 0;
  if (!rows.length) $("importer").hidden = false;
  const nodes = rows.map((row, i) => {
    const s = row.spec, job = row.job;
    // Keep focus and pointer targets intact when the selected shot changes on blur.
    const div = row.element ||= label("div", "", "row");
    div.classList.toggle("selected", row === selected);
    const pick = div.firstElementChild || label("button", "", "pick");
    pick.title = s.source_pattern;
    pick.setAttribute("aria-pressed", String(row === selected));
    pick.onclick = event => {
      select(row);
      if (event.detail) $("screen").focus({preventScroll:true});
    };
    const name = label("span", s.name || "Shot " + (i+1));
    if (row === master) name.prepend(label("span", "Master", "masterBadge"));
    name.append(label("small", s.source_pattern));
    const range = label("span", s.first_frame + " – " + s.last_frame);
    range.append(label("small", s.color_space));
    const state = label("span", statusText(row), "status " + (job?.status || ""));
    if (job?.overnight) {
      state.classList.add("overnightJob");
      if (job.split) state.prepend("Split · ");
      state.append(label("small", verifiedText(row), "verified"));
    }
    if (active(row)) {
      const meter = document.createElement("progress");
      meter.value = job.progress;
      meter.setAttribute("aria-label", "Progress for " + s.name);
      state.append(meter);
    }
    pick.replaceChildren(name, range, state);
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
    $("jobInfo").textContent = prefix + (job.error || message);
    if (job.overnight) {
      const range = job.split ? "Split · Soft blend" : selected.single ? "Single frame" : "Full range";
      const details = ["Overnight", verifiedText(selected), range,
                       "Attempts " + job.attempts, "Stall timeout " + job.stall_minutes + " min"];
      $("jobInfo").prepend(label("small", details.join(" · "), "verified"));
    }
  }
}
async function add() {
  if (importBusy) return;
  const paths = pathLines($("paths").value);
  if (!paths.length) return $("paths").focus();
  importBusy = $("add").disabled = true;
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
    return alertUser("Check the master shot’s Color Space and Manual ROI before submitting.");
  }
  const protect = action === "render" && !overnight.disabled && overnight.checked;
  if (protect && !stallMinutes.reportValidity()) return;
  if (batch.includes(selected)) viewer.pause();
  if (single && !viewer.hasFrame()) return;
  if (batch.includes(selected) && !$("controls").reportValidity()) return;
  if (batch.some(r => !r.spec.output_root)) {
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
    const {jobs} = await api("jobs");
    const map = new Map(jobs.map(j => [j.id,j]));
    let refresh = false;
    for (const row of submitted) {
      row.job = map.get(row.job.id) || {...row.job, status:"failed", error:"Job not found."};
      followMaster(row);
      if (!active(row) && row === selected) refresh = true;
    }
    if (refresh) return select(selected);
    drawRows();
    showFields();
    save();
  } catch (error) { alertUser(error.message); }
  finally { setTimeout(poll, 950); }
}

async function init() {
  try {
    const info = await api("init");
    $("connection").textContent = "Kyven Server · Local";
    $("connection").className = "online";
    presets = info.windows;
    spaces = info.spaces;
    options(field("color_space"), spaces);
    options(field("window"), presets);
    field("window").append(new Option("Custom","custom"));
    field("window").value = "57";
    field("frame_hold").replaceChildren(...info.holds.map(v => new Option("×" + v, v)));
    defaults = read();
    defaults.color_space = "auto";
    defaults.name = defaults.first_frame = defaults.last_frame = "";
    const stored = JSON.parse(sessionStorage.getItem("batch") || "null");
    overnight.disabled = info.overnight_supported !== true;
    overnight.setAttribute("aria-describedby", overnight.disabled ? "overnightUnavailable" : "overnightHint");
    $("overnightUnavailable").hidden = !overnight.disabled;
    overnight.checked = !overnight.disabled && stored?.overnight === true;
    const minutes = stored?.stall_minutes;
    if (Number.isInteger(minutes) && minutes >= 1 && minutes <= 1440) stallMinutes.value = minutes;
    showOvernight();
    $("root").value = stored?.root ?? info.jobs.at(-1)?.spec.output_root ?? "";
    if (stored) {
      rows = stored.items.map(r => ({...r, job:info.jobs.find(j => j.id === r.id)}));
      master = rows[stored.master] || null;
      syncMaster();
    } else {
      const latest = new Map(info.jobs.map(j => [j.spec.web_id || j.id, j]));
      rows = [...latest.values()].map(job => {
        const {web_range, ...spec} = job.spec;
        const frame = spec.first_frame;
        if (web_range) [spec.first_frame, spec.last_frame] = web_range;
        return {spec:{...defaults, ...spec}, frame, job, single:!!web_range,
                renderFrame:web_range ? frame : undefined};
      });
    }
    $("importer").hidden = rows.length > 0;
    $("add").disabled = false;
    select(rows[stored?.current ?? 0] || null);
    poll();
  } catch (error) {
    $("connection").textContent = "Disconnected";
    alertUser(error.message + " Run alpha-web.cmd to connect.");
  }
}
init();
