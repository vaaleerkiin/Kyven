const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const modes = document.querySelectorAll("[data-mode]");
const sizeText = size => size.join("×");

export function createViewer(api, onRoi) {
  let shot, image, meta, timer, start, mode = "source", serial = 0;
  let locked = false;
  function paint(draft) {
    if (!meta || !image) return;
    const [w, h] = meta.source_size;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0);
    const rect = (box, color) => {
      if (!box) return;
      const [x,y,r,b] = box;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.5, 1.5 * canvas.width / (canvas.clientWidth || canvas.width));
      ctx.strokeRect(x*canvas.width/w, y*canvas.height/h, (r-x)*canvas.width/w, (b-y)*canvas.height/h);
    };
    if (shot.spec.crop_mode !== "full" && $("showArea").checked) {
      rect(meta.processing_roi, "#80e3fa");
    }
    if (shot.spec.crop_mode === "manual") rect(draft || shot.spec.roi, "#ffcb68");
  }
  async function load(ticket) {
    $("loading").hidden = false;
    try {
      const info = await api("preview", {spec:shot.spec, frame:shot.frame, mode});
      if (ticket !== serial) return;
      const next = new Image();
      next.src = "data:image/png;base64," + info.image;
      await next.decode();
      if (ticket !== serial) return;
      const result = shot.job?.result;
      const union = shot.spec.crop_mode === "auto" && result?.processing_roi && !shot.single;
      meta = union ? {...info, ...result} : info;
      image = next;
      canvas.width = next.width;
      canvas.height = next.height;
      canvas.classList.toggle("checker", mode === "rgba");
      canvas.hidden = $("geometry").hidden = false;
      $("viewError").hidden = true;
      const parts = [sizeText(meta.source_size), "Model " + sizeText(meta.content_size),
                     "Canvas " + sizeText(meta.canvas)];
      if (shot.spec.crop_mode === "auto") {
        parts.push(union ? "Full range ROI" : "Frame ROI · Use Cache Frames for the full range");
        if (meta.empty_guide) parts.push("Empty mask · Full Frame");
      }
      $("geometry").textContent = parts.join("   ·   ");
      paint();
    } catch (error) {
      if (ticket !== serial) return;
      canvas.hidden = $("geometry").hidden = true;
      $("viewError").textContent = error.message;
      $("viewError").hidden = false;
    } finally {
      if (ticket === serial) $("loading").hidden = true;
    }
  }
  function update(row, blocked = false, delay = 0) {
    clearTimeout(timer);
    const changed = shot !== row;
    shot = row;
    locked = blocked;
    const ticket = ++serial;
    if (changed || !row) {
      mode = "source";
      canvas.hidden = $("geometry").hidden = $("viewError").hidden = $("loading").hidden = true;
      meta = image = null;
    }
    $("timeline").hidden = !row;
    $("empty").hidden = !!row;
    modes.forEach(b => {
      b.setAttribute("aria-pressed", String(mode === b.dataset.mode));
      b.disabled = !row;
    });
    if (!row) return;
    const {first_frame: first, last_frame: last} = row.spec;
    row.frame = Math.max(first, Math.min(last, row.frame));
    for (const id of ["scrub", "frame"]) {
      $(id).min = first;
      $(id).max = last;
      $(id).value = row.frame;
    }
    $("prev").disabled = row.frame <= first;
    $("next").disabled = row.frame >= last;
    canvas.classList.toggle("drawing", row.spec.crop_mode === "manual" && !blocked);
    timer = setTimeout(() => load(ticket), delay);
  }
  function seek(frame) {
    shot.frame = frame;
    update(shot, locked, 90);
  }
  $("prev").onclick = () => seek(shot.frame - 1);
  $("next").onclick = () => seek(shot.frame + 1);
  $("scrub").oninput = e => seek(Number(e.target.value));
  $("frame").onchange = e => seek(Math.round(Number(e.target.value)));
  $("showArea").onchange = () => paint();
  modes.forEach(button => button.onclick = () => {
    mode = button.dataset.mode;
    update(shot, locked);
  });

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return meta.source_size.map((limit, i) => {
      const pos = i ? (event.clientY-rect.top)/rect.height : (event.clientX-rect.left)/rect.width;
      return Math.round(limit * Math.max(0, Math.min(1, pos)));
    });
  }
  function box(event) {
    const [x,y] = point(event), [a,b] = start;
    return [Math.min(a,x), Math.min(b,y), Math.max(a,x), Math.max(b,y)];
  }
  canvas.onpointerdown = event => {
    if (!meta || event.button || shot.spec.crop_mode !== "manual" || locked) return;
    canvas.setPointerCapture(event.pointerId);
    start = point(event);
  };
  canvas.onpointermove = event => { if (start) paint(box(event)); };
  canvas.onpointercancel = () => {start = null; paint();};
  canvas.onpointerup = event => {
    if (!start) return;
    const roi = box(event);
    start = null;
    if (roi[2] > roi[0] && roi[3] > roi[1]) onRoi(roi);
    paint();
  };
  return {update, size: () => meta?.source_size};
}
