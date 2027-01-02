const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const modes = document.querySelectorAll("[data-mode]");
const sizeText = size => size.join("×");

export function createViewer(api, onRoi, save, updateSingle) {
  let shot, image, meta, timer, start, mode = "source", displayed;
  let locked = false, playing = false, loop = true, request, animation;
  const cache = new Map();
  let cacheBytes = 0;
  const hasFrame = () => !!shot && !canvas.hidden && displayed === shot.frame;
  function paint(draft) {
    if (!meta || !image) return;
    const [w, h] = meta.source_size;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const rect = (box, color) => {
      if (!box) return;
      const [x,y,r,b] = box;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.5, 1.5 * canvas.width / (canvas.clientWidth || canvas.width));
      ctx.strokeRect(x*canvas.width/w, y*canvas.height/h, (r-x)*canvas.width/w, (b-y)*canvas.height/h);
    };
    if (shot.spec.crop_mode !== "full" && $("showArea").checked) {
      rect(meta.processing_roi, "#8cdeac");
    }
    if (shot.spec.crop_mode === "manual") rect(draft || shot.spec.roi, "#ffcb68");
  }
  function timeline(frame) {
    shot.frame = frame;
    $("scrub").value = $("frame").value = frame;
    const {first_frame:first, last_frame:last} = shot.spec;
    $("scrub").style.setProperty("--position", 100 * (frame - first) / Math.max(1, last - first) + "%");
    $("prev").disabled = frame <= shot.spec.first_frame;
    $("next").disabled = frame >= shot.spec.last_frame;
    $("single").title = "Render only frame " + frame + " without temporal context";
  }
  function display(frame, info, next) {
    const result = shot.job?.result;
    const union = shot.spec.crop_mode === "auto" && result?.processing_roi && !shot.single;
    meta = union ? {...info, ...result} : info;
    image = next;
    // Keep the framing and drawing coordinates stable when a proxy replaces a still.
    const [w, h] = meta.source_size;
    const scale = Math.min(1, 1280 / w, 800 / h);
    const width = Math.max(1, Math.round(w * scale)), height = Math.max(1, Math.round(h * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    canvas.style.setProperty("--aspect", w / h);
    canvas.classList.toggle("checker", mode === "rgba");
    canvas.hidden = $("geometry").hidden = false;
    $("loading").hidden = $("viewError").hidden = true;
    const parts = [sizeText(meta.source_size), "Model " + sizeText(meta.content_size),
                   "Canvas " + sizeText(meta.canvas)];
    if (shot.spec.crop_mode === "auto") {
      parts.push(union ? "Full range ROI" : "Frame ROI · Use Cache Frames for the full range");
      if (meta.empty_guide) parts.push("Empty mask · Full Frame");
    }
    $("geometry").textContent = parts.join("   ·   ");
    displayed = frame;
    if (playing) timeline(frame);
    paint();
    updateSingle();
  }
  function setPlaying(value) {
    playing = value;
    const button = $("playback");
    const name = value ? "Pause" : "Play";
    button.title = name + " (Space)";
    button.setAttribute("aria-label", name);
    button.querySelector("use").setAttribute("href", value ? "#pause" : "#play");
  }
  function cancel() {
    clearTimeout(timer);
    cancelAnimationFrame(animation);
    request?.abort();
    $("loading").hidden = true;
    setPlaying(false);
  }
  // Keep compressed proxies for the current view only. Decode at most one frame ahead.
  async function preview(frame, signal) {
    let data = playing && cache.get(frame);
    if (!data) {
      data = await api("preview", {spec:shot.spec, frame, mode, playback:playing}, signal);
      if (signal.aborted) return;
      if (playing) {
        cache.set(frame, data);
        cacheBytes += data.image.length * 2;
        while (cacheBytes > 96 * 1024 * 1024 || cache.size > 1200) {
          const oldest = cache.keys().next().value;
          cacheBytes -= cache.get(oldest).image.length * 2;
          cache.delete(oldest);
        }
      }
    }
    const {image: encoded, mime, ...info} = data;
    const next = new Image();
    next.src = "data:" + (mime || "image/png") + ";base64," + encoded;
    await next.decode();
    return {info, next};
  }
  async function load(frame, deadline = 0) {
    request = new AbortController();
    const {signal} = request;
    timer = setTimeout(() => {
      $("loading").textContent = playing ? "Buffering…" : "Loading frame…";
      $("loading").hidden = false;
    }, playing ? 200 : 80);
    try {
      const data = await preview(frame, signal);
      if (signal.aborted) return;
      clearTimeout(timer);
      $("loading").hidden = true;
      if (!playing) return display(frame, data.info, data.next);
      const tick = now => {
        if (now < deadline) {
          animation = requestAnimationFrame(tick);
          return;
        }
        display(frame, data.info, data.next);
        const {first_frame, last_frame, fps} = shot.spec;
        if (frame === last_frame && !loop) return pause();
        const step = 1000 / fps;
        // A slow disk may lower effective FPS. Never skip a source frame to catch up.
        const due = deadline + step > now ? deadline + step : now + step;
        load(frame === last_frame ? first_frame : frame + 1, due);
      };
      animation = requestAnimationFrame(tick);
    } catch (error) {
      if (signal.aborted) return;
      cancel();
      timeline(frame);
      canvas.hidden = $("geometry").hidden = true;
      $("viewError").textContent = error.message;
      $("viewError").hidden = false;
      updateSingle();
    }
  }
  function pause() {
    if (!playing) return;
    cancel();
    save();
    load(shot.frame);
  }
  function togglePlay() {
    if (!shot || $("playback").disabled) return;
    if (playing) return pause();
    cancel();
    setPlaying(true);
    const {first_frame, last_frame, fps} = shot.spec;
    if (!hasFrame()) load(shot.frame);
    else if (shot.frame === last_frame) load(first_frame);
    else load(shot.frame + 1, performance.now() + 1000 / fps);
  }
  function update(row, blocked = false, delay = 0, keepCache = false) {
    cancel();
    if (!keepCache) {
      cache.clear();
      cacheBytes = 0;
    }
    start = null;
    const changed = shot !== row;
    shot = row;
    locked = blocked;
    displayed = null;
    updateSingle();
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
    const {first_frame: first, last_frame: last, fps} = row.spec;
    $("rangeStart").textContent = first;
    $("rangeEnd").textContent = last;
    $("rate").textContent = fps + " fps";
    $("loop").disabled = $("playback").disabled = last <= first || !(fps > 0) ||
      !Number.isInteger(first) || !Number.isInteger(last);
    for (const id of ["scrub", "frame"]) {
      $(id).min = first;
      $(id).max = last;
    }
    timeline(Math.max(first, Math.min(last, row.frame)));
    canvas.classList.toggle("drawing", row.spec.crop_mode === "manual" && !blocked);
    timer = setTimeout(() => load(row.frame), delay);
  }
  function seek(frame) {
    shot.frame = frame;
    update(shot, locked, 90, true);
    save();
  }
  $("playback").onclick = togglePlay;
  $("loop").onclick = () => {
    loop = !loop;
    $("loop").setAttribute("aria-pressed", String(loop));
    if (playing && !loop && shot.frame === shot.spec.last_frame) pause();
  };
  document.addEventListener("keydown", event => {
    if (event.code !== "Space" || event.altKey || event.metaKey || event.ctrlKey ||
        event.target.matches("input:not([type=range]), textarea, select, button:not(#playback)")) return;
    event.preventDefault();
    if (!event.repeat) togglePlay();
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  $("frame").onfocus = pause;
  $("prev").onclick = () => seek(shot.frame - 1);
  $("next").onclick = () => seek(shot.frame + 1);
  $("scrub").oninput = e => seek(Number(e.target.value));
  $("frame").onchange = e => seek(Math.round(Number(e.target.value)));
  $("showArea").onchange = () => paint();
  modes.forEach(button => button.onclick = event => {
    mode = button.dataset.mode;
    update(shot, locked);
    if (event.detail) $("screen").focus({preventScroll:true});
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
    if (!hasFrame() || event.button || shot.spec.crop_mode !== "manual" || locked) return;
    pause();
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
  return {update, pause, seek, hasFrame, size: () => meta?.source_size};
}
