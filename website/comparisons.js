(() => {
  const pairs = {
    segment: ["street-2k.jpg", "segment-2k", "Source", "Alpha", [630, 120, 1050, 960]],
    refine: ["segment-2k", "refine-2k", "Coarse alpha", "Refined alpha", [836, 203, 728, 662]],
    inpaint: ["source", "inpaint-result", "Source", "Big-LaMa removal"],
    "generative-fill": ["source", "generative-fill-feathered", "Source", "Generative Fill"],
    dlss: ["dlss-car-source", "dlss-car-result", "Source", "DLSS"],
    "dlss-roof": ["dlss-roof-source", "dlss-roof-result", "Composite", "DLSS"]
  };

  function element(tag, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    return node;
  }

  function movie(image, source, poster) {
    const video = element("video", "kyven-movie");
    video.controls = video.loop = video.muted = video.playsInline = true;
    video.preload = "none";
    video.poster = poster;
    video.src = source;
    video.setAttribute("aria-label", image.alt);
    const preview = image.closest("a") || image;
    video.addEventListener("error", () => video.replaceWith(preview), {once: true});
    preview.replaceWith(video);
    let visible = false;
    let manualPause = false;
    video.addEventListener("pause", () => { if (visible) manualPause = true; });
    video.addEventListener("play", () => { manualPause = false; });
    new IntersectionObserver(([entry]) => {
      visible = entry.intersectionRatio >= 0.3;
      if (!visible) video.pause();
      else if (!manualPause && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        video.play().catch(() => {});
      }
    }, {threshold: 0.3}).observe(video);
  }

  async function comparison(image, [before, after, leftName, rightName, crop]) {
    const images = await Promise.all([before, after].map(async name => {
      const img = new Image();
      img.src = new URL("../examples/" + (name.includes(".") ? name : name + ".png"), image.src);
      await img.decode();
      return img;
    }));
    const [x, y, w, h] = crop || [0, 0, images[0].width, images[0].height];
    const figure = element("figure", "kyven-comparison");
    const picture = element("div", "kyven-comparison-picture");
    const canvas = element("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.setAttribute("aria-label", image.alt);
    const left = element("span", "kyven-view-label");
    left.textContent = leftName;
    const right = element("span", "kyven-view-label kyven-view-right");
    right.textContent = rightName;
    const wipe = element("input", "kyven-wipe");
    wipe.type = "range";
    wipe.value = 50;
    wipe.setAttribute("aria-label", "Before and after divider");
    const line = element("span", "kyven-wipe-line");
    const bar = element("div", "kyven-comparison-bar");
    const toggle = element("button");
    toggle.type = "button";
    picture.append(canvas, left, right, line, wipe);
    bar.append(toggle);
    figure.append(picture, bar);
    image.parentElement.replaceWith(figure);

    let automatic = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    let visible = false;
    let phase = Math.PI / 2;
    let timer;
    function draw() {
      const fraction = Number(wipe.value) / 100;
      ctx.drawImage(images[1], x, y, w, h, 0, 0, w, h);
      if (fraction) ctx.drawImage(images[0], x, y, w * fraction, h, 0, 0, w * fraction, h);
      line.style.left = wipe.value + "%";
      left.hidden = fraction < .17;
      right.hidden = fraction > .83;
      line.hidden = fraction === 0 || fraction === 1;
    }
    function update() {
      cancelAnimationFrame(timer);
      toggle.textContent = automatic ? "Pause wipe" : "Play wipe";
      if (!automatic || !visible) return;
      let previous = performance.now();
      function animate(now) {
        phase += Math.min(100, now - previous) * Math.PI / 2000;
        previous = now;
        wipe.value = Math.round(50 + 50 * Math.cos(phase));
        draw();
        timer = requestAnimationFrame(animate);
      }
      timer = requestAnimationFrame(animate);
    }
    function manual() {
      automatic = false;
      phase = Math.acos(Number(wipe.value) / 50 - 1);
      update();
      draw();
    }
    wipe.addEventListener("pointerdown", manual);
    wipe.addEventListener("input", manual);
    toggle.onclick = () => { automatic = !automatic; update(); };
    new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); }).observe(picture);
    draw();
    update();
  }

  for (const img of document.querySelectorAll('.md-typeset p img[src*="/demos/"]')) {
    const path = new URL(img.src).pathname;
    if (path.includes("/ltx-pf0061/")) {
      const link = img.closest("a");
      if (link && /\.mp4$/i.test(link.pathname)) {
        movie(img, link.href, img.src.replace(/\.webp$/i, ".jpg"));
      }
      continue;
    }
    if (img.parentElement.tagName !== "P") continue;
    const key = path.split("/").pop().replace(/\.gif$/, "");
    if (pairs[key]) comparison(img, pairs[key]).catch(() => {});
    else if (["waft", "rooftop-point", "rooftop-planar"].includes(key)) {
      movie(img, img.src.replace(/\.gif$/, ".mp4"), img.src.replace(/\.gif$/, ".jpg"));
    }
  }
  const gallery = document.querySelector(".node-panel-gallery");
  if (gallery) {
    // Scale a captured Nuke pixel equally in both columns, even for wide legacy panels.
    const referenceWidth = 915; // Width of the LTX Alpha Gen review panel in capture pixels.
    for (const img of gallery.querySelectorAll(".node-panel-pair img")) {
      function sizeCapture() {
        img.closest("a").style.setProperty("--capture-width", (100 * img.naturalWidth / referenceWidth) + "%");
      }
      if (img.complete && img.naturalWidth) sizeCapture();
      else img.addEventListener("load", sizeCapture, {once: true});
    }
    const panels = Array.from(gallery.querySelectorAll(".node-panel-example"));
    const label = document.createElement("label");
    label.className = "node-panel-picker";
    label.append("Node ");
    const select = document.createElement("select");
    panels.forEach(panel => {
      const heading = panel.querySelector("h2");
      select.add(new Option(heading.firstChild.textContent.trim(), heading.id));
    });
    select.add(new Option("All panels", "all"));
    label.append(select);
    gallery.prepend(label);
    function showSelection() {
      const id = location.hash.slice(1);
      select.value = Array.from(select.options).some(option => option.value === id)
        ? id : select.options[0].value;
      panels.forEach(panel => {
        panel.hidden = select.value !== "all" && panel.querySelector("h2").id !== select.value;
      });
    }
    select.addEventListener("change", () => {
      history.replaceState(null, "", "#" + select.value);
      showSelection();
    });
    window.addEventListener("hashchange", showSelection);
    showSelection();
  }
})();
