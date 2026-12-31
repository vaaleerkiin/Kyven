// An output folder becomes writable only after checking the project already there.
export function createProject({api, root, snapshot, apply, locked, lock, alertUser, cleanPath}, jobsChanged) {
  const $ = id => document.getElementById(id);
  const input = $("root"), status = $("projectStatus"), dialog = $("projectDialog");
  const saved = JSON.parse(sessionStorage.getItem("project") || "null");
  let linked = !!root() && saved?.root === root(), revision = linked ? saved.revision : null;
  let previous = linked && !saved.dirty && !jobsChanged ? JSON.stringify(snapshot()) : null;
  let unconfirmed = linked ? saved.unconfirmed : null;
  let timer, writing, switching = false, failed = "";

  function display(state, message, hint = "kyven.project.json") {
    status.dataset.state = state;
    status.textContent = message;
    status.title = hint;
  }
  function idle() {
    if (!root()) display("idle", "Choose a folder");
    else if (!linked) display("idle", "Project not linked", "Open an existing project or save these shots.");
    else if (!revision) display("new", "New project");
    else display("saved", "Project saved");
  }
  function remember(dirty) {
    if (!linked) sessionStorage.removeItem("project");
    else sessionStorage.setItem("project", JSON.stringify({root:root(), revision, dirty, unconfirmed}));
  }
  function problem(error) {
    failed = error.message || "Unable to write the project.";
    display("error", "Save failed", error.message);
    alertUser(error.message);
  }
  function changed() {
    if (!linked || switching || writing || failed) return;
    const project = snapshot();
    clearTimeout(timer);
    if (!unconfirmed && ((!revision && !project.items.length) || previous === JSON.stringify(project))) {
      remember(false);
      return idle();
    }
    remember(true);
    display("pending", "Unsaved edits");
    timer = setTimeout(() => flush().catch(problem), 350);
  }
  async function write(force) {
    // Reloading the tab can lose an acknowledgement after the server wrote the file.
    // Only adopt that revision if the contents match the exact request we sent.
    if (unconfirmed) {
      const disk = await api("project/load", {root:root()});
      if (disk.project && JSON.stringify(disk.project) === unconfirmed) {
        revision = disk.revision;
        previous = unconfirmed;
      }
      unconfirmed = null;
    }
    const project = snapshot(), content = JSON.stringify(project);
    if (!force && (previous === content || (!revision && !project.items.length))) {
      remember(false);
      return idle();
    }
    display("saving", "Saving…");
    unconfirmed = content;
    remember(true);
    const result = await api("project/save", {root:root(), revision, project});
    revision = result.revision;
    previous = content;
    unconfirmed = null;
    failed = "";
    remember(false);
    idle();
  }
  async function flush(force = false) {
    clearTimeout(timer);
    while (writing) await writing;
    if (!linked) return;
    writing = write(force);
    try {
      await writing;
    } finally {
      writing = null;
    }
    // An edit or a job completion can arrive while a slow network share is writing.
    if (!switching) changed();
  }
  function confirmOpen(path, count) {
    $("projectNote").textContent = "Replace this tab’s shot list and settings with " + count +
      " saved shot" + (count === 1 ? "" : "s") + "?\n\n" + path +
      "\n\nUnsaved changes in this tab will be lost. No render will start.";
    dialog.returnValue = "";
    dialog.showModal();
    return new Promise(resolve => {
      dialog.onclose = () => resolve(dialog.returnValue === "open");
    });
  }
  $("cancelProject").onclick = () => dialog.close("cancel");
  $("openProject").onclick = () => dialog.close("open");

  async function choose(path, action = "change") {
    if (switching || locked()) return;
    if (action === "change" && path === root() && linked) return;
    switching = true;
    lock(true);
    try {
      clearTimeout(timer);
      if (action === "open" && path === root()) {
        // Open must read the last saved state before discarding pending edits.
        // A write already in flight cannot be recalled.
        if (writing) await writing;
      } else if (!failed) {
        try { await flush(); }
        catch (error) { problem(error); return; }
      }
      display("loading", "Checking folder…");
      const data = path ? await api("project/load", {root:path}) : {};
      if (data.project) {
        if (action === "save") throw new Error("This folder already contains a project. Open it or choose a new folder.");
        if (snapshot().items.length && !await confirmOpen(path, data.project.items.length)) return;
      } else if (action === "open") {
        throw new Error("No kyven.project.json in this folder. Use Save to create one.");
      }
      const jobs = data.project?.items.some(item => item.id) ? (await api("init")).jobs : [];
      await apply(path, data.project, jobs);
      linked = !!path;
      revision = data.revision || null;
      unconfirmed = null;
      // Restoring defaults or reordering JSON keys is not an edit.
      previous = data.project ? JSON.stringify(snapshot()) : null;
      failed = "";
      remember(false);
      alertUser();
      if (linked && !revision && (action === "save" || snapshot().items.length)) {
        try { await flush(true); } catch (error) { problem(error); }
      }
    } catch (error) {
      alertUser(error.message);
    } finally {
      input.value = root();
      switching = false;
      lock(false);
      if (failed) display("error", "Save failed", failed);
      else {
        idle();
        changed();
      }
    }
  }

  function manual(action) {
    if (switching || dialog.open) return;
    const path = cleanPath(input.value);
    if (!path) {
      alertUser("Enter an Output Folder for the project.");
      return input.focus();
    }
    if (action === "save" && path === root()) {
      // A queue restored from an older tab may have no project yet. Null revision
      // only permits creation, so Save can never overwrite an unseen file.
      linked = true;
      alertUser();
      flush(true).catch(problem);
    } else choose(path, action);
  }

  $("projectTools").hidden = false;
  $("loadProject").onclick = () => manual("open");
  $("saveProject").onclick = () => manual("save");
  input.onchange = () => choose(cleanPath(input.value));
  input.onkeydown = event => {
    if (event.key === "Enter") {
      event.preventDefault();
      input.blur();
      if (!switching && !linked && root()) choose(root());
    }
  };
  document.addEventListener("keydown", event => {
    if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== "s") return;
    event.preventDefault();
    if (event.repeat || dialog.open) return;
    document.activeElement?.blur();
    manual("save");
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && !switching && !failed) flush().catch(problem);
  });
  window.addEventListener("beforeunload", event => {
    if ((switching && snapshot().items.length) ||
        (linked && (failed || writing || status.dataset.state === "pending"))) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  idle();
  changed();
  return {changed};
}
