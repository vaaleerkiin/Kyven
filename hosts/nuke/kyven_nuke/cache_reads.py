"""Release matching Windows Read handles only while publishing replacement frames."""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path

from kyven.cache_layout import publish_files
from kyven_nuke import cache_io

_PREVIOUS = "kyven_pending_read_file"


def all_reads(nuke):
    # Nuke's class filter skips Groups before recursing into their children.
    return [node for node in nuke.allNodes(group=nuke.root(), recurseGroups=True) if node.Class() == "Read"]


def release(nuke, target: Path, saved: list) -> None:
    if os.name != "nt":
        return
    for read in all_reads(nuke):
        value = read["file"].value()
        if not value or read.knob(_PREVIOUS) is not None:
            continue
        path = Path(value)
        if path.parent != target.parent:
            continue
        if path != target:
            name = path.name.casefold().replace("####", "%04d")
            before, separator, after = name.partition("%04d")
            target_name = target.name.casefold()
            if not separator or not target_name.startswith(before) or not target_name.endswith(after):
                continue
            number = target_name[len(before):len(target_name) - len(after)]
            if not re.fullmatch(r"-?[0-9]+", number) or f"{int(number):04d}" != number:
                continue
        marker = nuke.String_Knob(_PREVIOUS, "")
        marker.setValue(value)
        marker.setVisible(False)
        read.addKnob(marker)
        saved.append(read)
        read["file"].setValue("")
        read["reload"].execute()
        read.forceValidate()


def restore(reads) -> None:
    for read in reads:
        try:
            marker = read.knob(_PREVIOUS)
            if marker is not None:
                if not read["file"].value():
                    read["file"].setValue(marker.value())
                    read["reload"].execute()
                read.removeKnob(marker)
        except ValueError:
            continue  # The artist deleted the Read during the job.


def publish(nuke, copies, progress=None) -> None:
    if not copies:
        return
    saved = []
    host_thread = threading.get_ident()

    def unlock(target: Path) -> None:
        if threading.get_ident() == host_thread:
            release(nuke, target, saved)
        else:
            nuke.executeInMainThreadWithResult(release, args=(nuke, target, saved))

    try:
        if progress is None:
            progress = nuke.ProgressTask("Publishing Kyven cache")
        with cache_io.session(progress.setMessage, progress.isCancelled):
            cache_io.run(copies[0][1], publish_files, copies, on_locked=unlock)
    finally:
        restore(saved)
