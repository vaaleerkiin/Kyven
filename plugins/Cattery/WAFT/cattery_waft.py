"""Cattery callbacks. No external Python packages are needed in Nuke."""
from pathlib import Path

import nuke
from waft_project_color import PROJECT_KNOBS, configure_ocio, native_input_space, project_rgb

_updating = False
_color_callbacks = False


def _configure_input_color(node):
    native = node.node('Colorspace1')
    bridge = node.node('WAFTWorkingToModelLinear')
    if native is None or bridge is None:
        return
    selected = native_input_space(nuke, native)
    configure_ocio(bridge, project_rgb(nuke) if selected == 'RGB' else None)


def _refresh_project_color():
    try:
        nodes = nuke.allNodes(group=nuke.root(), recurseGroups=True)
    except ValueError:
        return
    for node in nodes:
        if node.knob('WAFT') is not None and hasattr(node, 'node'):
            _configure_input_color(node)


def _project_knob_changed():
    knob = nuke.thisKnob()
    if knob is not None and knob.name() in PROJECT_KNOBS:
        _refresh_project_color()


def _replace_inference(node, inference, path, gpu):
    """Create a fresh native operator; changing modelFile retains loaded state."""
    links = [(consumer, index)
             for consumer in node.nodes()
             for index in range(consumer.inputs())
             if consumer.input(index) == inference]
    name = inference.name()
    with node:
        replacement = nuke.nodes.Inference(
            name=name + '_Reload',
            inputs=[inference.input(0)], modelFile=path,
            useGPUIfAvailable=gpu, halfPrecision=False)
        replacement.setXYpos(inference.xpos(), inference.ypos())
        nuke.delete(inference)
        for consumer, index in links:
            consumer.setInput(index, replacement)
        replacement.setName(name)


def _select_model(node, rebuild=True):
    global _updating
    if _updating:
        return
    _updating = True
    try:
        gpu = bool(node['useGPUIfAvailable'].value())
        half = gpu and node['precision'].getValue() == 0
        if node.knob('kyven_title') is not None:
            precision = 'FP16' if half else 'FP32'
            node['kyven_title'].setValue(
                '<font size="5" color="#dce9f2"><b>KYVEN / WAFT</b></font><br>'
                f'<font color="#91a3b0">WAFT-a1 · {precision}</font>')
        filename = 'WAFT.cat' if half else 'WAFT_FP32.cat'
        path = (Path(__file__).resolve().parent / filename).as_posix()
        for name in ('Inference1', 'Inference2'):
            inference = node.node(name)
            if inference is not None and not rebuild:
                inference['modelFile'].setValue(path)
                inference['useGPUIfAvailable'].clearAnimated()
                inference['useGPUIfAvailable'].setValue(gpu)
                continue
            if inference is not None and (
                inference['modelFile'].value() != path
                or inference['useGPUIfAvailable'].hasExpression()
                or inference['useGPUIfAvailable'].value() != gpu
            ):
                _replace_inference(node, inference, path, gpu)
    finally:
        _updating = False


def fit_roi(node):
    """Fit the current box to the source without deleting other keyframes."""
    source = node.input(0)
    try:
        fmt = source.format() if source is not None else nuke.root()['format'].value()
    except ValueError:
        # Nuke can restore use_roi before attaching the new root and its inputs.
        return
    box = node['roi_box']
    for i, value in enumerate((0, 0, fmt.width(), fmt.height())):
        if box.isAnimated(i):
            box.setValueAt(value, nuke.frame(), i)
        else:
            box.setValue(value, i)


def _show_roi(node):
    if node.knob('use_roi') is None:
        return
    active = bool(node['use_roi'].value())
    box = node['roi_box']
    if active and not box.isAnimated() and not any(box.value()):
        fit_roi(node)
    for name in ('roi_box', 'roi_padding', 'roi_fit'):
        node[name].setVisible(active)


def style_node(node):
    """Keep the DAG tile plain and place panel sections on their own rows."""
    node['icon'].setValue('')
    if node.name() == 'WAFT' or (node.name().startswith('WAFT') and node.name()[4:].isdigit()):
        node.setName('KyvenWAFT')
    if 'WAFT' in node.knobs():
        node['WAFT'].setLabel('Kyven WAFT')
    if 'kyven_title' in node.knobs():
        node['kyven_title'].setValue('<font size="5" color="#dce9f2"><b>KYVEN / WAFT</b></font>')
        node['kyven_title'].clearFlag(nuke.STARTLINE)
    for name in (
        'kyven_logo', 'model_section', 'model_info', 'precision', 'useGPUIfAvailable',
        'localGPU', 'processing', 'roi_section', 'use_roi', 'roi_box', 'roi_padding',
        'input_section', 'in_colorspace', 'channelsIn',
        'output_section', 'output_mode', 'cleanup_section', 'grid_cleanup', 'cleanup_range',
    ):
        if name in node.knobs():
            node[name].setFlag(nuke.STARTLINE)


def on_create():
    global _color_callbacks
    node = nuke.thisNode()
    if not _color_callbacks:
        nuke.addKnobChanged(_project_knob_changed, nodeClass='Root')
        nuke.addOnScriptLoad(_refresh_project_color)
        _color_callbacks = True
    style_node(node)
    _show_roi(node)
    _configure_input_color(node)
    if 'kyven_logo' in node.knobs():
        logo = (Path(__file__).resolve().parent / 'kyven_logo.png').as_posix()
        node['kyven_logo'].setValue(
            '<a href="https://github.com/vaaleerkiin/Kyven" title="Open Kyven on GitHub">'
            f'<img src="{logo}" width="28" height="28"></a>'
        )
    _select_model(node, rebuild=False)
    inference = node.node('Inference1')
    node['channelsIn'].setValue('RGB current frame + RGB adjacent frame (sRGB)')
    if inference is not None and 'gpuName' in inference.knobs():
        node['gpuName'].setValue(inference['gpuName'].value())


def knob_changed():
    node = nuke.thisNode()
    knob = nuke.thisKnob()
    if knob is not None and knob.name() in ('precision', 'useGPUIfAvailable'):
        _select_model(node)
    elif knob is not None and knob.name() in ('in_colorspace', 'colorspace_in'):
        _configure_input_color(node)
    elif knob is not None and knob.name() == 'use_roi':
        _show_roi(node)
