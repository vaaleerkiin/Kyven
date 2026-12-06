# Kyven documentation

[Project overview](../README.md) · [Install](INSTALLATION.md) · [Nuke](NUKE.md) ·
[Troubleshooting](TROUBLESHOOTING.md)

1. [Install Kyven and connect Nuke](INSTALLATION.md).
2. [Choose a tool by the result you need](NODES.md), then open its guide for the first frame.
3. [Prepare a range and save the result](NUKE.md). For setup, processing or cache errors, open [Troubleshooting](TROUBLESHOOTING.md).

## Reference

| Guide | What it covers |
| --- | --- |
| [Examples and settings](EXAMPLES.md) | Source shots, rendered results and capture settings |
| [Nuke controls](NODE_CONTROLS.md) | Control labels, factory values and menu choices |
| [Node panels](NODE_PANELS.md) | Before and current properties panels |
| [Models](MODELS.md) | Model choices, downloads and hardware |
| [Server API](SERVER.md) | Job payloads, queueing and cache behavior |
| [Benchmarks](BENCHMARKS.md) | Recorded performance and test scope |

## Development

Start with the [project scope](../PROJECT_BIBLE.md) and [test guide](TESTING.md). The [model catalog decision](adr/0001-selectable-model-catalog.md) describes how providers are selected. The [WAFT architecture decision](adr/0008-standalone-waft.md) covers its standalone Nuke runtime. For documentation changes, see the [website build guide](WEBSITE.md).
