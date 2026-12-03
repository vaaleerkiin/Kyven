# ADR 0011 — Local LTX Alpha Gen worker

Accepted on 2026-12-03 for the owner-requested LTX group.

The supplied reference uses quantized LTX-2.5 weights and a temporally windowed guide and sampler. Matching these components gives the artist a reproducible starting point on the 8 GB workstation. The existing Nuke adapter and server queue already provide input snapshots, cooperative cancellation and exclusive access to the active model.

Kyven owns the request, process lifetime, empty-prompt cache, frame preparation and publication of the final matte. The optional worker calls the local inference libraries for INT8 ConvRot loading, video VAE and temporal fusion. Offline setup stages these libraries in a private runtime and links the four model files by path and digest. Nuke uses the authenticated Kyven API and reads a published EXR sequence.

The video model produces context-dependent results across frames. Cache identity covers the full input range. A worker writes to a staging directory and the server publishes a complete, verified generation. Separate version paths allow an existing Nuke Read to keep its files open during retries on Windows.

The CPU and low-memory Kyven nodes keep their existing execution paths. Alpha Gen is optional and its GPU process exits after each job. See the [node and runtime guide](../LTX_ALPHA.md).
