# v0.1.0 — Initial public beta

- Full-neural video upscaling and detailing in one workflow, with automatic target-resolution conditioning, dynamic tile-aware Balanced and Maximum quality supersampling, and aspect-ratio preservation.
- Isolated acceleration setup for qualified Windows Blackwell systems: NVFP4, Sage3, TensorRT-RTX VAE and CUDA Graphs. Compatible runtime/engine caches reused; no SHARP requirement or shared package modifications.
- Bundled universal decoder calibration from 209 sampled tiles across 30 videos; no per-video decoder fitting. FP8 default and optional FP16 high precision share the same PCA basis, with separately cached engines. FP16 may reduce banding at an estimated 7–8% longer processing time in prior paired tests.
- Sample workflow with a shared Path/Upload input selector, full-path text box, and RAM guidance. Manual model installation documented with direct download links.
- Practical hover help on all 19 inputs, including conditional controls.
- Intrinsic 2x/area-downsample native detailing, plus portable compatibility rendering.
- Persistent Meta Batch workers, shared FP32 output buffers, FPS presets, audio, progress, RAM guidance and opt-in local diagnostic reports (off by default). VHS previews hidden by default.
- Optional QuietNoise queue-continuation guard; no upstream file edits. Consecutive Kandinsky Meta Batch queueing verified.

Measured on RTX 5080: about 0.75–0.77 warm node FPS for 720p → 4K with settings in the README. Other hardware/runtime combinations, clean standalone native setup, final packaged precision switching and mixed-project queue/cancellation stress tests remain unverified. Beta, not a guarantee of artifact-free output or equal speed at all settings.

Latest matched warm renderer results: 720p → 1200p Balanced 1.550 FPS (6 tiles); 720p → 4K Balanced 0.768 FPS (12 tiles), Maximum quality 0.395 FPS (24 tiles); 1080p → 4K Maximum quality 0.769 FPS (12 tiles). Maximum quality is optional and content-dependent.
