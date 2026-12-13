# BO3 Recomp Enhanced — iPadOS roadmap

## Milestone 1: reproducible private iOS build
- Generate MP and ZM PPC sources locally from the owner's game using tools/prepare.sh.
- Keep ppc/, extracted/, content/, private/ and game-derived assets out of the public fork and public CI artifacts.
- Build an unsigned ARM64 IPA in a private build environment; verify both modes on device.
- Preserve the original installation data and use a separate test installation where possible.

## Milestone 2: fullscreen and display layout (priority)
- Investigate iPadOS windowing behavior: Info.plist already declares UIRequiresFullScreen and gpu/vk.cpp already requests SDL_WINDOW_FULLSCREEN on iOS.
- Inspect UIKit window scene geometry, SDL window/pixel dimensions, swapchain extent and resize events; distinguish OS window size from renderer letterboxing.
- Default to full-screen landscape where the OS permits. Do not rely on private APIs.
- Keep aspect-correct 16:9 fit as the safe default; investigate native iPad aspect ratio with correct projection and HUD placement. Offer stretch only as an explicit option if useful.
- Validate launcher, multiplayer, zombies, touch input, controller overlay, rotation, and external display regression behavior on iPad.

## Milestone 3: performance and scaling
- Reuse the existing FPS counter where practical; expose FPS and frame time on iOS.
- Establish GPU/CPU baseline and actual guest render resolution.
- Add internal render scaling only after auditing render targets, resolves and viewport mapping.
- Prototype spatial upscaling (portable Vulkan path or MetalFX with explicit MoltenVK interop and synchronization); retain the original presentation path as fallback.
- Expose scaling, sharpening and aspect options in graphics settings.
- Investigate 60/120 Hz pacing separately from game simulation; test timing-sensitive behavior.
- Dynamic resolution, temporal upscaling and frame generation are exploratory, not committed features.

## Milestone 4: on-device shader and pipeline precompilation
- Expose a dedicated "Precompile shaders" action in the iOS launcher, separately for Multiplayer and Zombies, with all-known-maps and per-map modes.
- Reuse the existing shader_preload, pipeline-list, shader base pack and SPIR-V cache mechanisms in runtime/src/gpu/renderer.cpp; distinguish shader translation from actual Vulkan/MoltenVK graphics pipeline creation on the target device.
- Record missing shader/pipeline variants during normal play, and make the locally recorded lists available for future precompilation. Never claim complete first-run coverage without a verified inventory.
- Show phase, completed/queued/failed counts, progress, cancellation and safe resume. Preserve usable cache entries, and report unknown or failed variants explicitly.
- Keep caches local to the device; invalidate incompatible entries when translator, pipeline format, app version or GPU/driver compatibility changes. Do not redistribute game-derived shader packs.
- Bound worker concurrency, memory and thermal load; offer an explicit intensive mode for plugged-in devices. Avoid compiling on the gameplay critical path whenever possible.
- Measure cold-cache vs warm-cache map loading, shader-related stalls, 1% lows, p99 frame time and cache footprint on iPad M5; verify both modes and unexpected variants.
- Future Metal backend: evaluate MTLBinaryArchive separately. Do not assume a SPIR-V cache eliminates Metal pipeline compilation.

## Acceptance
No regressions in original data loading, multiplayer or zombies startup; correct HUD and input alignment; no forced distortion; documented device test results.
