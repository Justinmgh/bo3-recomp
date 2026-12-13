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
- **High priority: native 4:3 iPad rendering without letterboxing.** Build #1 device screenshot confirms the app fills the 2752x2064 display but the 1280x720 game image is still fitted as 16:9 with black bars above and below.
- Implement a true aspect-aware 4:3 scene projection and render-target/viewport mapping; use the full drawable area, preserve undistorted geometry and correct HUD, menus, aiming, FOV and touch/controller coordinates. Do not achieve this by stretching or cropping the existing 16:9 image.
- Retain aspect-correct 16:9 fit as a selectable compatibility fallback. Derive native aspect from actual drawable dimensions for other displays.
- First experimental step: iOS launcher Video -> Game aspect ratio -> 4:3 selects a consistent 960x720 non-widescreen guest mode (XAM, Vd imports and display register/extents); the renderer continues aspect-correct fitting. Actual resolved front-buffer dimensions are displayed and logged. Verify that the game honors this mode; if it still emits 16:9, engine-specific projection/viewport hooks are needed. This is not yet a verified native 4:3 implementation.
- Acceptance: on the 13-inch iPad, the 3D scene fills the 2752x2064 drawable (with independently selectable internal resolution/upscaling); verify MP and ZM, HUD, cutscenes, aiming, and performance at the 120 FPS target. Benchmark against 16:9 under identical gameplay conditions.
- Validate launcher, multiplayer, zombies, touch input, controller overlay, rotation, and external display regression behavior on iPad.

## Milestone 3: performance and scaling
- Reuse the existing FPS counter where practical; expose FPS and frame time on iOS.
- Establish GPU/CPU baseline and actual guest render resolution.
- Add internal render scaling only after auditing render targets, resolves and viewport mapping.
- Prototype spatial upscaling (portable Vulkan path or MetalFX with explicit MoltenVK interop and synchronization); retain the original presentation path as fallback.
- Expose scaling, sharpening and aspect options in graphics settings.
- Add an in-game **Field of View (FOV) slider** for Zombies and Multiplayer, with a numeric degree readout, persistent per-mode settings and a reset-to-original-default action. Proposed range: 60–120 degrees in 1-degree steps, subject to engine validation. Clearly define the reference aspect ratio (e.g. horizontal FOV at 16:9), convert correctly for 4:3 and other aspect ratios, and verify the actual camera projection rather than stretching the final image. Apply live where safe; preserve ADS zoom, weapon/viewmodel proportions, HUD alignment, cutscenes and gameplay timing. Validate supported offline modes and avoid bypassing online restrictions. Benchmark wider FOV for CPU/GPU cost at the 120 FPS target.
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

### ZM native-aspect experiment (front-buffer verified; proportions pending)

Build #3 verified that the guest accepts the reported 4:3 mode but still submits 1280x720. Build #4 uses a guarded TU1 Zombies-only video initialization hook to select 960x720 and the alternate render configuration bit before device creation. This preserves the original 720-line height and leaves the final blit aspect-correct. Verify actual front-buffer size, projection, HUD, cutscenes, rendering integrity and FPS; multiplayer is not patched. A working 4:3 projection has not yet been established.

Build #4 device test: 960x720 front buffer and 2752x2064 swapchain confirmed in Zombies gameplay, with 4:3 aspect field and 768x720 scene dimensions. Screenshot confirms no letterboxing and a centered, approximately symmetric crosshair; menu/HUD and video still appear narrow. Engine initialization computes separate pixel-aspect compensation for scene and back buffer, so do not simply widen the complete image or change the scene target size without evidence. Next acceptance test: matched 16:9/4:3 gameplay screenshots at the same camera pose, assess HUD, world projection and video independently. Sample warmed gameplay reached 120 FPS, but the log also contains dips; sustained 120 FPS is not yet demonstrated. Multiplayer remains untested for 4:3.

Build #4 HUD comparison: the 16:9 and 4:3 screenshots have identical 1536x1152 captured dimensions. The bright pixels of the same score text '500' span about 59x31 px in 16:9 and 59x42 px in 4:3 (threshold-based measurement; approximate). This supports an approximately 4/3 vertical UI stretch at unchanged width. Crosshair remains approximately symmetric, and the two camera poses differ, so this is not evidence that the whole 3D projection is incorrect. Locate the UI virtual-coordinate/placement transform and correct per-axis scaling while preserving safe-area anchors; handle cinematic video separately. Do not apply a global inverse stretch to the rendered scene. Both screenshots report about 120 FPS and 5.5 ms GPU time; they are not a controlled performance benchmark.

### Build #5: opt-in ZM HUD aspect experiment

Identified a 124-byte screen-placement setup at 0x822EE2E8, with separate normal/full X/Y scales and inverse transforms, physical and virtual safe-area bounds, and alignment consumers at 0x822EE5D8, 0x822EE6B8 and 0x822EE798. New launcher option `4:3 + HUD fix` enables a guarded correction to normal vertical UI scale (0.75 at 4:3), reciprocal scale and virtual safe-area Y coordinates. Default canvas is vertically centered; explicit physical edge anchors and full/stretch alignment remain unchanged. The original 4:3 and 16:9 modes remain available. No change to 3D projection, cinematic rendering, FOV or Multiplayer. Verify `aspect-hud: applied` or `skipped` diagnostics and compare HUD, menus and input on device; coverage of the affected UI rendering path is not yet verified.

### TU1 Zombies native UI experiment

Private iOS run #5 compiled and packaged the earlier screen-placement experiment. Device coverage of that hook is still open.

The separate LUI root constructors receive a width calculated from back-buffer height times the reference aspect at render-config offset 44. The initial caller is `0x825B8860` and the viewport refresh caller is `0x822B75D8`. Both root functions build a UI projection from width/height and pass those dimensions into layout. The opt-in **4:3 + Native UI** mode supplies 960×720 at these two boundaries when the guest has a full 960×720 buffer and the input still corresponds to 1280×720. This mode selects LUI independently of the Build #5 placement experiment, allowing a direct comparison. HUD coverage, edge anchors, text wrapping and menu navigation need device tests.

The movie setup at `0x82600810` installs its own LUI render callback. The movie lookup at `0x822BCB30` returns a handle. It does not specify a draw rectangle. In Native UI mode, the file-backed open path reads the Bink header once per open. The movie draw fits an axis-aligned full-screen quad to the encoded dimensions when the movie ID and decoder match. A 16:9 source occupies 960×540 in a 960×720 canvas. Unidentified sources, asset-backed streams and other cinematic draw paths require separate verification.

**Projection and acceptance.** The renderer initializer `0x824A0F18` writes distinct back-buffer and scene pixel-aspect factors at offsets 48 and 52. With the reported 960×720 buffer, 768×720 scene and 4:3 display aspect, the formulas give 1.0 and 1.25 respectively. This establishes compensation at initialization. The final gameplay camera, weapon projection and ADS still require a matched-pose comparison. Capture the score, a stationary world object, the same menu frame and the ADS sight in each mode with the same map, player position and graphics settings. Record frame time after warming the same shader cache.

Host-side synthetic checks covered LUI creation/refresh, partial viewports, original modes, movie handle mismatch and fitting a 16:9 file-backed quad. Device checks should include `aspect-lui:`, `aspect-movie: open` and `aspect-movie: fit` from the same run. A source size of 0×0 means the dimensions were unavailable.
