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

## Acceptance
No regressions in original data loading, multiplayer or zombies startup; correct HUD and input alignment; no forced distortion; documented device test results.
