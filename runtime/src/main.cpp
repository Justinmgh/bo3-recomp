// BO3 Recomp runtime entry point.
//
//   bo3_mp [--game DIR] [--update DIR] [--trace]
//
// DIR defaults are relative to the repository root (the current directory).
#include "ui.h"
#include "guest.h"
#include "setup.h"
#include "kernel_vars.h"
#include "loader.h"
#include "stubs.h"
#include "thread.h"
#include "vfs.h"
#include "gpu/vk.h"
#include "cloud.h"
#include "host_input.h"
#include "video_options.h"
#include "platform.h"
#include "gpu/overlay.h"
#include "profiler.h"
#include "xma.h"
#include "write_watch.h"

#include <SDL3/SDL.h>
#include <unistd.h>
#include <vector>
#include <atomic>
#include "ios_support.h"
#if defined(__ANDROID__) || defined(BO3_IOS)
#include <SDL3/SDL_main.h>   // main() becomes SDL_main, called by the Java activity
#endif
#include <thread>
#include <chrono>
#include <cstring>

#include <csignal>
#ifdef __linux__
#include <execinfo.h>
#include <ucontext.h>
#endif
#include <mutex>
#include <set>
#include <string>
#ifndef _WIN32
#include <ucontext.h>
#endif

#ifndef BO3_EXE_KIND
#define BO3_EXE_KIND "mp"
#endif

void ImportUnimplemented(PPCContext& ctx, const char* name)
{
    static std::mutex m;
    static std::set<const char*> seen;
    bool first;
    {
        std::lock_guard lock(m);
        first = seen.insert(name).second;
    }
    if (first || g_logImports)
        LogWarn("UNIMPLEMENTED %s(0x%X, 0x%X, 0x%X, 0x%X) lr=0x%08X", name, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32,
                ctx.r6.u32, uint32_t(ctx.lr));
    ctx.r3.u64 = 0;
}

// Indirect call (bctrl / bctr) to an address that is not a recompiled function start.
static PPC_FUNC(UnknownIndirectCall)
{
#ifdef PPC_CONFIG_CTR_AS_LOCAL
    // (CTR is a local of the calling function: the target address is not visible here)
    Fatal("indirect call to an address that is not a known function start (lr=0x%08X) - "
          "add it to the config's functions list", uint32_t(ctx.lr));
#else
    Fatal("indirect call to 0x%08X, which is not a known function start (lr=0x%08X) - "
          "add it to the config's functions list", ctx.ctr.u32, uint32_t(ctx.lr));
#endif
}

#ifdef _WIN32
// Windows: faults reach us through the vectored exception handler (hostmem_win.cpp)
static bool OnFaultWin(void* addr, bool write, void* ctx)
{
    if (write && XmaHandleFault(addr, ctx)) return true;   // guest store to the emulated XMA register page
    if (write && WatchHandleFault(addr)) return true;      // store to a write-tracked physical page
    return false;
}

static void OnCrashWin(uint32_t code, void* addr, void* ctx)
{
    (void)ctx;
    uintptr_t fault = (uintptr_t)addr;
    GuestThread* t = CurrentThread();
    if (fault >= (uintptr_t)g_base && fault < (uintptr_t)g_base + 0x100000000ull)
        fprintf(stderr, "\n*** exception 0x%08X: guest memory access at 0x%08X (thread %u)\n", code, uint32_t(fault - (uintptr_t)g_base), t ? t->id : 0);
    else
        fprintf(stderr, "\n*** exception 0x%08X at host address %p (thread %u)\n", code, addr, t ? t->id : 0);
    if (t && t->ctx)
        fprintf(stderr, "    guest backtrace: %s\n", GuestBacktrace(*t->ctx).c_str());
    LogError("*** crash: exception 0x%08X at %p", code, addr);
    fflush(stderr);
}
#else
static void OnCrash(int sig, siginfo_t* info, void* uctx)
{
#ifdef __APPLE__
    // (Apple reports protection violations as SIGBUS, bad addresses as SIGSEGV)
    const bool memFault = sig == SIGSEGV || sig == SIGBUS;
#else
    const bool memFault = sig == SIGSEGV;
#endif
    // guest store to an emulated MMIO register page (XMA): handled, execution continues
    if (memFault && XmaHandleFault(info->si_addr, uctx)) return;
    // store to a write-tracked physical page (texture cache): unprotected, the store is retried
    if (memFault && WatchHandleFault(info->si_addr)) return;
    uintptr_t fault = (uintptr_t)info->si_addr;
    GuestThread* t = CurrentThread();
#if defined(__ANDROID__) || defined(BO3_IOS)
    // stderr goes nowhere on Android / iOS: the crash into the log too, and last_crash for the launcher
    // (com.bo3recomp.GameStart sends the log at the next start). We are going down anyway.
    {
        char what[256];
        if (fault >= (uintptr_t)g_base && fault < (uintptr_t)g_base + 0x100000000ull)
            snprintf(what, sizeof(what), "signal %d: guest memory access at 0x%08X (thread %u)", sig, uint32_t(fault - (uintptr_t)g_base), t ? t->id : 0);
        else
            snprintf(what, sizeof(what), "signal %d at host address %p (thread %u)", sig, info->si_addr, t ? t->id : 0);
        LogError("*** crash: %s", what);
        if (t && t->ctx) LogError("    guest backtrace: %s", GuestBacktrace(*t->ctx).c_str());
        if (FILE* cf = fopen("last_crash", "w")) { fprintf(cf, "%s\n", what); fclose(cf); }
    }
#endif
    if (fault >= (uintptr_t)g_base && fault < (uintptr_t)g_base + 0x100000000ull)
        fprintf(stderr, "\n*** signal %d: guest memory access at 0x%08X (thread %u)\n", sig,
                uint32_t(fault - (uintptr_t)g_base), t ? t->id : 0);
    else
        fprintf(stderr, "\n*** signal %d at host address %p (thread %u)\n", sig, info->si_addr, t ? t->id : 0);
    if (t && t->ctx)
    {
        // (registers the compiled code keeps in host registers may be stale)
        const PPCContext& c = *t->ctx;
        const uint32_t r[32] = {c.r0.u32, c.r1.u32, c.r2.u32, c.r3.u32, c.r4.u32, c.r5.u32, c.r6.u32, c.r7.u32, c.r8.u32, c.r9.u32, c.r10.u32, c.r11.u32, c.r12.u32, c.r13.u32, c.r14.u32, c.r15.u32, c.r16.u32, c.r17.u32, c.r18.u32, c.r19.u32, c.r20.u32, c.r21.u32, c.r22.u32, c.r23.u32, c.r24.u32, c.r25.u32, c.r26.u32, c.r27.u32, c.r28.u32, c.r29.u32, c.r30.u32, c.r31.u32};
        for (int i = 0; i < 32; i++)
            fprintf(stderr, "%s r%-2d=%08X", i % 8 == 0 ? "\n   " : "", i, r[i]);
        fprintf(stderr, "\n    guest backtrace: %s\n", GuestBacktrace(c).c_str());
    }
#if defined(__linux__) && !defined(__ANDROID__)   // (no backtrace() on Android before API 33)
    {
        // where in the host code (diagnostics): the faulting instruction and the stack of the faulting thread
        ucontext_t* uc = static_cast<ucontext_t*>(uctx);
#ifdef __x86_64__
        fprintf(stderr, "    host rip %p\n", (void*)uc->uc_mcontext.gregs[REG_RIP]);
#endif
        void* frames[24];
        int n = backtrace(frames, 24);
        backtrace_symbols_fd(frames, n, 2);
    }
#endif
    signal(sig, SIG_DFL);
    raise(sig);
}


#endif

#ifdef __ANDROID__
#include <csetjmp>
#include <chrono>
static sigjmp_buf s_diagJmp;
static void DiagBus(int) { siglongjmp(s_diagJmp, 1); }
// Guest physical memory as the CPU sees it: read speed vs normal memory and whether atomic
// instructions work on it (SIGBUS on uncached / device memory).
static void MemoryDiagnose()
{
    auto speed = [](const uint8_t* p) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t s = 0;
        for (size_t i = 0; i < (8u << 20) / 8; i++) s += reinterpret_cast<const volatile uint64_t*>(p)[i];
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 8.0 / (ms / 1000.0) + double(s & 0);
    };
    std::vector<uint8_t> normal(8u << 20, 1);
    double sp = speed(g_base + 0xA1000000u), sn = speed(normal.data());
    struct sigaction sa{}, old{};
    sa.sa_handler = DiagBus;
    sigaction(SIGBUS, &sa, &old);
    bool atomicOk = false;
    if (sigsetjmp(s_diagJmp, 1) == 0)
    {
        auto* w = reinterpret_cast<std::atomic<uint32_t>*>(g_base + 0xA1000000u);
        uint32_t e = w->load();
        w->compare_exchange_strong(e, e);
        atomicOk = true;
    }
    sigaction(SIGBUS, &old, nullptr);
    Log("memory: guest memory read %.0f MB/s (normal memory %.0f MB/s), atomics %s", sp, sn, atomicOk ? "ok" : "FAULT (SIGBUS)");
}
#endif

char** g_argv = nullptr;   // (title relaunch: xam.cpp)

int main(int argc, char** argv)
{
    g_argv = argv;
#ifndef __ANDROID__
    // the launcher window (the AppImage's entry): starts bo3_mp / bo3_zm as child processes
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--launcher")) { int r = LauncherUiRun(); return r < 0 ? 1 : 0; }
#endif
#ifdef BO3_IOS
    // game data, saves, shader cache, bo3.log: the app's Documents folder (shown in the Files app)
    {
        std::string d = IosDocumentsDir();
        if (!d.empty()) chdir(d.c_str());
        // MoltenVK's messages (Metal shader compiler errors) go to stderr: into a file next to bo3.log
        freopen("bo3_stderr.log", "w", stderr);
        setenv("MVK_CONFIG_LOG_LEVEL", "2", 0);   // errors + warnings
        // Metal argument buffers: raises MoltenVK's per-shader texture / sampler limits (16 samplers otherwise: the
        // translator then shares slots between textures, which mixes them up on screen)
        setenv("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "1", 0);
        // Metal's fast math turns NaN / infinities (which the Xbox shaders produce and expect to survive) into black dots
        // on the screen: off (0 = never)
        setenv("MVK_CONFIG_FAST_MATH_ENABLED", "0", 0);
    }
#endif
#ifdef __ANDROID__
    // game data, saves, shader cache and bo3recomp.ini live in the app's external files folder
    // (/sdcard/Android/data/<package>/files: copy extracted/, content/ there with adb push)
    if (const char* dir = SDL_GetAndroidExternalStoragePath()) chdir(dir);
#endif
#if defined(__ANDROID__) || defined(BO3_IOS) || defined(_WIN32)
    // no shell environment on Android / iOS (and none handy on Windows): bo3env.txt in the data folder holds KEY=VALUE lines (debug / test vars)
    if (FILE* ef = fopen("bo3env.txt", "r"))
    {
        char line[1024];
        while (fgets(line, sizeof(line), ef))
        {
            line[strcspn(line, "\r\n")] = 0;
            char* eq = strchr(line, '=');
            if (line[0] == '#' || !eq) continue;
            *eq = 0;
            setenv(line, eq + 1, 1);
        }
        fclose(ef);
    }
#endif
    std::string root = ".";
    std::string game = "extracted/game";
    std::string update = "content/0000000000000000/4156091D/000B0000/tu00000001_00000000";
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--trace") g_logImports = true;
        else if (a == "--game" && i + 1 < argc) game = argv[++i];
        else if (a == "--update" && i + 1 < argc) update = argv[++i];
        else if (a == "--fullscreen") setenv("BO3_FULLSCREEN", "1", 1);
        else if (a == "--windowed") setenv("BO3_FULLSCREEN", "0", 1);
        else { fprintf(stderr, "usage: %s [--game DIR] [--update DIR] [--trace] [--fullscreen|--windowed]\n", argv[0]); return 1; }
    }

#ifdef _WIN32
    HostInstallCrashHandler(OnFaultWin, OnCrashWin);
    if (getenv("BO3_CRASH_TEST"))   // checks the crash report (a wild pointer, like the one seen on Intel)
        std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(4)); *reinterpret_cast<volatile int*>(~uintptr_t(0)) = 1; }).detach();
#else
    struct sigaction sa{};
    sa.sa_sigaction = OnCrash;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
#ifdef BO3_PGO_GEN
    // PGO training runs are stopped with SIGTERM / SIGINT: write the profile first
    { struct sigaction st{}; st.sa_handler = [](int) { QuickExit(0); }; sigaction(SIGTERM, &st, nullptr); sigaction(SIGINT, &st, nullptr); }
#endif
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGTRAP, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
#ifdef __ANDROID__
    sigaction(SIGABRT, &sa, nullptr);   // Fatal(): marked as a crash for the log upload
#endif
#endif

    Log("BO3 Recomp runtime (%s)", BO3_EXE_KIND);
    const bool windowed = !getenv("BO3_NO_WINDOW");
#ifndef __ANDROID__
    // first run (Linux): the installer window, where the player picks the files of their copy (as
    // on Android: always shown; only BO3_SETUP_YES=1 installs from "instalar/" without it)
    if (windowed && !SetupInstalled() && !(getenv("BO3_SETUP_YES") && *getenv("BO3_SETUP_YES") == '1'))
    {
        int ir = InstallerUiRun(BO3_EXE_KIND[0] == 'z');
        if (ir == 0) return 0;
#ifdef _WIN32
        if (ir < 0)
        {
            UiMessage("BO3 Recomp", "Could not open the installer (see bo3.log next to the executable).");
            return 1;
        }
#endif
    }
#endif
#ifdef BO3_IOS
    // the launcher screen (play + settings: resolution, FPS limit, shadows, controller layout) before the game
    // (right after the launcher switched the game: this start goes straight into it)
    bool autoplay = access("mode_autoplay", F_OK) == 0;
    if (autoplay) unlink("mode_autoplay");
    // a Home Screen quick action (long press on the icon): this game starts straight away; the other one is chosen for the next start
    if (int want = IosLaunchShortcut())
    {
        if (want == (BO3_EXE_KIND[0] == 'm' ? 2 : 1)) autoplay = true;
        else
        {
            if (FILE* f = fopen("mode.txt", "w")) { fputs(want == 2 ? "mp" : "zm", f); fclose(f); }
            if (FILE* f = fopen("mode_autoplay", "w")) fclose(f);
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_INFORMATION, "BO3 Recomp", want == 2 ? "The app will close. Open it again to start Multiplayer." : "The app will close. Open it again to start Zombies.", nullptr);
            return 0;
        }
    }
    if (windowed && SetupInstalled() && !autoplay && !getenv("BO3_NO_LAUNCHER"))
        if (LauncherUiRun() == 0) return 0;
#endif
    if (windowed)
    {
        // Vulkan first: guest physical memory is allocated by the GPU driver (dma-buf) so the
        // CPU can alias it at all physical views while the GPU reads it without copies.
        VkCreateWindow(BO3_EXE_KIND[0] == 'z' ? "Black Ops III - Zombies (BO3 Recomp)" : "Black Ops III (BO3 Recomp)", 1280, 720);
#ifdef BO3_IOS
        IosVirtualPadInit(g_vk.window);   // the on-screen controller over the game
        IosOptionsButtonInit(g_vk.window);   // OPCIONES (top centre): the in-game options panel
        // no GPU work while the app is in the background (the system kills the Metal device otherwise: "Insufficient
        // Permission (to submit GPU work from background)"): queue submissions and presents wait (gpu/vk.h)
        SDL_AddEventWatch([](void*, SDL_Event* ev) -> bool {
            switch (ev->type)
            {
            case SDL_EVENT_WILL_ENTER_BACKGROUND: case SDL_EVENT_DID_ENTER_BACKGROUND: Log("app: to the background (event %d)", int(ev->type)); g_appBackground.store(true, std::memory_order_release); break;
            case SDL_EVENT_WILL_ENTER_FOREGROUND: case SDL_EVENT_DID_ENTER_FOREGROUND: Log("app: back in the foreground (event %d)", int(ev->type)); g_appBackground.store(false, std::memory_order_release); break;
            case SDL_EVENT_LOW_MEMORY: Log("app: the system warns about low memory"); break;
            default: break;
            }
            return true;
        }, nullptr);
#endif
        VkInit();
        // GPU memory exported as a dma-buf (desktop drivers); otherwise (Android) a memfd at
        // the three physical views, imported into Vulkan as host memory (BO3_NO_DMABUF=1 tests it).
#ifdef __ANDROID__
        bool placed = false;
        if (g_vk.hasPlacedMap)
        {
            MemoryInit(kPhysExternal);
            placed = VkMapGuestMemoryPlaced();
            if (!placed) Fatal("vk: guest memory could not be mapped by the driver");
        }
        if (!placed)
#endif
        {
            bool preferHost = getenv("BO3_NO_DMABUF") != nullptr;
#ifdef __ANDROID__
            // KGSL dma-buf mmaps come out uncached and fault on atomics: import cached CPU memory
            // instead when the driver can (our Turnip build adds VK_EXT_external_memory_host).
            if (g_vk.hasHostImport && !getenv("BO3_DMABUF") && !getenv("BO3_AHB")) preferHost = true;   // (BO3_AHB=1: test the stock-driver path)
#endif
            int fd = -1;
#ifdef __ANDROID__
            // the phone's own driver (Mali, Adreno stock...): an AHardwareBuffer, any driver has it
            if (!preferHost && !getenv("BO3_DMABUF")) fd = VkAhbGuestMemory();
#endif
            if (fd < 0 && !preferHost) fd = VkExportGuestMemory();
            if (fd < 0 && !g_vk.hasHostImport) Log("vk: no dma-buf / AHardwareBuffer for guest memory");
            MemoryInit(fd);
            if (fd < 0)
            {
                VkImportGuestMemory();
#ifdef __ANDROID__
                WatchEnableGpuFlush();   // (KGSL user memory: IO-coherent only on newer kernels)
#endif
            }
#ifdef __ANDROID__
            MemoryDiagnose();
#endif
        }
    }
    else
        MemoryInit();
    if (getenv("BO3_MEMBENCH"))
    {
        // CPU bandwidth of the physical-memory mapping vs plain anonymous memory
        auto bench = [](uint32_t addr) {
            volatile uint64_t sum = 0;
            memset(g_base + addr, 1, 64 << 20);
            auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 4; rep++)
                for (size_t i = 0; i < (64u << 20) / 8; i += 8) sum += reinterpret_cast<uint64_t*>(g_base + addr)[i];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            Log("membench 0x%08X: %.1f ms for 256 MiB of reads (%.1f GB/s)", addr, ms, 256.0 / 1024 / (ms / 1000));
        };
        bench(0x50000000);
        bench(0xB0000000);
        QuickExit(0);
    }

    XmaInit();

    // Function table used by indirect calls (PPC_LOOKUP_FUNC). Every slot that is not a known
    // function start traps with a useful message instead of jumping to host address 0.
    for (uint64_t a = PPC_CODE_BASE; a < PPC_CODE_BASE + PPC_CODE_SIZE; a += 4)
        PPC_LOOKUP_FUNC(g_base, a) = UnknownIndirectCall;
    size_t n = 0;
    for (PPCFuncMapping* m = PPCFuncMappings; m->host; m++, n++)
        PPC_LOOKUP_FUNC(g_base, m->guest) = m->host;
    Log("function table: %zu functions", n);

    // first run: install the game from the player's own copy (disc image, Title Update, DLC)
    if (!SetupGameData()) return 1;
    CloudStartupSync();   // newer saves from the cloud before the game reads them (bo3recomp.ini [online])
    VfsInit(game, update);
    LoadModule(std::string("private/") + BO3_EXE_KIND + "/default_patched.xex");
    KernelVarsStartTimeThread();

    if (!windowed)
    {
        int code = RunMainThread(g_module.entryPoint);
        Log("main thread exited with 0x%X", code);
        return code;
    }
    // The window and its event loop live on the host main thread (SDL requirement); the game
    // runs on guest threads and the GPU thread renders/presents.
    std::thread([] {
        int code = RunMainThread(g_module.entryPoint);
        Log("main thread exited with 0x%X", code);
        QuickExit(code);
    }).detach();
    ProfilerStartWatch();
    HostInputInit();
    HostInputSetWindow(g_vk.window);
    // Resolution / fullscreen from bo3recomp.ini (F1 options dialog; the renderer letterboxes
    // the 16:9 image into whatever size the window has).
    VideoOptionsInit(g_vk.window);
    ShaderShareAsk();
    uint64_t optionsIgnoreUntil = 0;   // (SDL_GetTicks: taps are ignored until then)
    // the gear (Android): a short tap opens the options, holding it ~0.35 s and dragging moves it
    bool gearPressing = false, gearDragging = false;
    SDL_FingerID gearFinger = 0;
    uint64_t gearDownAt = 0;
    constexpr uint64_t kGearHoldMs = 350;
    for (;;)
    {
        SDL_Event e;
#ifdef __ANDROID__
        // SDL's timed wait polls in a loop on Android (a whole core): poll, then sleep
        SDL_Delay(4);
        while (SDL_PollEvent(&e))
#else
        while (SDL_WaitEventTimeout(&e, 4))
#endif
        {
            if (e.type == SDL_EVENT_WILL_ENTER_BACKGROUND || e.type == SDL_EVENT_TERMINATING) { VkSavePipelineCache(); CloudFlush(); }
            if (e.type == SDL_EVENT_QUIT) { VkSavePipelineCache(); CloudFlush(); Log("window closed"); QuickExit(0); }
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat &&
                (e.key.scancode == SDL_SCANCODE_F11 || (e.key.scancode == SDL_SCANCODE_RETURN && (e.key.mod & SDL_KMOD_ALT))))
                VideoOptionsSetFullscreen(g_vk.window, !VideoOptionsFullscreen());
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.scancode == SDL_SCANCODE_F2) VideoOptionsCycleOverlay();
            bool optionsTap = false;
            if (PlatformTouchUi())
            {
                auto inGear = [&](float x, float y) {
                    float r[4];
                    OverlayButtonRect(r);
                    return x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];
                };
                if (e.type == SDL_EVENT_FINGER_DOWN && !gearPressing && SDL_GetTicks() >= optionsIgnoreUntil && inGear(e.tfinger.x, e.tfinger.y))
                {
                    gearPressing = true; gearDragging = false; gearFinger = e.tfinger.fingerID; gearDownAt = SDL_GetTicks();
                    continue;
                }
                if (gearPressing)
                {
                    if ((e.type == SDL_EVENT_FINGER_MOTION || e.type == SDL_EVENT_FINGER_UP || e.type == SDL_EVENT_FINGER_CANCELED) && e.tfinger.fingerID == gearFinger)
                    {
                        if (e.type == SDL_EVENT_FINGER_MOTION)
                        {
                            if (!gearDragging && SDL_GetTicks() - gearDownAt >= kGearHoldMs) gearDragging = true;
                            if (gearDragging) OverlayButtonDrag(e.tfinger.x, e.tfinger.y);
                            continue;
                        }
                        const bool held = SDL_GetTicks() - gearDownAt >= kGearHoldMs;
                        gearPressing = false;
                        if (gearDragging || held) { gearDragging = false; OverlayButtonDragEnd(); continue; }
                        if (e.type == SDL_EVENT_FINGER_CANCELED) continue;
                        optionsTap = true;   // a short tap
                    }
                    else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_UP || e.type == SDL_EVENT_MOUSE_MOTION)
                        continue;   // (the mouse events SDL makes up from this touch)
                }
            }
            if (!optionsTap && PlatformTouchUi() && (e.type == SDL_EVENT_FINGER_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_DOWN))
            {
                // finger coordinates are normalized; mouse ones are window points
                float x, y;
                if (e.type == SDL_EVENT_FINGER_DOWN) { x = e.tfinger.x; y = e.tfinger.y; }
                else
                {
                    int ww = 1, wh = 1;
                    SDL_GetWindowSize(g_vk.window, &ww, &wh);
                    x = e.button.x / float(std::max(ww, 1)); y = e.button.y / float(std::max(wh, 1));
                }
                float r[4];
                OverlayButtonRect(r);
                optionsTap = x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];
                // (one touch arrives as a finger event AND a synthesized mouse event, and the closing tap of the panel is queued too:
                // taps right after the panel closed must not open it again)
                if (SDL_GetTicks() < optionsIgnoreUntil) { optionsTap = false; continue; }
                // (taps elsewhere do nothing - but the clicks of a real mouse are the game's)
                const bool realClick = e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.which != SDL_TOUCH_MOUSEID && e.button.which != SDL_PEN_MOUSEID;
                if (!optionsTap && PlatformGamepadOnly() && !realClick) continue;
            }
            if (optionsTap || (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.scancode == SDL_SCANCODE_F1))
            {
                HostInputNeutral();   // the game keeps running while the dialog is open
                VideoOptionsDialog(g_vk.window);
                g_vk.swapchainDirty = true;
                SDL_FlushEvents(SDL_EVENT_FINGER_DOWN, SDL_EVENT_FINGER_CANCELED);
                SDL_FlushEvents(SDL_EVENT_MOUSE_MOTION, SDL_EVENT_MOUSE_WHEEL);
                optionsIgnoreUntil = SDL_GetTicks() + 700;
                continue;
            }
            if (e.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) g_vk.swapchainDirty = true;
            HostInputEvent(e);
        }
        if (gearPressing && !gearDragging && SDL_GetTicks() - gearDownAt >= kGearHoldMs) { gearDragging = true; OverlayButtonDrag(-1, -1); }
#ifdef BO3_IOS
        {
            static uint64_t nextScreenCheck = 0;
            const uint64_t nowMs = SDL_GetTicks();
            if (nowMs >= nextScreenCheck) { nextScreenCheck = nowMs + 500; VkIosScreenPoll(); }   // AirPlay / HDMI connected or removed while playing
        }
#endif
        HostInputUpdate();
    }
}
