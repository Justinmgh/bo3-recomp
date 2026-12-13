#ifdef BO3_IOS
#include "guest.h"
#include "guest_display.h"
#include "vfs.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
bool NativeUI()
{
    static const bool enabled = !GuestDisplayMode().widescreen && ConfigValue("hud_aspect_fix") == "2";
    return enabled;
}

constexpr uint32_t renderConfig = 0x8385E670;
constexpr uint32_t activeMovie = 0x82E828D0;
constexpr uint32_t movieRecordSize = 828;

// Bounded diagnostics: sample distinct call sites per UI phase, not every draw.
// No guest memory is dereferenced by the new probes.
std::atomic<unsigned> tracePhase{1};
struct TraceSites
{
    unsigned phase = 0, count = 0;
    std::array<uint32_t, 24> callers{};
    bool Accept(uint32_t caller)
    {
        const auto current = tracePhase.load(std::memory_order_relaxed);
        if (phase != current) { phase = current; count = 0; }
        if (count == callers.size()) return false;
        for (unsigned i = 0; i < count; ++i)
            if (callers[i] == caller) return false;
        callers[count++] = caller;
        return true;
    }
};

bool Near(double a, double b) { return std::abs(a - b) <= 0.5; }

void SetRootWidth(PPCContext& ctx, const char* stage)
{
    if (!NativeUI()) return;
    const auto& mode = GuestDisplayMode();
    const auto w = GuestRead32(renderConfig + 12), h = GuestRead32(renderConfig + 16);
    const float refAspect = std::bit_cast<float>(GuestRead32(renderConfig + 44));
    // Both full-screen root callers use height * reference aspect as width.
    // Leave partial viewports, already corrected inputs and other title layouts alone.
    if (w != mode.width || h != mode.height || !Near(ctx.f2.f64, h) ||
        std::abs(refAspect - 16.f / 9.f) > 0.001f || !Near(ctx.f1.f64, h * refAspect))
        return;

    static thread_local unsigned reports = 0;
    if (reports < 8)
    {
        ++reports;
        Log("aspect-lui: %s root %.1fx%.1f -> %ux%u", stage, ctx.f1.f64, ctx.f2.f64, w, h);
    }
    ctx.f1.f64 = w;
    const auto phase = tracePhase.fetch_add(1, std::memory_order_relaxed) + 1;
    Log("aspect-probe: v1 root phase=%u stage=%s lr=%08X r3=%08X r4=%08X",
        phase, stage, uint32_t(ctx.lr), ctx.r3.u32, ctx.r4.u32);
}

// The TU1 movie allocator recycles IDs 1..32. Match both the ID and the
// decoder returned by the guest open before using metadata on the UI thread.
std::array<std::atomic<uint64_t>, 33> movieSources{};
thread_local uint32_t drawingSource = 0;

uint32_t ReadBinkSize(const std::string& path)
{
    const auto file = VfsResolve(path);
    if (!file || !file->exists || file->isDir) return 0;
    FILE* fp = std::fopen(file->host.c_str(), "rb");
    if (!fp) return 0;
    unsigned char header[28];
    const auto bytes = std::fread(header, 1, sizeof(header), fp);
    std::fclose(fp);
    if (bytes != sizeof(header)) return 0;
    const bool bink1 = std::memcmp(header, "BIK", 3) == 0 && std::strchr("bfghik", header[3]);
    const bool bink2 = std::memcmp(header, "KB2", 3) == 0 && std::strchr("adfghijk", header[3]);
    if (header[3] == 0 || (!bink1 && !bink2)) return 0;
    auto le32 = [](const unsigned char* p) {
        return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
    };
    const auto w = le32(header + 20), h = le32(header + 24);
    if (!w || !h || w > 16384 || h > 16384) return 0;
    return w << 16 | h;
}
}

// LUI root creation and refresh. Each original builds the UI projection and
// passes the same dimensions to the layout engine.
PPC_FUNC_IMPL(__imp__sub_825B8258);
PPC_FUNC(sub_825B8258)
{
    SetRootWidth(ctx, "create");
    __imp__sub_825B8258(ctx, base);
}
PPC_FUNC_IMPL(__imp__sub_825B9C28);
PPC_FUNC(sub_825B9C28)
{
    SetRootWidth(ctx, "refresh");
    __imp__sub_825B9C28(ctx, base);
}

// Movie open. The file-backed branch takes a resolved guest filename.
// Defer to the engine for asset-backed clips without confirmed dimensions.
PPC_FUNC_IMPL(__imp__sub_822BD1D0);
PPC_FUNC(sub_822BD1D0)
{
    const uint32_t record = ctx.r3.u32;
    const bool knownRecord = record == activeMovie || record == activeMovie + movieRecordSize;
    const uint32_t id = NativeUI() && knownRecord ? GuestRead32(record) : 0;
    if (!id || id >= movieSources.size())
    {
        __imp__sub_822BD1D0(ctx, base);
        return;
    }
    movieSources[id].store(0, std::memory_order_relaxed);
    const bool fileBacked = (ctx.r5.u32 & 4) == 0;
    const std::string path = fileBacked ? GuestString(ctx.r4.u32) : std::string();
    __imp__sub_822BD1D0(ctx, base);
    if (!ctx.r3.u32) return;
    const auto size = path.empty() ? 0 : ReadBinkSize(path);
    movieSources[id].store(uint64_t(ctx.r3.u32) << 32 | size, std::memory_order_relaxed);
    Log("aspect-movie: open id=%u source=%ux%u", id, size >> 16, size & 65535);
    const auto phase = tracePhase.fetch_add(1, std::memory_order_relaxed) + 1;
    Log("aspect-probe: v1 movie phase=%u id=%u decoder=%08X", phase, id, ctx.r3.u32);
}

// The LUI cinematic callback owns element+160 (movie ID). Ordinary HUD
// images and the world renderer never enter this scope.
PPC_FUNC_IMPL(__imp__sub_825F24E0);
PPC_FUNC(sub_825F24E0)
{
    if (NativeUI())
    {
        static thread_local TraceSites sites;
        if (sites.Accept(uint32_t(ctx.lr)))
            Log("aspect-probe: v1 image phase=%u lr=%08X r3=%08X r4=%08X r5=%08X r6=%08X r7=%08X f1=%.3f f2=%.3f",
                sites.phase, uint32_t(ctx.lr), ctx.r3.u32, ctx.r4.u32, ctx.r5.u32,
                ctx.r6.u32, ctx.r7.u32, ctx.f1.f64, ctx.f2.f64);
    }
    const uint32_t previous = drawingSource;
    drawingSource = 0;
    // Return address of the image draw inside the cinematic callback.
    if (ctx.lr == 0x826007C0 && NativeUI() && ctx.r4.u32)
    {
        const auto id = GuestRead32(ctx.r4.u32 + 160);
        if (id && id < movieSources.size())
        {
            const auto source = movieSources[id].load(std::memory_order_relaxed);
            const auto decoder = uint32_t(source >> 32);
            // The engine has two movie records. Accept only an exact ID/decoder match.
            for (const auto record : {activeMovie, activeMovie + movieRecordSize})
                if (decoder && id == GuestRead32(record) && decoder == GuestRead32(record + 4))
                    drawingSource = uint32_t(source);
        }
        static thread_local unsigned reports = 0;
        if (reports++ < 8)
            Log("aspect-movie: callback id=%u source=%ux%u", id, drawingSource >> 16, drawingSource & 65535);
    }
    __imp__sub_825F24E0(ctx, base);
    drawingSource = previous;
}

// Guest quad builder returns TL, TR, BL, BR as four XYZ triples after the
// LUI transform. Fit only axis-aligned full-screen movie geometry. The
// geometry is consumed by both cached and immediate draws. UVs are separate.
PPC_FUNC_IMPL(__imp__sub_825BAD30);
PPC_FUNC(sub_825BAD30)
{
    if (NativeUI())
    {
        static thread_local TraceSites sites;
        if (sites.Accept(uint32_t(ctx.lr)))
            Log("aspect-probe: v1 quad phase=%u lr=%08X r3=%08X r4=%08X r5=%08X r6=%08X r7=%08X source=%08X f1=%.3f f2=%.3f",
                sites.phase, uint32_t(ctx.lr), ctx.r3.u32, ctx.r4.u32, ctx.r5.u32,
                ctx.r6.u32, ctx.r7.u32, drawingSource, ctx.f1.f64, ctx.f2.f64);
    }
    const auto quad = ctx.r7.u32;
    __imp__sub_825BAD30(ctx, base);
    if (!drawingSource || !quad) return;
    const auto& mode = GuestDisplayMode();
    const float w = float(mode.width), h = float(mode.height);
    // Do not assume a particular vertex ordering. Require all four unique
    // corners of the actual viewport before changing any geometry.
    unsigned corners = 0;
    std::array<unsigned, 4> cornerOrder{};
    std::array<float, 4> xs{}, ys{};
    bool full = true;
    for (unsigned i = 0; i < 4; ++i)
    {
        const auto v = quad + 12 * i;
        xs[i] = std::bit_cast<float>(GuestRead32(v));
        ys[i] = std::bit_cast<float>(GuestRead32(v + 4));
        if ((!Near(xs[i], 0.f) && !Near(xs[i], w)) ||
            (!Near(ys[i], 0.f) && !Near(ys[i], h)))
        {
            full = false;
            continue;
        }
        const unsigned corner = (Near(xs[i], w) ? 1u : 0u) | (Near(ys[i], h) ? 2u : 0u);
        cornerOrder[i] = corner;
        corners |= 1u << corner;
    }
    if (!full || corners != 15)
    {
        static thread_local unsigned reports = 0;
        if (reports++ < 8)
            Log("aspect-movie: rejected quad viewport=%.0fx%.0f vertices=(%.2f,%.2f) (%.2f,%.2f) (%.2f,%.2f) (%.2f,%.2f)",
                w, h, xs[0], ys[0], xs[1], ys[1], xs[2], ys[2], xs[3], ys[3]);
        return;
    }
    const float aspect = float(drawingSource >> 16) / float(drawingSource & 65535);
    const float fitW = std::min(w, h * aspect), fitH = std::min(h, w / aspect);
    if (Near(w, fitW) && Near(h, fitH)) return;
    const float left = (w - fitW) * 0.5f, top = (h - fitH) * 0.5f;
    for (unsigned i = 0; i < 4; ++i)
    {
        const auto v = quad + 12 * i;
        GuestWrite32(v, std::bit_cast<uint32_t>(left + ((cornerOrder[i] & 1) ? fitW : 0.f)));
        GuestWrite32(v + 4, std::bit_cast<uint32_t>(top + ((cornerOrder[i] & 2) ? fitH : 0.f)));
    }
    static thread_local uint32_t lastReported = 0;
    if (lastReported != drawingSource)
    {
        Log("aspect-movie: fit %ux%u into %.0fx%.0f at %.1f,%.1f",
            drawingSource >> 16, drawingSource & 65535, fitW, fitH, left, top);
        lastReported = drawingSource;
    }
}
#endif
