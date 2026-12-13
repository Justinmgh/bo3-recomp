// Host renderer: turns Xenos draws into Vulkan work. All calls come from the GPU thread.
//
// Model (simplified "host render targets", like Xenia's RTV/DSV path):
//   * every EDRAM render-target configuration (base tile, pitch, format) is a Vulkan image;
//   * draws render into the bound images with dynamic rendering;
//   * a resolve (draw with RB_MODECONTROL = copy) copies a rectangle of a render target into a
//     "resolved texture" keyed by its guest physical destination, optionally clearing the RT;
//   * a swap presents the resolved texture at the front-buffer address.
// Shaders are translated from Xenos microcode (shader_translator.cpp); vertex and index data
// are read in the shader directly from guest memory (imported as a storage buffer).
#include "oncecall.h"
#include "renderer.h"
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include "../profiler.h"
#include "shader_translator.h"
#include "texture_cache.h"
#include "overlay.h"
#include "fsr.h"
#include "../platform.h"
#include "vk.h"
#include "../log.h"
#include "../memory.h"
#include "../write_watch.h"
#include "../thread.h"
#include "../assets.h"
#include "../http.h"
#include <set>
#include <unistd.h>

#include "xenia/gpu/registers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <functional>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

std::string ConfigValue(const char* key);   // xam.cpp: bo3recomp.ini
int GpuFrameLimit();
void GpuSetFrameLimit(int hz);   // gpu.cpp

using namespace xe::gpu;

bool CompileGlslStage(int stage, const std::string& glsl, std::vector<uint32_t>& spirv, std::string& error);


void PerfHintFrame(double workMs, int fpsLimit);
int GpuFrameLimit();
static uint64_t g_vertTotal = 0;   // cumulative stats for the dvar fuzzing diagnostics
static std::atomic<float> g_gpuFrameEma{ 0 };   // moving average of the GPU's busy time per frame (ms)
static double g_gpuMsTotal = 0;
namespace
{
constexpr uint32_t kFrames = 2;
constexpr uint32_t kUniformRingSize = 64 * 1024 * 1024;
constexpr uint32_t kIndexRingSize = 16 * 1024 * 1024;   // host-endian copies of the frame's index buffers
constexpr uint32_t kRtHeight = 2048;

template <class T> T Reg() { T v; v.value = GpuReg(T::register_index); return v; }

const uint32_t kColorInfoRegs[4] = { XE_GPU_REG_RB_COLOR_INFO, XE_GPU_REG_RB_COLOR1_INFO, XE_GPU_REG_RB_COLOR2_INFO, XE_GPU_REG_RB_COLOR3_INFO };
const uint32_t kBlendRegs[4] = { XE_GPU_REG_RB_BLENDCONTROL0, XE_GPU_REG_RB_BLENDCONTROL1, XE_GPU_REG_RB_BLENDCONTROL2, XE_GPU_REG_RB_BLENDCONTROL3 };

struct Frame
{
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cmds;   // cmd buffers of this frame (a new one after each mid-frame submit)
    uint32_t cmdIndex = 0;
    VkCommandBuffer presentCmd = VK_NULL_HANDLE;   // swapchain blit only (waits for acquire)
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
    VkBufferObj uniforms;
    uint32_t uniformOffset = 0;
    VkBufferObj indexRing;
    uint32_t indexOffset = 0;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSet set0 = VK_NULL_HANDLE;
    bool recording = false;
    // GPU timing (BO3_GPU_TIMING): 2 timestamps per draw
    VkQueryPool queries = VK_NULL_HANDLE;
    uint32_t queryCount = 0;
    // BO3_GPU_TIMING: serialized timestamps after each operation; the delta to the previous
    // mark is that operation's cost.
    struct Mark { std::string label; };
    std::vector<Mark> marks;
    bool timingPending = false;
    // GPU busy time: a timestamp at the start and the end of every command buffer of the frame
    VkQueryPool busyQ = VK_NULL_HANDLE;
    uint32_t busyN = 0;
};

struct ShaderEntry
{
    TranslatedShader t;
    VkShaderModule module = VK_NULL_HANDLE;
    VkShaderModule rectModule = VK_NULL_HANDLE, quadModule = VK_NULL_HANDLE;   // VS without geometry shaders
    VkShaderModule mxModule = VK_NULL_HANDLE;   // memexport as a compute shader (no vertex-stage storage writes)
    VkPipeline mxPipe = VK_NULL_HANDLE;         // (created on first use, render thread)
    // the same pipeline built ahead by a pipeline thread (MxPipelineKick): 0 not asked, 1 building, 2 ready, 3 failed
    std::atomic<int> mxBg{ 0 };
    std::atomic<VkPipeline> mxPipeBg{ VK_NULL_HANDLE };
    std::atomic<uint64_t> mxWant{ 0 };
    std::atomic<int> state{ 0 };   // 0 compiling (background), 1 ready, 2 failed
    bool ok() const { return state.load(std::memory_order_acquire) == 1; }
};

struct HostRT
{
    uint32_t base = 0, pitch = 0, format = 0, height = 0;   // pitch/height: host image (sample space x scale)
    // EDRAM aliasing at resolves: the last draw (sequence number) into this surface, and per band of
    // 256 guest rows the last draw that reached into it
    uint64_t lastSeq = 0, bandSeq[8] = {};
    bool depth = false;
    VkImageObj img;
};

struct Resolved
{
    uint32_t phys = 0, width = 0, height = 0;
    float scale = 1.0f;
    VkImageObj img;
};

struct R
{
    bool ready = false;
    Frame frames[kFrames];
    std::vector<VkSemaphore> presentReady;
    uint32_t frameIndex = 0;
    uint64_t swapCount = 0, drawCount = 0, resolveCount = 0, skipped = 0, vertCount = 0;
    uint64_t skip[12] = {};
    uint64_t passCount = 0;   // reasons a draw was dropped (see RendererDraw)

    std::unordered_map<uint64_t, std::unique_ptr<ShaderEntry>> shaders;
    uint64_t shadersPendingSkips = 0;
    uint64_t curVS = 0, curPS = 0;

    VkDescriptorSetLayout setLayout0 = VK_NULL_HANDLE, setLayout1 = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorPool staticPool = VK_NULL_HANDLE;
    VkShaderModule rectGs = VK_NULL_HANDLE, quadGs = VK_NULL_HANDLE;
    // resolve -> guest memory (compute)
    VkDescriptorSetLayout resolveSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout resolveLayout = VK_NULL_HANDLE;
    VkPipeline resolvePipe = VK_NULL_HANDLE;
    std::map<uint32_t, Resolved> resolvedDepth;   // depth resolves by guest physical address
    uint64_t drawSeq = 0;   // draws into depth surfaces (EDRAM aliasing order)
    uint64_t memexportDraws = 0;
    // GPU work that writes guest memory (resolve-to-memory, memexport): recorded in the open
    // command buffer / submitted but maybe not finished. See RendererFlushGuestWrites.
    bool guestWritesRecorded = false, guestWritesInFlight = false;
    uint64_t blockPushes = 0;   // constant blocks uploaded (stats)
    uint64_t stateChanges[32] = {};   // per-draw state commands recorded (stats, BO3_STATE_STATS)
    bool midFrameRestart = false;   // the frame's command buffer was submitted early (flush)
    // CPU-visible fence writes waiting for the GPU work recorded before them
    std::vector<std::function<void()>> deferred;
    std::vector<std::pair<uint32_t, uint32_t>> deferredWrites;   // (guest address, host bytes) of the 32-bit ones
    uint64_t guestWriteFlushes = 0;
    double shaderMs = 0, pipelineMs = 0, worstFrameMs = 0;   // stats per log interval
    double gpuBusyMs = 0, ovGpuMs = 0, presentMs = 0, acquireMs = 0;   // (ov*: overlay window accumulators)
    uint64_t barriers = 0;
    uint64_t submits = 0, fenceBatches = 0, interruptWaits = 0;
    uint32_t drawsSinceSubmit = 0;
    struct PipeEntry { std::atomic<VkPipeline> p{ VK_NULL_HANDLE }; std::atomic<int> state{ 0 }; std::atomic<uint64_t> want{ 0 }; uint32_t mapId = 0; };   // want: last frame a draw needed it; mapId: the map list it was recorded in   // 0 compiling, 1 ready, 2 failed
    // keyed by the PipelineDesc bytes, looked up without building a string (transparent hash)
    struct BytesHash { using is_transparent = void; size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); } };
    std::unordered_map<std::string, std::unique_ptr<PipeEntry>, BytesHash, std::equal_to<>> pipelines;
    uint64_t pipelinePendingSkips = 0;

    std::map<uint64_t, HostRT> rts;
    struct RtMemo { uint64_t key = ~0ull; HostRT* rt = nullptr; } rtMemo[4];   // last lookups (map nodes are stable; reset with rts)
    std::map<uint32_t, Resolved> resolved;   // by guest physical address

    bool pendingShot = false;
    uint32_t shotW = 0, shotH = 0;
    VkBufferObj* shotBuf = nullptr;
    std::string shotPath;

    bool inPass = false;
    // Dynamic rendering: a pass begins at its first draw (PassBegin), so clears before it become clear
    // load ops (tilers: no load of the targets) and a pass without draws is not begun at all
    bool passPending = false, pendClear = false;
    VkRenderingInfo pendRi{};
    VkRenderingAttachmentInfo pendCa[4] = {}, pendDa{}, pendSa{};
    VkImage passColor[4] = {};
    VkImage passDepth = VK_NULL_HANDLE;
    uint32_t passWidth = 0, passHeight = 0, passMsaa = 0;
};
R r;

Frame& Cur() { return r.frames[r.frameIndex]; }
static int g_idxBound = -1;   // index type bound in the current command buffer (-1: none)
static VkBuffer g_idxBoundBuf = VK_NULL_HANDLE;   // ... and the buffer it came from

// Persistent host-endian index buffers. The conversion of a draw's guest indices (big-endian, 16 / 32 bit) used to
// run for every draw of every frame: a memory-bound copy of megabytes per frame on the command-processor thread.
// Static geometry - nearly all of a scene - does not change, so each conversion is kept in one of two slabs, found
// again by (address, count, size, endian) and reused while the guest memory it came from was not written (the write
// watch: WatchCheckAndArm, one stamp per entry). Converted data is never rewritten in place (the GPU may still read
// it for frames in flight): a changed buffer is converted again into a fresh spot. A full slab is retired for the
// other one, which must have been idle for a few frames - otherwise that draw takes the per-frame ring as before.
struct IdxEntry { uint64_t key = 0; uint32_t offset = 0, stamp = 0; };   // key 0 = empty slot
// (a flat open-addressing table: a std::unordered_map's node lookups cost 8% of the thread in a profile)
struct IdxSlab
{
    static constexpr uint32_t kTable = 1u << 15;   // entries; filled to half at most
    VkBufferObj buf;
    uint32_t head = 0, used = 0;
    uint64_t lastUse = 0;   // swap count of its last draw
    std::vector<IdxEntry> table = std::vector<IdxEntry>(kTable);
    static uint32_t Slot(uint64_t key) { return uint32_t((key * 0x9E3779B97F4A7C15ull) >> 49); }   // (top 15 bits)
    IdxEntry* Find(uint64_t key)
    {
        for (uint32_t i = Slot(key);; i = (i + 1) & (kTable - 1))
        {
            if (table[i].key == key) return &table[i];
            if (!table[i].key) return nullptr;
        }
    }
    bool Full() const { return used >= kTable / 2; }
    IdxEntry* Insert(uint64_t key)   // (the key is not in the table; not Full())
    {
        uint32_t i = Slot(key);
        while (table[i].key) i = (i + 1) & (kTable - 1);
        table[i].key = key;
        used++;
        return &table[i];
    }
    void Reset() { std::fill(table.begin(), table.end(), IdxEntry{}); head = used = 0; }
};
constexpr uint32_t kIdxSlabSize = 24u * 1024 * 1024;
static IdxSlab s_idxSlab[2];
static int s_idxCur = 0;
static uint64_t s_idxHits = 0, s_idxMisses = 0, s_idxFallbacks = 0;
void BusyMark(Frame& f, bool end)
{
    if (!f.busyQ || f.busyN >= 512) return;
    vkCmdWriteTimestamp(f.cmd, end ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, f.busyQ, f.busyN++);
}
void SubmitDeferredBatch(const VkSubmitInfo* si = nullptr);
void CompletionThread();
void SubmitThread();
void QueueSync();
void QueueOp(std::function<void()> fn);
void SubmitRecorded();
static uint64_t g_frameSerial = 0;   // incremented when a frame starts recording
void RendererForgetView(VkImageView v);
extern "C" { uint64_t g_lastDrawVS = 0, g_lastDrawPS = 0; uint32_t g_lastDrawInfo[12] = {}; }   // (crash report: the draw in flight; C linkage: this is inside an unnamed namespace)
extern std::vector<std::pair<VkFramebuffer, uint64_t>> s_fbGraveyard;
// Internal resolution multiplier: EDRAM render targets and resolve images are S times the
// guest size in both dimensions (applied between frames; see RendererSetScale).
static float g_scale = 1.0f;                        // 1, 1.5, 2, 3
static std::atomic<uint32_t> g_pendingScale{ 0 };   // requested scale x 60 (0 = none)
static std::atomic<float> g_userScale{ 0 };        // what the player chose (0 = never set)
// Scene share (dynamic resolution that rebuilds nothing): the 3D scene's surfaces (880 wide) keep the size they were made with and the draws
// fill only the first share x share of them (viewport and scissor); a resolve out of one stretches that part over the rectangle the game
// names. BO3_SCENE_SHARE=<0.5..1> fixes it (tests); BO3_SCENE_DYNAMIC=1 / ini scene_dynamic=1 lets the GPU time move it between 100% and 58%.
static std::atomic<float> g_sceneShareGoal{ 1.0f };
static float s_frameShare = 1.0f;   // the share of this frame (changed only between frames)
static float SceneShare(uint32_t guestPitch) { return guestPitch == 880 ? s_frameShare : 1.0f; }
static std::atomic<float> g_dynScale{ 0 };         // dynamic resolution: the scale it settled on (0 = none: the player's)
static inline int R(float v) { return int(v >= 0 ? v + 0.5f : v - 0.5f); }   // (round half away from zero, like lround: it is called for every draw and lround is a library call)

// Surfaces narrower than 256 samples (colour-grading LUTs, bloom chains, small effect buffers)
// stay at 1x: no gain from resolution, and position-based math in them breaks when scaled.
// Shadow quality (video options): 1 = high, the shadow maps at full resolution whatever the internal
// resolution (they used to follow it: 364 px wide at 35%); 0 = low, half resolution (weak GPUs).
// (Tried: skipping the shadow-map geometry entirely, "off": no GPU gain on an Adreno 618 - 33-36 ms against 30.)
// BO3's shadow maps are the only 1x surfaces of these pitches: the 1024x2048 sun cascades (1040)
// and the 512x512 spot lights (560).
int g_shadowQuality = 1;
std::atomic<int> g_pendingShadows{ -1 };

float SurfaceScale(uint32_t surfacePitch, uint32_t msaa)
{
    static const bool followScale = getenv("BO3_SHADOWS_FOLLOW_SCALE") != nullptr;   // (the old behaviour)
    if (msaa == 0 && (surfacePitch == 1040 || surfacePitch == 560) && !followScale) return g_shadowQuality == 1 ? 1.0f : 0.5f;
    static const uint32_t minPitch = getenv("BO3_SCALE_MIN_PITCH") ? uint32_t(atoi(getenv("BO3_SCALE_MIN_PITCH"))) : 256u;   // diagnostics
    uint32_t samplePitch = surfacePitch * (msaa == 2 ? 2u : 1u);
    return samplePitch >= minPitch ? g_scale : 1.0f;
}

// Host sample grid per guest pixel: EDRAM sample space (MSAA samples are separate host
// pixels - surfaces of different MSAA modes alias like in EDRAM) times the surface's
// resolution scale. Pixel shading still runs once per (scaled) pixel through the fragment
// shading rate (see RendererDraw), like real MSAA.
// Without fragment shading rate (e.g. Adreno 6xx) sample space shades every sample: 2x MSAA
// surfaces (BO3's main scene) then keep one sample per pixel - half the pixel work, no MSAA
// edges. 4x stays in full sample space: D3D clears 1x/2x depth through a 4x surface at half
// pitch, which then still covers every row (a superset for collapsed 2x surfaces, harmless).
// BO3_MSAA_FULL=1 keeps all samples.
static bool MsaaRowCollapsed()
{
    static const bool c = getenv("BO3_MSAA_COLLAPSE") || (!g_vk.hasVrs && !getenv("BO3_MSAA_FULL"));
    return c;
}
static uint32_t MsaaRows(uint32_t msaa) { return msaa >= 2 || (msaa == 1 && !MsaaRowCollapsed()) ? 2u : 1u; }

void HostGrid(uint32_t msaa, uint32_t surfacePitch, float& gx, float& gy)
{
    float mx = msaa == 2 ? 2.0f : 1.0f, my = float(MsaaRows(msaa)), S = SurfaceScale(surfacePitch, msaa);
    gx = mx * S;
    gy = my * S;
}

// (the iPhone kept an old bo3env.txt with BO3_GPU_TIMING for weeks: serialized timestamps + thousands of log lines slowed every run - on Apple it only
// counts with BO3_GPU_TIMING_FORCE=1 next to it)
static bool TimingAllowed()
{
#ifdef __APPLE__
    return getenv("BO3_GPU_TIMING") && getenv("BO3_GPU_TIMING_FORCE");
#else
    return getenv("BO3_GPU_TIMING") != nullptr;
#endif
}
static int TimingMode() { static const int m = TimingAllowed() ? atoi(getenv("BO3_GPU_TIMING")) : 0; return m; }
void TimingMarkRaw(const char* label);
void TimingMark(const char* label)
{
    if (TimingMode() >= 2) return;   // per-pass / per-draw modes: only EndPass / resolves / draws mark
    TimingMarkRaw(label);
}
void TimingMarkRaw(const char* label)
{
    Frame& f = Cur();
    if (!f.queries || !f.recording || f.queryCount >= 8192) return;
    vkCmdWriteTimestamp(f.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.queries, f.queryCount++);
    f.marks.push_back({ label });
}

uint64_t Hash(const uint32_t* p, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

void BeginFrame()
{
    Frame& f = Cur();
    if (f.recording) return;
    // a GPU that never finishes (hang): say so in the log every 5 s instead of a silent black screen
    for (int waited = 0;; waited += 5)
    {
        VkResult wr = vkWaitForFences(g_vk.device, 1, &f.fence, VK_TRUE, 5000000000ull);
        if (wr == VK_SUCCESS) break;
        if (wr != VK_TIMEOUT) VK_CHECK(wr);
        LogError("renderer: the GPU has not finished a frame for %d s (GPU hang?)", waited + 5);
    }
    VK_CHECK(vkResetCommandPool(g_vk.device, f.pool, 0));
    VK_CHECK(vkResetDescriptorPool(g_vk.device, f.descPool, 0));
    f.cmdIndex = 0;
    f.cmd = f.cmds[0];
    TextureCacheBeginFrame(r.frameIndex, !r.midFrameRestart);
    r.midFrameRestart = false;
    f.uniformOffset = 0;
    f.indexOffset = 0;
    g_frameSerial++;
    // framebuffers of destroyed render targets, once no frame in flight uses them (render pass fallback)
    for (size_t i = 0; i < s_fbGraveyard.size();)
        if (s_fbGraveyard[i].second + kFrames + 1 <= g_frameSerial)
        {
            vkDestroyFramebuffer(g_vk.device, s_fbGraveyard[i].first, nullptr);
            s_fbGraveyard[i] = s_fbGraveyard.back();
            s_fbGraveyard.pop_back();
        }
        else i++;
    static const bool timing = TimingAllowed();
    if (timing)
    {
        if (!f.queries)
        {
            VkQueryPoolCreateInfo qi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 8192;
            VK_CHECK(vkCreateQueryPool(g_vk.device, &qi, nullptr, &f.queries));
        }
        if (f.timingPending && f.queryCount > 1)
        {
            std::vector<uint64_t> ts(f.queryCount);
            vkGetQueryPoolResults(g_vk.device, f.queries, 0, f.queryCount, ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            double period = g_vk.props.limits.timestampPeriod * 1e-6;   // ms per tick
            static uint64_t frames = 0;
            static std::map<std::string, std::pair<double, uint64_t>> acc;
            static double accTotal = 0;
            for (size_t i = 1; i < f.queryCount && i < f.marks.size(); i++)
            {
                double ms = (ts[i] - ts[i - 1]) * period;
                auto& e = acc[f.marks[i].label];
                e.first += ms;
                e.second++;
                accTotal += ms;
            }
            if (++frames % 60 == 0)
            {
                std::vector<std::pair<double, std::string>> v;
                for (auto& [k, e] : acc) v.push_back({ e.first, k });
                std::sort(v.rbegin(), v.rend());
                Log("gpu timing: %.2f ms/frame over 60 frames", accTotal / 60);
                for (size_t k = 0; k < v.size() && k < (TimingMode() == 3 ? 25u : 16u); k++)
                    Log("  %7.2f ms/frame  %5.1f/frame  %s", v[k].first / 60, double(acc[v[k].second].second) / 60, v[k].second.c_str());
                acc.clear();
                accTotal = 0;
            }
        }
        f.queryCount = 0;
        f.marks.clear();
        f.timingPending = false;
    }
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!f.busyQ)
    {
        VkQueryPoolCreateInfo qi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 512;
        VK_CHECK(vkCreateQueryPool(g_vk.device, &qi, nullptr, &f.busyQ));
    }
    else if (f.busyN >= 2)
    {
        uint64_t ts[512];
        if (vkGetQueryPoolResults(g_vk.device, f.busyQ, 0, f.busyN & ~1u, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
        {
            double frameMs = 0;
            for (uint32_t i = 0; i + 1 < (f.busyN & ~1u); i += 2)
            {
                double ms = double(ts[i + 1] - ts[i]) * g_vk.props.limits.timestampPeriod * 1e-6;
                r.gpuBusyMs += ms;
                g_gpuMsTotal = g_gpuMsTotal + ms;
                r.ovGpuMs += ms;
                frameMs += ms;
            }
            g_gpuFrameEma.store(g_gpuFrameEma.load() * 0.9f + float(frameMs) * 0.1f, std::memory_order_relaxed);
            PerfHintFrame(frameMs, GpuFrameLimit());   // (Android: the system raises the clocks before the frame rate drops)
        }
    }
    VK_CHECK(vkBeginCommandBuffer(f.cmd, &bi));
    g_idxBound = -1; g_idxBoundBuf = VK_NULL_HANDLE;
    vkCmdResetQueryPool(f.cmd, f.busyQ, 0, 512);
    f.busyN = 0;
    BusyMark(f, false);
    if (f.queries) vkCmdResetQueryPool(f.cmd, f.queries, 0, 8192);
    f.recording = true;
    TimingMark("frame start");
}

// why passes end (BO3_PASS_STATS; tilers load and store the targets of every pass)
static uint32_t s_passEnd[10];
static double s_passEndMpx[10];   // (megasamples of the ended passes' area x attachments)
static const char* const kPassEndWhy[10] = { "other", "new RT image", "resolve", "textures", "targets", "taller", "memexport", "guest flush", "mid-frame submit", "swap" };
void PassBegin(VkCommandBuffer cmd)
{
    if (!r.passPending) return;
    r.passPending = false;
    r.pendRi.pColorAttachments = r.pendCa;
    if (r.pendRi.pDepthAttachment) { r.pendRi.pDepthAttachment = &r.pendDa; r.pendRi.pStencilAttachment = &r.pendSa; }
    vkCmdBeginRendering(cmd, &r.pendRi);
}

// ---- deferred memexport barriers. A draw that memexports (the skinning of characters: vertex shaders storing to guest
// memory) used to end the render pass and add a memory barrier after itself - up to 21 pass breaks a frame, each one a
// load / store of the targets on a tiler. The barrier is only needed before something reads (or overwrites) the
// exported range, so it is deferred: the exported ranges are remembered and the pass goes on; a draw whose vertex /
// index / texture reads touch them, or that exports over them, ends the pass first (EndPass emits the barrier). The
// ranges the pass has read are kept too, so a later export over data an earlier draw still reads (a scratch buffer
// reused for the next character) also ends it. BO3_MX_EAGER=1 = the old behaviour.
struct MxRange { uint32_t lo, hi; };
static MxRange s_mxPend[16], s_mxReads[64];
static int s_mxPendN = 0, s_mxReadN = 0;
static bool s_mxPending = false, s_mxReadOverflow = false;
static inline bool MxHit(const MxRange* a, int n, uint32_t lo, uint32_t hi)
{
    for (int i = 0; i < n; i++) if (lo < a[i].hi && hi > a[i].lo) return true;
    return false;
}
void MemoryBarrierAll(VkCommandBuffer cmd);

void EndPass(int why = 0)
{
    if (!r.inPass) return;
    if (r.passPending)
    {
        if (!r.pendClear) { r.passPending = false; r.inPass = false; r.passCount--; return; }   // (nothing drawn)
        PassBegin(Cur().cmd);
    }
    s_passEnd[why]++;
    s_passEndMpx[why] += double(r.passWidth) * r.passHeight * ((r.passColor[0] ? 1 : 0) + (r.passDepth ? 1 : 0)) / 1e6;
    if (g_vk.hasDynRendering) vkCmdEndRendering(Cur().cmd);
    else vkCmdEndRenderPass(Cur().cmd);
    r.inPass = false;
    if (s_mxPending) { MemoryBarrierAll(Cur().cmd); s_mxPending = false; }   // (the deferred memexport barrier)
    s_mxPendN = s_mxReadN = 0;
    s_mxReadOverflow = false;
    if (TimingMode() >= 2)
    {
        char label[96];
        snprintf(label, sizeof(label), "pass %ux%u m%u c%s d%s", r.passWidth, r.passHeight, r.passMsaa, r.passColor[0] ? "1" : "0", r.passDepth ? "1" : "0");
        TimingMarkRaw(label);
    }
}

void CreatePresentSemaphores()
{
    for (auto s : r.presentReady) vkDestroySemaphore(g_vk.device, s, nullptr);
    r.presentReady.resize(g_vk.swapImages.size());
    VkSemaphoreCreateInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (auto& s : r.presentReady) VK_CHECK(vkCreateSemaphore(g_vk.device, &si, nullptr, &s));
}

VkShaderModule MakeModule(const std::vector<uint32_t>& spirv)
{
    VkShaderModuleCreateInfo ci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    ci.codeSize = spirv.size() * 4;
    ci.pCode = spirv.data();
    VkShaderModule m;
    VK_CHECK(vkCreateShaderModule(g_vk.device, &ci, nullptr, &m));
    return m;
}

// Geometry shaders for primitives Vulkan lacks. Rect list: 3 vertices of a rectangle; the 4th
// mirrors the right-angle corner (the vertex opposite the longest edge).
const char* kRectGs = R"(#version 460
layout(triangles) in;
layout(triangle_strip, max_vertices = 4) out;
layout(location = 0) in vec4 iInterp[][16];
layout(location = 0) out vec4 oInterp[16];
void emitV(int i) { gl_Position = gl_in[i].gl_Position; for (int k = 0; k < 16; k++) oInterp[k] = iInterp[i][k]; EmitVertex(); }
void main() {
    vec2 p0 = gl_in[0].gl_Position.xy / gl_in[0].gl_Position.w, p1 = gl_in[1].gl_Position.xy / gl_in[1].gl_Position.w,
         p2 = gl_in[2].gl_Position.xy / gl_in[2].gl_Position.w;
    float d01 = distance(p0, p1), d12 = distance(p1, p2), d20 = distance(p2, p0);
    int c, a, b;
    if (d01 >= d12 && d01 >= d20) { c = 2; a = 0; b = 1; }
    else if (d12 >= d01 && d12 >= d20) { c = 0; a = 1; b = 2; }
    else { c = 1; a = 2; b = 0; }
    // strip c, a, b, d: both triangles share the a-b diagonal
    emitV(c); emitV(a); emitV(b);
    gl_Position = gl_in[a].gl_Position + gl_in[b].gl_Position - gl_in[c].gl_Position;
    for (int k = 0; k < 16; k++) oInterp[k] = iInterp[a][k] + iInterp[b][k] - iInterp[c][k];
    EmitVertex();
    EndPrimitive();
}
)";
const char* kQuadGs = R"(#version 460
layout(lines_adjacency) in;
layout(triangle_strip, max_vertices = 4) out;
layout(location = 0) in vec4 iInterp[][16];
layout(location = 0) out vec4 oInterp[16];
void emitV(int i) { gl_Position = gl_in[i].gl_Position; for (int k = 0; k < 16; k++) oInterp[k] = iInterp[i][k]; EmitVertex(); }
void main() { emitV(0); emitV(1); emitV(3); emitV(2); EndPrimitive(); }
)";

VkShaderModule CompileGs(const char* src)
{
    std::vector<uint32_t> spv;
    std::string err;
    if (!CompileGlslStage(2, src, spv, err)) Fatal("geometry shader: %s", err.c_str());
    return MakeModule(spv);
}

// The constants ring as one uniform buffer, bound once (see shader_translator.cpp CONST_RING): needs the device to accept
// a uniform range that large (not NVIDIA: 64 KiB); BO3_NO_CONST_RING=1 keeps the per-draw dynamic offsets.
static int g_constRing = 0;   // 0 dynamic offsets, 1 ring-wide uniform buffer, 2 ring-wide storage buffer (uniform range limits of 64 KiB: Adreno)
void CreateLayouts()
{
    const auto& lim = g_vk.props.limits;
    g_constRing = 0;   // measured on an Adreno 618 (Zombies replay): no gain over the dynamic offsets, so off by default
    if (const char* e = getenv("BO3_CONST_RING")) g_constRing = std::clamp(atoi(e), 0, 2) == 1 && lim.maxUniformBufferRange < kUniformRingSize ? 0 : std::clamp(atoi(e), 0, 2);   // tests: 1 uniform buffer (needs a big uniform range), 2 storage buffer
    ShaderTranslatorSetConstRing(g_constRing ? kUniformRingSize / 16 : 0, g_constRing == 2);
    Log("renderer: constants %s (uniform range limit %u KiB, storage %u MiB)", g_constRing == 1 ? "in one ring-wide uniform buffer, offsets in push constants" : g_constRing == 2 ? "in one ring-wide storage buffer, offsets in push constants" : "with per-draw dynamic offsets", lim.maxUniformBufferRange >> 10, lim.maxStorageBufferRange >> 20);
    VkDescriptorSetLayoutBinding b0[4] = {};
    const bool memTexels = VkMemTexels();
    // (+ compute: the memexport vertex shaders run as compute shaders on GPUs without vertex-stage storage writes)
    const VkShaderStageFlags kAllStages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
    b0[0] = { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kAllStages, nullptr };
    const VkDescriptorType stateType = g_constRing == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    b0[1] = { 1, stateType, 1, kAllStages, nullptr };
    b0[2] = { 2, stateType, 1, kAllStages, nullptr };
    VkDescriptorSetLayoutCreateInfo l0{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    if (memTexels) b0[3] = { 3, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, kAllStages, nullptr };   // (the guest memory as texels: binding 3)
    l0.bindingCount = memTexels ? 4 : 3;
    l0.pBindings = b0;
    VK_CHECK(vkCreateDescriptorSetLayout(g_vk.device, &l0, nullptr, &r.setLayout0));

    VkDescriptorSetLayoutBinding b1[3] = {};
    for (uint32_t i = 0; i < 3; i++) b1[i] = { i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g_vk.texSlotsK[i], VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo l1{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    l1.bindingCount = 3;
    l1.pBindings = b1;
    VK_CHECK(vkCreateDescriptorSetLayout(g_vk.device, &l1, nullptr, &r.setLayout1));

    VkDescriptorSetLayout sets[2] = { r.setLayout0, r.setLayout1 };
    VkPushConstantRange drawPc[2] = { { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128 /* 2 x DrawConsts */ },
                                      { VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 /* the vertex block, for the memexport compute shaders */ } };
    VkPipelineLayoutCreateInfo pl{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pl.setLayoutCount = 2;
    pl.pSetLayouts = sets;
    pl.pushConstantRangeCount = 2;
    pl.pPushConstantRanges = drawPc;
    VK_CHECK(vkCreatePipelineLayout(g_vk.device, &pl, nullptr, &r.pipelineLayout));

    VkDescriptorPoolSize ps[3] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (g_constRing == 2 ? 3u : 1u) * kFrames }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 * kFrames }, { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, kFrames } };
    VkDescriptorPoolCreateInfo pci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    pci.maxSets = kFrames;
    pci.poolSizeCount = memTexels ? 3 : 2;
    pci.pPoolSizes = ps;
    VK_CHECK(vkCreateDescriptorPool(g_vk.device, &pci, nullptr, &r.staticPool));
    for (auto& f : r.frames)
    {
        VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ai.descriptorPool = r.staticPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &r.setLayout0;
        VK_CHECK(vkAllocateDescriptorSets(g_vk.device, &ai, &f.set0));
        VkDescriptorBufferInfo mem{ g_vk.guestBuffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo ubo{ f.uniforms.buffer, 0, g_constRing ? VkDeviceSize(kUniformRingSize) : VkDeviceSize(kStageStateSize) };
        VkWriteDescriptorSet w[4] = {};
        for (uint32_t i = 0; i < 4; i++) { w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = f.set0; w[i].dstBinding = i; w[i].descriptorCount = 1; }
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &mem;
        w[1].descriptorType = stateType; w[1].pBufferInfo = &ubo;
        w[2].descriptorType = stateType; w[2].pBufferInfo = &ubo;
        VkBufferView tv = memTexels ? VkGuestTexelView() : VK_NULL_HANDLE;
        w[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; w[3].pTexelBufferView = &tv;
        vkUpdateDescriptorSets(g_vk.device, memTexels ? 4 : 3, w, 0, nullptr);
    }
}

// ---------------------------------------------------------------- render targets

VkFormat ColorFormat(uint32_t f)
{
    switch (xenos::ColorRenderTargetFormat(f))
    {
    case xenos::ColorRenderTargetFormat::k_8_8_8_8:
    case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA: return VK_FORMAT_R8G8B8A8_UNORM;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case xenos::ColorRenderTargetFormat::k_16_16: return VK_FORMAT_R16G16_SNORM;
    case xenos::ColorRenderTargetFormat::k_16_16_16_16: return VK_FORMAT_R16G16B16A16_SNORM;
    case xenos::ColorRenderTargetFormat::k_16_16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
    case xenos::ColorRenderTargetFormat::k_32_FLOAT: return VK_FORMAT_R32_SFLOAT;
    case xenos::ColorRenderTargetFormat::k_32_32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
    default: return VK_FORMAT_R8G8B8A8_UNORM;
    }
}

// EDRAM render targets are host images of the sample grid (x scale). Their height grows on
// demand (the rows a surface really uses depend on predicated tiling / EDRAM wrap-around and
// cannot be derived from its base): `rows` is what the caller is about to touch.
uint32_t MaxRtRows()
{
    static const uint32_t cap = getenv("BO3_RT_ROWS") ? uint32_t(atoi(getenv("BO3_RT_ROWS"))) : kRtHeight;   // diagnostics
    // (not below the unscaled height: surfaces under 256 samples stay at 1x whatever the scale - the
    // colour-grading LUT is 1024 rows; capped at 2048 x scale it lost its bright rows below 0.5x)
    return std::min<uint32_t>(uint32_t(R(float(cap) * std::max(g_scale, 1.0f))), 16384);
}

void EnsureRTHeight(HostRT& rt, uint32_t rows)
{
    rows = std::min<uint32_t>(rows, MaxRtRows());
    if (rt.img.image && rt.img.height >= rows) return;
    uint32_t h = std::min<uint32_t>(std::max<uint32_t>((rows + 63) & ~63u, rt.img.image ? rt.img.height + rt.img.height / 4 : 0), MaxRtRows());
    static const bool preAlloc = getenv("BO3_RT_PREALLOC") != nullptr;   // diagnostics: never grow (Intel UHD 600 crash after a growth)
    if (preAlloc) h = MaxRtRows();
    VkFormat vf = rt.depth ? g_vk.depthFormat : ColorFormat(rt.format);
    uint32_t w = std::clamp<uint32_t>(rt.pitch, 1, 16384);
    VkImageUsageFlags common = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageObj img = rt.depth ? VkCreateImage(w, h, vf, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | common)
                              : VkCreateImage(w, h, vf, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | common);
    EndPass(1);
    VkCommandBuffer cmd = Cur().cmd;
    VkTransition(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageSubresourceRange range{ img.aspect, 0, 1, 0, 1 };
    if (rt.depth) { VkClearDepthStencilValue v{ 1.0f, 0 }; vkCmdClearDepthStencilImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range); }
    else { VkClearColorValue v{}; vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range); }
    if (rt.img.image)
    {
        VkTransition(cmd, rt.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkImageCopy rc{};
        rc.srcSubresource = { rt.img.aspect, 0, 0, 1 };
        rc.dstSubresource = rc.srcSubresource;
        rc.extent = { w, rt.img.height, 1 };
        vkCmdCopyImage(cmd, rt.img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rc);
        TextureCacheForgetImage(rt.img.image);
        RendererForgetView(rt.img.view);
        TextureCacheDeferDestroy(rt.img);
        Log("renderer: %s RT base %u pitch %u grown to %u rows", rt.depth ? "depth" : "color", rt.base, rt.pitch, h);
    }
    rt.img = img;
    rt.height = h;
}

HostRT& GetRT(uint32_t base, uint32_t pitch, uint32_t format, bool depth, uint32_t rows)
{
    // EDRAM aliasing: formats with the same host representation (e.g. 2_10_10_10 and
    // 2_10_10_10_AS_10_10_10_10) share one image, like they share the EDRAM tiles.
    uint32_t hostFmt = depth ? 0u : uint32_t(ColorFormat(format));
    uint64_t key = (uint64_t(base) << 44) | (uint64_t(pitch) << 30) | (uint64_t(hostFmt) << 1) | (depth ? 1 : 0);
    for (auto& m : r.rtMemo)
        if (m.key == key) { EnsureRTHeight(*m.rt, rows); return *m.rt; }
    auto it = r.rts.find(key);
    if (it != r.rts.end())
    {
        static uint32_t next = 0;
        r.rtMemo[next++ & 3] = { key, &it->second };
        EnsureRTHeight(it->second, rows);
        return it->second;
    }
    HostRT rt;
    rt.base = base; rt.pitch = pitch; rt.format = format; rt.depth = depth;
    auto& ref = r.rts.emplace(key, rt).first->second;
    EnsureRTHeight(ref, std::max<uint32_t>(rows, 64));
    Log("renderer: new %s RT base %u pitch %u format %u (%ux%u)", depth ? "depth" : "color", base, pitch, format, ref.img.width, ref.img.height);
    return ref;
}

// ---------------------------------------------------------------- pipelines

VkBlendFactor BlendFactor(xenos::BlendFactor f)
{
    switch (f)
    {
    case xenos::BlendFactor::kZero: return VK_BLEND_FACTOR_ZERO;
    case xenos::BlendFactor::kOne: return VK_BLEND_FACTOR_ONE;
    case xenos::BlendFactor::kSrcColor: return VK_BLEND_FACTOR_SRC_COLOR;
    case xenos::BlendFactor::kOneMinusSrcColor: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case xenos::BlendFactor::kSrcAlpha: return VK_BLEND_FACTOR_SRC_ALPHA;
    case xenos::BlendFactor::kOneMinusSrcAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case xenos::BlendFactor::kDstColor: return VK_BLEND_FACTOR_DST_COLOR;
    case xenos::BlendFactor::kOneMinusDstColor: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case xenos::BlendFactor::kDstAlpha: return VK_BLEND_FACTOR_DST_ALPHA;
    case xenos::BlendFactor::kOneMinusDstAlpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case xenos::BlendFactor::kConstantColor: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case xenos::BlendFactor::kOneMinusConstantColor: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case xenos::BlendFactor::kConstantAlpha: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case xenos::BlendFactor::kOneMinusConstantAlpha: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case xenos::BlendFactor::kSrcAlphaSaturate: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(xenos::BlendOp o)
{
    switch (o)
    {
    case xenos::BlendOp::kSubtract: return VK_BLEND_OP_SUBTRACT;
    case xenos::BlendOp::kMin: return VK_BLEND_OP_MIN;
    case xenos::BlendOp::kMax: return VK_BLEND_OP_MAX;
    case xenos::BlendOp::kRevSubtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
    default: return VK_BLEND_OP_ADD;
    }
}

struct PipelineDesc
{
    uint64_t vs, ps;
    int32_t gs;                   // 0 none, 1 rect, 2 quad
    uint32_t topologyClass;       // VkPrimitiveTopology of the draw (point/line/tri/adjacency)
    VkFormat color[4];
    uint32_t colorCount;
    VkFormat depth;
    uint32_t blend[4], writeMask[4];
    uint32_t discard;             // memexport-only draw: rasterizer discard, no attachments
    // drivers without extended dynamic state: these are part of the pipeline (0 otherwise)
    uint8_t sCull, sFront, sTopo, sDtest, sDwrite, sDcmp, sStest, sSop[4], sPad;
};

// Pipelines are compiled by background threads (~50 ms each when the driver's cache misses -
// a new shader, a new map, or a translator update); draws needing one that is not ready are
// skipped meanwhile. BO3_SYNC_SHADERS=1 compiles inline.
// Build threads (pipelines, shaders) must not starve the game's own threads: on a 2-core PC
// (Celeron N4020) a first run spends minutes compiling, and at normal priority the guest threads wait.
#ifdef _WIN32
extern "C" __declspec(dllimport) void* GetCurrentThread();
extern "C" __declspec(dllimport) int SetThreadPriority(void*, int);
#endif
// A backlog that does not shrink (a 2-core PC compiling a whole map while the game keeps both cores busy: the builders at below-normal priority
// got almost no time - 160 pipelines waited 8 minutes) or the preload holding the load: the builders run above normal until it is done.
static std::atomic<int> s_buildBoost{ 0 };   // 0 below normal, 1 normal (a backlog), 2 above normal (the preload holds the load)
static void ApplyBuildPriority()
{
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), s_buildBoost.load(std::memory_order_relaxed) - 1);   // BELOW_NORMAL / NORMAL / ABOVE_NORMAL
#endif
}
static void LowerBuildThreadPriority()
{
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), -1);   // THREAD_PRIORITY_BELOW_NORMAL
#endif
#ifdef __APPLE__
    // utility QoS: the system keeps these on the efficiency cores and behind the game's threads (MoltenVK +
    // the Metal compiler saturated every core while pipelines compiled: the game's frame rate collapsed)
    pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0);
#endif
}
// Mali's driver hung with several threads creating pipelines at once (a Mali-G68 MC4, driver r38): on Mali they are created one at a time
// (BO3_SERIAL_PIPELINES=0|1 forces it either way)
static std::mutex s_serialPipeLock;
struct SerialPipeLock
{
    std::unique_lock<std::mutex> l;
    SerialPipeLock()
    {
        static const bool on = getenv("BO3_SERIAL_PIPELINES") ? atoi(getenv("BO3_SERIAL_PIPELINES")) != 0 : g_vk.props.vendorID == 0x13B5;
        if (on) l = std::unique_lock<std::mutex>(s_serialPipeLock);
    }
};
static int BuildThreadCount(int normal)
{
    unsigned c = std::thread::hardware_concurrency();
#ifdef __APPLE__
    return std::min(normal, 3);   // (3 builders at default / user-initiated QoS: 2 left most pipelines 5-9 s late in the iPhone log; the game's threads are user-interactive)
#endif
    return c && c <= 2 ? 1 : normal;
}
std::atomic<uint64_t> g_pipelineUs{ 0 };
std::mutex s_pipeLock;
std::condition_variable s_pipeCv;
struct PipeJob { std::atomic<uint64_t>* want; std::function<void()> fn; };
std::vector<PipeJob> s_pipeJobs;   // the most recently wanted pipeline is built first
std::atomic<int> s_pipeJobsPending{ 0 };
std::atomic<uint64_t> g_workAdded{ 0 };     // shader + pipeline jobs ever queued (the loading bar)
std::atomic<int> s_prewarmRemaining{ 0 };   // pipelines of the list not queued yet

// Pipeline prewarm (see PrewarmStep): while the previous runs' pipelines are being rebuilt - in the menu, with the CPU idle -
// two extra builders help; later they only wake up when the queue is long.
std::atomic<bool> s_prewarmActive{ false };

void PipelineWorker(bool extra = false)
{
    pthread_setname_np(pthread_self(), "pipeline-build");
    LowerBuildThreadPriority();
    for (;;)
    {
        std::function<void()> job;
        {
            std::unique_lock lock(s_pipeLock);
            if (extra) s_pipeCv.wait(lock, [] { return !s_pipeJobs.empty() && (s_prewarmActive.load() || s_pipeJobs.size() > 24); });
            else s_pipeCv.wait(lock, [] { return !s_pipeJobs.empty(); });
            size_t best = 0;
            uint64_t bestWant = 0;
            for (size_t i = 0; i < s_pipeJobs.size(); i++)
            {
                uint64_t w = s_pipeJobs[i].want->load(std::memory_order_relaxed);
                if (w >= bestWant) { bestWant = w; best = i; }   // (ties: the later request)
            }
            job = std::move(s_pipeJobs[best].fn);
            s_pipeJobs[best] = std::move(s_pipeJobs.back());
            s_pipeJobs.pop_back();
        }
#ifdef __APPLE__
        // a long queue (cold cache): default QoS so the missing geometry shows up soon; a short one (warm cache, only
        // the odd new pipeline): utility, which keeps the Metal compiler on the efficiency cores and the game's frame rate up
        // (iPhone logs: at utility QoS single pipelines took 5-9 s each - the Metal compiler service works at the caller's QoS - and draws stayed missing
        // all that time; the game's own threads are user-interactive, so they still win the cores)
        pthread_set_qos_class_self_np(s_pipeJobsPending.load() > 24 ? QOS_CLASS_USER_INITIATED : QOS_CLASS_DEFAULT, 0);
#endif
        ApplyBuildPriority();
        job();
        s_pipeJobsPending--;
        // persist new pipelines every few seconds (the app may be killed at any time on Android)
        static std::atomic<int64_t> lastSave{ 0 };
        static std::mutex saveLock;
        int64_t now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
#ifdef __APPLE__
        const int64_t saveEvery = 30;   // (the blob is 16+ MB: serializing and writing it every 5 s took CPU from the game; backgrounding saves too)
#else
        const int64_t saveEvery = 5;
#endif
        if (now - lastSave.load() >= saveEvery && saveLock.try_lock())
        {
            lastSave = now;
            VkSavePipelineCache();
            saveLock.unlock();
        }
    }
}

VkPipeline BuildPipeline(const PipelineDesc& d, VkShaderModule vsm, VkShaderModule psm);

// ---- pipeline list: every pipeline a run asked for is appended to shadercache/pipelines_<mp|zm>.list; the next run rebuilds them
// from the cached SPIR-V while the menu is up (the Metal compiler takes 2-3 s per pipeline: on iOS they used to compile
// during the game, with the draws skipped and a few frames stalled until each was ready). The cache folder is wiped
// whenever the translator changes, which drops this list too. BO3_PIPELINE_PREWARM=0/1 forces it off/on (default: Apple only).
static bool PrewarmEnabled()
{
    static const bool e = [] {
        const char* v = getenv("BO3_PIPELINE_PREWARM");
#ifdef __APPLE__
        return !v || atoi(v) != 0;
#else
        return v && atoi(v) != 0;
#endif
    }();
    return e;
}
#ifndef BO3_EXE_KIND
#define BO3_EXE_KIND "mp"
#endif
// Shader preload (shader_preload=1 in bo3recomp.ini, the launchers' "Shader loading" option): when the game starts loading a map, its
// loading is held until the pipelines the previous runs of that map needed are built (shadercache/pipelines_<game>_<map>.list)
static bool PreloadMode()
{
    static const bool on = getenv("BO3_SHADER_PRELOAD") ? atoi(getenv("BO3_SHADER_PRELOAD")) != 0 : ConfigValue("shader_preload") == "1";
    return on;
}
// Community lists (share_shader_lists, default on when the online backend is configured): the pipelines a map needed are shared as hashes + render
// state (no shader code, tools/supabase_shader_lists.sql); the list of the map being loaded is downloaded and the variants of a shader are built
// as soon as one of them is needed.
static bool CommunityEnabled()   // receiving lists (needs the online backend); share_shader_lists=off turns the whole thing off
{
    static const bool on = ConfigValue("share_shader_lists") != "off" && !ConfigValue("supabase_url").empty() && !ConfigValue("supabase_key").empty() &&
                           !getenv("BO3_NO_COMMUNITY_LISTS");
    return on;
}
static bool CommunityShare()     // sending this device's lists: only after the player accepted (share_shader_lists=1; asked once, video_options.cpp)
{
    static const bool on = CommunityEnabled() && ConfigValue("share_shader_lists") == "1";
    return on;
}
// How long a draw that writes memory (memexport) may wait for its shader / pipeline to finish compiling before it is skipped (its exports
// feed later draws: skipped, the character's vertices / the video frame are stale for a frame or two; waiting, the whole game freezes - 5-9 s
// on a 2-core PC when a wave brings new shaders). 8 s; Apple keeps 30 s (its compiler takes longer and a skipped video decode shows for long).
// BO3_MX_WAIT_MS overrides.
static std::chrono::milliseconds MemexportWaitCap()
{
    static const int ms = getenv("BO3_MX_WAIT_MS") ? atoi(getenv("BO3_MX_WAIT_MS"))
#ifdef __APPLE__
                                                  : 30000;
#else
                                                  : 8000;
#endif
    return std::chrono::milliseconds(ms);
}
static bool ListRecording() { return PrewarmEnabled() || PreloadMode() || CommunityEnabled(); }
static void CommunityQueueUpload(const PipelineDesc& d);
static void CommunityRelated(const PipelineDesc& d);
static const char* kPipeListPath = "shadercache/pipelines_" BO3_EXE_KIND ".list";   // (one per game: the iOS app holds both)
static size_t PipeListMax() { return PreloadMode() ? 8000 : 1500; }   // (the preload keeps everything the mode ever needed)
struct PipeListState
{
    FILE* f = nullptr;
    std::unordered_set<std::string> seen;
    std::vector<PipelineDesc> list;   // what the previous runs asked for, oldest first
    bool loaded = false;
};
static PipeListState s_pl;

static void PipeListLoad()
{
    if (s_pl.loaded) return;
    s_pl.loaded = true;
    const uint32_t magic = 0x314C5750, sz = uint32_t(sizeof(PipelineDesc));
    std::vector<PipelineDesc> all;
    bool ok = false;
    if (FILE* f = fopen(kPipeListPath, "rb"))
    {
        uint32_t h[2] = {};
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (fread(h, 4, 2, f) == 2 && h[0] == magic && h[1] == sz && len >= 8 && (len - 8) % long(sz) == 0)
        {
            ok = true;
            PipelineDesc d;
            while (fread(&d, sizeof(d), 1, f) == 1) all.push_back(d);
        }
        fclose(f);
    }
    const size_t maxList = PipeListMax();
    bool rewrite = !ok || all.size() > maxList + maxList / 4;
    if (all.size() > maxList) all.erase(all.begin(), all.end() - ptrdiff_t(maxList));
    if (rewrite)
    {
        std::error_code ec;
        std::filesystem::create_directories("shadercache", ec);
        std::string tmp = std::string(kPipeListPath) + ".tmp";
        if (FILE* f = fopen(tmp.c_str(), "wb"))
        {
            bool w = fwrite(&magic, 4, 1, f) == 1 && fwrite(&sz, 4, 1, f) == 1;
            for (auto& d : all) w = w && fwrite(&d, sizeof(d), 1, f) == 1;
            fclose(f);
            if (w) std::rename(tmp.c_str(), kPipeListPath); else std::remove(tmp.c_str());
        }
    }
    s_pl.f = fopen(kPipeListPath, "ab");
    for (auto& d : all) s_pl.seen.insert(std::string((const char*)&d, sizeof(d)));
    s_pl.list = std::move(all);
}

static void PipeListRecord(const PipelineDesc& d)
{
    if (!ListRecording()) return;
    PipeListLoad();
    if (!s_pl.f || !s_pl.seen.insert(std::string((const char*)&d, sizeof(d))).second) return;
    fwrite(&d, sizeof(d), 1, s_pl.f);
    fflush(s_pl.f);
}

// ---- per-map pipeline lists (the preload): pipelines a draw used while that map was loaded
struct MapListState
{
    FILE* f = nullptr;
    std::unordered_set<std::string> seen;
    std::vector<PipelineDesc> list;
    uint32_t id = 0;   // request id of the map (0 = none: menus)
    std::string name;
};
static MapListState s_ml;

static std::string MapListPath(const std::string& map) { return std::string("shadercache/pipelines_" BO3_EXE_KIND "_") + map + ".list"; }

static void ReadPipeList(const std::string& path, std::vector<PipelineDesc>& out)
{
    const uint32_t magic = 0x314C5750, sz = uint32_t(sizeof(PipelineDesc));
    out.clear();
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return;
    uint32_t h[2] = {};
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fread(h, 4, 2, f) == 2 && h[0] == magic && h[1] == sz && len >= 8 && (len - 8) % long(sz) == 0)
    {
        PipelineDesc d;
        while (fread(&d, sizeof(d), 1, f) == 1) out.push_back(d);
    }
    fclose(f);
}

static void MapListOpen(const std::string& map, uint32_t id)
{
    if (s_ml.f) { fclose(s_ml.f); s_ml.f = nullptr; }
    s_ml.seen.clear();
    s_ml.list.clear();
    s_ml.id = id;
    s_ml.name = map;
    if (map.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories("shadercache", ec);
    ReadPipeList(MapListPath(map), s_ml.list);
    for (auto& d : s_ml.list) s_ml.seen.insert(std::string((const char*)&d, sizeof(d)));
    const bool fresh = s_ml.list.empty();
    s_ml.f = fopen(MapListPath(map).c_str(), fresh ? "wb" : "ab");
    if (s_ml.f && fresh)
    {
        const uint32_t magic = 0x314C5750, sz = uint32_t(sizeof(PipelineDesc));
        fwrite(&magic, 4, 1, s_ml.f);
        fwrite(&sz, 4, 1, s_ml.f);
        fflush(s_ml.f);
    }
}

static void MapListRecord(const PipelineDesc& d)
{
    if (!s_ml.f || !s_ml.seen.insert(std::string((const char*)&d, sizeof(d))).second) return;
    fwrite(&d, sizeof(d), 1, s_ml.f);
    fflush(s_ml.f);
    CommunityQueueUpload(d);
}

// GPUs without vertex-stage storage writes (Apple, some Mali) run a memexport vertex shader as a compute shader as well (video
// decoding, skinning: its results feed later frames, a draw that is skipped leaves green blocks in a video). Its pipeline took
// seconds to build (Metal) on the command processor thread: a pipeline thread builds it ahead.
static void MxPipelineKick(ShaderEntry& e)
{
    if (!e.mxModule || !(g_vk.storeFlags & 1) || e.mxPipe) return;
    int expect = 0;
    if (!e.mxBg.compare_exchange_strong(expect, 1)) return;
    ShaderEntry* pe = &e;
    auto job = [pe] {
        VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, pe->mxModule, "main", nullptr };
        ci.layout = r.pipelineLayout;
        VkPipeline p = VK_NULL_HANDLE;
        { SerialPipeLock sl; if (vkCreateComputePipelines(g_vk.device, g_vk.pipelineCache, 1, &ci, nullptr, &p) != VK_SUCCESS) p = VK_NULL_HANDLE; }
        pe->mxPipeBg.store(p);
        pe->mxBg.store(p ? 2 : 3, std::memory_order_release);
    };
    s_pipeJobsPending++;
    g_workAdded++;
    {
        std::lock_guard lock(s_pipeLock);
        e.mxWant.store(r.swapCount, std::memory_order_relaxed);
        s_pipeJobs.push_back({ &e.mxWant, job });
    }
    s_pipeCv.notify_all();
}

VkPipeline GetPipeline(const PipelineDesc& d)
{
    // consecutive draws mostly use the same pipeline
    static PipelineDesc lastDesc;
    static VkPipeline lastPipe = VK_NULL_HANDLE;
    if (lastPipe && FastEq(&lastDesc, &d, sizeof(d))) return lastPipe;
    std::string_view key((const char*)&d, sizeof(d));
    auto it = r.pipelines.find(key);
    if (it == r.pipelines.end())
    {
        auto* e = r.pipelines.emplace(std::string(key), std::make_unique<R::PipeEntry>()).first->second.get();
        PipeListRecord(d);
        ShaderEntry& vse = *r.shaders[d.vs];
        VkShaderModule vsm = vse.module, psm = r.shaders[d.ps]->module;
        if (d.gs && !g_vk.hasGs)
        {
            vsm = d.gs == 1 ? vse.rectModule : vse.quadModule;   // (no geometry shaders: the VS variant)
            static int warned = 0;
            if (!vsm && warned++ < 5)
                LogWarn("renderer: VS %016llx has no %s variant (%zu/%zu words, prim emu %d)", (unsigned long long)d.vs, d.gs == 1 ? "rect" : "quad",
                        vse.t.spirvRect.size(), vse.t.spirvQuad.size(), int(ShaderTranslatorPrimEmu()));
        }
        auto job = [e, d, vsm, psm] {
            VkPipeline p = BuildPipeline(d, vsm, psm);
            e->p.store(p);
            e->state.store(p ? 1 : 2, std::memory_order_release);
        };
        static const bool sync = getenv("BO3_SYNC_SHADERS") != nullptr;
        if (sync) job();
        else
        {
            static HostOnceFlag started;
            HostCallOnce(started, [] {
                for (int i = 0, n = BuildThreadCount(3); i < n; i++) std::thread([] { PipelineWorker(false); }).detach();
                if (ListRecording())
                {
                    // the preload runs while nothing else needs the cores (menu / loading screen): more builders for it (not on Apple: the
                    // Metal compiler already uses every core and the system kills an app that starves the game's threads)
                    int extra = 2;
#ifndef __APPLE__
                    if (PreloadMode()) extra = std::clamp(int(std::thread::hardware_concurrency()) - 3, 2, 6);
#endif
                    if (std::thread::hardware_concurrency() <= 2) extra = PreloadMode() ? 1 : 0;   // (more builders than cores starve the game)
                    for (int i = 0; i < extra; i++) std::thread([] { PipelineWorker(true); }).detach();
                }
            });
            s_pipeJobsPending++;
            g_workAdded++;
            {
                std::lock_guard lock(s_pipeLock);
                e->want.store(r.swapCount, std::memory_order_relaxed);
                s_pipeJobs.push_back({ &e->want, job });
            }
            s_pipeCv.notify_all();
        }
        it = r.pipelines.find(key);
        CommunityRelated(d);
        it = r.pipelines.find(key);
    }
    R::PipeEntry& e = *it->second;
    if (s_ml.f && e.mapId != s_ml.id) { e.mapId = s_ml.id; MapListRecord(d); }
    if (e.state.load(std::memory_order_acquire) != 1)
    {
        if (e.state.load() == 0) { r.pipelinePendingSkips++; e.want.store(r.swapCount, std::memory_order_relaxed); }
        return VK_NULL_HANDLE;
    }
    lastDesc = d;
    lastPipe = e.p.load();
    return lastPipe;
}

// ---------------------------------------------------------------- render passes
// Drivers without dynamic rendering (Vulkan 1.1 / 1.2: Adreno stock drivers of Android 11-13, older Mali):
// one VkRenderPass per attachment format set (load / store everything, layouts unchanged) and one
// framebuffer per image set. Framebuffers are destroyed a few frames after one of their images goes.
std::mutex s_rpLock;
std::map<std::string, VkRenderPass> s_renderPasses;
VkRenderPass GetRenderPass(const VkFormat* color, uint32_t colorCount, VkFormat depth)
{
    std::string key((const char*)color, colorCount * sizeof(VkFormat));
    key.append((const char*)&depth, sizeof(depth));
    std::lock_guard lock(s_rpLock);
    auto it = s_renderPasses.find(key);
    if (it != s_renderPasses.end()) return it->second;
    VkAttachmentDescription att[5] = {};
    VkAttachmentReference cref[4], dref{};
    uint32_t n = 0;
    for (uint32_t i = 0; i < colorCount; i++)
    {
        if (color[i] == VK_FORMAT_UNDEFINED) { cref[i] = { VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED }; continue; }
        att[n] = { 0, color[i], VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                   VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        cref[i] = { n++, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    }
    if (depth != VK_FORMAT_UNDEFINED)
    {
        att[n] = { 0, depth, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_LOAD,
                   VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        dref = { n++, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = colorCount;
    sp.pColorAttachments = colorCount ? cref : nullptr;
    sp.pDepthStencilAttachment = depth != VK_FORMAT_UNDEFINED ? &dref : nullptr;
    // (the work before / after: barriers outside the pass do the rest, like with dynamic rendering)
    VkSubpassDependency dep[2] = {};
    dep[0] = { VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
               VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, 0 };
    dep[1] = { 0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
               VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, 0 };
    VkRenderPassCreateInfo ci{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    ci.attachmentCount = n;
    ci.pAttachments = att;
    ci.subpassCount = 1;
    ci.pSubpasses = &sp;
    ci.dependencyCount = 2;
    ci.pDependencies = dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(g_vk.device, &ci, nullptr, &rp));
    s_renderPasses[key] = rp;
    return rp;
}

struct FbEntry { std::vector<VkImageView> views; uint32_t w, h; VkRenderPass rp; VkFramebuffer fb; };
std::vector<FbEntry> s_framebuffers;
std::vector<std::pair<VkFramebuffer, uint64_t>> s_fbGraveyard;   // (framebuffer, frame it was dropped)

VkFramebuffer GetFramebuffer(VkRenderPass rp, const std::vector<VkImageView>& views, uint32_t w, uint32_t h)
{
    for (auto& e : s_framebuffers)
        if (e.rp == rp && e.w == w && e.h == h && e.views == views) return e.fb;
    VkFramebufferCreateInfo ci{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
    ci.renderPass = rp;
    ci.attachmentCount = uint32_t(views.size());
    ci.pAttachments = views.data();
    ci.width = w;
    ci.height = h;
    ci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(g_vk.device, &ci, nullptr, &fb));
    s_framebuffers.push_back({ views, w, h, rp, fb });
    return fb;
}

// an image view about to be destroyed: its framebuffers go too (once the frames using them are done)
void RendererForgetView(VkImageView v)
{
    if (g_vk.hasDynRendering || !v) return;
    for (size_t i = 0; i < s_framebuffers.size();)
    {
        auto& e = s_framebuffers[i];
        if (std::find(e.views.begin(), e.views.end(), v) != e.views.end())
        {
            s_fbGraveyard.push_back({ e.fb, g_frameSerial });
            s_framebuffers[i] = s_framebuffers.back();
            s_framebuffers.pop_back();
        }
        else i++;
    }
}

// begins a pass on these attachments with the render pass of their formats (no dynamic rendering)
void BeginRenderPassFallback(VkCommandBuffer cmd, HostRT* const* colors, uint32_t colorCount, HostRT* depth, uint32_t w, uint32_t h)
{
    VkFormat fmts[4] = {};
    std::vector<VkImageView> views;
    for (uint32_t i = 0; i < colorCount; i++)
        if (colors[i]) { fmts[i] = colors[i]->img.format; views.push_back(colors[i]->img.view); }
    if (depth) views.push_back(depth->img.view);
    VkRenderPass rp = GetRenderPass(fmts, colorCount, depth ? depth->img.format : VK_FORMAT_UNDEFINED);
    VkRenderPassBeginInfo bi{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    bi.renderPass = rp;
    bi.framebuffer = GetFramebuffer(rp, views, w, h);
    bi.renderArea = { { 0, 0 }, { w, h } };
    vkCmdBeginRenderPass(cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
}

VkPipeline BuildPipeline(const PipelineDesc& d, VkShaderModule vsm, VkShaderModule psm)
{
    VkPipelineShaderStageCreateInfo st[3] = {};
    uint32_t nst = 0;
    st[nst++] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main", nullptr };
    if (!vsm) return VK_NULL_HANDLE;
    if (d.gs && g_vk.hasGs) st[nst++] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_GEOMETRY_BIT, d.gs == 1 ? r.rectGs : r.quadGs, "main", nullptr };
    st[nst++] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, psm, "main", nullptr };

    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = d.gs && !g_vk.hasGs ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST : VkPrimitiveTopology(g_vk.hasEds ? d.topologyClass : d.sTopo);
    VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    // (memexport-only draws: rasterizer discard - unless BO3_MEMEXPORT_NO_DISCARD, drivers that then skip
    // the vertex shader's memory writes: no attachments, the fragments go nowhere)
    static const bool noDiscard = getenv("BO3_MEMEXPORT_NO_DISCARD") != nullptr;
    rs.rasterizerDiscardEnable = d.discard && !noDiscard ? VK_TRUE : VK_FALSE;
    rs.lineWidth = 1.0f;
    rs.depthClampEnable = VK_TRUE;
    rs.depthBiasEnable = VK_TRUE;   // values are dynamic (0 when the guest has polygon offset off)
    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    if (!g_vk.hasEds)
    {
        rs.cullMode = d.sCull;
        rs.frontFace = VkFrontFace(d.sFront);
        ds.depthTestEnable = d.sDtest;
        ds.depthWriteEnable = d.sDwrite;
        ds.depthCompareOp = VkCompareOp(d.sDcmp);
        ds.stencilTestEnable = d.sStest;
        ds.front = { VkStencilOp(d.sSop[0]), VkStencilOp(d.sSop[1]), VkStencilOp(d.sSop[2]), VkCompareOp(d.sSop[3]), 0, 0, 0 };
        ds.back = ds.front;
    }
    VkPipelineColorBlendAttachmentState att[4] = {};
    for (uint32_t i = 0; i < d.colorCount; i++)
    {
        reg::RB_BLENDCONTROL b;
        b.value = d.blend[i];
        att[i].colorWriteMask = d.writeMask[i];
        bool opaque = b.color_srcblend == xenos::BlendFactor::kOne && b.color_destblend == xenos::BlendFactor::kZero &&
                      b.color_comb_fcn == xenos::BlendOp::kAdd && b.alpha_srcblend == xenos::BlendFactor::kOne &&
                      b.alpha_destblend == xenos::BlendFactor::kZero && b.alpha_comb_fcn == xenos::BlendOp::kAdd;
        att[i].blendEnable = !opaque && d.color[i] != VK_FORMAT_UNDEFINED;
        att[i].srcColorBlendFactor = BlendFactor(b.color_srcblend);
        att[i].dstColorBlendFactor = BlendFactor(b.color_destblend);
        att[i].colorBlendOp = BlendOp(b.color_comb_fcn);
        att[i].srcAlphaBlendFactor = BlendFactor(b.alpha_srcblend);
        att[i].dstAlphaBlendFactor = BlendFactor(b.alpha_destblend);
        att[i].alphaBlendOp = BlendOp(b.alpha_comb_fcn);
    }
    VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = d.colorCount;
    cb.pAttachments = att;
    VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                             VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
                             VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
                             VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                             VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_DEPTH_BIAS,
                             VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR /* last: only with VRS */ };
    std::vector<VkDynamicState> dynList;
    for (VkDynamicState x : dyn)
    {
        if (x == VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR && !g_vk.hasVrs) continue;
        bool eds = x == VK_DYNAMIC_STATE_CULL_MODE || x == VK_DYNAMIC_STATE_FRONT_FACE || x == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY ||
                   x == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE || x == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE || x == VK_DYNAMIC_STATE_DEPTH_COMPARE_OP ||
                   x == VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE || x == VK_DYNAMIC_STATE_STENCIL_OP;
        if (eds && !g_vk.hasEds) continue;   // (static: in the pipeline)
        dynList.push_back(x);
    }
    VkPipelineDynamicStateCreateInfo dy{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dy.dynamicStateCount = uint32_t(dynList.size());
    dy.pDynamicStates = dynList.data();
    VkPipelineRenderingCreateInfo ri{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    ri.colorAttachmentCount = d.colorCount;
    ri.pColorAttachmentFormats = d.color;
    ri.depthAttachmentFormat = d.depth;
    ri.stencilAttachmentFormat = d.depth;

    VkGraphicsPipelineCreateInfo gp{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, g_vk.hasDynRendering ? &ri : nullptr };
    if (!g_vk.hasDynRendering) gp.renderPass = GetRenderPass(d.color, d.colorCount, d.depth);
    gp.stageCount = nst;
    gp.pStages = st;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = r.pipelineLayout;
    VkPipeline p = VK_NULL_HANDLE;
    auto t0 = std::chrono::steady_clock::now();
    VkResult res;
    { SerialPipeLock sl; res = vkCreateGraphicsPipelines(g_vk.device, g_vk.pipelineCache, 1, &gp, nullptr, &p); }
    const double createMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_pipelineUs += uint64_t(createMs * 1000.0);
    // (which pipelines are the slow ones: on iOS Metal took 20-37 s for some; the shader hashes name them in the shader dumps / base pack)
    if (static const double slowMs = getenv("BO3_SLOW_PIPELINE_MS") ? atof(getenv("BO3_SLOW_PIPELINE_MS")) : 2000.0; createMs >= slowMs)
        LogWarn("renderer: slow pipeline %.1f s: vs %016llx ps %016llx gs %d colors %u depth %d blend0 0x%08X", createMs / 1000.0,
                (unsigned long long)d.vs, (unsigned long long)d.ps, int(d.gs), d.colorCount, int(d.depth), d.blend[0]);
    if (res != VK_SUCCESS) { LogError("renderer: pipeline creation failed (%d)", int(res)); p = VK_NULL_HANDLE; }
    return p;
}

// ---------------------------------------------------------------- uniforms

struct DrawConsts
{
    float ndcScale[4], ndcOffset[4];
    uint32_t drawInfo[4], psInfo[4];
};
static_assert(2 * sizeof(DrawConsts) == 128);
struct StageBlock
{
    float c[256][4];
    uint32_t fetch[192];
    uint32_t boolc[8];
    uint32_t loopc[32];
};

static_assert(sizeof(StageBlock) == kStageStateSize);

// Consecutive draws usually share their constants: reuse the previous block of the same stage
// (compared against a host copy - the ring itself is write-combined memory).

// Only the float constant groups in `chunks` (bit i = c[4i..4i+3]) and the fetch constant
// uvec4s in `fetch` are written - the rest of the slot is never read by the draws using it;
// bool / loop constants always are.
void CopyMasked(uint8_t* dst, const uint8_t* src, uint64_t mask, uint32_t unit)
{
    while (mask)
    {
        uint32_t first = uint32_t(__builtin_ctzll(mask));
        uint64_t run = mask >> first;
        uint32_t n = run == ~0ull >> first ? 64 - first : uint32_t(__builtin_ctzll(~run));
        memcpy(dst + first * unit, src + first * unit, n * unit);
        mask = n + first >= 64 ? 0 : mask & ~(((1ull << n) - 1) << first);
    }
}

uint32_t PushStageBlock(const StageBlock& b, uint64_t chunks, uint64_t fetch)
{
    Frame& f = Cur();
    uint32_t align = uint32_t(g_vk.props.limits.minUniformBufferOffsetAlignment);
    uint32_t off = (f.uniformOffset + align - 1) & ~(align - 1);
    if (off + sizeof(b) > kUniformRingSize)
    {
        static int n = 0;
        if (n++ % 1000 == 0) LogWarn("renderer: uniform ring full (%d times)", n);
        return UINT32_MAX;
    }
    uint8_t* dst = (uint8_t*)f.uniforms.mapped + off;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&b);
    CopyMasked(dst, src, chunks, 64);
    CopyMasked(dst + offsetof(StageBlock, fetch), src + offsetof(StageBlock, fetch), fetch & ((1ull << 48) - 1), 16);
    memcpy(dst + offsetof(StageBlock, boolc), src + offsetof(StageBlock, boolc), sizeof(b) - offsetof(StageBlock, boolc));
    f.uniformOffset = off + uint32_t(sizeof(b));
    r.blockPushes++;
    return off;
}

void FillCommon(StageBlock& b, uint32_t constBase)
{
    // The register file lives in the guest MMIO mirror (big-endian; the CPU may write it too).
    const uint32_t* mmio = GpuRegsRaw();
    auto copy = [&](void* dst, uint32_t reg, uint32_t n) {
        uint32_t* d = static_cast<uint32_t*>(dst);
        for (uint32_t i = 0; i < n; i++) d[i] = __builtin_bswap32(mmio[reg + i]);
    };
    copy(b.c, 0x4000 + constBase * 4, 1024);
    copy(b.fetch, 0x4800, 192);
    copy(b.boolc, 0x4900, 8);
    copy(b.loopc, 0x4908, 32);
}

ShaderEntry* GetShader(uint64_t h)
{
    auto it = r.shaders.find(h);
    if (it == r.shaders.end()) return nullptr;
    if (!it->second->ok()) { if (it->second->state.load() == 0) r.shadersPendingSkips++; return nullptr; }
    return it->second.get();
}

// Clears a rectangle of an attachment with a tiny rendering pass.
void ClearRect(HostRT& rt, const VkClearRect& rect, const VkClearValue& v)
{
    VkCommandBuffer cmd = Cur().cmd;
    VkRenderingAttachmentInfo a{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    VkImageLayout layout = rt.depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkTransition(cmd, rt.img, layout);
    a.imageView = rt.img.view;
    a.imageLayout = layout;
    a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
    ri.renderArea = { { 0, 0 }, { rt.img.width, rt.img.height } };
    ri.layerCount = 1;
    if (rt.depth) { ri.pDepthAttachment = &a; ri.pStencilAttachment = &a; }
    else { ri.colorAttachmentCount = 1; ri.pColorAttachments = &a; }
    HostRT* one[1] = { &rt };
    // Dynamic rendering: a pass over just the rectangle with a clear load op - the same result (the
    // load op clears the render area, the rest of the image is kept) without loading the whole
    // image and storing it back (tilers: up to 2048 rows each, ~20 times a frame).
    // Android: on (BO3_OLD_CLEAR=1 turns it off); desktops: BO3_RECT_CLEAR=1
#ifdef __ANDROID__
    static const bool oldClear = getenv("BO3_OLD_CLEAR") != nullptr;
#else
    static const bool oldClear = getenv("BO3_RECT_CLEAR") == nullptr;
#endif
    if (g_vk.hasDynRendering && !oldClear)
    {
        VkRect2D area = rect.rect;
        area.offset.x = std::max(area.offset.x, 0);
        area.offset.y = std::max(area.offset.y, 0);
        if (area.offset.x >= int(rt.img.width) || area.offset.y >= int(rt.img.height)) return;
        area.extent.width = std::min(area.extent.width, rt.img.width - uint32_t(area.offset.x));
        area.extent.height = std::min(area.extent.height, rt.img.height - uint32_t(area.offset.y));
        if (!area.extent.width || !area.extent.height) return;
        ri.renderArea = area;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.clearValue = v;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdEndRendering(cmd);
        if (TimingMode() >= 2) TimingMarkRaw(rt.depth ? "clear depth (rect)" : "clear color (rect)");
        return;
    }
    if (g_vk.hasDynRendering) vkCmdBeginRendering(cmd, &ri);
    else BeginRenderPassFallback(cmd, rt.depth ? nullptr : one, rt.depth ? 0 : 1, rt.depth ? &rt : nullptr, rt.img.width, rt.img.height);
    VkClearAttachment ca{ rt.depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, v };
    vkCmdClearAttachments(cmd, 1, &ca, 1, &rect);
    if (g_vk.hasDynRendering) vkCmdEndRendering(cmd);
    else vkCmdEndRenderPass(cmd);
    if (TimingMode() >= 2) TimingMarkRaw(rt.depth ? "clear depth (full)" : "clear color (full)");
}

// ---------------------------------------------------------------- resolve

// BO3_FRAME_LOG + BO3_FRAME_DUMP=dir: every resolve of the logged frame is written to
// dir/NN_<addr>.ppm (HDR formats clamped to [0,1]) with per-channel means in the log.
struct PendingDump { VkBufferObj buf; uint32_t w, h; VkFormat fmt; std::string path; };
static std::vector<PendingDump> s_dumps;

void DumpImage(VkCommandBuffer cmd, VkImageObj& img, uint32_t w, uint32_t h, const char* tag)
{
    static const char* dir = getenv("BO3_FRAME_DUMP");
    if (!dir || !g_frameLog || s_dumps.size() >= 40) return;   // (disk space)
    PendingDump d;
    d.w = std::min(w, img.width);
    d.h = std::min(h, img.height);
    d.fmt = img.format;
    d.buf = VkCreateBuffer(uint64_t(d.w) * d.h * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    char path[512];
    snprintf(path, sizeof(path), "%s/%02zu_%s.ppm", dir, s_dumps.size(), tag);
    d.path = path;
    VkImageLayout old = img.layout;
    VkTransition(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy bic{};
    bool depth = (img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    bic.imageSubresource = { depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1 };
    bic.imageExtent = { d.w, d.h, 1 };
    vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.buf.buffer, 1, &bic);
    if (old != VK_IMAGE_LAYOUT_UNDEFINED) VkTransition(cmd, img, old);
    s_dumps.push_back(std::move(d));
}

static float HalfToFloat(uint16_t h)
{
    uint32_t sign = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF, bits;
    if (e == 0) return (sign ? -1.0f : 1.0f) * float(m) * (1.0f / 16777216.0f);
    else if (e == 31) bits = sign | 0x7F800000 | (m << 13);
    else bits = sign | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

void WriteDumps()
{
    if (s_dumps.empty()) return;
    QueueSync();
    vkQueueWaitIdle(g_vk.queue);
    for (auto& d : s_dumps)
    {
        std::vector<uint8_t> rgb(size_t(d.w) * d.h * 3);
        double sum[4] = {}, mx[4] = {};
        const uint8_t* p = (const uint8_t*)d.buf.mapped;
        for (uint32_t i = 0; i < d.w * d.h; i++)
        {
            float v[4] = { 0, 0, 0, 1 };
            switch (d.fmt)
            {
            case VK_FORMAT_R8G8B8A8_UNORM: for (int k = 0; k < 4; k++) v[k] = p[i * 4 + k] / 255.0f; break;
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32: { uint32_t w; memcpy(&w, p + i * 4, 4); v[0] = (w & 1023) / 1023.0f; v[1] = ((w >> 10) & 1023) / 1023.0f; v[2] = ((w >> 20) & 1023) / 1023.0f; v[3] = (w >> 30) / 3.0f; break; }
            case VK_FORMAT_R16G16B16A16_SFLOAT: for (int k = 0; k < 4; k++) { uint16_t hh; memcpy(&hh, p + i * 8 + k * 2, 2); v[k] = HalfToFloat(hh); } break;
            case VK_FORMAT_R16G16B16A16_SNORM: for (int k = 0; k < 4; k++) { int16_t hh; memcpy(&hh, p + i * 8 + k * 2, 2); v[k] = hh / 32767.0f; } break;
            case VK_FORMAT_R16G16_SFLOAT: for (int k = 0; k < 2; k++) { uint16_t hh; memcpy(&hh, p + i * 4 + k * 2, 2); v[k] = HalfToFloat(hh); } break;
            case VK_FORMAT_R32_SFLOAT: memcpy(&v[0], p + i * 4, 4); v[1] = v[2] = v[0]; break;
            case VK_FORMAT_D24_UNORM_S8_UINT: { uint32_t w; memcpy(&w, p + i * 4, 4); v[0] = v[1] = v[2] = (w & 0xFFFFFF) / 16777215.0f; break; }
            default: break;
            }
            for (int k = 0; k < 4; k++) { sum[k] += v[k]; mx[k] = std::max(mx[k], double(v[k])); }
            for (int k = 0; k < 3; k++) rgb[i * 3 + k] = uint8_t(std::clamp(v[k], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        double n = double(d.w) * d.h;
        Log("frame: dump %s %ux%u fmt %d mean %.3f %.3f %.3f %.3f max %.2f %.2f %.2f %.2f", d.path.c_str(), d.w, d.h, int(d.fmt),
            sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n, mx[0], mx[1], mx[2], mx[3]);
        if (FILE* f = fopen(d.path.c_str(), "wb"))
        {
            fprintf(f, "P6\n%u %u\n255\n", d.w, d.h);
            fwrite(rgb.data(), 1, rgb.size(), f);
            fclose(f);
        }
        vkDestroyBuffer(g_vk.device, d.buf.buffer, nullptr);
        vkFreeMemory(g_vk.device, d.buf.memory, nullptr);
    }
    s_dumps.clear();
}

// Writes a resolved rectangle into guest memory like the hardware: destination format and
// number format, exponent bias (fixed-point formats), R/B swap, endian, 2D tiling.
const char* kResolveCs = R"(#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, std430) buffer GuestMemory { uint mem[]; };
layout(set = 0, binding = 1) uniform sampler2D src;
layout(push_constant) uniform P { ivec4 rect; uvec4 info; } pc;

int tiled2D(int x, int y, uint pitchAligned, int log2bpb) {
    int outer = ((y >> 5) * int(pitchAligned >> 5) + (x >> 5)) << 6;
    int inner = (((y >> 1) & 7) << 3) | (x & 7);
    int oib = (outer | inner) << log2bpb;
    int bank = (y >> 4) & 1;
    int pipe = ((x >> 3) & 3) ^ (((y >> 3) & 1) << 1);
    return ((y & 1) << 4) | (pipe << 6) | (bank << 11) | (oib & 15) | (((oib >> 4) & 1) << 5) | (((oib >> 5) & 7) << 8) | ((oib >> 8) << 12);
}
uint swapE(uint v, uint e) {
    // (bitfield ops: Intel's Windows driver miscompiles the shift-and-mask byte swap)
    if (e == 1u) return bitfieldInsert(bitfieldInsert(bitfieldInsert(bitfieldExtract(v, 8, 8), v, 8, 8), bitfieldExtract(v, 24, 8), 16, 8), v >> 16, 24, 8);
    if (e == 2u || e == 4u || e == 5u) return bitfieldInsert(bitfieldInsert(bitfieldInsert(bitfieldExtract(v, 24, 8), bitfieldExtract(v, 16, 8), 8, 8), bitfieldExtract(v, 8, 8), 16, 8), v, 24, 8);
    if (e == 3u) return bitfieldInsert(v >> 16, v, 16, 16);
    return v;
}
uint packN(float v, uint number, uint bits) {
    float m = float((1u << bits) - 1u);
    if (number == 0u) return uint(clamp(v, 0.0, 1.0) * m + 0.5);                  // unorm
    if (number == 1u) {                                                            // snorm
        float h = float((1u << (bits - 1u)) - 1u);
        return uint(int(round(clamp(v, -1.0, 1.0) * h))) & ((1u << bits) - 1u);
    }
    if (number == 3u) {                                                            // sint
        float h = float((1u << (bits - 1u)) - 1u);
        return uint(int(round(clamp(v, -h - 1.0, h)))) & ((1u << bits) - 1u);
    }
    return uint(clamp(round(v), 0.0, m));                                          // uint
}
void main() {
    ivec2 g = ivec2(gl_GlobalInvocationID.xy);
    if (g.x >= pc.rect.z || g.y >= pc.rect.w) return;
    int x = pc.rect.x + g.x, y = pc.rect.y + g.y;
    // host texels per guest pixel, x12 fixed point (fractional with 2/3 or 1.5x resolution scales)
    vec2 fs = vec2(float((pc.info.w >> 8) & 255u), float((pc.info.w >> 16) & 255u)) / 12.0;
    ivec2 a = ivec2(floor(vec2(x, y) * fs)), b = max(a + 1, ivec2(floor(vec2(x + 1, y + 1) * fs)));
    int ssx = b.x - a.x, ssy = b.y - a.y;
    vec4 v = vec4(0.0);
    for (int j = 0; j < ssy; j++)
        for (int i = 0; i < ssx; i++) v += texelFetch(src, a + ivec2(i, j), 0);
    v /= float(ssx * ssy);
    uint fmt = pc.info.z & 0xFFu, number = (pc.info.z >> 8) & 7u, endian = (pc.info.z >> 12) & 7u;
    bool isFloat = fmt == 30u || fmt == 31u || fmt == 32u || fmt == 36u || fmt == 37u || fmt == 38u;
    if (!isFloat) v *= exp2(float(bitfieldExtract(int(pc.info.w), 0, 8)));
    if (((pc.info.z >> 16) & 1u) != 0u) v = v.bgra;
    uint w0 = 0u, w1 = 0u;
    int log2bpb = 2;
    if (fmt == 6u) w0 = packN(v.r, number, 8u) | (packN(v.g, number, 8u) << 8) | (packN(v.b, number, 8u) << 16) | (packN(v.a, number, 8u) << 24);
    else if (fmt == 7u) w0 = packN(v.r, number, 10u) | (packN(v.g, number, 10u) << 10) | (packN(v.b, number, 10u) << 20) | (packN(v.a, number, 2u) << 30);
    else if (fmt == 25u) w0 = packN(v.r, number, 16u) | (packN(v.g, number, 16u) << 16);
    else if (fmt == 26u) { w0 = packN(v.r, number, 16u) | (packN(v.g, number, 16u) << 16); w1 = packN(v.b, number, 16u) | (packN(v.a, number, 16u) << 16); log2bpb = 3; }
    else if (fmt == 31u) w0 = packHalf2x16(v.rg);
    else if (fmt == 32u) { w0 = packHalf2x16(v.rg); w1 = packHalf2x16(v.ba); log2bpb = 3; }
    else if (fmt == 36u) w0 = floatBitsToUint(v.r);
    else if (fmt == 37u) { w0 = floatBitsToUint(v.r); w1 = floatBitsToUint(v.g); log2bpb = 3; }
    else return;
    uint addr = pc.info.x + uint(tiled2D(x, y, pc.info.y, log2bpb));
    if (log2bpb == 3) {
        if (endian == 4u) { uint t = w0; w0 = w1; w1 = t; }
        mem[(addr >> 2) & 0x7FFFFFFu] = swapE(w0, endian);
        mem[((addr >> 2) + 1u) & 0x7FFFFFFu] = swapE(w1, endian);
    } else {
        mem[(addr >> 2) & 0x7FFFFFFu] = swapE(w0, endian);
    }
}
)";

void CreateResolvePipeline()
{
    VkDescriptorSetLayoutBinding b[2] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    };
    VkDescriptorSetLayoutCreateInfo li{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 2;
    li.pBindings = b;
    VK_CHECK(vkCreateDescriptorSetLayout(g_vk.device, &li, nullptr, &r.resolveSetLayout));
    VkPushConstantRange pr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 };
    VkPipelineLayoutCreateInfo pl{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &r.resolveSetLayout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(g_vk.device, &pl, nullptr, &r.resolveLayout));
    std::vector<uint32_t> spv;
    std::string err;
    if (!CompileGlslStage(3, kResolveCs, spv, err)) Fatal("resolve compute shader: %s", err.c_str());
    VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, MakeModule(spv), "main", nullptr };
    ci.layout = r.resolveLayout;
    VK_CHECK(vkCreateComputePipelines(g_vk.device, g_vk.pipelineCache, 1, &ci, nullptr, &r.resolvePipe));
}

void MemoryBarrierAll(VkCommandBuffer cmd)
{
    g_vkBarrierCount++;
    VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    VkCmdBarrier2(cmd, &di);
}

// Recorded GPU write to guest memory: the texture cache's write tracking learns it now (a check
// before the GPU ran still reads the old data) and again when the submission completes.
void GpuWroteGuest(uint32_t phys, uint32_t size)
{
    WatchMarkDirty(phys, size);
    if (g_vk.guestCopy)
    {
        // copy mode: the GPU writes its own copy; back into guest memory once that work is done
        auto snap = WatchGpuWriteBegin(phys, size);
        RendererDeferGuestWrite([phys, size, snap] { WatchGpuWriteDone(phys, size, snap, VkGuestCopyInvalidate); WatchMarkDirty(phys, size); });
        return;
    }
    RendererDeferGuestWrite([phys, size] { WatchMarkDirty(phys, size); });
}

// Resolve of a colour RT rectangle into guest memory (outside a rendering pass).
void ResolveToMemory(VkCommandBuffer cmd, HostRT& src, int x0, int y0, int x1, int y1, uint32_t destBase, uint32_t destPitch,
                     const reg::RB_COPY_DEST_INFO& di, float ssx, float ssy)
{
    static VkSampler pointSampler = VK_NULL_HANDLE;
    if (!pointSampler)
    {
        VkSamplerCreateInfo si{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        si.magFilter = si.minFilter = VK_FILTER_NEAREST;
        VK_CHECK(vkCreateSampler(g_vk.device, &si, nullptr, &pointSampler));
    }
    VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = Cur().descPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &r.resolveSetLayout;
    VkDescriptorSet set;
    if (vkAllocateDescriptorSets(g_vk.device, &ai, &set) != VK_SUCCESS) return;
    VkTransition(cmd, src.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    VkDescriptorBufferInfo mem{ g_vk.guestBuffer, 0, VK_WHOLE_SIZE };
    VkDescriptorImageInfo img{ pointSampler, src.img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkWriteDescriptorSet w[2] = {};
    w[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mem, nullptr };
    w[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img, nullptr, nullptr };
    vkUpdateDescriptorSets(g_vk.device, 2, w, 0, nullptr);
    struct { int32_t rect[4]; uint32_t info[4]; } pc;
    pc.rect[0] = x0; pc.rect[1] = y0; pc.rect[2] = x1 - x0; pc.rect[3] = y1 - y0;
    pc.info[0] = destBase;
    pc.info[1] = (destPitch + 31) & ~31u;
    pc.info[2] = uint32_t(di.copy_dest_format) | (uint32_t(di.copy_dest_number) << 8) | (uint32_t(di.copy_dest_endian) << 12) |
                 (uint32_t(di.copy_dest_swap) << 16);
    pc.info[3] = (uint32_t(int32_t(di.copy_dest_exp_bias)) & 0xFFu) | (uint32_t(R(ssx * 12)) << 8) | (uint32_t(R(ssy * 12)) << 16);
    MemoryBarrierAll(cmd);
    r.guestWritesRecorded = true;
    // (generous: tiled rows of 32, up to 16 bytes per pixel)
    // (tiled rows of 32; 8 bytes per pixel for the 64-bit formats the resolve shader writes, else 4 - exact,
    // copy mode copies this range back into guest memory)
    const uint32_t dfmt = uint32_t(di.copy_dest_format), bpp = (dfmt == 26 || dfmt == 32 || dfmt == 37) ? 8u : 4u;
    GpuWroteGuest(destBase, pc.info[1] * ((uint32_t(y1) + 31) & ~31u) * bpp);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.resolvePipe);
    g_computeDispatched = true;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.resolveLayout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, r.resolveLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (pc.rect[2] + 7) / 8, (pc.rect[3] + 7) / 8, 1);
    MemoryBarrierAll(cmd);
}

void Resolve()
{
    auto copy = Reg<reg::RB_COPY_CONTROL>();
    auto surface = Reg<reg::RB_SURFACE_INFO>();
    uint32_t destBase = GpuReg(XE_GPU_REG_RB_COPY_DEST_BASE) & 0x1FFFFFFF;
    auto destPitch = Reg<reg::RB_COPY_DEST_PITCH>();
    // Rectangle: bounding box of the 3 rect-list vertices in vertex fetch constant 0.
    uint32_t d0 = GpuReg(0x4800), d1 = GpuReg(0x4801);
    uint32_t vaddr = 0xA0000000 | ((d0 & ~3u) & 0x1FFFFFFF);
    uint32_t endian = d1 & 3;
    float v[6];
    for (int i = 0; i < 6; i++)
    {
        uint32_t w;
        memcpy(&w, g_base + vaddr + i * 4, 4);
        switch (endian) { case 1: w = ((w & 0x00FF00FF) << 8) | ((w & 0xFF00FF00) >> 8); break; case 2: w = __builtin_bswap32(w); break; case 3: w = (w << 16) | (w >> 16); break; }
        memcpy(&v[i], &w, 4);
    }
    int x0 = int(std::floor(std::min({ v[0], v[2], v[4] }) + 0.5f)), y0 = int(std::floor(std::min({ v[1], v[3], v[5] }) + 0.5f));
    int x1 = int(std::floor(std::max({ v[0], v[2], v[4] }) + 0.5f)), y1 = int(std::floor(std::max({ v[1], v[3], v[5] }) + 0.5f));
    if (Reg<reg::PA_SU_SC_MODE_CNTL>().vtx_window_offset_enable)
    {
        auto wo = Reg<reg::PA_SC_WINDOW_OFFSET>();
        x0 += wo.window_x_offset; x1 += wo.window_x_offset; y0 += wo.window_y_offset; y1 += wo.window_y_offset;
    }
    // rect is in pixels; the source RT is stored in sample space (see RendererDraw)
    const uint32_t msaa = uint32_t(surface.msaa_samples);
    const float S = SurfaceScale(surface.surface_pitch, msaa);
    const float shr = SceneShare(surface.surface_pitch);   // (the scene's surfaces drawn smaller: only that part of the source is meant)
    float ssx, ssy;   // guest pixel -> host sample grid
    HostGrid(uint32_t(msaa), surface.surface_pitch, ssx, ssy);
    uint32_t pitch = surface.surface_pitch;
    x0 = std::max(x0, 0); y0 = std::max(y0, 0);
    x1 = std::min<int>(x1, int(pitch)); y1 = std::min<int>(y1, int(float(kRtHeight) * S / ssy));
    if (x1 <= x0 || y1 <= y0 || !pitch) return;
    const uint32_t samplePitch = uint32_t(R(float(pitch) * ssx));
    // Copies a pixel rect of the (sample-space) source to the same pixel rect of `dst`,
    // averaging (colour) or picking (depth) the samples.
    auto copyRect = [&](VkCommandBuffer cmd, HostRT& from, VkImageObj& dst, bool depth) {
        VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        if (ssx == 1 && ssy == 1 && shr >= 1.0f)
        {
            VkImageCopy rc{};
            rc.srcSubresource = { aspect, 0, 0, 1 };
            rc.dstSubresource = rc.srcSubresource;
            rc.srcOffset = { x0, y0, 0 };
            rc.dstOffset = { x0, y0, 0 };
            rc.extent = { uint32_t(x1 - x0), uint32_t(y1 - y0), 1 };
            vkCmdCopyImage(cmd, from.img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rc);
        }
        else
        {
            VkImageBlit b{};
            b.srcSubresource = { aspect, 0, 0, 1 };
            b.dstSubresource = b.srcSubresource;
            b.srcOffsets[0] = { R(x0 * ssx * shr), R(y0 * ssy * shr), 0 };
            b.srcOffsets[1] = { R(x1 * ssx * shr), std::min<int>(R(y1 * ssy * shr), int(from.img.height)), 1 };
            b.dstOffsets[0] = { R(x0 * S), R(y0 * S), 0 };
            b.dstOffsets[1] = { R(x1 * S), std::min<int>(R(y1 * S), int(dst.height)), 1 };
            vkCmdBlitImage(cmd, from.img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b,
                           depth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
        }
    };
    r.resolveCount++;

    bool depthSrc = copy.copy_src_select >= 4;
    if (g_frameLog)
    {
        auto di = Reg<reg::RB_COPY_DEST_INFO>();
        reg::RB_COLOR_INFO ci;
        ci.value = GpuReg(kColorInfoRegs[copy.copy_src_select & 3]);
        Log("frame: RESOLVE msaa %u src %s base %u fmt %u pitch %u rect %d,%d-%d,%d -> 0x%08X dest fmt %u number %u exp_bias %d endian %u array %u "
            "pitch %u h %u cmd %u clear c%u d%u",
            uint32_t(surface.msaa_samples), depthSrc ? "depth" : "color", depthSrc ? Reg<reg::RB_DEPTH_INFO>().depth_base : ci.color_base,
            depthSrc ? uint32_t(Reg<reg::RB_DEPTH_INFO>().depth_format) : uint32_t(ci.color_format), pitch, x0, y0, x1, y1, destBase,
            uint32_t(di.copy_dest_format), uint32_t(di.copy_dest_number), int(di.copy_dest_exp_bias), uint32_t(di.copy_dest_endian),
            uint32_t(di.copy_dest_array), uint32_t(destPitch.copy_dest_pitch), uint32_t(destPitch.copy_dest_height),
            uint32_t(copy.copy_command), uint32_t(copy.color_clear_enable), uint32_t(copy.depth_clear_enable));
        Log("frame:   dest swap %u", uint32_t(Reg<reg::RB_COPY_DEST_INFO>().copy_dest_swap));
    }
    HostRT* src;
    if (depthSrc)
    {
        auto di = Reg<reg::RB_DEPTH_INFO>();
        src = &GetRT(di.depth_base, samplePitch, uint32_t(di.depth_format), true, uint32_t(R(y1 * ssy)));
    }
    else
    {
        reg::RB_COLOR_INFO ci;
        ci.value = GpuReg(kColorInfoRegs[copy.copy_src_select]);
        src = &GetRT(ci.color_base, samplePitch, uint32_t(ci.color_format), false, uint32_t(R(y1 * ssy)));
    }

    EndPass(2);
    VkCommandBuffer cmd = Cur().cmd;
    if (copy.copy_command != xenos::CopyCommand::kNull && destBase && depthSrc)
    {
        // Depth resolve: keep a depth image for 24_8 texture fetches at the destination.
        uint32_t dw = uint32_t(std::ceil(std::max<uint32_t>(destPitch.copy_dest_pitch, uint32_t(x1)) * S)), dh = uint32_t(std::ceil(std::max<uint32_t>(destPitch.copy_dest_height, uint32_t(y1)) * S));
        auto& res = r.resolvedDepth[destBase];
        if (!res.img.image || res.img.width < dw || res.img.height < dh)
        {
            if (res.img.image) { TextureCacheForgetImage(res.img.image); TextureCacheDeferDestroy(res.img); }
            res.img = VkCreateImage(dw, dh, src->img.format, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            res.phys = destBase; res.width = dw; res.height = dh;
            Log("renderer: depth resolve target 0x%08X %ux%u", destBase, dw, dh);
        }
        // EDRAM aliasing: another depth surface of the same pitch whose base lies inside this rect
        // shares those tiles on the console (BO3's sun shadows: cascade 1 drawn at EDRAM base
        // 1216 = row 1024 of the 1024x2048 atlas at base 384, then all resolved from 384). Its
        // rows replace the ones this surface did not draw last; this surface's copy stops there.
        struct Alias { HostRT* rt; int rowY, rows; };
        std::vector<Alias> aliases;
        static const bool noAlias = getenv("BO3_NO_DEPTH_ALIAS") != nullptr;
        if (!noAlias)
        {
            const uint32_t msX = msaa >= 2 ? 2u : 1u, msY = msaa >= 1 ? 2u : 1u;
            const uint32_t srcBase = Reg<reg::RB_DEPTH_INFO>().depth_base;
            const uint32_t tilesPerRow = (pitch * msX + 79) / 80;
            for (auto& [key, a] : r.rts)
            {
                if (!a.depth || &a == src || a.pitch != src->pitch || a.format != src->format || a.base <= srcBase || !a.lastSeq) continue;
                uint32_t off = a.base - srcBase;
                if (!tilesPerRow || off % tilesPerRow) continue;
                int rowY = int(off / tilesPerRow * 16 / msY);   // guest pixel row of the alias's first row
                // (only when it was drawn after this surface last reached those rows)
                if (rowY >= y1 || a.lastSeq <= src->bandSeq[std::min(rowY / 256, 7)]) continue;
                int rows = std::min<int>(y1 - rowY, int(float(a.img.height) / ssy));
                if (rows > 0) aliases.push_back({ &a, rowY, rows });
            }
        }
        VkTransition(cmd, src->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkTransition(cmd, res.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        {
            int ownEnd = y1;
            for (auto& al : aliases)
                if (al.rowY + al.rows == y1) ownEnd = std::min(ownEnd, al.rowY);   // (the alias reaches the end: no need to copy below it)
            int fullY1 = y1;
            y1 = std::max(ownEnd, y0);
            if (y1 > y0) copyRect(cmd, *src, res.img, true);
            y1 = fullY1;
        }
        for (auto& al : aliases)
        {
            HostRT& a = *al.rt;
            VkTransition(cmd, a.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkImageBlit bl{};
            bl.srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
            bl.dstSubresource = bl.srcSubresource;
            bl.srcOffsets[0] = { R(x0 * ssx), 0, 0 };
            bl.srcOffsets[1] = { R(x1 * ssx), std::min<int>(R(al.rows * ssy), int(a.img.height)), 1 };
            bl.dstOffsets[0] = { R(x0 * S), R(al.rowY * S), 0 };
            bl.dstOffsets[1] = { R(x1 * S), std::min<int>(R((al.rowY + al.rows) * S), int(res.img.height)), 1 };
            vkCmdBlitImage(cmd, a.img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, res.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);
            static int logged = 0;
            if (logged++ < 4) Log("renderer: depth resolve 0x%08X: rows %d.. from the aliased surface at EDRAM base %u", destBase, al.rowY, a.base);
        }
        VkTransition(cmd, res.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        {
            char tag[64];
            snprintf(tag, sizeof(tag), "%08X_depth", destBase);
            DumpImage(cmd, res.img, uint32_t(x1), uint32_t(y1), tag);
        }
        res.scale = S;
        TextureCacheRegisterDepthResolve(destBase, &res.img, S);
        TimingMark("resolve depth copy");
        if (TimingMode() >= 2) TimingMarkRaw("resolve depth");
    }
    if (copy.copy_command != xenos::CopyCommand::kNull && destBase && !depthSrc)
    {
        static const bool noResolveMem = getenv("BO3_NO_RESOLVE_MEM") != nullptr;   // diagnostics
        // Only resolves read back through memory are written there (each one forces a GPU
        // sync before the next CPU-visible fence). BO3_RESOLVE_MEM_ALL=1 writes all of them.
        static const bool allMem = getenv("BO3_RESOLVE_MEM_ALL") != nullptr;
        const bool toMem = !noResolveMem && (allMem || TextureCacheResolveNeedsMemory(destBase));
        if (toMem)
            ResolveToMemory(cmd, *src, x0, y0, x1, y1, destBase, destPitch.copy_dest_pitch, Reg<reg::RB_COPY_DEST_INFO>(), ssx, ssy);
        TimingMark("resolve to memory");
        if (TimingMode() >= 2)
        {
            char lb[120];
            snprintf(lb, sizeof(lb), "resolve to memory %s dest %08X rect %dx%d src %ux%u fmt %u destfmt %u", toMem ? "COMPUTE" : "none", destBase, x1 - x0, y1 - y0,
                     src->img.width, src->img.height, uint32_t(src->format), uint32_t(Reg<reg::RB_COPY_DEST_INFO>().copy_dest_format));
            TimingMarkRaw(lb);
        }
        uint32_t dw = uint32_t(std::ceil(std::max<uint32_t>(destPitch.copy_dest_pitch, uint32_t(x1)) * S)), dh = uint32_t(std::ceil(std::max<uint32_t>(destPitch.copy_dest_height, uint32_t(y1)) * S));
        auto& res = r.resolved[destBase];
        if (!res.img.image || res.img.width < dw || res.img.height < dh || res.img.format != src->img.format)
        {
            if (res.img.image) { TextureCacheForgetImage(res.img.image); TextureCacheDeferDestroy(res.img); }
            res.img = VkCreateImage(dw, dh, src->img.format, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            res.phys = destBase;
            res.width = dw;
            res.height = dh;
            Log("renderer: resolve target 0x%08X %ux%u", destBase, dw, dh);
        }
        VkTransition(cmd, src->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkTransition(cmd, res.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        copyRect(cmd, *src, res.img, false);
        VkTransition(cmd, res.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        {
            char tag[64];
            snprintf(tag, sizeof(tag), "%08X_fmt%u", destBase, src->format);
            DumpImage(cmd, res.img, uint32_t(x1), uint32_t(y1), tag);
        }
        res.scale = S;
        TextureCacheRegisterResolve(destBase, &res.img, uint32_t(res.width), uint32_t(res.height), Reg<reg::RB_COPY_DEST_INFO>().copy_dest_swap, S);
        TimingMark("resolve copy");
        if (TimingMode() >= 2) TimingMarkRaw("resolve color");
    }
    VkClearRect cr{ { { R(x0 * ssx), R(y0 * ssy) }, { uint32_t(R(x1 * ssx) - R(x0 * ssx)), uint32_t(R(y1 * ssy) - R(y0 * ssy)) } }, 0, 1 };
    auto clampRect = [&](HostRT& rt) {
        VkClearRect c2 = cr;
        int maxH = int(rt.img.height) - c2.rect.offset.y;
        if (maxH <= 0) c2.rect.extent.height = 0;
        else c2.rect.extent.height = std::min<uint32_t>(c2.rect.extent.height, uint32_t(maxH));
        return c2;
    };
    if (copy.color_clear_enable)
    {
        reg::RB_COLOR_INFO ci;
        ci.value = GpuReg(kColorInfoRegs[copy.copy_src_select & 3]);
        HostRT& rt = GetRT(ci.color_base, samplePitch, uint32_t(ci.color_format), false, uint32_t(R(y1 * ssy)));
        uint32_t c = GpuReg(XE_GPU_REG_RB_COLOR_CLEAR);
        VkClearValue v{};
        v.color = { { (c & 0xFF) / 255.0f, ((c >> 8) & 0xFF) / 255.0f, ((c >> 16) & 0xFF) / 255.0f, (c >> 24) / 255.0f } };
        VkClearRect c2 = clampRect(rt);
        if (c2.rect.extent.height) ClearRect(rt, c2, v);
        TimingMark("resolve color clear");
    }
    if (copy.depth_clear_enable)
    {
        auto di = Reg<reg::RB_DEPTH_INFO>();
        HostRT& rt = GetRT(di.depth_base, samplePitch, uint32_t(di.depth_format), true, uint32_t(R(y1 * ssy)));
        uint32_t dc = GpuReg(XE_GPU_REG_RB_DEPTH_CLEAR);
        VkClearValue v{};
        v.depthStencil = { float(dc >> 8) / float(0xFFFFFF), dc & 0xFF };
        VkClearRect c2 = clampRect(rt);
        if (c2.rect.extent.height) ClearRect(rt, c2, v);
        TimingMark("resolve depth clear");
    }
}
}

// ======================================================================= API

namespace { void ShaderCacheInit(); void ShaderWorker(); }

void RendererInit()
{
    VkInit();
    for (auto& f : r.frames)
    {
        VkCommandPoolCreateInfo pi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pi.queueFamilyIndex = g_vk.queueFamily;
        VK_CHECK(vkCreateCommandPool(g_vk.device, &pi, nullptr, &f.pool));
        VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(g_vk.device, &ai, &f.cmd));
        f.cmds.push_back(f.cmd);
        VK_CHECK(vkAllocateCommandBuffers(g_vk.device, &ai, &f.presentCmd));
        VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_CHECK(vkCreateFence(g_vk.device, &fi, nullptr, &f.fence));
        VkSemaphoreCreateInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VK_CHECK(vkCreateSemaphore(g_vk.device, &si, nullptr, &f.acquired));
        f.uniforms = VkCreateBuffer(kUniformRingSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
        f.indexRing = VkCreateBuffer(kIndexRingSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, true);
        VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 96 * 8192 }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 } };
        VkDescriptorPoolCreateInfo dp{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dp.maxSets = 8192;
        dp.poolSizeCount = 2;
        dp.pPoolSizes = ps;
        VK_CHECK(vkCreateDescriptorPool(g_vk.device, &dp, nullptr, &f.descPool));
    }
    CreatePresentSemaphores();
    CreateLayouts();
    if (g_vk.hasGs)
    {
        r.rectGs = CompileGs(kRectGs);
        r.quadGs = CompileGs(kQuadGs);
    }
    ShaderTranslatorSetPrimEmu(!g_vk.hasGs);
    CreateResolvePipeline();
    std::thread(CompletionThread).detach();
    std::thread(SubmitThread).detach();
    ShaderCacheInit();
    if (const char* e = getenv("BO3_RENDER_SCALE")) g_scale = float(std::lround(std::clamp(float(atof(e)), 0.25f, 4.0f) * 60)) / 60.0f;
    Log("renderer: internal scale x%g", g_scale);
    for (int i = 0, n = BuildThreadCount(4); i < n; i++) std::thread(ShaderWorker).detach();
    TextureCacheInit(r.setLayout1);
    r.ready = true;
    Log("renderer: ready");
}

// ---------------------------------------------------------------- shader cache + async compile
// Translating a Xenos shader and compiling the GLSL takes ~10 ms; doing it on the command
// processor thread when a new shader shows up made the game hitch (over a second when a map
// starts). Compiled shaders are kept on disk (shadercache/, invalidated when the translator is
// rebuilt) and new ones are compiled by background threads; until then draws using them are
// skipped (BO3_SYNC_SHADERS=1 compiles inline instead).
namespace
{
const char* kShaderCacheDir = "shadercache";
struct ShaderCacheHeader
{
    uint32_t magic, pixel, texturesUsed;
    uint8_t dim[32], mag[32], min[32];
    uint32_t colorExports, writesDepth, kills, memexports, spirvWords;
    uint8_t memexportConsts[4], memexportConstCount, pad[3];
    uint64_t constChunks, fetchVec4;
    uint32_t rectWords, quadWords;   // VS variants without geometry shaders (after the main SPIR-V)
    uint32_t mxWords;                // the memexport compute variant (after those)
    uint8_t vfFlags[96];
    uint16_t vfStride[96], vfMinOff[96], vfMaxEnd[96];
};

std::string ShaderCachePath(uint64_t h)
{
    char path[256];
    snprintf(path, sizeof(path), "%s/%016llx.spv", kShaderCacheDir, (unsigned long long)h);
    return path;
}

void ShaderCacheInit()
{
    std::string id = std::string(ShaderTranslatorBuildId()) + " / " + std::to_string(sizeof(ShaderCacheHeader)) +
                     (g_vk.texSlotsK[0] < 32 || g_vk.texSlotsK[1] < 32 || g_vk.texSlotsK[2] < 32 ? " / slots " + std::to_string(g_vk.texSlotsK[0]) + "." + std::to_string(g_vk.texSlotsK[1]) + "." + std::to_string(g_vk.texSlotsK[2]) : std::string()) +
                     (g_vk.storeFlags ? " / stores " + std::to_string(g_vk.storeFlags) : std::string()) + (g_constRing ? " / ring" + std::to_string(g_constRing) : "");
    std::string versionPath = std::string(kShaderCacheDir) + "/version";
    char buf[128] = {};
    if (FILE* f = fopen(versionPath.c_str(), "r")) { size_t n = fread(buf, 1, sizeof(buf) - 1, f); buf[n] = 0; fclose(f); }
    if (id != buf)
    {
        std::error_code ec;
        std::filesystem::remove_all(kShaderCacheDir, ec);
        std::filesystem::create_directories(kShaderCacheDir, ec);
        if (FILE* f = fopen(versionPath.c_str(), "w")) { fputs(id.c_str(), f); fclose(f); }
        Log("renderer: shader cache reset (translator %s)", ShaderTranslatorBuildId());
    }
}

bool ShaderCacheLoad(uint64_t h, TranslatedShader& t)
{
    FILE* f = fopen(ShaderCachePath(h).c_str(), "rb");
    if (!f) return false;
    ShaderCacheHeader hd;
    bool ok = fread(&hd, sizeof(hd), 1, f) == 1 && hd.magic == 0x42335348 && hd.spirvWords > 0 && hd.spirvWords < (16u << 20);
    if (ok)
    {
        t.spirv.resize(hd.spirvWords);
        ok = fread(t.spirv.data(), 4, hd.spirvWords, f) == hd.spirvWords;
        t.pixel = hd.pixel; t.texturesUsed = hd.texturesUsed;
        memcpy(t.textureDim, hd.dim, 32); memcpy(t.texMag, hd.mag, 32); memcpy(t.texMin, hd.min, 32);
        t.colorExports = hd.colorExports; t.writesDepth = hd.writesDepth; t.kills = hd.kills; t.memexports = hd.memexports;
        memcpy(t.memexportConsts, hd.memexportConsts, 4); t.memexportConstCount = hd.memexportConstCount;
        t.constChunks = hd.constChunks; t.fetchVec4 = hd.fetchVec4;
        memcpy(t.vfFlags, hd.vfFlags, sizeof(hd.vfFlags)); memcpy(t.vfStride, hd.vfStride, sizeof(hd.vfStride));
        t.vfUsedCount = 0;
        for (uint32_t p = 0; p < 96; p++) if (t.vfFlags[p] & 1) t.vfUsed[t.vfUsedCount++] = uint8_t(p);
        memcpy(t.vfMinOff, hd.vfMinOff, sizeof(hd.vfMinOff)); memcpy(t.vfMaxEnd, hd.vfMaxEnd, sizeof(hd.vfMaxEnd));
        if (ok && hd.rectWords < (16u << 20) && hd.quadWords < (16u << 20))
        {
            t.spirvRect.resize(hd.rectWords);
            t.spirvQuad.resize(hd.quadWords);
            ok = fread(t.spirvRect.data(), 4, hd.rectWords, f) == hd.rectWords && fread(t.spirvQuad.data(), 4, hd.quadWords, f) == hd.quadWords;
        }
        if (ok && hd.mxWords < (16u << 20))
        {
            t.spirvMx.resize(hd.mxWords);
            ok = fread(t.spirvMx.data(), 4, hd.mxWords, f) == hd.mxWords;
        }
        if (ok && !t.pixel && ShaderTranslatorPrimEmu() && (t.spirvRect.empty() || t.spirvQuad.empty())) ok = false;   // (translate again)
        if (ok && !t.pixel && t.memexports && (g_vk.storeFlags & 1) && t.spirvMx.empty()) ok = false;
    }
    fclose(f);
    return ok;
}

void ShaderCacheStore(uint64_t h, const TranslatedShader& t)
{
    ShaderCacheHeader hd{};
    hd.magic = 0x42335348; hd.pixel = t.pixel; hd.texturesUsed = t.texturesUsed;
    memcpy(hd.dim, t.textureDim, 32); memcpy(hd.mag, t.texMag, 32); memcpy(hd.min, t.texMin, 32);
    hd.colorExports = t.colorExports; hd.writesDepth = t.writesDepth; hd.kills = t.kills; hd.memexports = t.memexports;
    memcpy(hd.memexportConsts, t.memexportConsts, 4); hd.memexportConstCount = t.memexportConstCount;
    hd.constChunks = t.constChunks; hd.fetchVec4 = t.fetchVec4;
    hd.spirvWords = uint32_t(t.spirv.size());
    hd.rectWords = uint32_t(t.spirvRect.size());
    memcpy(hd.vfFlags, t.vfFlags, sizeof(hd.vfFlags)); memcpy(hd.vfStride, t.vfStride, sizeof(hd.vfStride));
    memcpy(hd.vfMinOff, t.vfMinOff, sizeof(hd.vfMinOff)); memcpy(hd.vfMaxEnd, t.vfMaxEnd, sizeof(hd.vfMaxEnd));
    hd.quadWords = uint32_t(t.spirvQuad.size());
    hd.mxWords = uint32_t(t.spirvMx.size());
    std::string path = ShaderCachePath(h), tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = fwrite(&hd, sizeof(hd), 1, f) == 1 && fwrite(t.spirv.data(), 4, t.spirv.size(), f) == t.spirv.size() &&
              fwrite(t.spirvRect.data(), 4, t.spirvRect.size(), f) == t.spirvRect.size() && fwrite(t.spirvQuad.data(), 4, t.spirvQuad.size(), f) == t.spirvQuad.size() &&
              fwrite(t.spirvMx.data(), 4, t.spirvMx.size(), f) == t.spirvMx.size();
    fclose(f);
    if (ok) std::rename(tmp.c_str(), path.c_str()); else std::remove(tmp.c_str());
}

// Translate + compile + module (any thread).
void BuildShader(uint64_t h, uint32_t type, ShaderEntry& e, std::vector<uint32_t> code)
{
    auto t0 = std::chrono::steady_clock::now();
    e.t = TranslateShader(type != 0, code.data(), uint32_t(code.size()));
    if (!e.t.error.empty())
    {
        LogError("renderer: %s shader %016llx failed: %s", type ? "pixel" : "vertex", (unsigned long long)h, e.t.error.c_str());
        e.state.store(2, std::memory_order_release);
        return;
    }
    ShaderCacheStore(h, e.t);
    e.t.glsl.clear();
    e.t.glsl.shrink_to_fit();
    e.module = MakeModule(e.t.spirv);
    if (!e.t.spirvRect.empty()) e.rectModule = MakeModule(e.t.spirvRect);
    if (!e.t.spirvQuad.empty()) e.quadModule = MakeModule(e.t.spirvQuad);
    if (!e.t.spirvMx.empty()) e.mxModule = MakeModule(e.t.spirvMx);
    e.state.store(1, std::memory_order_release);
    static std::atomic<uint64_t> totalUs{ 0 };
    totalUs += uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    (void)totalUs;
}

struct ShaderJob { uint64_t h; uint32_t type; ShaderEntry* e; std::vector<uint32_t> code; };
std::mutex s_jobLock;
std::condition_variable s_jobCv;
std::deque<ShaderJob> s_jobs;
std::atomic<int> s_jobsPending{ 0 };

void ShaderWorker()
{
    pthread_setname_np(pthread_self(), "shader-compile");
    LowerBuildThreadPriority();
    for (;;)
    {
        ShaderJob j;
        {
            std::unique_lock lock(s_jobLock);
            s_jobCv.wait(lock, [] { return !s_jobs.empty(); });
            j = std::move(s_jobs.front());
            s_jobs.pop_front();
        }
        ApplyBuildPriority();
        BuildShader(j.h, j.type, *j.e, std::move(j.code));
        s_jobsPending--;
    }
}
}

// Hash of a shader's microcode (one thread only: the command processor, or its parser).
// D3D reloads the microcode for almost every draw: the hash of a shader in physical memory
// stays valid while the write tracking reports no store into it. `code` (optional) gets the
// microcode.
uint64_t RendererShaderHash(uint32_t type, uint32_t guestAddr, uint32_t dwords, const uint32_t* inlineCode, std::vector<uint32_t>* code)
{
    auto read = [&](std::vector<uint32_t>& out) {
        out.resize(dwords);
        for (uint32_t i = 0; i < dwords; i++) out[i] = inlineCode ? inlineCode[i] : GuestRead32(guestAddr + i * 4);
    };
    struct ShaderMemo { uint32_t stamp = 0; uint64_t h = 0; };
    static std::unordered_map<uint64_t, ShaderMemo> memo;
    ShaderMemo* m = nullptr;
    if (!inlineCode && WatchEnabled() && guestAddr >= 0xA0000000u && guestAddr < 0xE0000000u)
    {
        m = &memo[uint64_t(guestAddr) | (uint64_t(dwords) << 32) | (uint64_t(type) << 62)];
        if (WatchCheckAndArm(guestAddr & 0x1FFFFFFFu, dwords * 4, m->stamp) && m->h)
        {
            if (code) read(*code);
            return m->h;
        }
    }
    std::vector<uint32_t> local;
    read(local);
    uint64_t h = Hash(local.data(), local.size()) ^ (uint64_t(type) << 63);
    if (m) m->h = h;
    if (code) *code = std::move(local);
    return h;
}

void RendererShaderLoad(uint32_t type, uint32_t guestAddr, uint32_t dwords, const uint32_t* inlineCode)
{
    uint64_t h = RendererShaderHash(type, guestAddr, dwords, inlineCode, nullptr);
    if (r.shaders.count(h)) { if (type == 0) r.curVS = h; else r.curPS = h; return; }
    std::vector<uint32_t> code;
    RendererShaderHash(type, guestAddr, dwords, inlineCode, &code);
    RendererShaderSet(type, h, std::move(code));
}

// Make shader `h` current; translate it from `code` if it is new.
void RendererShaderSet(uint32_t type, uint64_t h, std::vector<uint32_t> code)
{
    if (type == 0) r.curVS = h; else r.curPS = h;
    if (r.shaders.count(h) || code.empty()) return;

    static const char* dumpDir = getenv("BO3_DUMP_SHADERS");
    if (dumpDir)
    {
        static const bool made = [&] { std::error_code ec; std::filesystem::create_directories(dumpDir, ec); return true; }();   // (the folder is made on first use)
        (void)made;
        char path[512];
        snprintf(path, sizeof(path), "%s/%s_%016llx.bin", dumpDir, type == 0 ? "vs" : "ps", (unsigned long long)h);
        if (FILE* f = fopen(path, "wb")) { fwrite(code.data(), 4, code.size(), f); fclose(f); }
    }
    auto t0 = std::chrono::steady_clock::now();
    struct AddMs { std::chrono::steady_clock::time_point t; ~AddMs() { r.shaderMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); } } addMs{ t0 };
    ShaderEntry* e = r.shaders.emplace(h, std::make_unique<ShaderEntry>()).first->second.get();
    if (!r.ready) { e->state = 2; return; }
    static const bool noCache = getenv("BO3_NO_SHADER_CACHE") != nullptr;
    if (!noCache && ShaderCacheLoad(h, e->t))
    {
        e->module = MakeModule(e->t.spirv);
        if (!e->t.spirvRect.empty()) e->rectModule = MakeModule(e->t.spirvRect);
        if (!e->t.spirvQuad.empty()) e->quadModule = MakeModule(e->t.spirvQuad);
        if (!e->t.spirvMx.empty()) e->mxModule = MakeModule(e->t.spirvMx);
        e->state.store(1, std::memory_order_release);
        return;
    }
    static const bool sync = getenv("BO3_SYNC_SHADERS") != nullptr;
    if (sync) { BuildShader(h, type, *e, std::move(code)); return; }
    s_jobsPending++;
    g_workAdded++;
    {
        std::lock_guard lock(s_jobLock);
        s_jobs.push_back({ h, type, e, std::move(code) });
    }
    s_jobCv.notify_one();
}

// Rebuilds the pipelines of the previous runs (shadercache/pipelines.list) from the cached SPIR-V, a few per frame, on the
// command processor thread (it owns r.shaders); the build threads do the compiling. Draws that ask for one of them later
// find it ready. Menu frames are light (a few dozen draws) so up to 28 may be queued; in a game frame only a trickle.
// ---- the shader base pack (shaderbase_<game>.pack, made by tools/make_shader_pack.py from recorded sessions): what travels between platforms -
// the Xenos microcode of the shaders and the pipelines each map needs (no GPU code: every device compiles its own). With the preload on the
// pack's shaders are translated here, on this device with this device's options, and its pipelines are built before the match.
struct PackShader { uint32_t type, off, dwords; };
struct PackPipe { uint32_t map; PipelineDesc d; };
static struct ShaderPack
{
    bool tried = false, ok = false;
    std::unordered_map<uint64_t, PackShader> shaders;
    std::vector<uint32_t> blob;
    std::vector<std::string> maps;
    std::vector<PackPipe> pipes;
} s_pack;

static void ShaderPackLoad()
{
    if (s_pack.tried) return;
    s_pack.tried = true;
    std::vector<uint8_t> f;
    if (!HostLoadAsset("shaderbase_" BO3_EXE_KIND ".pack", f)) { Log("renderer: no shader base pack"); return; }
    struct Hd { uint32_t magic, version, descSize, nShaders, nMaps, nPipes, blobWords, pad; } hd;
    if (f.size() < sizeof(hd)) return;
    memcpy(&hd, f.data(), sizeof(hd));
    if (hd.magic != 0x50533342u || hd.version != 1 || hd.descSize != sizeof(PipelineDesc))
    {
        Log("renderer: shader base pack ignored (made for another build: desc %u, mine %zu)", hd.descSize, sizeof(PipelineDesc));
        return;
    }
    size_t p = sizeof(hd);
    const size_t need = p + size_t(hd.nMaps) * 48 + size_t(hd.nShaders) * 24 + size_t(hd.nPipes) * (8 + hd.descSize) + size_t(hd.blobWords) * 4;
    if (f.size() < need) { LogWarn("renderer: shader base pack truncated"); return; }
    for (uint32_t i = 0; i < hd.nMaps; i++, p += 48) s_pack.maps.emplace_back(reinterpret_cast<const char*>(&f[p]), strnlen(reinterpret_cast<const char*>(&f[p]), 48));
    struct ShRec { uint64_t h; uint32_t type, dwords, off, pad; };
    for (uint32_t i = 0; i < hd.nShaders; i++, p += 24)
    {
        ShRec s; memcpy(&s, &f[p], 24);
        s_pack.shaders[s.h] = { s.type, s.off, s.dwords };
    }
    for (uint32_t i = 0; i < hd.nPipes; i++, p += 8 + hd.descSize)
    {
        PackPipe pp; memcpy(&pp.map, &f[p], 4); memcpy(&pp.d, &f[p + 8], hd.descSize);
        s_pack.pipes.push_back(pp);
    }
    s_pack.blob.resize(hd.blobWords);
    memcpy(s_pack.blob.data(), &f[p], size_t(hd.blobWords) * 4);
    s_pack.ok = true;
    Log("renderer: shader base pack: %u shaders, %u pipelines, %u maps", hd.nShaders, hd.nPipes, hd.nMaps);
}

// A pack pipeline as this device builds it (the recording device's depth format; devices without extended dynamic state need per-draw
// state in the key, which the pack does not have: they take no pipelines from it)
static bool PackAdjust(PipelineDesc& d)
{
    if (!g_vk.hasEds) return false;
    if (d.depth == VK_FORMAT_D24_UNORM_S8_UINT || d.depth == VK_FORMAT_D32_SFLOAT_S8_UINT) d.depth = g_vk.depthFormat;
    return true;
}

// 1 ready, 2 being translated (try again later), 0 unknown. Shaders come from the translation cache, else from the pack's microcode.
static int EnsureShader(uint64_t h)
{
    auto it = r.shaders.find(h);
    if (it != r.shaders.end()) { const int st = it->second->state.load(std::memory_order_acquire); return st == 1 ? 1 : st == 0 ? 2 : 0; }
    TranslatedShader t;
    if (ShaderCacheLoad(h, t))
    {
        ShaderEntry* e = r.shaders.emplace(h, std::make_unique<ShaderEntry>()).first->second.get();
        e->t = std::move(t);
        e->module = MakeModule(e->t.spirv);
        if (!e->t.spirvRect.empty()) e->rectModule = MakeModule(e->t.spirvRect);
        if (!e->t.spirvQuad.empty()) e->quadModule = MakeModule(e->t.spirvQuad);
        if (!e->t.spirvMx.empty()) e->mxModule = MakeModule(e->t.spirvMx);
        e->state.store(1, std::memory_order_release);
        return 1;
    }
    auto ps = s_pack.shaders.find(h);
    if (!s_pack.ok || ps == s_pack.shaders.end()) return 0;
    ShaderEntry* e = r.shaders.emplace(h, std::make_unique<ShaderEntry>()).first->second.get();
    std::vector<uint32_t> code(s_pack.blob.begin() + ps->second.off, s_pack.blob.begin() + ps->second.off + ps->second.dwords);
    s_jobsPending++;
    g_workAdded++;
    {
        std::lock_guard lock(s_jobLock);
        s_jobs.push_back({ h, ps->second.type, e, std::move(code) });
    }
    s_jobCv.notify_one();
    return 2;
}

namespace {   // (the same unnamed namespace as the forward declarations above)
// ---- community lists: upload what this device saw, download what others saw (hashes + render state only)
static struct Community
{
    std::mutex lock;
    std::vector<std::string> pending;              // base64 records not on the server yet
    std::unordered_set<std::string> known;         // records on the server or queued (under lock)
    std::vector<PipelineDesc> incoming;            // downloaded list of the map being loaded (under lock)
    std::atomic<bool> incomingReady{ false };
    std::unordered_map<uint64_t, std::vector<PipelineDesc>> byShader;   // command processor thread only
    std::chrono::steady_clock::time_point lastFlush = std::chrono::steady_clock::now();
} s_cm;

static std::string B64Encode(const uint8_t* p, size_t n)
{
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < n; i += 3)
    {
        uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < n ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        o += t[v >> 18 & 63]; o += t[v >> 12 & 63];
        o += i + 1 < n ? t[v >> 6 & 63] : '='; o += i + 2 < n ? t[v & 63] : '=';
    }
    return o;
}
static bool B64Decode(const std::string& s, std::vector<uint8_t>& out)
{
    out.clear();
    uint32_t acc = 0; int bits = 0;
    for (char c : s)
    {
        int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (c == '=') break;
        if (v < 0) return false;
        acc = acc << 6 | uint32_t(v); bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back(uint8_t(acc >> bits)); }
    }
    return true;
}
static PipelineDesc CanonDesc(PipelineDesc d)   // (the recording device's depth format must not matter)
{
    if (d.depth == VK_FORMAT_D32_SFLOAT_S8_UINT) d.depth = VK_FORMAT_D24_UNORM_S8_UINT;
    return d;
}
static std::string DeviceKey() { return VkDeviceKey(); }
static std::vector<std::pair<std::string, std::string>> CommunityHeaders()
{
    const std::string key = ConfigValue("supabase_key");
    return { { "apikey", key }, { "Authorization", "Bearer " + key }, { "Content-Type", "application/json" } };
}

static void CommunityQueueUpload(const PipelineDesc& d)   // (command processor thread, a pipeline new to this map's list)
{
    if (!CommunityShare() || !g_vk.hasEds || s_ml.name.empty()) return;
    const PipelineDesc c = CanonDesc(d);
    const std::string rec = B64Encode(reinterpret_cast<const uint8_t*>(&c), sizeof(c));
    std::lock_guard<std::mutex> lock(s_cm.lock);
    if (s_cm.known.insert(rec).second) s_cm.pending.push_back(rec);
}

static void CommunityFlush(const std::string& map)   // (any thread; the upload runs in its own thread)
{
    if (!CommunityShare() || map.empty()) return;
    std::vector<std::string> v;
    {
        std::lock_guard<std::mutex> lock(s_cm.lock);
        v.swap(s_cm.pending);
    }
    s_cm.lastFlush = std::chrono::steady_clock::now();
    if (v.empty()) return;
    Log("renderer: community lists: sending %zu pipelines of %s", v.size(), map.c_str());
    std::thread([map, v] {
        const std::string url = ConfigValue("supabase_url") + "/rest/v1/rpc/shader_lists_upload";
        for (size_t i = 0; i < v.size(); i += 300)
        {
            std::string body = "{\"p_game\":\"" BO3_EXE_KIND "\",\"p_map\":\"" + map + "\",\"p_device\":\"" + DeviceKey() + "\",\"p_desc_size\":" + std::to_string(sizeof(PipelineDesc)) + ",\"p_recs\":[";
            for (size_t k = i; k < v.size() && k < i + 300; k++) body += std::string(k > i ? "," : "") + "\"" + v[k] + "\"";
            body += "]}";
            HttpResponse rs = HttpRequest("POST", url, CommunityHeaders(), body, 15000);
            if (rs.status / 100 != 2) LogWarn("renderer: community lists: upload failed (%d %s)", rs.status, rs.error.c_str());
        }
    }).detach();
}

// Downloads the list of `map` (stream thread, before the preload gate): a day-old copy on disk is used as is, an older one when offline.
static void CommunityFetch(const std::string& map)
{
    if (!CommunityEnabled() || map.empty() || !g_vk.hasEds) return;
    const std::string path = std::string("shadercache/community_" BO3_EXE_KIND "_") + map + ".json";
    std::string json;
    bool fresh = false;
    std::error_code ec;
    auto mt = std::filesystem::last_write_time(path, ec);
    if (!ec)
    {
        if (FILE* f = fopen(path.c_str(), "rb")) { char b[65536]; size_t n; while ((n = fread(b, 1, sizeof(b), f)) > 0) json.append(b, n); fclose(f); }
        fresh = std::chrono::file_clock::now() - mt < std::chrono::hours(24);
    }
    if (!fresh)
    {
        const std::string body = "{\"p_game\":\"" BO3_EXE_KIND "\",\"p_map\":\"" + map + "\",\"p_device\":\"" + DeviceKey() + "\",\"p_desc_size\":" + std::to_string(sizeof(PipelineDesc)) + "}";
        HttpResponse rs = HttpRequest("POST", ConfigValue("supabase_url") + "/rest/v1/rpc/shader_list_get", CommunityHeaders(), body, 6000);
        if (rs.status == 200 && !rs.body.empty())
        {
            json = rs.body;
            std::filesystem::create_directories("shadercache", ec);
            if (FILE* f = fopen(path.c_str(), "wb")) { fwrite(json.data(), 1, json.size(), f); fclose(f); }
        }
        else if (json.empty()) { Log("renderer: community lists: no list for %s (%d)", map.c_str(), rs.status); return; }
    }
    std::vector<PipelineDesc> got;
    std::vector<uint8_t> raw;
    for (size_t p = 0; (p = json.find('"', p)) != std::string::npos;)
    {
        const size_t e = json.find('"', p + 1);
        if (e == std::string::npos) break;
        if (B64Decode(json.substr(p + 1, e - p - 1), raw) && raw.size() == sizeof(PipelineDesc)) { PipelineDesc d; memcpy(&d, raw.data(), sizeof(d)); got.push_back(d); }
        p = e + 1;
    }
    {
        std::lock_guard<std::mutex> lock(s_cm.lock);
        for (auto& d : got) s_cm.known.insert(B64Encode(reinterpret_cast<const uint8_t*>(&d), sizeof(d)));   // (already on the server: not sent back)
        s_cm.incoming = std::move(got);
    }
    Log("renderer: community lists: %zu pipelines known for %s", s_cm.incoming.size(), map.c_str());
    s_cm.incomingReady.store(true, std::memory_order_release);
}

// (command processor thread) the downloaded list becomes the map's table of variants per shader
static void CommunityTake()
{
    if (!s_cm.incomingReady.exchange(false, std::memory_order_acq_rel)) return;
    std::vector<PipelineDesc> v;
    {
        std::lock_guard<std::mutex> lock(s_cm.lock);
        v.swap(s_cm.incoming);
    }
    s_cm.byShader.clear();
    for (auto d : v)
        if (PackAdjust(d)) { s_cm.byShader[d.vs].push_back(d); if (d.ps != d.vs) s_cm.byShader[d.ps].push_back(d); }
}

// A draw made a new pipeline: the other pipelines the community saw with the same shaders are built too, once both of their shaders are ready.
static void CommunityRelated(const PipelineDesc& d)
{
    static bool busy = false;
    if (busy || s_cm.byShader.empty() || s_pipeJobsPending.load() > 64) return;
    busy = true;
    int n = 0;
    for (uint64_t h : { d.vs, d.ps })
    {
        auto it = s_cm.byShader.find(h);
        if (it == s_cm.byShader.end()) continue;
        for (const PipelineDesc& o : it->second)
        {
            if (n >= 16) break;
            auto vs = r.shaders.find(o.vs), ps = r.shaders.find(o.ps);
            if (vs == r.shaders.end() || ps == r.shaders.end() || !vs->second->ok() || !ps->second->ok()) continue;
            if (r.pipelines.count(std::string(std::string_view(reinterpret_cast<const char*>(&o), sizeof(o))))) continue;
            if (o.gs && !g_vk.hasGs && !(o.gs == 1 ? vs->second->rectModule : vs->second->quadModule)) continue;
            GetPipeline(o);
            n++;
        }
    }
    busy = false;
}

}   // namespace

static std::atomic<bool> s_prewarmDone{ false };   // the general pre-build of the mode's pipelines has finished (or has nothing to do)

void PrewarmStep()
{
    static bool finished = false;
    if (finished || !(PrewarmEnabled() || PreloadMode()) || !r.ready || r.swapCount < 30) return;
    PipeListLoad();
    if (PreloadMode())
    {
        static bool merged = false;
        if (!merged)
        {
            merged = true;
            ShaderPackLoad();
            size_t added = 0;
            for (auto d : [&] { std::vector<PipelineDesc> v; for (auto& pp : s_pack.pipes) { PipelineDesc a = pp.d; if (PackAdjust(a)) v.push_back(a); } return v; }())
                if (s_pl.seen.insert(std::string((const char*)&d, sizeof(d))).second) { s_pl.list.push_back(d); added++; }
            if (added) Log("renderer: shader preload: %zu pipelines of the base pack added to the list (%zu in all)", added, s_pl.list.size());
        }
    }
    static size_t idx = 0;
    static uint64_t lastDraws = 0;
    static double avgDraws = 0;
    static auto t0 = std::chrono::steady_clock::now();
    avgDraws = avgDraws * 0.9 + double(r.drawCount - lastDraws) * 0.1;
    lastDraws = r.drawCount;
    if (idx == 0) t0 = std::chrono::steady_clock::now();
    if (s_pl.list.empty()) { finished = true; s_prewarmDone.store(true); return; }
    s_prewarmActive.store(true);
    s_prewarmRemaining.store(int(s_pl.list.size() - std::min(idx, s_pl.list.size())));
    const int cap = PreloadMode() ? 48 : (avgDraws < 250 ? 28 : 6);
    static uint32_t started = 0, skippedMissing = 0;
    int budget = PreloadMode() ? 8 : 3, scanned = 0;
    if (s_pack.ok)   // (translations of the next entries are requested ahead: they run on the shader threads meanwhile)
        for (size_t k = idx; k < s_pl.list.size() && k < idx + 96; k++) { EnsureShader(s_pl.list[k].vs); EnsureShader(s_pl.list[k].ps); }
    while (budget > 0 && scanned++ < 64 && idx < s_pl.list.size() && s_pipeJobsPending.load() < cap)
    {
        const PipelineDesc d = s_pl.list[idx++];
        if (r.pipelines.count(std::string(std::string_view((const char*)&d, sizeof(d))))) continue;   // (a draw asked for it first)
        const int sv = EnsureShader(d.vs), sp = EnsureShader(d.ps);
        if (sv == 2 || sp == 2) { idx--; break; }   // (still being translated: the next frame)
        if (sv != 1 || sp != 1) { skippedMissing++; continue; }
        if (r.shaders[d.vs]->t.memexports) MxPipelineKick(*r.shaders[d.vs]);
        if (d.gs && !g_vk.hasGs && !(d.gs == 1 ? r.shaders[d.vs]->rectModule : r.shaders[d.vs]->quadModule)) { skippedMissing++; continue; }
        GetPipeline(d);
        started++;
        budget--;
    }
    if (PreloadMode())
    {
        const double total = double(std::max<size_t>(s_pl.list.size(), 1));
        const double frac = std::clamp((double(idx) - double(s_pipeJobsPending.load() + s_jobsPending.load())) / total, 0.0, 1.0);
        char lb[64];
        snprintf(lb, sizeof(lb), "PRECOMPILING SHADERS %d%%", int(frac * 100.0));
        OverlayBannerSet(lb);
    }
    if (idx >= s_pl.list.size() && (!PreloadMode() || (s_pipeJobsPending.load() == 0 && s_jobsPending.load() == 0)))
    {
        finished = true;
        s_prewarmDone.store(true);
        if (PreloadMode()) OverlayBannerSet(nullptr);
        s_prewarmActive.store(false);
        s_prewarmRemaining.store(0);
        Log("renderer: pipeline prewarm: %u pipelines queued from %zu in the list (%u skipped: shader not in the cache), %.1f s",
            started, s_pl.list.size(), skippedMissing, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
}

// ---- shader preload: the map that is being loaded (set by the stream thread when the game opens its zone) and the gate that holds the load
static std::mutex s_plLock;
static std::condition_variable s_plCv;
static std::string s_plMap;                 // the map of the last request ("" = menus)
static uint32_t s_plReq = 0;                // request counter
static std::atomic<uint32_t> s_plDone{ 0 }; // last request whose preload finished
static std::atomic<uint32_t> s_plProgress{ 0 };   // moves while the preload works (a stalled one is given up)

// Called from the thread that opens the map's zone files: names the map (recording target of the per-map list) and, with the preload on,
// holds the caller until that map's pipelines are built. "" = back in the menus.
void RendererMapZone(const std::string& map)
{
    if (!ListRecording()) return;
    uint32_t id;
    std::string prev;
    {
        std::lock_guard<std::mutex> lock(s_plLock);
        if (map == s_plMap) return;
        prev = s_plMap;
        s_plMap = map;
        id = ++s_plReq;
    }
    CommunityFlush(prev);
    CommunityFetch(map);
    if (map.empty() || !PreloadMode()) { s_plDone.store(id); return; }
    Log("renderer: shader preload: map %s", map.c_str());
    auto last = std::chrono::steady_clock::now();
    uint32_t lastProg = s_plProgress.load();
    std::unique_lock<std::mutex> lock(s_plLock);
    while (s_plDone.load() < id)
    {
        s_plCv.wait_for(lock, std::chrono::milliseconds(500));
        const uint32_t p = s_plProgress.load();
        const auto now = std::chrono::steady_clock::now();
        if (p != lastProg) { lastProg = p; last = now; }
        else if (now - last > std::chrono::seconds(120)) { LogWarn("renderer: shader preload of %s stalled, loading goes on", map.c_str()); break; }
    }
    OverlayBannerSet(nullptr);
}

// Command processor thread, once per frame: switches the per-map list when a new map was named and, with the preload on, builds the
// map's pipelines (its list; the list of everything seen before when the map has none yet) a few per frame; the load is released
// when they are all built.
static void PreloadStep()
{
    if (!ListRecording() || !r.ready) return;
    static uint32_t cur = 0;
    static size_t idx = 0;
    static std::vector<PipelineDesc> list;
    static std::string curMap;
    static auto t0 = std::chrono::steady_clock::now();
    static uint32_t started = 0, missing = 0;
    uint32_t req;
    std::string map;
    {
        std::lock_guard<std::mutex> lock(s_plLock);
        req = s_plReq;
        map = s_plMap;
    }
    CommunityTake();
    if (CommunityShare() && !curMap.empty() && std::chrono::steady_clock::now() - s_cm.lastFlush > std::chrono::seconds(150)) CommunityFlush(curMap);
    if (req != cur)
    {
        cur = req;
        curMap = map;
        MapListOpen(map, req);
        idx = 0; started = missing = 0;
        t0 = std::chrono::steady_clock::now();
        if (PreloadMode() && !map.empty())
        {
            list = s_ml.list;
            ShaderPackLoad();
            if (s_pack.ok)
            {
                std::unordered_set<std::string> have;
                for (auto& d : list) have.insert(std::string((const char*)&d, sizeof(d)));
                for (auto& pp : s_pack.pipes)
                {
                    if (pp.map >= s_pack.maps.size() || s_pack.maps[pp.map] != map) continue;
                    PipelineDesc a = pp.d;
                    if (PackAdjust(a) && have.insert(std::string((const char*)&a, sizeof(a))).second) list.push_back(a);
                }
            }
            const bool own = !list.empty();
            if (!own) { PipeListLoad(); list = s_pl.list; }
            Log("renderer: shader preload: %zu pipelines to build for %s (%s)", list.size(), map.c_str(), own ? "its own list" : "no list of its own yet: everything seen before");
        }
        else list.clear();
    }
    if (s_plDone.load() >= cur) return;
    int budget = 8, scanned = 0;
    if (s_pack.ok)
        for (size_t k = idx; k < list.size() && k < idx + 96; k++) { EnsureShader(list[k].vs); EnsureShader(list[k].ps); }
    while (budget > 0 && scanned++ < 128 && idx < list.size() && s_pipeJobsPending.load() < 48)
    {
        const PipelineDesc d = list[idx++];
        if (r.pipelines.count(std::string(std::string_view((const char*)&d, sizeof(d))))) continue;
        const int sv = EnsureShader(d.vs), sp = EnsureShader(d.ps);
        if (sv == 2 || sp == 2) { idx--; break; }
        if (sv != 1 || sp != 1) { missing++; continue; }
        if (r.shaders[d.vs]->t.memexports) MxPipelineKick(*r.shaders[d.vs]);
        if (d.gs && !g_vk.hasGs && !(d.gs == 1 ? r.shaders[d.vs]->rectModule : r.shaders[d.vs]->quadModule)) { missing++; continue; }
        GetPipeline(d);
        started++;
        budget--;
    }
    const int pend = s_jobsPending.load() + s_pipeJobsPending.load();
    s_prewarmActive.store(true);   // (the extra builders work while the load is held)
    s_plProgress.fetch_add(1);
    const double total = double(std::max<size_t>(list.size(), 1));
    const double frac = std::clamp((double(idx) - double(pend)) / total, 0.0, 1.0);
    char lb[64];
    snprintf(lb, sizeof(lb), "PRECOMPILING SHADERS %d%%", int(frac * 100.0));
    if (s_prewarmDone.load()) OverlayBannerSet(lb);   // (until then the general pre-build of the mode owns the banner)
    if (idx >= list.size() && pend == 0 && s_prewarmDone.load())
    {
        Log("renderer: shader preload of %s done: %u pipelines built (%u skipped: shader not in the cache), %.1f s", curMap.c_str(), started, missing,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        OverlayBannerSet(nullptr);
        s_prewarmActive.store(false);
        s_plDone.store(cur);
        s_plCv.notify_all();
    }
}

// A clear quad as vkCmdClearAttachments (see RendererDraw); false = draw it normally.
static uint32_t s_clearFolded, s_clearFast, s_clearPending, s_clearCand;   // (fast clears that became load ops; stats)
static bool FastClear(VkCommandBuffer cmd, HostRT* const colors[4], HostRT* depth, const PipelineDesc& pd, reg::RB_DEPTHCONTROL dc,
                      float wx, float wy, float ssx, float ssy, const VkRect2D& sc)
{
    // vertices: fetch constant 0, 7 floats each (x, y, z window space; r, g, b, a)
    uint32_t d0 = GpuReg(0x4800), d1 = GpuReg(0x4801);
    if ((d0 & 3u) != 3u) return false;   // (type: vertex)
    uint32_t addr = 0xA0000000u | ((d0 & ~3u) & 0x1FFFFFFFu), endian = d1 & 3u;
    float v[3][7];
    for (int i = 0; i < 21; i++)
    {
        uint32_t w;
        memcpy(&w, g_base + addr + i * 4, 4);
        switch (endian) { case 1: w = ((w & 0x00FF00FFu) << 8) | ((w & 0xFF00FF00u) >> 8); break; case 2: w = __builtin_bswap32(w); break; case 3: w = (w << 16) | (w >> 16); break; }
        memcpy(&v[i / 7][i % 7], &w, 4);
    }
    for (int i = 1; i < 3; i++)
        for (int k = 2; k < 7; k++)
            if (v[i][k] != v[0][k]) return false;   // not one colour / depth
    float x0 = std::min({ v[0][0], v[1][0], v[2][0] }), x1 = std::max({ v[0][0], v[1][0], v[2][0] });
    float y0 = std::min({ v[0][1], v[1][1], v[2][1] }), y1 = std::max({ v[0][1], v[1][1], v[2][1] });
    if (!(x1 > x0 && y1 > y0)) return false;
    VkClearAttachment att[5];
    uint32_t n = 0;
    for (uint32_t i = 0; i < pd.colorCount; i++)
    {
        if (!colors[i]) continue;
        if (pd.writeMask[i] != 0xF || pd.blend[i] != 0x00010001u) return false;
        auto f = xenos::ColorRenderTargetFormat(colors[i]->format);
        if (f == xenos::ColorRenderTargetFormat::k_16_16 || f == xenos::ColorRenderTargetFormat::k_16_16_16_16) return false;   // (range scaling)
        VkClearAttachment& a = att[n++];
        a.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        a.colorAttachment = i;
        for (int k = 0; k < 4; k++) a.clearValue.color.float32[k] = v[0][3 + k];
    }
    // (Intel: a colour + D24S8 clear drawn as a triangle crashes the Windows driver (igvk64 31.0.101.2111, UHD 600) on the way from the
    // game to the end screen / menus, every time; clearing it with vkCmdClearAttachments does not)
    static const int depthMode = getenv("BO3_FAST_CLEAR_DEPTH") ? atoi(getenv("BO3_FAST_CLEAR_DEPTH")) : g_vk.props.vendorID == 0x8086 ? 1 : 0;
    // depth: drawn (partial depth clears left lost tiles on RADV) - unless the clear becomes the load op of
    // a pass that has not begun (a whole-area clear, checked below)
    static const bool foldDepth = !getenv("BO3_NO_DEPTH_FOLD");
    const bool depthOnlyIfFolded = depth && depthMode == 0 && (dc.z_enable || dc.stencil_enable);
    if (depthOnlyIfFolded && !(foldDepth && r.passPending)) return false;
    if (depth)
    {
        VkImageAspectFlags aspect = 0;
        VkClearAttachment a{};
        if (dc.z_enable && dc.z_write_enable)
        {
            if (uint32_t(dc.zfunc) != 7) return false;   // (ALWAYS)
            aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
            a.clearValue.depthStencil.depth = std::clamp(v[0][2], 0.0f, 1.0f);
        }
        else if (dc.z_enable && uint32_t(dc.zfunc) != 7) return false;   // (a depth test that could reject pixels)
        if (dc.stencil_enable)
        {
            auto srm = Reg<reg::RB_STENCILREFMASK>();
            // only "always pass, replace": the stencil becomes the reference
            if (dc.backface_enable || uint32_t(dc.stencilfunc) != 7 || uint32_t(dc.stencilzpass) != 2 || srm.stencilwritemask != 0xFF) return false;
            aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
            a.clearValue.depthStencil.stencil = srm.stencilref;
        }
        if (depthMode == 2 && aspect == VK_IMAGE_ASPECT_DEPTH_BIT) { aspect |= VK_IMAGE_ASPECT_STENCIL_BIT; a.clearValue.depthStencil.stencil = 0; }   // (test)
        if (aspect) { a.aspectMask = aspect; att[n++] = a; }
    }
    if (!n) return false;
    int hx0 = std::max(R((x0 + wx) * ssx), sc.offset.x), hy0 = std::max(R((y0 + wy) * ssy), sc.offset.y);
    int hx1 = std::min(R((x1 + wx) * ssx), sc.offset.x + int(sc.extent.width)), hy1 = std::min(R((y1 + wy) * ssy), sc.offset.y + int(sc.extent.height));
    if (hx1 <= hx0 || hy1 <= hy0) return !depthOnlyIfFolded;   // nothing visible
    VkClearRect rect{ { { hx0, hy0 }, { uint32_t(hx1 - hx0), uint32_t(hy1 - hy0) } }, 0, 1 };
    s_clearFast++;
    if (r.passPending) s_clearPending++;
    if (r.passPending && hx0 <= 0 && hy0 <= 0 && uint32_t(hx1) >= r.passWidth)
    {
        // the pass has not begun: a clear of its whole area is its load op. (The area may shrink to the
        // cleared rows while nothing else was cleared yet - a draw below them starts a taller pass.)
        uint32_t bottom = uint32_t(hy1);
        if (!r.pendClear && bottom < r.passHeight) { r.passHeight = bottom; r.pendRi.renderArea.extent.height = bottom; }
        if (bottom >= r.passHeight)
        {
            for (uint32_t k = 0; k < n; k++)
            {
                const VkClearAttachment& a = att[k];
                if (a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) { r.pendCa[a.colorAttachment].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; r.pendCa[a.colorAttachment].clearValue = a.clearValue; }
                if (a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) { r.pendDa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; r.pendDa.clearValue = a.clearValue; }
                if (a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) { r.pendSa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; r.pendSa.clearValue = a.clearValue; }
            }
            r.pendClear = true;
            s_clearFolded++;
            return true;
        }
    }
    if (depthOnlyIfFolded) return false;
    PassBegin(cmd);
    vkCmdClearAttachments(cmd, n, att, 1, &rect);
    return true;
}

// Index data copies (guest big-endian -> host): 8 bytes per step, no aliasing (the plain loops cost ~6% of the recorder thread)
static inline void CopyBswap16(uint16_t* __restrict d, const uint16_t* __restrict s, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
    {
        uint64_t x;
        memcpy(&x, s + i, 8);
        x = ((x & 0x00FF00FF00FF00FFull) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFull);
        memcpy(d + i, &x, 8);
    }
    for (; i < n; i++) d[i] = __builtin_bswap16(s[i]);
}
static inline void CopyBswap32(uint32_t* __restrict d, const uint32_t* __restrict s, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 2 <= n; i += 2)
    {
        uint64_t x;
        memcpy(&x, s + i, 8);
        x = __builtin_bswap64(x);
        x = (x >> 32) | (x << 32);
        memcpy(d + i, &x, 8);
    }
    for (; i < n; i++) d[i] = __builtin_bswap32(s[i]);
}

struct Breadcrumb
{
    uint64_t frame;
    uint32_t draw;
    uint64_t vs, ps;
    uint32_t count, prim, msaa, colorFmt, colorPitch, depthFmt, blend0, colorMask, memexports;
    bool fresh;
};
static constexpr uint32_t kCrumbs = 512;
static Breadcrumb s_crumbs[kCrumbs];
static std::atomic<uint32_t> s_crumbN{ 0 };

// A lost device (Adreno/Turnip hang): the newest draws, runs of the same setup folded, "NEW" marks the first
// use of a shader pair / target setup - the usual culprit. In the log tail the error reports upload.
void RendererDumpBreadcrumbs()
{
    uint32_t n = s_crumbN.load();
    if (!n) return;
    uint32_t from = n > kCrumbs ? n - kCrumbs : 0;
    LogError("gpu: device lost - recent draws (frame, draw#, vs, ps, prim, n, msaa, color fmt/pitch, depth fmt, blend0, mask, memexport) NEW = first use");
    uint32_t shown = 0;
    // newest 60 distinct runs, printed oldest first
    std::vector<std::pair<Breadcrumb, uint32_t>> runs;
    for (uint32_t i = n; i > from && runs.size() < 60; i--)
    {
        const Breadcrumb& b = s_crumbs[(i - 1) % kCrumbs];
        if (!runs.empty() && runs.back().first.vs == b.vs && runs.back().first.ps == b.ps && runs.back().first.colorFmt == b.colorFmt && runs.back().first.depthFmt == b.depthFmt)
        {
            runs.back().second++;
            runs.back().first.fresh |= b.fresh;
            runs.back().first.draw = b.draw;
        }
        else runs.push_back({ b, 1 });
    }
    for (size_t i = runs.size(); i-- > 0 && shown < 60; shown++)
    {
        auto& [b, c] = runs[i];
        LogError("gpu:  f%llu #%u x%u %s vs %08llx ps %08llx p%u n%u m%u c%u/%u d%u bl%08X k%X x%u", (unsigned long long)b.frame, b.draw, c, b.fresh ? "NEW" : "   ",
                 (unsigned long long)(b.vs & 0xFFFFFFFF), (unsigned long long)(b.ps & 0xFFFFFFFF), b.prim, b.count, b.msaa, b.colorFmt, b.colorPitch, b.depthFmt, b.blend0 & 0xFFFFFF, b.colorMask & 15, b.memexports);
    }
}

void RendererDraw(uint32_t initiator, uint32_t indexBase, uint32_t indexSize, bool indexed)
{
    if (!r.ready) return;
    BeginFrame();
    reg::VGT_DRAW_INITIATOR di;
    di.value = initiator;
    auto mode = Reg<reg::RB_MODECONTROL>().edram_mode;
    if (mode == xenos::EdramMode::kCopy) { Resolve(); return; }
    if (mode != xenos::EdramMode::kColorDepth && mode != xenos::EdramMode::kDepthOnly) { r.skip[0]++; return; }

    uint32_t count = di.num_indices;
    if (!count) { r.skip[1]++; return; }
    VkPrimitiveTopology topo;
    int gs = 0;
    switch (di.prim_type)
    {
    case xenos::PrimitiveType::kPointList: topo = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
    case xenos::PrimitiveType::kLineList: topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
    case xenos::PrimitiveType::kLineStrip: topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
    case xenos::PrimitiveType::kTriangleList: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
    case xenos::PrimitiveType::kTriangleFan: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN; break;
    case xenos::PrimitiveType::kTriangleStrip: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
    case xenos::PrimitiveType::kRectangleList: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; gs = 1; break;
    case xenos::PrimitiveType::kQuadList: topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY; gs = 2; break;
    default:
        if (r.skipped++ < 10) LogWarn("renderer: unsupported primitive type %u", uint32_t(di.prim_type));
        r.skip[2]++;
        return;
    }
    // "<hash>=<hash>": draws with the first pixel shader use the second. Default: the masked-quad shader of the map images /
    // the Zombies title (its soft-edge mask reads the atlas UVs and dims the whole image) draws as plain text/quad.
    // BO3_PS_ALIAS=none turns it off.
    // (iOS only by default: that shader is the UI's text / glyph-atlas shader everywhere - a plain-quad replacement broke the titles and
    // labels on the other platforms; BO3_PS_ALIAS=<hash>=<hash> forces it anywhere)
    if (static const char* al = [] {
            const char* e = getenv("BO3_PS_ALIAS");
            if (e) return strcmp(e, "none") ? e : (const char*)nullptr;
#ifdef __APPLE__
            return "ae9078e3e7bcfcd4=f7cfb05d968b9513";
#else
            return "ae9078e3e7bcfcd4=f7cfb05d968b9513";   // (only its alpha-blended draws off Apple: see below)
#endif
        }(); al)
    {
        static uint64_t from = strtoull(al, nullptr, 16), to = strchr(al, '=') ? strtoull(strchr(al, '=') + 1, nullptr, 16) : 0;
#ifdef __APPLE__
        const bool blendOk = true;
#else
        // the dark band behind the Zombies title / map images is that shader's plain alpha-blended draw (blend 0x07060706); its
        // additive draws (0x01060106) are the glyphs and must keep their own shader
        static const bool anyBlend = getenv("BO3_PS_ALIAS") != nullptr;
        const bool blendOk = anyBlend || GpuReg(kBlendRegs[0]) == 0x07060706u;
#endif
        if (r.curPS == from && to && blendOk) r.curPS = to;
    }
    ShaderEntry* vs = GetShader(r.curVS);
    ShaderEntry* ps = GetShader(r.curPS);
    if (!vs || !ps)
    {
        // A draw that may only write memory (memexport: skinning of the characters, video decoding) - colour writes off, no depth / stencil test -
        // is never skipped for a shader that is still being translated: the vertices it exports feed the next draws, and a skipped one leaves
        // the zombies' vertices stale ("exploded") until the next frame that exports them. Like the memexport pipeline wait below.
        auto dc0 = Reg<reg::RB_DEPTHCONTROL>();
        const bool mayExport = (GpuReg(XE_GPU_REG_RB_COLOR_MASK) & 0xFFFF) == 0 && !dc0.z_enable && !dc0.stencil_enable;
        auto failed = [&](uint64_t h) { auto it = r.shaders.find(h); return it == r.shaders.end() || it->second->state.load() == 2; };
        if (mayExport && !failed(r.curVS) && !failed(r.curPS))
        {
            const auto t0 = std::chrono::steady_clock::now();
            while ((!vs || !ps) && std::chrono::steady_clock::now() - t0 < MemexportWaitCap() && !failed(r.curVS) && !failed(r.curPS))
            {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                vs = GetShader(r.curVS);
                ps = GetShader(r.curPS);
            }
        }
    }
    if (!vs || !ps) { r.skip[3]++; return; }

    auto surface = Reg<reg::RB_SURFACE_INFO>();
    uint32_t colorMask = GpuReg(XE_GPU_REG_RB_COLOR_MASK);
    auto depthCtl = Reg<reg::RB_DEPTHCONTROL>();
    // MSAA surfaces live in sample space (EDRAM stores samples): 2x doubles the height, 4x
    // both dimensions. Host RTs are single-sampled images of that sample grid, so a 4x clear
    // at half pitch and a 2x scene at full pitch hit the same image, like on hardware.
    const uint32_t msaa = uint32_t(surface.msaa_samples);
    float ssx, ssy;   // guest pixel -> host sample grid
    HostGrid(msaa, surface.surface_pitch, ssx, ssy);
    const float surfScale = SurfaceScale(surface.surface_pitch, msaa);
    const float shr = SceneShare(surface.surface_pitch);   // (1 except for the 3D scene's surfaces while the scene is drawn smaller)
    const uint32_t msx = msaa == 2 ? 2 : 1, msy = MsaaRows(msaa);   // host pixels per scaled pixel (MSAA samples)
    uint32_t pitch = uint32_t(R(float(surface.surface_pitch) * ssx));
    if (!pitch) { r.skip[4]++; return; }
    // Rows this draw can touch: the viewport bottom, limited by the scissor (both in guest
    // pixels, with the window offset) - the targets grow to that.
    uint32_t needRows;
    {
        auto vte0 = Reg<reg::PA_CL_VTE_CNTL>();
        auto sc0 = Reg<reg::PA_SU_SC_MODE_CNTL>();
        float woy = sc0.vtx_window_offset_enable ? float(Reg<reg::PA_SC_WINDOW_OFFSET>().window_y_offset) : 0.0f;
        float vpBottom = 1e9f;
        if (vte0.vport_y_scale_ena && vte0.vport_y_offset_ena)
            vpBottom = GpuRegF(XE_GPU_REG_PA_CL_VPORT_YOFFSET) + std::fabs(GpuRegF(XE_GPU_REG_PA_CL_VPORT_YSCALE)) + woy;
        auto stl0 = Reg<reg::PA_SC_WINDOW_SCISSOR_TL>();
        auto sbr0 = Reg<reg::PA_SC_WINDOW_SCISSOR_BR>();
        float scBottom = float(sbr0.br_y) + (stl0.window_offset_disable ? 0.0f : float(Reg<reg::PA_SC_WINDOW_OFFSET>().window_y_offset));
        float bottom = std::min(vpBottom, scBottom);
        if (!(bottom > 0.0f)) bottom = 1.0f;
        needRows = uint32_t(R((std::min(bottom, float(kRtHeight)) + 1.0f) * ssy));
    }
    PipelineDesc pd;
    memset(&pd, 0, sizeof(pd));   // compared bytewise (padding included)
    pd.vs = r.curVS;
    pd.ps = r.curPS;
    pd.gs = gs;
    pd.topologyClass = topo;
    HostRT* colors[4] = {};
    if (mode == xenos::EdramMode::kColorDepth)
        for (uint32_t i = 0; i < 4; i++)
        {
            uint32_t m = (colorMask >> (i * 4)) & 0xF;
            if (!m || !(ps->t.colorExports & (1u << i))) continue;
            reg::RB_COLOR_INFO ci;
            ci.value = GpuReg(kColorInfoRegs[i]);
            colors[i] = &GetRT(ci.color_base, pitch, uint32_t(ci.color_format), false, needRows);
            pd.color[i] = colors[i]->img.format;
            pd.blend[i] = GpuReg(kBlendRegs[i]);
            pd.writeMask[i] = m;
            pd.colorCount = i + 1;
        }
    HostRT* depth = nullptr;
    if (depthCtl.z_enable || depthCtl.stencil_enable)
    {
        auto dinfo = Reg<reg::RB_DEPTH_INFO>();
        depth = &GetRT(dinfo.depth_base, pitch, uint32_t(dinfo.depth_format), true, needRows);
        {
            uint64_t seq = ++r.drawSeq;
            depth->lastSeq = seq;
            for (uint32_t b = 0; b < 8; b++)
                if (needRows > uint32_t(R(b * 256 * ssy)) + 1) depth->bandSeq[b] = seq;
        }
        pd.depth = depth->img.format;
    }
    // EDRAM aliasing, depth -> colour: a depth write over the EDRAM tiles of a colour target wipes that target (the hardware has one memory for
    // both). BO3's UI text cache (a colour target at base 1164) is cleared exactly like that - a depth-only clear quad over its tiles - and
    // its text is drawn over the zeros; with separate images the old text and widgets of the previous screen stayed (the garbled GobbleGum
    // menu: "IES" of the ZOMBIES title, orange rings). BO3_NO_ALIAS_CLEAR=1 turns it off.
    if (static const bool noAliasClear = getenv("BO3_NO_ALIAS_CLEAR") != nullptr; !noAliasClear && depth && !pd.colorCount && depthCtl.z_write_enable && uint32_t(depthCtl.zfunc) == 7)
    {
        for (auto& [key, ct] : r.rts)
        {
            if (ct.depth || ct.base != depth->base || !ct.img.image) continue;
            EndPass(8);
            VkClearValue zero{};
            VkClearRect cr{ { { 0, 0 }, { ct.img.width, ct.img.height } }, 0, 1 };
            ClearRect(ct, cr, zero);
            static int logged = 0;
            if (logged++ < 4) Log("renderer: depth write over the tiles of colour target base %u: the colour target is cleared", ct.base);
        }
    }
    static const bool noMemexport = getenv("BO3_NO_MEMEXPORT") != nullptr;   // diagnostics
    if (!pd.colorCount && !depth && vs->t.memexports && !noMemexport)
        pd.discard = 1;   // the vertex shader only writes memory
    else if (!pd.colorCount && !depth)
    {
        if (r.skip[5]++ < 8)
            LogWarn("renderer: draw without targets: mode %u colorMask 0x%04X psExports 0x%X depthctl 0x%08X colorinfo0 0x%08X prim %u count %u",
                    uint32_t(mode), colorMask, ps->t.colorExports, depthCtl.value, GpuReg(XE_GPU_REG_RB_COLOR_INFO), uint32_t(di.prim_type), count);
        return;
    }
    // shadow maps (square, depth only): with shadows off their draws are not issued at all - the draw count, not the
    // vertex count, is what limits phone GPUs (about 3 us per draw on an Adreno 618)
    if (static const bool dbgDepthOnly = getenv("BO3_DBG_DEPTHONLY") != nullptr; dbgDepthOnly && !pd.colorCount && depth)
    {
        static std::set<std::pair<uint32_t, uint32_t>> seen;
        if (seen.insert({ depth->pitch, depth->height }).second) Log("depth-only draw target: pitch %u height %u format %u", depth->pitch, depth->height, depth->format);
    }
    // Shadows "off" (option value 2): their draws are not issued - about 12 of the 40 passes of a frame and the vertices of every caster again
    static const bool envSkipShadow = getenv("BO3_SKIP_SHADOW_DRAWS") != nullptr;
    if (const bool skipShadowDraws = g_shadowQuality == 2 || envSkipShadow; skipShadowDraws && !pd.colorCount && depth && !pd.discard)
    {
        auto tl = Reg<reg::PA_SC_WINDOW_SCISSOR_TL>(); auto br = Reg<reg::PA_SC_WINDOW_SCISSOR_BR>();
        int w = int(br.br_x) - int(tl.tl_x), h = int(br.br_y) - int(tl.tl_y);
        if (w >= 128 && w == h) { r.skip[10]++; return; }
    }
    // Effects "low" (BO3_EFFECTS=1): the blended draws that do not write depth (particles, smoke, glass, fog sheets) of a scene pass
    // are not issued - on a small GPU they are a big share of the draw count. Targets under 100 px (blits) and passes without depth stay.
    if (static const bool lowFx = getenv("BO3_EFFECTS") && atoi(getenv("BO3_EFFECTS")) == 1; lowFx && pd.colorCount && depth && !pd.discard && !depthCtl.z_write_enable)
    {
        reg::RB_BLENDCONTROL bc; bc.value = GpuReg(kBlendRegs[0]);
        bool opaqueB = bc.color_srcblend == xenos::BlendFactor::kOne && bc.color_destblend == xenos::BlendFactor::kZero;
        if (!opaqueB && count < 6000) { r.skip[11]++; return; }
    }
    // BO3_SKIP_RANGE_FILE=<path>: the same, with the range read again from that file every 15 frames ("lo-hi", e.g. to bisect which
    // draws make something on screen: write a range, look at the picture, narrow it)
    static const bool skipRangeOn = getenv("BO3_SKIP_RANGE") || getenv("BO3_SKIP_RANGE_FILE");   // (looked up once: the per-draw getenv was 5 % of the command thread)
    if (static const char* sr = getenv("BO3_SKIP_RANGE"); skipRangeOn)   // "from-to[,swapAfter]": skips the draws with that per-frame index
    {
        static uint64_t sw = ~0ull; static uint32_t idx = 0, lo = 0, hi = 0; static uint64_t after = 0;
        static bool init = false;
        if (!init) { init = true; unsigned a1 = 0, b1 = 0, c1 = 0; if (sr) sscanf(sr, "%u-%u,%u", &a1, &b1, &c1); lo = a1; hi = b1; after = c1; }
        if (static const char* srf = getenv("BO3_SKIP_RANGE_FILE"); srf && r.swapCount % 15 == 0 && r.swapCount != sw)
            if (FILE* rf = fopen(srf, "r")) { unsigned a1 = 0, b1 = 0; if (fscanf(rf, "%u-%u", &a1, &b1) == 2 && (lo != a1 || hi != b1)) { lo = a1; hi = b1; Log("skiprange: now draws %u-%u", lo, hi); } fclose(rf); }
        if (sw != r.swapCount) { if (after && r.swapCount % 600 == 0 && sw != ~0ull) Log("skiprange: %u draws in the last frame", idx); sw = r.swapCount; idx = 0; }
        uint32_t i = idx++;
        if (r.swapCount >= after && i >= lo && i < hi && !pd.discard) { r.skip[10]++; return; }
    }
    if (static const char* skipPs = getenv("BO3_SKIP_PS"); skipPs && !pd.discard)
    {
        char h[20]; snprintf(h, sizeof(h), "%016llx", (unsigned long long)r.curPS);
        if (strstr(skipPs, h)) { r.skip[10]++; return; }
    }
    if (static const char* skipVs = getenv("BO3_SKIP_VS"); skipVs && !pd.discard)
    {
        char h[20]; snprintf(h, sizeof(h), "%016llx", (unsigned long long)r.curVS);
        if (strstr(skipVs, h)) { r.skip[10]++; return; }
    }
    if (!g_vk.hasEds)
    {
        // (the same values the dynamic state calls below would set)
        auto sm = Reg<reg::PA_SU_SC_MODE_CNTL>();
        uint32_t cullv = (sm.cull_front ? VK_CULL_MODE_FRONT_BIT : 0) | (sm.cull_back ? VK_CULL_MODE_BACK_BIT : 0);
        pd.sCull = uint8_t(gs ? VK_CULL_MODE_NONE : cullv);
        pd.sFront = uint8_t(sm.face ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
        pd.sTopo = uint8_t(topo);
        pd.sDtest = depth && depthCtl.z_enable;
        pd.sDwrite = depth && depthCtl.z_enable && depthCtl.z_write_enable;
        pd.sDcmp = uint8_t(depthCtl.zfunc);
        pd.sStest = depth && depthCtl.stencil_enable;
        pd.sSop[0] = uint8_t(depthCtl.stencilfail); pd.sSop[1] = uint8_t(depthCtl.stencilzpass);
        pd.sSop[2] = uint8_t(depthCtl.stencilzfail); pd.sSop[3] = uint8_t(depthCtl.stencilfunc);
    }
    VkPipeline pipe = GetPipeline(pd);
    if (!pipe && (vs->t.memexports || ps->t.memexports))
    {
        // a draw that writes memory (memexport: BO3's video decoding, skinning) is never skipped -
        // its results feed later frames (a skipped one corrupts the video until its next key frame)
        auto t0 = std::chrono::steady_clock::now();
        while (!pipe && std::chrono::steady_clock::now() - t0 < MemexportWaitCap())
        {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            pipe = GetPipeline(pd);
            auto it = r.pipelines.find(std::string_view((const char*)&pd, sizeof(pd)));
            if (it != r.pipelines.end() && it->second->state.load() == 2) break;   // (failed)
        }
    }
    if (!pipe) { r.skip[6]++; return; }

    Frame& f = Cur();
    VkCommandBuffer cmd = f.cmd;

    // Textures first: binding them may need layout transitions, which cannot happen inside
    // a rendering pass.
    if (TimingMode() >= 2 && !r.inPass) TimingMarkRaw("between passes: before texture setup");
    VkDescriptorSet set1 = TextureCacheBuildSet(cmd, f.descPool, vs->t, ps->t, [] { EndPass(3); });
    if (TimingMode() >= 2 && !r.inPass) TimingMarkRaw("texture setup (uploads, untiling, transitions)");
    if (!set1) { r.skip[7]++; return; }

    // memexport hazards (see s_mxPend): end the pass before a draw that reads / overwrites exported data, or
    // that exports over data this pass has read
    static const bool mxEager = getenv("BO3_MX_DEFER") == nullptr;   // (off: measured no gain - the draw after an export almost always reads it)
    static const bool noMxEnv = getenv("BO3_NO_MEMEXPORT") != nullptr;
    const bool mxCompute = vs->t.memexports && (g_vk.storeFlags & 1) && vs->mxModule && !noMxEnv;
    const bool idx32 = di.index_size == xenos::IndexFormat::kInt32;
    MxRange mxEx[8];
    int mxExN = 0;
    bool mxExUnknown = false;
    if (!mxCompute && !mxEager && (s_mxPending || r.memexportDraws || vs->t.memexports))
    {
        MxRange rd[14];
        int rdN = 0;
        bool rdOver = false;
        auto addRd = [&](uint32_t lo, uint32_t hi) { if (rdN < 14) rd[rdN++] = { lo, hi }; else rdOver = true; };
        auto fetches = [&](const TranslatedShader& t) {
            for (uint32_t k = 0; k < t.vfUsedCount; k++)
            {
                const uint32_t p = t.vfUsed[k];
                uint32_t d0 = GpuReg(0x4800 + 2 * p), d1 = GpuReg(0x4800 + 2 * p + 1);
                if ((d0 & 3u) != 3u) continue;
                uint32_t base = (d0 & ~3u) & 0x1FFFFFFFu;
                addRd(base, base + ((d1 >> 2) & 0xFFFFFFu) * 4);
            }
            for (uint32_t tx = 0; tx < 32; tx++)
                if (t.texturesUsed & (1u << tx)) { uint32_t b = (GpuReg(0x4800 + tx * 6 + 1) & ~0xFFFu) & 0x1FFFFFFFu; addRd(b, b + (1u << 20)); }
        };
        fetches(vs->t);
        fetches(ps->t);
        if (indexed) addRd(indexBase & 0x1FFFFFFFu, (indexBase & 0x1FFFFFFFu) + count * (idx32 ? 4u : 2u));
        if (vs->t.memexports || ps->t.memexports)
        {
            auto streams = [&](const TranslatedShader& t, uint32_t constBase) {
                for (uint32_t k = 0; k < t.memexportConstCount; k++)
                {
                    uint32_t reg = 0x4000 + (constBase + t.memexportConsts[k]) * 4;
                    uint32_t d0 = GpuReg(reg), d1 = GpuReg(reg + 1), d3 = GpuReg(reg + 3);
                    if ((d0 >> 30) != 1 || d1 != 0x4B000000u) continue;
                    uint32_t base = (d0 & 0x3FFFFFFFu) << 2;
                    if (mxExN < 8) mxEx[mxExN++] = { base, base + (d3 & 0x7FFFFFu) * 16 }; else mxExUnknown = true;
                }
            };
            streams(vs->t, 0);
            streams(ps->t, 256);
            if (!mxExN) mxExUnknown = true;
        }
        bool need = mxExUnknown;
        if (s_mxPending)
        {
            if (rdOver) need = true;
            for (int i = 0; i < rdN && !need; i++) need = MxHit(s_mxPend, s_mxPendN, rd[i].lo, rd[i].hi);
            for (int i = 0; i < mxExN && !need; i++) need = MxHit(s_mxPend, s_mxPendN, mxEx[i].lo, mxEx[i].hi);
        }
        if (!need && mxExN)
        {
            if (s_mxReadOverflow) need = true;
            for (int i = 0; i < mxExN && !need; i++) need = MxHit(s_mxReads, s_mxReadN, mxEx[i].lo, mxEx[i].hi);
        }
        if (need) EndPass(6);
        // this draw's reads, for the exports that follow in this pass
        for (int i = 0; i < rdN; i++) { if (s_mxReadN < 64) s_mxReads[s_mxReadN++] = rd[i]; else s_mxReadOverflow = true; }
        if (rdOver) s_mxReadOverflow = true;
    }

    VkImage wantColor[4] = {};
    for (uint32_t i = 0; i < 4; i++) wantColor[i] = colors[i] ? colors[i]->img.image : VK_NULL_HANDLE;
    VkImage wantDepth = depth ? depth->img.image : VK_NULL_HANDLE;
    // the pass covers the rows its draws use (not the whole 2048-row surface: tilers load and store all of
    // the render area each pass); a draw reaching further starts a taller one
    static const bool fullArea = getenv("BO3_FULL_PASS_AREA") != nullptr;
    const bool hasTargets = pd.colorCount || depth;
    if (!r.inPass || !FastEq(wantColor, r.passColor, sizeof(wantColor)) || wantDepth != r.passDepth ||
        (hasTargets && !fullArea && needRows > r.passHeight))
    {
        EndPass(r.inPass && FastEq(wantColor, r.passColor, sizeof(wantColor)) && wantDepth == r.passDepth ? 5 : 4);
        VkRenderingAttachmentInfo ca[4] = {};
        uint32_t w = UINT32_MAX, h = kRtHeight * 16;
        for (uint32_t i = 0; i < pd.colorCount; i++)
        {
            ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            if (!colors[i]) continue;
            VkTransition(cmd, colors[i]->img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            ca[i].imageView = colors[i]->img.view;
            ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            w = std::min(w, colors[i]->img.width);
            h = std::min(h, colors[i]->img.height);
        }
        VkRenderingAttachmentInfo da{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        if (depth)
        {
            VkTransition(cmd, depth->img, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            da.imageView = depth->img.view;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            w = std::min(w, depth->img.width);
            h = std::min(h, depth->img.height);
        }
        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        if (w == UINT32_MAX) { w = std::max(pitch, 1u); h = uint32_t(R(kRtHeight * g_scale)); }   // no attachments (memexport)
        else if (!fullArea) h = std::min(h, std::max<uint32_t>((needRows + 63) & ~63u, 64));
        ri.renderArea = { { 0, 0 }, { w, h } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = pd.colorCount;
        ri.pColorAttachments = ca;
        ri.pDepthAttachment = depth ? &da : nullptr;
        ri.pStencilAttachment = depth ? &da : nullptr;
        if (TimingMode() >= 2) TimingMarkRaw("between passes (copies, waits for the CPU)");
        // Android: on (BO3_EAGER_PASS=1 turns it off); desktops: BO3_LAZY_PASS=1
#ifdef __ANDROID__
        static const bool eagerBegin = getenv("BO3_EAGER_PASS") != nullptr;
#else
        static const bool eagerBegin = getenv("BO3_LAZY_PASS") == nullptr;
#endif
        if (g_vk.hasDynRendering && !eagerBegin)
        {
            r.pendRi = ri;
            memcpy(r.pendCa, ca, sizeof(ca));
            r.pendDa = r.pendSa = da;
            r.passPending = true;
            r.pendClear = false;
        }
        else if (g_vk.hasDynRendering) vkCmdBeginRendering(cmd, &ri);
        else BeginRenderPassFallback(cmd, colors, pd.colorCount, depth, w, h);
        r.passCount++;
        r.inPass = true;
        memcpy(r.passColor, wantColor, sizeof(wantColor));
        r.passDepth = wantDepth;
        r.passWidth = w;
        r.passHeight = h;
        r.passMsaa = msaa;
    }

    // Uniforms: the big constant blocks only change when the CP writes constant registers;
    // the per-draw values go in push constants.
    static StageBlock vb, pb;
    static uint64_t blocksGen = ~0ull, blocksFrame = ~0ull;
    static uint32_t vOffCached = UINT32_MAX, pOffCached = UINT32_MAX;
    DrawConsts vdc{}, pdc{};
    auto vte = Reg<reg::PA_CL_VTE_CNTL>();
    float W = float(r.passWidth), H = float(r.passHeight);
    float xs = vte.vport_x_scale_ena ? GpuRegF(XE_GPU_REG_PA_CL_VPORT_XSCALE) : 1.0f;
    float xo = vte.vport_x_offset_ena ? GpuRegF(XE_GPU_REG_PA_CL_VPORT_XOFFSET) : 0.0f;
    float ys = vte.vport_y_scale_ena ? GpuRegF(XE_GPU_REG_PA_CL_VPORT_YSCALE) : 1.0f;
    float yo = vte.vport_y_offset_ena ? GpuRegF(XE_GPU_REG_PA_CL_VPORT_YOFFSET) : 0.0f;
    float zs = vte.vport_z_scale_ena ? GpuRegF(XE_GPU_REG_PA_CL_VPORT_ZSCALE) : 1.0f;
    float zo = vte.vport_z_offset_ena ? GpuRegF(XE_GPU_REG_PA_CL_VPORT_ZOFFSET) : 0.0f;
    auto scMode = Reg<reg::PA_SU_SC_MODE_CNTL>();
    float wx = 0, wy = 0;
    if (scMode.vtx_window_offset_enable)
    {
        auto wo = Reg<reg::PA_SC_WINDOW_OFFSET>();
        wx = float(wo.window_x_offset);
        wy = float(wo.window_y_offset);
    }
    float ndcS[4] = { xs * 2.0f * ssx / W, ys * 2.0f * ssy / H, zs, 0 };
    float ndcO[4] = { (xo + wx) * 2.0f * ssx / W - 1.0f, (yo + wy) * 2.0f * ssy / H - 1.0f, zo, 0 };
    memcpy(vdc.ndcScale, ndcS, 16);
    memcpy(vdc.ndcOffset, ndcO, 16);
    memcpy(pdc.ndcScale, ndcS, 16);
    memcpy(pdc.ndcOffset, ndcO, 16);
    // Indexed draws: the indices are copied (byte-swapped) into a host index buffer and drawn
    // with vkCmdDrawIndexed, so the GPU's post-transform cache reuses shaded vertices (BO3
    // meshes reuse each vertex ~2-3 times). The vertex shader's own index fetch from guest
    // memory remains for geometry-shader primitives and when the ring is full.
    int64_t hostFirstIndex = -1;
    // Default on Android only: there the GPU is the limit; desktops are bound by this (CP)
    // thread, which the copy slows down (185 -> 165 fps measured). BO3_HOST_INDEX=1 / BO3_GUEST_INDEX=1.
#ifdef __ANDROID__
    static const bool hostIndex = !getenv("BO3_GUEST_INDEX");
#else
    static const bool hostIndex = getenv("BO3_HOST_INDEX") != nullptr;
#endif
    // (memexport as a compute shader reads the guest indices itself: no host index buffer)
    VkBuffer hostIndexBuf = VK_NULL_HANDLE;   // the buffer hostFirstIndex points into
    if (indexed && gs == 0 && hostIndex && !mxCompute)
    {
        Frame& fr = Cur();
        const uint32_t isz = idx32 ? 4u : 2u, e = indexSize >> 30;
        const uint32_t phys = indexBase & 0x1FFFFFFF;
        const uint8_t* src = g_base + 0xA0000000ull;
        auto swapE = [](uint32_t v, uint32_t en) {
            if (en == 1) return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
            if (en == 2) return __builtin_bswap32(v);
            if (en == 3) return (v << 16) | (v >> 16);
            return v;
        };
        auto word = [&](uint32_t byteAddr) { uint32_t w; memcpy(&w, src + ((byteAddr & ~3u) & 0x1FFFFFFFu), 4); return swapE(w, e); };
        // the conversion of this draw's indices into dst (count entries)
        auto convert = [&](uint8_t* dst) {
            if (idx32)
            {
                uint32_t* d = (uint32_t*)dst;
                if (e == 2 && !(phys & 3))
                    CopyBswap32(d, (const uint32_t*)(src + phys), count);
                else
                    for (uint32_t i = 0; i < count; i++) d[i] = word(phys + i * 4);
            }
            else
            {
                uint16_t* d = (uint16_t*)dst;
                if (e == 1 && !(phys & 1))
                    CopyBswap16(d, (const uint16_t*)(src + phys), count);   // 8-in-16: plain 16-bit byte swap
                else
                    for (uint32_t i = 0; i < count; i++)
                    {
                        uint32_t a = phys + i * 2, w = word(a);
                        d[i] = uint16_t((a & 2u) ? (w >> 16) : (w & 0xFFFFu));
                    }
            }
        };
        static const bool noIdxCache = getenv("BO3_NO_INDEX_CACHE") != nullptr;
        const uint32_t bytes = count * isz;
        bool done = false;
        if (!noIdxCache && bytes <= kIdxSlabSize / 4)
        {
            if (!s_idxSlab[0].buf.mapped)
                for (auto& sl : s_idxSlab) sl.buf = VkCreateBuffer(kIdxSlabSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, true);
            IdxSlab* sl = &s_idxSlab[s_idxCur];
            const uint64_t key = uint64_t(phys) | (uint64_t(count) << 29) | (uint64_t(idx32) << 53) | (uint64_t(e) << 54) | (1ull << 62);   // (never 0)
            IdxEntry* ent = sl->Find(key);
            if (ent && WatchCheckAndArm(phys, bytes, ent->stamp))
            {
                hostFirstIndex = ent->offset / isz;   // unchanged since converted: nothing to copy
                hostIndexBuf = sl->buf.buffer;
                sl->lastUse = r.swapCount;
                s_idxHits++;
                done = true;
            }
            else
            {
                uint32_t off0 = (sl->head + 3u) & ~3u;
                if (off0 + bytes > kIdxSlabSize || (!ent && sl->Full()))
                {
                    // retire this slab for the other, if that one has been idle long enough
                    IdxSlab& other = s_idxSlab[1 - s_idxCur];
                    if (r.swapCount > other.lastUse + 4)
                    {
                        s_idxCur = 1 - s_idxCur;
                        other.Reset();
                        sl = &other;
                        ent = nullptr;
                        off0 = 0;
                    }
                    else off0 = UINT32_MAX;   // (no room: this draw takes the frame ring)
                }
                if (off0 != UINT32_MAX)
                {
                    if (!ent) { ent = sl->Insert(key); ent->stamp = 0; }
                    WatchCheckAndArm(phys, bytes, ent->stamp);   // (armed before the copy reads: later writes are noticed)
                    convert((uint8_t*)sl->buf.mapped + off0);
                    ent->offset = off0;
                    sl->head = off0 + bytes;
                    sl->lastUse = r.swapCount;
                    hostFirstIndex = off0 / isz;
                    hostIndexBuf = sl->buf.buffer;
                    s_idxMisses++;
                    done = true;
                }
                else
                {
                    s_idxFallbacks++;
                    // (a stale entry's stamp may have moved on without a new conversion: make it never match)
                    if (ent) ent->stamp = 0;
                }
            }
        }
        if (!done)
        {
            uint32_t off0 = (fr.indexOffset + 3u) & ~3u;
            if (fr.indexRing.mapped && off0 + bytes <= kIndexRingSize)
            {
                convert((uint8_t*)fr.indexRing.mapped + off0);
                fr.indexOffset = off0 + bytes;
                hostFirstIndex = off0 / isz;
                hostIndexBuf = fr.indexRing.buffer;
            }
        }
    }
    vdc.drawInfo[0] = 0;   // (index base: vkCmdDraw firstInstance)
    vdc.drawInfo[1] = hostFirstIndex >= 0 ? 0u : (indexed ? 1u : 0u) | (idx32 ? 2u : 0u);
    vdc.drawInfo[2] = indexSize >> 30;
    vdc.drawInfo[3] = hostFirstIndex >= 0 ? 0u : GpuReg(XE_GPU_REG_VGT_INDX_OFFSET);
    auto prog = Reg<reg::SQ_PROGRAM_CNTL>();
    auto misc = Reg<reg::SQ_CONTEXT_MISC>();
    auto cc = Reg<reg::RB_COLORCONTROL>();
    pdc.psInfo[0] = prog.param_gen ? misc.param_gen_pos : 0xFF;
    pdc.psInfo[1] = cc.alpha_test_enable ? (8u | uint32_t(cc.alpha_func)) : 0u;
    pdc.psInfo[2] = GpuReg(XE_GPU_REG_RB_ALPHA_REF);
    pdc.psInfo[3] = msx | (msy << 4) | (uint32_t(R(surfScale * shr * 60)) << 8);   // (scale x 60 in bits 8..15)   // MSAA sample grid + resolution scale (param_gen position is in guest pixels)
    memcpy(vdc.psInfo, pdc.psInfo, 16);
    memcpy(pdc.drawInfo, vdc.drawInfo, 16);
    // Constant blocks: refresh only the 16-register chunks the CP changed (all of them when a
    // new command buffer starts - the uniform ring is per frame). A stage's block is uploaded
    // again only when a constant group its shader reads (or a fetch/bool/loop constant) changed,
    // and only those groups are written.
    static const bool noConstCache = getenv("BO3_DBG_NO_CONSTCACHE") != nullptr;
    static uint64_t vValid = 0, pValid = 0;   // float constant groups current in the cached blocks
    static uint64_t vFetch = 0, pFetch = 0;   // fetch constant uvec4s current in them
    static bool vMeta = false, pMeta = false; // bool / loop constants current in them
    {
        bool full = noConstCache || blocksFrame != g_frameSerial || vOffCached == UINT32_MAX || pOffCached == UINT32_MAX;
        const uint32_t* mmio = GpuRegsRaw();
        if (full)
        {
            FillCommon(vb, 0);
            FillCommon(pb, 256);
            vValid = pValid = 0;
            vFetch = pFetch = 0;
            vMeta = pMeta = false;
        }
        else if (g_gpuConstDirty[0] | g_gpuConstDirty[1] | g_gpuConstDirty[2])
        {
            for (uint32_t w = 0; w < 3; w++)
                for (uint64_t bits = g_gpuConstDirty[w]; bits; bits &= bits - 1)
                {
                    uint32_t chunk = w * 64 + uint32_t(__builtin_ctzll(bits));
                    uint32_t reg = 0x4000 + chunk * 16;
                    auto copy16 = [&](uint32_t* dst, uint32_t n) { for (uint32_t i = 0; i < n; i++) dst[i] = __builtin_bswap32(mmio[reg + i]); };
                    if (reg < 0x4400) { copy16(reinterpret_cast<uint32_t*>(vb.c) + (reg - 0x4000), 16); vValid &= ~(1ull << ((reg - 0x4000) >> 4)); }
                    else if (reg < 0x4800) { copy16(reinterpret_cast<uint32_t*>(pb.c) + (reg - 0x4400), 16); pValid &= ~(1ull << ((reg - 0x4400) >> 4)); }
                    else if (reg < 0x48C0)
                    {
                        copy16(vb.fetch + (reg - 0x4800), 16);
                        memcpy(pb.fetch + (reg - 0x4800), vb.fetch + (reg - 0x4800), 64);
                        uint64_t stale = 0xFull << ((reg - 0x4800) >> 2);   // 16 registers = 4 uvec4s
                        vFetch &= ~stale; pFetch &= ~stale;
                    }
                    else if (reg >= 0x4900 && reg < 0x4930)
                    {
                        // bool (0x4900..0x4907) + loop (0x4908..0x4927) constants
                        for (uint32_t i = 0; i < 16; i++)
                        {
                            uint32_t rr = reg + i;
                            uint32_t v = __builtin_bswap32(mmio[rr]);
                            if (rr < 0x4908) vb.boolc[rr - 0x4900] = pb.boolc[rr - 0x4900] = v;
                            else if (rr < 0x4928) vb.loopc[rr - 0x4908] = pb.loopc[rr - 0x4908] = v;
                        }
                        vMeta = pMeta = false;
                    }
                }
        }
        g_gpuConstDirty[0] = g_gpuConstDirty[1] = g_gpuConstDirty[2] = 0;
        const bool oldMask = AbOld("constmask");
        uint64_t vNeed = oldMask ? ~0ull : vs->t.constChunks, pNeed = oldMask ? ~0ull : ps->t.constChunks;
        uint64_t vfNeed = oldMask ? ~0ull : vs->t.fetchVec4, pfNeed = oldMask ? ~0ull : ps->t.fetchVec4;
        if (!vMeta || (vNeed & ~vValid) || (vfNeed & ~vFetch))
        {
            vOffCached = PushStageBlock(vb, vNeed, vfNeed);
            bool ok = vOffCached != UINT32_MAX;
            vValid = ok ? vNeed : 0; vFetch = ok ? vfNeed : 0; vMeta = ok;
        }
        if (!pMeta || (pNeed & ~pValid) || (pfNeed & ~pFetch))
        {
            pOffCached = PushStageBlock(pb, pNeed, pfNeed);
            bool ok = pOffCached != UINT32_MAX;
            pValid = ok ? pNeed : 0; pFetch = ok ? pfNeed : 0; pMeta = ok;
        }
        blocksGen = g_gpuConstGen;
        blocksFrame = g_frameSerial;
    }
    uint32_t vOff = vOffCached, pOff = pOffCached;
    if (vOff == UINT32_MAX || pOff == UINT32_MAX) { r.skip[8]++; return; }

    TimingMark("draw setup (texture uploads, transitions, pass begin)");
    // Bound state / dynamic state persist within a command buffer: only record what changed.
    struct DynState
    {
        VkPipeline pipe; VkDescriptorSet set0, set1; uint32_t dyn[2];
        DrawConsts pcs[2];
        VkViewport vp; VkRect2D sc; float bc[4];
        uint32_t cull, front, topo, dtest, dwrite, dcmp, stest;
        float bias[2];
        uint32_t sop[4], smask, swmask, sref;
        uint32_t vrs;
    };
    static DynState last;
    static VkCommandBuffer lastCmd = VK_NULL_HANDLE;
    static const bool noDynCache = getenv("BO3_NO_DYNCACHE") != nullptr;   // diagnostics
    if (lastCmd != cmd || noDynCache || g_computeDispatched) { memset(&last, 0xFF, sizeof(last)); lastCmd = cmd; g_computeDispatched = false; }
    DynState cur;   // (every field is assigned below)
    cur.pipe = pipe;
    cur.vrs = 0;
    if (cur.pipe != last.pipe)
    {
        r.stateChanges[0]++, vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        // Some Mali drivers (r41p0 on a Mali-G57) do not keep the dynamic state (depth / stencil tests, culling, viewport...) across a pipeline
        // bind, and a map was not drawn: on Mali everything is set again after each bind (BO3_STATE_AFTER_BIND=0|1 forces it either way)
        static const bool reapply = getenv("BO3_STATE_AFTER_BIND") ? atoi(getenv("BO3_STATE_AFTER_BIND")) != 0 : g_vk.props.vendorID == 0x13B5;
        if (reapply) memset(&last, 0xFF, sizeof(last));
    }
    {
        if (g_constRing) { vdc.drawInfo[0] = vOff / 16; pdc.drawInfo[0] = pOff / 16; }
        cur.pcs[0] = vdc; cur.pcs[1] = pdc;
        if (g_frameLog) Log("frame:   push ndcScale %g %g ndcOffset %g %g psInfo %u %u %u %u", cur.pcs[0].ndcScale[0], cur.pcs[0].ndcScale[1], cur.pcs[0].ndcOffset[0], cur.pcs[0].ndcOffset[1], cur.pcs[1].psInfo[0], cur.pcs[1].psInfo[1], cur.pcs[1].psInfo[2], cur.pcs[1].psInfo[3]);
        if (!FastEq(cur.pcs, last.pcs, sizeof(cur.pcs)) || cur.pipe != last.pipe)
            r.stateChanges[1]++, vkCmdPushConstants(cmd, r.pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(cur.pcs), cur.pcs);
    }
    cur.set0 = f.set0; cur.dyn[0] = g_constRing ? 0 : vOff; cur.dyn[1] = g_constRing ? 0 : pOff; cur.set1 = set1;
    static const bool dbgNoDyn = getenv("BO3_DBG_NO_DYNBIND") != nullptr;   // (diagnostics: constants descriptor offsets bound once per pass - what the per-draw rebinding costs)
    if (cur.set0 != last.set0 || ((cur.dyn[0] != last.dyn[0] || cur.dyn[1] != last.dyn[1]) && !(dbgNoDyn && g_ab && !vs->t.memexports && !ps->t.memexports)))
        r.stateChanges[2]++, vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.pipelineLayout, 0, 1, &f.set0, g_constRing == 2 ? 0 : 2, cur.dyn);
    static const bool dbgNoSet1 = getenv("BO3_DBG_NO_SET1") != nullptr;   // (diagnostics, with BO3_DBG_TINY_COUNT: texture set rebinding cost)
    if ((cur.set1 != last.set1 && !(dbgNoSet1 && g_ab)) || cur.set0 != last.set0)
        r.stateChanges[3]++, vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.pipelineLayout, 1, 1, &set1, 0, nullptr);

    cur.vp = { 0, 0, shr < 1.0f ? std::floor(W * shr) : W, shr < 1.0f ? std::floor(H * shr) : H, 0.0f, 1.0f };
    if (memcmp(&cur.vp, &last.vp, sizeof(cur.vp))) r.stateChanges[4]++, vkCmdSetViewport(cmd, 0, 1, &cur.vp);
    auto stl = Reg<reg::PA_SC_WINDOW_SCISSOR_TL>();
    auto sbr = Reg<reg::PA_SC_WINDOW_SCISSOR_BR>();
    int sx0 = stl.tl_x, sy0 = stl.tl_y, sx1 = sbr.br_x, sy1 = sbr.br_y;
    if (!stl.window_offset_disable)
    {
        auto wo = Reg<reg::PA_SC_WINDOW_OFFSET>();
        sx0 += wo.window_x_offset; sx1 += wo.window_x_offset; sy0 += wo.window_y_offset; sy1 += wo.window_y_offset;
    }
    sx0 = R(sx0 * ssx); sx1 = R(sx1 * ssx); sy0 = R(sy0 * ssy); sy1 = R(sy1 * ssy);
    if (shr < 1.0f) { sx0 = int(std::floor(sx0 * shr)); sx1 = int(std::ceil(sx1 * shr)); sy0 = int(std::floor(sy0 * shr)); sy1 = int(std::ceil(sy1 * shr)); }
    const int limW = shr < 1.0f ? int(cur.vp.width) : int(W), limH = shr < 1.0f ? int(cur.vp.height) : int(H);
    sx0 = std::clamp(sx0, 0, limW); sx1 = std::clamp(sx1, 0, limW);
    sy0 = std::clamp(sy0, 0, limH); sy1 = std::clamp(sy1, 0, limH);
    if (sx1 <= sx0 || sy1 <= sy0) { r.skip[9]++; last = cur; last.sc = { { -1, -1 }, { 0, 0 } }; memset(&last.bc, 0xFF, sizeof(DynState) - offsetof(DynState, bc)); return; }
    cur.sc = { { sx0, sy0 }, { uint32_t(sx1 - sx0), uint32_t(sy1 - sy0) } };
    static const bool tinyScissor = getenv("BO3_DBG_TINY_SCISSOR") != nullptr;   // (diagnostics: no pixel work - what the vertices and passes cost alone)
    if (tinyScissor) cur.sc = { { 0, 0 }, { 1, 1 } };
    // diagnostics: 1x1 scissor on big targets - vertex work stays, pixel work goes (cost split)
    if (static const bool tiny = getenv("BO3_DBG_TINY_SCISSOR") != nullptr; tiny && W >= 256) cur.sc.extent = { 1, 1 };
    if (memcmp(&cur.sc, &last.sc, sizeof(cur.sc))) r.stateChanges[5]++, vkCmdSetScissor(cmd, 0, 1, &cur.sc);
    cur.bc[0] = GpuRegF(XE_GPU_REG_RB_BLEND_RED); cur.bc[1] = GpuRegF(XE_GPU_REG_RB_BLEND_GREEN);
    cur.bc[2] = GpuRegF(XE_GPU_REG_RB_BLEND_BLUE); cur.bc[3] = GpuRegF(XE_GPU_REG_RB_BLEND_ALPHA);
    if (memcmp(cur.bc, last.bc, sizeof(cur.bc))) r.stateChanges[6]++, vkCmdSetBlendConstants(cmd, cur.bc);
    VkCullModeFlags cull = (scMode.cull_front ? VK_CULL_MODE_FRONT_BIT : 0) | (scMode.cull_back ? VK_CULL_MODE_BACK_BIT : 0);
    if (gs) cull = VK_CULL_MODE_NONE;
    cur.cull = cull;
    if (cur.cull != last.cull && g_vk.hasEds) r.stateChanges[7]++, vkCmdSetCullMode(cmd, cull);
    cur.front = scMode.face ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    if (cur.front != last.front && g_vk.hasEds) r.stateChanges[8]++, vkCmdSetFrontFace(cmd, VkFrontFace(cur.front));
    cur.topo = topo;
    if (cur.topo != last.topo && g_vk.hasEds) r.stateChanges[9]++, vkCmdSetPrimitiveTopology(cmd, topo);
    cur.dtest = depth && depthCtl.z_enable;
    if (cur.dtest != last.dtest && g_vk.hasEds) r.stateChanges[10]++, vkCmdSetDepthTestEnable(cmd, cur.dtest);
    cur.dwrite = depth && depthCtl.z_enable && depthCtl.z_write_enable;
    if (cur.dwrite != last.dwrite && g_vk.hasEds) r.stateChanges[11]++, vkCmdSetDepthWriteEnable(cmd, cur.dwrite);
    cur.dcmp = uint32_t(depthCtl.zfunc);
    if (cur.dcmp != last.dcmp && g_vk.hasEds) r.stateChanges[12]++, vkCmdSetDepthCompareOp(cmd, VkCompareOp(cur.dcmp));
    cur.stest = depth && depthCtl.stencil_enable;
    if (cur.stest != last.stest && g_vk.hasEds) r.stateChanges[13]++, vkCmdSetStencilTestEnable(cmd, cur.stest);
    {
        // Polygon offset (shadow maps): Xenos constant offset is a depth fraction (host D24:
        // x 2^24), the slope scale is in 1/16 subpixel units (Xenia's conversion).
        float scale = 0, offset = 0;
        if (!gs && scMode.poly_offset_front_enable) { scale = GpuRegF(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE); offset = GpuRegF(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET); }
        else if (!gs && scMode.poly_offset_back_enable) { scale = GpuRegF(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_SCALE); offset = GpuRegF(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_OFFSET); }
        cur.bias[0] = offset * 16777216.0f; cur.bias[1] = scale * (1.0f / 16.0f);
        if (memcmp(cur.bias, last.bias, sizeof(cur.bias))) r.stateChanges[14]++, vkCmdSetDepthBias(cmd, cur.bias[0], 0.0f, cur.bias[1]);
        if (g_frameLog && (scale != 0 || offset != 0)) Log("frame:   poly offset scale %g offset %g", scale, offset);
    }
    auto srm = Reg<reg::RB_STENCILREFMASK>();
    cur.sop[0] = uint32_t(depthCtl.stencilfail); cur.sop[1] = uint32_t(depthCtl.stencilzpass);
    cur.sop[2] = uint32_t(depthCtl.stencilzfail); cur.sop[3] = uint32_t(depthCtl.stencilfunc);
    if (memcmp(cur.sop, last.sop, sizeof(cur.sop)) && g_vk.hasEds)
        r.stateChanges[15]++, vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, VkStencilOp(cur.sop[0]), VkStencilOp(cur.sop[1]), VkStencilOp(cur.sop[2]), VkCompareOp(cur.sop[3]));
    cur.smask = srm.stencilmask; cur.swmask = srm.stencilwritemask; cur.sref = srm.stencilref;
    if (cur.smask != last.smask) r.stateChanges[16]++, vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, cur.smask);
    if (cur.swmask != last.swmask) r.stateChanges[17]++, vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, cur.swmask);
    if (cur.sref != last.sref) r.stateChanges[18]++, vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, cur.sref);
    if (g_vk.hasVrs)
    {
        // MSAA surfaces live in sample space (one host pixel per sample): shade once per guest
        // (scaled) pixel like real MSAA - depth/stencil/coverage stay per sample.
        cur.vrs = msx | (msy << 8);
        if (cur.vrs != last.vrs)
        {
            VkExtent2D ext{ msx, msy };
            VkFragmentShadingRateCombinerOpKHR ops[2] = { VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR };
            r.stateChanges[19]++, g_vk.cmdSetFragmentShadingRate(cmd, &ext, ops);
        }
    }
    last = cur;
    if (WatchNeedsRequests())
    {
        // copy mode: what this draw reads from guest memory goes up first - its indices and, per vertex
        // fetch constant (type 3: address, size in dwords), the vertices it reads: the index range x the
        // shader's stride (the constants often span a whole heap of tens of MB). Fetches indexed by other
        // data (bone matrices) take the constant's whole range. GPUs that do not snoop the CPU caches:
        // the same ranges are cleaned from the CPU caches instead (only granules the CPU wrote, either way).
        uint32_t minIdx = 0, maxIdx = count ? count - 1 : 0;
        bool rangeKnown = !indexed;
        const uint32_t idxOffset = GpuReg(XE_GPU_REG_VGT_INDX_OFFSET);
        const uint32_t ib = indexBase & 0x1FFFFFFFu;
        if (indexed) WatchRequestUpload(ib, count * (idx32 ? 4u : 2u));
        // (indices as the vertex shader's fetchIndex reads them: 32-bit words in the index endian mode;
        // scanned only when a fetch constant's memory has CPU writes to send)
        auto scanIndices = [&] {
            rangeKnown = true;
            const uint32_t en = indexSize >> 30;
            auto swapE = [en](uint32_t v) {
                if (en == 1) return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
                if (en == 2) return __builtin_bswap32(v);
                if (en == 3) return (v << 16) | (v >> 16);
                return v;
            };
            const uint8_t* mem = g_base + 0xA0000000ull;
            minIdx = UINT32_MAX; maxIdx = 0;
            for (uint32_t i = 0; i < count; i++)
            {
                uint32_t byteAddr = ib + i * (idx32 ? 4u : 2u), w;
                memcpy(&w, mem + ((byteAddr & ~3u) & 0x1FFFFFFFu), 4);
                w = swapE(w);
                uint32_t v = idx32 ? w : ((byteAddr & 2u) ? (w >> 16) : (w & 0xFFFFu));
                if (v == (idx32 ? 0xFFFFFFFFu : 0xFFFFu)) continue;   // (primitive reset)
                minIdx = std::min(minIdx, v); maxIdx = std::max(maxIdx, v);
            }
            if (minIdx > maxIdx) minIdx = maxIdx = 0;
        };
        auto upFetch = [&](const TranslatedShader& t) {
            for (uint32_t k = 0; k < t.vfUsedCount; k++)
            {
                const uint32_t p = t.vfUsed[k];
                uint32_t d0 = GpuReg(0x4800 + 2 * p), d1 = GpuReg(0x4800 + 2 * p + 1);
                if ((d0 & 3u) != 3u) continue;
                uint32_t base = (d0 & ~3u) & 0x1FFFFFFFu, size = ((d1 >> 2) & 0xFFFFFFu) * 4;
                if (!WatchAnyDirty(base, size)) continue;   // (static geometry: nothing to send)
                if (!(t.vfFlags[p] & 2))
                {
                    if (!rangeKnown) scanIndices();
                    uint64_t lo = (uint64_t(minIdx + idxOffset) * t.vfStride[p] + t.vfMinOff[p]) * 4;
                    uint64_t hi = (uint64_t(maxIdx + idxOffset) * t.vfStride[p] + t.vfMaxEnd[p]) * 4;
                    if (lo >= size) continue;
                    hi = std::min<uint64_t>(hi, size);
                    WatchRequestUpload(base + uint32_t(lo), uint32_t(hi - lo));
                }
                else WatchRequestUpload(base, size);
            }
        };
        upFetch(vs->t);
        upFetch(ps->t);
    }
    // BO3's clear quads (D3D's Clear: one rect list of 3 window-space vertices, position + colour,
    // depth ALWAYS) become vkCmdClearAttachments - a fast clear (HTILE / DCC on AMD) instead of
    // shading every pixel: 9 per frame, ~0.75 ms on the 680M (the 1040x2048 shadow atlas, the scene).
    bool fastCleared = false;
    static const bool noFastClear = getenv("BO3_NO_FAST_CLEAR") != nullptr;
    if (!indexed && count == 3 && di.prim_type == xenos::PrimitiveType::kRectangleList)
    {
        s_clearCand++;
        static uint32_t logged = 0;
        static const bool passStats = getenv("BO3_PASS_STATS") != nullptr;
        if (passStats && r.swapCount > 30000 && r.swapCount % 600 == 0 && logged++ < 40)
            Log("rect draw: vs %016llx ps %016llx vte 0x%X alphatest %d bias %g %g depthctl 0x%08X colors %u depth %d",
                (unsigned long long)r.curVS, (unsigned long long)r.curPS, vte.value, int(Reg<reg::RB_COLORCONTROL>().alpha_test_enable),
                cur.bias[0], cur.bias[1], depthCtl.value, pd.colorCount, depth ? 1 : 0);
    }
    if (!noFastClear && r.curVS == 0x3ab766e338a19a76ull && r.curPS == 0x50c7e9595fc160b9ull && !indexed && count == 3 &&
        di.prim_type == xenos::PrimitiveType::kRectangleList && vte.value == 0x300 && !Reg<reg::RB_COLORCONTROL>().alpha_test_enable &&
        cur.bias[0] == 0 && cur.bias[1] == 0)
        fastCleared = FastClear(cmd, colors, depth, pd, depthCtl, wx, wy, ssx, ssy, cur.sc);
    if (!fastCleared) PassBegin(cmd);
    g_lastDrawVS = r.curVS; g_lastDrawPS = r.curPS; g_lastDrawInfo[0] = r.passWidth; g_lastDrawInfo[1] = r.passHeight; g_lastDrawInfo[2] = count; g_lastDrawInfo[3] = uint32_t(di.prim_type);
    g_lastDrawInfo[4] = pd.colorCount; g_lastDrawInfo[5] = depth ? 1 : 0; g_lastDrawInfo[6] = depthCtl.value; g_lastDrawInfo[7] = uint32_t(pd.color[0]); g_lastDrawInfo[8] = uint32_t(pd.depth); g_lastDrawInfo[9] = pd.blend[0]; g_lastDrawInfo[10] = pd.writeMask[0]; g_lastDrawInfo[11] = uint32_t(gs) | (uint32_t(pd.discard) << 8) | (uint32_t(hostFirstIndex >= 0) << 16);
    // Intel's Windows driver (igvk64 31.0.101.2111) crashes inside vkCmdDraw on this one point-list draw (1 run in 5
    // at the end-of-game transition: 320x192 colour-only pass): it is skipped there (BO3_INTEL_DRAW_SKIP=0 keeps it)
    static const bool intelSkip = g_vk.props.vendorID == 0x8086 && !(getenv("BO3_INTEL_DRAW_SKIP") && atoi(getenv("BO3_INTEL_DRAW_SKIP")) == 0);
    const bool skipDraw = intelSkip && r.curVS == 0x8e8b506a7e8690cbull && r.curPS == 0xdcf36030de9eb23dull &&
                          di.prim_type == xenos::PrimitiveType::kPointList && r.passWidth == 320 && r.passHeight == 192;
    if (fastCleared || skipDraw) {}
    else if (hostFirstIndex >= 0)
    {
        VkIndexType it = idx32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
        if (g_idxBound != int(it) || g_idxBoundBuf != hostIndexBuf)
        {
            vkCmdBindIndexBuffer(cmd, hostIndexBuf, 0, it);
            g_idxBound = int(it);
            g_idxBoundBuf = hostIndexBuf;
        }
        static const bool zeroDrawsAll = getenv("BO3_DBG_ZERO_DRAWS") != nullptr;   // (diagnostics: the per-draw fixed cost)
        static const bool tinyCount = getenv("BO3_DBG_TINY_COUNT") != nullptr;   // (diagnostics: every draw keeps its state but has 3 vertices - per-draw vs per-vertex cost)
        static const bool skipShadow = getenv("BO3_DBG_SKIP_SHADOW") != nullptr;   // (diagnostics: depth-only 200x200 passes draw nothing)
        const bool zeroDraws = zeroDrawsAll || (skipShadow && !r.passColor[0] && r.passWidth == 200 && r.passHeight == 200);
        vkCmdDrawIndexed(cmd, zeroDraws ? 0 : (tinyCount && g_ab ? std::min<uint32_t>(count, 3) : count), 1, uint32_t(hostFirstIndex), int32_t(GpuReg(XE_GPU_REG_VGT_INDX_OFFSET)), 0);
        if (static const bool dup = getenv("BO3_DBG_DUP_DRAWS") != nullptr; dup && g_ab && !zeroDraws) vkCmdDrawIndexed(cmd, tinyCount ? std::min<uint32_t>(count, 3) : count, 1, uint32_t(hostFirstIndex), int32_t(GpuReg(XE_GPU_REG_VGT_INDX_OFFSET)), 0);   // (diagnostics: the same draw twice - draw packet vs state flush cost)
    }
    else
    {
        // no geometry shaders: 6 host vertices per rectangle (3 guest) / quad (4 guest)
        uint32_t hostCount = !gs || g_vk.hasGs ? count : gs == 1 ? count / 3 * 6 : count / 4 * 6;
        static const bool zeroDrawsAll = getenv("BO3_DBG_ZERO_DRAWS") != nullptr;   // (diagnostics: the per-draw fixed cost)
        static const bool tinyCount = getenv("BO3_DBG_TINY_COUNT") != nullptr;   // (diagnostics: every draw keeps its state but has 3 vertices - per-draw vs per-vertex cost)
        static const bool skipShadow = getenv("BO3_DBG_SKIP_SHADOW") != nullptr;   // (diagnostics: depth-only 200x200 passes draw nothing)
        const bool zeroDraws = zeroDrawsAll || (skipShadow && !r.passColor[0] && r.passWidth == 200 && r.passHeight == 200);
        vkCmdDraw(cmd, zeroDraws ? 0 : (tinyCount && g_ab ? std::min<uint32_t>(hostCount, 3) : hostCount), 1, 0, indexed ? (indexBase & 0x1FFFFFFF) : 0);
        if (static const bool dup = getenv("BO3_DBG_DUP_DRAWS") != nullptr; dup && g_ab && !zeroDraws) vkCmdDraw(cmd, tinyCount ? std::min<uint32_t>(hostCount, 3) : hostCount, 1, 0, indexed ? (indexBase & 0x1FFFFFFF) : 0);
    }
    if (TimingMode() == 3)
    {
        // per draw (rough: pipelined), by pixel shader and target size
        char label[128];
        snprintf(label, sizeof(label), "ps %016llx vs %016llx v%s %ux%u", (unsigned long long)r.curPS, (unsigned long long)r.curVS, count >= 3000 ? "3000+" : count >= 600 ? "600+" : count >= 100 ? "100+" : "<100", r.passWidth, r.passHeight);
        TimingMarkRaw(label);
    }
    if (vs->t.memexports || ps->t.memexports)
    {
        // The texture cache's write tracking only sees CPU stores: report the exported range
        // (stream constant: base address >> 2, element count; up to 16 bytes per element).
        auto streams = [](const TranslatedShader& t, uint32_t constBase) {
            uint32_t found = 0;
            for (uint32_t k = 0; k < t.memexportConstCount; k++)
            {
                uint32_t reg = 0x4000 + (constBase + t.memexportConsts[k]) * 4;
                uint32_t d0 = GpuReg(reg), d1 = GpuReg(reg + 1), d3 = GpuReg(reg + 3);
                if ((d0 >> 30) != 1 || d1 != 0x4B000000u) continue;
                GpuWroteGuest((d0 & 0x3FFFFFFFu) << 2, (d3 & 0x7FFFFFu) * 16);
                found++;
            }
            return found;
        };
        uint32_t found = streams(vs->t, 0) + streams(ps->t, 256);
        if (!found)
        {
            static int n = 0;
            if (n++ < 10)
                LogWarn("renderer: memexport draw without a known stream constant (vs %016llx, %u candidates, ps %016llx, %u)",
                        (unsigned long long)r.curVS, vs->t.memexportConstCount, (unsigned long long)r.curPS, ps->t.memexportConstCount);
        }
    }
    if (vs->t.memexports)
    {
        // later draws/fetches may read what this one exported: deferred (see s_mxPend) unless the exported ranges are
        // unknown or this is the compute emulation (its dispatch cannot run inside the pass)
        const bool defer = !mxCompute && !mxEager && !mxExUnknown && mxExN > 0 && s_mxPendN + mxExN <= 16;
        if (defer)
        {
            for (int i = 0; i < mxExN; i++) s_mxPend[s_mxPendN++] = mxEx[i];
            s_mxPending = true;
        }
        else EndPass(6);
        if (mxCompute)
        {
            // GPUs without vertex-stage storage writes (some Mali / PowerVR drivers): the exports - dropped from the
            // graphics draw above - are done by the same vertex shader as a compute shader, one invocation per vertex
            if (!vs->mxPipe && vs->mxBg.load(std::memory_order_acquire) == 1)
            {
                // being built by a pipeline thread: wait for it (skipping the export would corrupt what reads it later)
                vs->mxWant.store(r.swapCount, std::memory_order_relaxed);
                auto tw = std::chrono::steady_clock::now();
                while (vs->mxBg.load(std::memory_order_acquire) == 1 && std::chrono::steady_clock::now() - tw < MemexportWaitCap())
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
            if (!vs->mxPipe && vs->mxBg.load(std::memory_order_acquire) == 2) vs->mxPipe = vs->mxPipeBg.load();
            if (!vs->mxPipe)
            {
                VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
                ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, vs->mxModule, "main", nullptr };
                ci.layout = r.pipelineLayout;
                if (vkCreateComputePipelines(g_vk.device, g_vk.pipelineCache, 1, &ci, nullptr, &vs->mxPipe) != VK_SUCCESS)
                {
                    vs->mxPipe = VK_NULL_HANDLE;
                    vs->mxModule = VK_NULL_HANDLE;
                    LogError("renderer: memexport compute pipeline failed (vs %016llx)", (unsigned long long)r.curVS);
                }
            }
            if (vs->mxPipe)
            {
                MemoryBarrierAll(cmd);
                DrawConsts mc = vdc;
                mc.psInfo[0] = indexed ? (indexBase & 0x1FFFFFFF) : 0;   // (index buffer address and vertex count for the compute shader)
                mc.psInfo[1] = count;
                mc.psInfo[2] = mc.psInfo[3] = 0;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vs->mxPipe);
                vkCmdPushConstants(cmd, r.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, &mc);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipelineLayout, 0, 1, &f.set0, g_constRing == 2 ? 0 : 2, cur.dyn);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipelineLayout, 1, 1, &set1, 0, nullptr);
                vkCmdDispatch(cmd, (count + 63) / 64, 1, 1);
                g_computeDispatched = true;
                static int mxLogged = 0;
                if (mxLogged++ < 3) Log("renderer: memexport as compute: vs %016llx, %u vertices", (unsigned long long)r.curVS, count);
            }
        }
        if (!defer) MemoryBarrierAll(cmd);
        r.memexportDraws++;
        r.guestWritesRecorded = true;
        static const bool mxLog = getenv("BO3_MEMEXPORT_LOG") != nullptr;
        if (mxLog && r.memexportDraws < 400)
        {
            uint32_t c0[4], c255[4];
            for (int k = 0; k < 4; k++) { c0[k] = GpuReg(0x4000 + k); c255[k] = GpuReg(0x4000 + 255 * 4 + k); }
            Log("memexport draw vs %016llx n %u prim %u: c0 %08X %08X %08X %08X (base 0x%08X idx %u fmt %u endian %u count %u) c255 %g %g %g %g",
                (unsigned long long)r.curVS, count, uint32_t(di.prim_type), c0[0], c0[1], c0[2], c0[3], (c0[0] & 0x3FFFFFFF) << 2,
                c0[1] & 0x7FFFFF, (c0[2] >> 8) & 63, c0[2] & 7, c0[3] & 0x7FFFFF, GpuRegF(0x4000 + 1020), GpuRegF(0x4000 + 1021),
                GpuRegF(0x4000 + 1022), GpuRegF(0x4000 + 1023));
        }
    }
    static uint32_t frameDraw = 0;
    static uint64_t frameDrawFrame = ~0ull;
    if (frameDrawFrame != r.swapCount) { frameDrawFrame = r.swapCount; frameDraw = 0; }
    frameDraw++;
    {
        // breadcrumbs for a lost device (RendererDumpBreadcrumbs): what was drawn last, and whether
        // this vertex/pixel shader pair and target setup had not been used before
        static uint64_t seenBits[4096];   // 256 Kbit: a hash of the combination (a rare false "seen" costs only the NEW mark)
        uint64_t key = r.curVS * 0x9E3779B97F4A7C15ull ^ r.curPS ^ (uint64_t(colors[0] ? colors[0]->format + 1 : 0) << 56) ^
                       (uint64_t(depth ? depth->format + 1 : 0) << 52) ^ (uint64_t(uint32_t(di.prim_type)) << 44) ^ (uint64_t(colorMask & 15) << 40) ^
                       (uint64_t(GpuReg(kBlendRegs[0]) & 0xFFFFFF) << 8);
        const uint32_t cn = s_crumbN.load(std::memory_order_relaxed);
        s_crumbN.store(cn + 1, std::memory_order_relaxed);   // (the recorder thread is the only writer: no locked add)
        Breadcrumb& b = s_crumbs[cn % kCrumbs];
        b = { r.swapCount, frameDraw, r.curVS, r.curPS, count, uint32_t(di.prim_type), uint32_t(surface.msaa_samples),
              colors[0] ? colors[0]->format : 99u, colors[0] ? colors[0]->pitch : 0u, depth ? depth->format : 99u, GpuReg(kBlendRegs[0]), colorMask,
              uint32_t(vs->t.memexports), [&] { uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> 46; uint64_t& w = seenBits[h >> 6]; uint64_t m = 1ull << (h & 63); bool fresh = !(w & m); w |= m; return fresh; }() };
    }
    if (g_frameLog)
    {
        // BO3_FRAME_DUMP_DRAWS=n,m,...: dump the bound colour (or depth) target after those draws
        static const std::vector<uint32_t> dumpDraws = [] {
            std::vector<uint32_t> v;
            const char* e = getenv("BO3_FRAME_DUMP_DRAWS");
            for (const char* p = e ? e : ""; *p;)
            {
                char* end;
                v.push_back(uint32_t(strtoul(p, &end, 10)));
                p = *end ? end + 1 : end;
            }
            return v;
        }();
        // BO3_FRAME_DUMP_BASE=n: also dump after every draw into the colour RT at EDRAM base n
        static const int dumpBase = getenv("BO3_FRAME_DUMP_BASE") ? atoi(getenv("BO3_FRAME_DUMP_BASE")) : -1;
        if (std::find(dumpDraws.begin(), dumpDraws.end(), frameDraw) != dumpDraws.end() ||
            (dumpBase >= 0 && colors[0] && int(colors[0]->base) == dumpBase))
        {
            EndPass();
            char tag[64];
            snprintf(tag, sizeof(tag), "draw%05u", frameDraw);
            HostRT* t = colors[0] ? colors[0] : depth;
            if (t) DumpImage(cmd, t->img, t->img.width, 1440, tag);
        }
        Log("frame:   #%u colorcontrol 0x%08X a2c %u alphatest %u", frameDraw, cc.value, uint32_t(cc.alpha_to_mask_enable), uint32_t(cc.alpha_test_enable));
        auto blend0 = GpuReg(kBlendRegs[0]);
        Log("frame:   msaa %u depthctl 0x%08X zfunc %u vte 0x%08X clip 0x%08X sc_mode 0x%08X vp scale %g %g %g off %g %g %g", uint32_t(surface.msaa_samples), depthCtl.value, uint32_t(depthCtl.zfunc), vte.value, GpuReg(XE_GPU_REG_PA_CL_CLIP_CNTL),
            scMode.value, xs, ys, zs, xo, yo, zo);
        Log("frame: draw vs %016llx ps %016llx prim %u n %u | color %s | depth %s ztest %u zwrite %u | blend0 0x%08X mask 0x%04X | pass %ux%u",
            (unsigned long long)r.curVS, (unsigned long long)r.curPS, uint32_t(di.prim_type), count,
            [&] { static char b[160]; b[0] = 0; for (int i = 0; i < 4; i++) if (colors[i]) { char t[40]; snprintf(t, 40, "[%d] base %u fmt %u p %u ", i, colors[i]->base, colors[i]->format, colors[i]->pitch); strcat(b, t); } return b; }(),
            depth ? (std::to_string(depth->base) + " fmt " + std::to_string(depth->format)).c_str() : "-", uint32_t(depthCtl.z_enable),
            uint32_t(depthCtl.z_write_enable), blend0, colorMask, r.passWidth, r.passHeight);
    }
    if (f.queries)
    {
        char label[96];
        snprintf(label, sizeof(label), "draw vs %016llx ps %016llx %ux%u", (unsigned long long)r.curVS, (unsigned long long)r.curPS,
                 r.passWidth, r.passHeight);
        TimingMark(label);
    }
    r.drawCount++;
    r.vertCount += count;
    g_vertTotal += count;
    if (static const long logFrame = getenv("BO3_DRAW_LOG") ? atol(getenv("BO3_DRAW_LOG")) : -1; logFrame >= 0 && r.swapCount >= uint64_t(logFrame) && r.swapCount < uint64_t(logFrame) + 2)
    {
        static uint64_t lsw = ~0ull; static uint32_t li = 0;
        if (lsw != r.swapCount) { lsw = r.swapCount; li = 0; Log("drawlog: ---- frame %llu", (unsigned long long)r.swapCount); }
        char tb[256]; int o = 0;
        for (uint32_t tx = 0; tx < 32 && o < 200; tx++)
            if (ps->t.texturesUsed & (1u << tx))
                o += snprintf(tb + o, sizeof(tb) - o, " t%u[%08X %08X %08X %08X]", tx, GpuReg(0x4800 + tx * 6), GpuReg(0x4800 + tx * 6 + 1), GpuReg(0x4800 + tx * 6 + 2), GpuReg(0x4800 + tx * 6 + 3));
        tb[o] = 0;
        auto fc = [](uint32_t k, uint32_t c) { uint32_t w = GpuReg(0x4000 + (256 + k) * 4 + c); float f; memcpy(&f, &w, 4); return f; };
        static const char* drawLogVtx = getenv("BO3_DRAW_LOG_VTX");   // (looked up once: this runs for every draw)
        if (drawLogVtx && r.curPS == strtoull(drawLogVtx, nullptr, 16) && vs->t.vfUsedCount)
        {
            const uint32_t p = vs->t.vfUsed[0];
            uint32_t d0 = GpuReg(0x4800 + 2 * p), d1 = GpuReg(0x4800 + 2 * p + 1);
            uint32_t base = (d0 & ~3u) & 0x1FFFFFFFu, nd = std::min<uint32_t>((d1 >> 2) & 0xFFFFFFu, 48);
            char vb[1200]; int vo = snprintf(vb, sizeof(vb), "vtx@%08X size %u:", base, (d1 >> 2) & 0xFFFFFFu);
            for (uint32_t k = 0; k < nd && vo < 1100; k++) { uint32_t w; memcpy(&w, g_base + 0xA0000000ull + base + k * 4, 4); w = __builtin_bswap32(w); float f; memcpy(&f, &w, 4); vo += snprintf(vb + vo, sizeof(vb) - vo, " %g", f); }
            Log("drawlog:   %s", vb);
        }
        Log("drawlog: #%u vs %016llx ps %016llx n=%u pass %ux%u col %u%s c254[%g %g %g %g] c255[%g %g %g %g]", li++, (unsigned long long)r.curVS, (unsigned long long)r.curPS, count, r.passWidth, r.passHeight, pd.colorCount, tb,
            fc(254,0), fc(254,1), fc(254,2), fc(254,3), fc(255,0), fc(255,1), fc(255,2), fc(255,3));
    }
    if (static const bool drawStats = getenv("BO3_DRAW_STATS") != nullptr; drawStats)
    {
        static std::map<std::pair<uint64_t, uint64_t>, std::pair<uint64_t, uint64_t>> acc;   // (vs, ps) -> draws, vertices
        static std::map<uint32_t, uint64_t> sizes;
        static uint64_t frames = 0, lastSwap = 0;
        auto& e = acc[{ r.curVS, r.curPS }]; e.first++; e.second += count;
        sizes[count < 64 ? 0 : count < 256 ? 1 : count < 1024 ? 2 : count < 4096 ? 3 : count < 16384 ? 4 : 5] += count;
        if (r.swapCount / 120 != lastSwap)
        {
            lastSwap = r.swapCount / 120;
            std::vector<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>> v;
            uint64_t tot = 0, draws = 0;
            for (auto& [k2, x] : acc) { v.push_back({ x.second, { x.first, k2.first ^ (k2.second * 31) } }); tot += x.second; draws += x.first; }
            std::sort(v.rbegin(), v.rend());
            Log("drawstats: %llu draws %llu vertices (%zu shader pairs); vertices by draw size <64:%.0f%% <256:%.0f%% <1k:%.0f%% <4k:%.0f%% <16k:%.0f%% bigger:%.0f%%",
                (unsigned long long)draws, (unsigned long long)tot, acc.size(), 100.0 * sizes[0] / std::max<uint64_t>(tot, 1), 100.0 * sizes[1] / std::max<uint64_t>(tot, 1),
                100.0 * sizes[2] / std::max<uint64_t>(tot, 1), 100.0 * sizes[3] / std::max<uint64_t>(tot, 1), 100.0 * sizes[4] / std::max<uint64_t>(tot, 1), 100.0 * sizes[5] / std::max<uint64_t>(tot, 1));
            for (size_t i = 0; i < v.size() && i < 8; i++)
                for (auto& [k2, x] : acc) if ((k2.first ^ (k2.second * 31)) == v[i].second.second)
                { Log("  vs %016llx ps %016llx: %llu draws, %llu vertices (%.0f%%)", (unsigned long long)k2.first, (unsigned long long)k2.second, (unsigned long long)x.first, (unsigned long long)x.second, 100.0 * x.second / std::max<uint64_t>(tot, 1)); break; }
            acc.clear(); sizes.clear();
        }
    }
    // Hand the GPU work in chunks while recording, so it runs in parallel with the command
    // processor instead of waiting for a whole frame to be recorded (BO3_SUBMIT_EVERY=n draws).
    static const uint32_t submitEvery = getenv("BO3_SUBMIT_EVERY") ? uint32_t(atoi(getenv("BO3_SUBMIT_EVERY"))) : 0;
    if (submitEvery && ++r.drawsSinceSubmit >= submitEvery)
    {
        SubmitRecorded();
    }
}

// ---------------------------------------------------------------- performance overlay
std::atomic<int> g_overlayMode{ 0 };   // 0 off, 1 FPS, 2 detailed
static std::atomic<uint32_t> s_frontWidth{0}, s_frontHeight{0};
extern double g_cpIdleTotalMs;
void UpdateOverlay();

void UpdateOverlayNow()
{
    using clk = std::chrono::steady_clock;
    static clk::time_point winStart = clk::now(), lastFrame = clk::now();
    static uint32_t frames = 0;
    static double worst = 0;
    static uint64_t draws0 = 0, resolves0 = 0;
    static double idle0 = 0;
    auto now = clk::now();
    worst = std::max(worst, std::chrono::duration<double, std::milli>(now - lastFrame).count());
    // a long frame (stutter): where the time went - the command processor waiting for the game's own threads
    // (idle: the guest side was late) or busy (the renderer / GPU was)
    {
        static double idlePrev = 0;
        static uint64_t drawsPrev = 0, resolvesPrev = 0;
        double gap = std::chrono::duration<double, std::milli>(now - lastFrame).count();
        if (gap > 70.0)
            Log("renderer: spike %.0f ms - command processor idle %.0f ms, %llu draws, %llu resolves in that frame", gap,
                g_cpIdleTotalMs - idlePrev, (unsigned long long)(r.drawCount - drawsPrev), (unsigned long long)(r.resolveCount - resolvesPrev));
        idlePrev = g_cpIdleTotalMs; drawsPrev = r.drawCount; resolvesPrev = r.resolveCount;
    }
    lastFrame = now;
    // the loading bar (always on): shader translations + pipeline builds queued since the burst began, plus the pipelines of the
    // previous runs not queued yet; shown for bursts of a few jobs (not for the odd single pipeline) and a moment after
    {
        static uint64_t base = 0;
        static bool active = false, shown = false;
        static clk::time_point lastBusy = now, activeSince = now;
        const uint64_t added = g_workAdded.load();
        const int pend = s_jobsPending.load() + s_pipeJobsPending.load(), rem = s_prewarmRemaining.load();
        {
            // builders above normal priority while the backlog lasts (see ApplyBuildPriority); on a CPU with 4 cores or fewer the game is also paced
            // down (emulated vsync) while the preload holds the load, so its threads leave the cores to the builders
            static clk::time_point backlogSince = now;
            static int savedHz = 0;
            if (pend == 0) backlogSince = now;
            const bool preloading = s_prewarmActive.load();
            // (above normal only while the load is held: with the game running, builders above it starved it - a 30 s freeze on 2 cores)
            s_buildBoost.store(preloading ? 2 : (pend > 0 && now - backlogSince > std::chrono::seconds(8)) ? 1 : 0, std::memory_order_relaxed);
            if (std::thread::hardware_concurrency() <= 4)
            {
                if (preloading && !savedHz) { savedHz = GpuFrameLimit(); GpuSetFrameLimit(15); }
                else if (!preloading && savedHz) { GpuSetFrameLimit(savedHz); savedHz = 0; }
            }
        }
        if (pend + rem > 0)
        {
            if (!active) { active = true; activeSince = now; base = added - std::min<uint64_t>(added, uint64_t(pend)); }
            lastBusy = now;
        }
        if (active)
        {
            const double total = double(added - base) + rem, done = double(added - base) - pend;
            if (pend + rem == 0 && now - lastBusy > std::chrono::milliseconds(1500)) { active = false; shown = false; OverlayProgressSet(-1, nullptr); }
            else if (total >= 4 || shown || now - activeSince > std::chrono::milliseconds(300))   // (a lone pipeline that takes seconds on a slow CPU counts too)
            {
                shown = true;
                float frac = total > 0 ? float(std::clamp(done / total, 0.0, 1.0)) : 1.0f;
                char lb[48];
                snprintf(lb, sizeof(lb), "CARGA DE SHADERS %d%%", int(frac * 100.0f));
                OverlayProgressSet(frac, lb);
            }
        }
    }
    frames++;
    double win = std::chrono::duration<double>(now - winStart).count();
    if (win < 0.5) return;
    int mode = g_overlayMode.load();
    double fps = frames / win, avgMs = win * 1000.0 / frames;
    double gpu = r.ovGpuMs / frames;
    double cpBusy = std::clamp(1.0 - (g_cpIdleTotalMs - idle0) / (win * 1000.0), 0.0, 1.0);
    std::vector<std::string> lines;
    char b[96];
    if (mode == 1)
    {
        snprintf(b, sizeof(b), "FPS %.0f", fps);
        lines.push_back(b);
    }
    else if (mode == 2)
    {
        snprintf(b, sizeof(b), "FPS %.1f / %d  %.1f MS  MAX %.1f MS", fps, GpuFrameLimit(), avgMs, worst); lines.push_back(b);
        snprintf(b, sizeof(b), "GPU %.1f MS/FRAME (%.0f%%)", gpu, std::min(100.0, gpu / avgMs * 100.0)); lines.push_back(b);
        snprintf(b, sizeof(b), "CPU COMANDOS GPU %.0f%%", cpBusy * 100.0); lines.push_back(b);
        snprintf(b, sizeof(b), "DRAWS %.0f  RESOLVES %.0f", double(r.drawCount - draws0) / frames, double(r.resolveCount - resolves0) / frames); lines.push_back(b);
        snprintf(b, sizeof(b), "RES %ux%u (x%g)  PANTALLA %ux%u", s_frontWidth.load(), s_frontHeight.load(), g_scale, g_vk.swapExtent.width, g_vk.swapExtent.height); lines.push_back(b);
    }
    OverlaySetText(lines);
    winStart = now;
    frames = 0;
    worst = 0;
    r.ovGpuMs = 0;
    draws0 = r.drawCount;
    resolves0 = r.resolveCount;
    idle0 = g_cpIdleTotalMs;
}

void UpdateOverlay() { UpdateOverlayNow(); }
void RendererSetOverlay(int mode) { g_overlayMode = std::clamp(mode, 0, 2); }
static std::atomic<int> g_fsr{ 0 };
void RendererSetFsr(int mode) { g_fsr = std::clamp(mode, 0, 1); }
int RendererOverlay() { return g_overlayMode.load(); }

// presentation (RendererSwap): the swapchain is used by the command processor (acquire) and the
// submit thread (present) - one at a time
std::mutex s_swapLock;
std::atomic<bool> s_presentStale{ false };   // the last present wants a new swapchain
std::atomic<uint64_t> s_presentUs{ 0 };     // time in vkQueuePresentKHR on the submit thread

// after each frame is handed over: scale / shadow changes, frame logs, statistics
static void AfterPresent()
{
    if (static const char* sw = getenv("BO3_SCALE_SWITCH"); sw)   // diagnostics: "<frame>:<scale>"
        if (r.swapCount == strtoull(sw, nullptr, 10) && strchr(sw, ':')) g_pendingScale = uint32_t(R(float(atof(strchr(sw, ':') + 1)) * 60));
    // diagnostics: BO3_SCALE_FILE=<path> - writing a scale (e.g. 0.35) to it switches to it (the file is then deleted)
    if (static const char* sf = getenv("BO3_SCALE_FILE"); sf && r.swapCount % 15 == 0)
        if (FILE* f = fopen(sf, "r"))
        {
            float v = 0;
            if (fscanf(f, "%f", &v) == 1 && v > 0) g_pendingScale = uint32_t(R(std::clamp(v, 0.25f, 4.0f) * 60));
            fclose(f);
            remove(sf);
        }
    // Menus and loading screens (a few dozen draws a frame, no 3D scene) draw at 100 %: their text and widgets are small and fall apart at a
    // lower internal resolution (and cost almost nothing there); the player's scale comes back as soon as a 3D scene (hundreds of draws) is drawn.
    {
        static uint64_t drawsPrev = 0;
        static int menuFrames = 0, sceneFrames = 0;
        static bool menuMode = false;
        static const bool noMenuFull = getenv("BO3_NO_MENU_FULLRES") != nullptr || ConfigValue("menu_fullres") == "0";
        // a GPU that needs more than 14 ms per frame for the menus at 100 % (an integrated Intel one: 40-58 ms) keeps the player's resolution there
        static int slowFrames = 0;
        static bool slowGpu = false;
        uint64_t d = r.drawCount - drawsPrev;
        drawsPrev = r.drawCount;
        if (d < 220) { menuFrames++; sceneFrames = 0; }
        else if (d > 360) { sceneFrames++; menuFrames = 0; }
        const float user = g_userScale.load();
        const float eff = g_dynScale.load() > 0 ? g_dynScale.load() : user;   // (the scale the 3D scenes use)
        if (menuMode && !slowGpu)
        {
            slowFrames = g_gpuFrameEma.load() > 14.0f ? slowFrames + 1 : 0;
            if (slowFrames >= 90) { slowGpu = true; Log("renderer: menus at x1 cost %.0f ms of GPU per frame here: the player's resolution stays in the menus", g_gpuFrameEma.load()); }
        }
        if (!noMenuFull && !slowGpu && user > 0 && user < 0.99f)
        {
            if (!menuMode && menuFrames >= 45) { menuMode = true; g_pendingScale = 60; Log("renderer: menu: internal resolution x1 (the player's x%g returns in the game)", user); }
            else if (menuMode && sceneFrames >= 20) { menuMode = false; g_pendingScale = uint32_t(R(eff * 60)); Log("renderer: game: internal resolution x%g", eff); }
        }
        else if (menuMode) { menuMode = false; g_pendingScale = uint32_t(R(eff * 60)); }   // (switched off while in menu mode: back to the player's scale)
        else menuMode = false;
        // Dynamic resolution (ini dynamic_res=1 / BO3_DYNAMIC_RES=1): in a 3D scene the internal resolution follows the GPU, between 25 % and the
        // player's choice, tracking the selected 30/60/120 fps limit rather than a fixed 30 fps.
        // Require GPU pressure before lowering resolution and headroom before raising it. Changes rebuild render targets, so keep the cooldowns.
        static const bool dyn = (ConfigValue("dynamic_res") == "1" || (getenv("BO3_DYNAMIC_RES") && *getenv("BO3_DYNAMIC_RES") == '1')) && !getenv("BO3_NO_DYNAMIC_RES");
        if (dyn && user > 0 && !menuMode && sceneFrames >= 60)
        {
            static uint64_t winSwap = 0;
            static auto winStart = std::chrono::steady_clock::now(), lastChange = std::chrono::steady_clock::now();
            // a window is 120 frames, or 6 seconds when the game crawls (at 5 fps 120 frames took 24 s per step)
            if (r.swapCount - winSwap >= 120 || (r.swapCount - winSwap >= 20 && std::chrono::duration<double>(std::chrono::steady_clock::now() - winStart).count() >= 6.0))
            {
                const auto nowT = std::chrono::steady_clock::now();
                const double secs = std::chrono::duration<double>(nowT - winStart).count(), since = std::chrono::duration<double>(nowT - lastChange).count();
                const double fps = secs > 0 ? double(r.swapCount - winSwap) / secs : 0;
                const uint64_t framesInWindow = r.swapCount - winSwap;
                winSwap = r.swapCount;
                winStart = nowT;
                static const float steps[] = { 0.25f, 0.35f, 0.5f, 0.75f, 1.0f };
                const float cur = g_dynScale.load() > 0 ? g_dynScale.load() : user;
                int idx = 0;
                for (int i = 0; i < 5; i++) if (std::fabs(steps[i] - cur) < std::fabs(steps[idx] - cur)) idx = i;
                const float gpu = g_gpuFrameEma.load();
                float want = 0;
                const int targetHz = std::clamp(GpuFrameLimit(), 30, 120);
                const float budgetMs = 1000.0f / float(targetHz);
                // Keep the original 30 Hz thresholds; require stronger GPU pressure at higher targets.
                const float downGpuMs = targetHz == 30 ? 18.0f : budgetMs * 0.80f;
                const float upGpuMs = targetHz == 30 ? 11.0f : budgetMs * 0.55f;
                if (fps < targetHz * (27.5 / 30.0) && gpu > downGpuMs && idx > 0 && since > 8)
                    want = steps[std::max(0, idx - (fps < targetHz * (8.0 / 30.0) ? 4 : fps < targetHz * 0.5 ? 2 : 1))];
                else if (fps >= targetHz * (29.5 / 30.0) && gpu > 0 && gpu < upGpuMs && since > 25 && framesInWindow >= 100 && idx < 4 && steps[idx + 1] <= user + 0.01f)
                    want = steps[idx + 1];
                // Do not increase scale in a downstep or exceed the player's selected upper bound.
                if (want > user + 0.01f || (fps < targetHz * (27.5 / 30.0) && want >= cur)) want = 0;
                if (want > 0)
                {
                    g_dynScale = want;
                    g_pendingScale = uint32_t(R(want * 60));
                    lastChange = nowT;
                    Log("renderer: dynamic resolution: %.1f/%d fps, GPU %.2f ms (budget %.2f ms) -> x%g", fps, targetHz, gpu, budgetMs, want);
                }
            }
        }
    }
    // The scene share for the next frame (never changed inside one): fixed by BO3_SCENE_SHARE, or moved by the GPU's time against the frame limit
    // (BO3_SCENE_DYNAMIC=1 / ini scene_dynamic=1): down a step when the GPU takes over 97% of the frame's time (two steps over 112%), up one step
    // after 1.5 s under 80% of it. Steps: 100, 92, 84, 76, 70, 64, 58 %. Only in 3D scenes (hundreds of draws), never in menus.
    {
        static const float fixedShare = getenv("BO3_SCENE_SHARE") ? std::clamp(float(atof(getenv("BO3_SCENE_SHARE"))), 0.5f, 1.0f) : 0.0f;
        static const bool dynShare = !fixedShare && ((getenv("BO3_SCENE_DYNAMIC") && *getenv("BO3_SCENE_DYNAMIC") == '1') || ConfigValue("scene_dynamic") == "1");
        static uint64_t drawsPrev2 = 0;
        static int sceneRun = 0, goodRun = 0;
        static int step = 0;
        static const float kSteps[] = { 1.0f, 0.92f, 0.84f, 0.76f, 0.70f, 0.64f, 0.58f };
        const uint64_t d2 = r.drawCount - drawsPrev2;
        drawsPrev2 = r.drawCount;
        sceneRun = d2 > 360 ? sceneRun + 1 : d2 < 220 ? 0 : sceneRun;
        if (fixedShare > 0) g_sceneShareGoal = fixedShare;
        else if (dynShare)
        {
            const int hz = std::clamp(GpuFrameLimit(), 24, 120);
            const float budget = 1000.0f / float(hz), gpu = g_gpuFrameEma.load();
            static int cooldown = 0, judgeIn = 0, lockFrames = 0;
            static float gpuAtStep = 0;
            if (sceneRun < 30) { step = 0; goodRun = 0; cooldown = judgeIn = 0; }
            else
            {
                if (lockFrames > 0) lockFrames--;
                if (cooldown > 0) cooldown--;
                // a step down must have bought something: the GPU time 30 frames later is under 97% of what it was, else the scene's pixels are
                // not what costs here (shadows, vertices, resolves...): the step is taken back and no more are tried for 20 s
                if (judgeIn > 0 && --judgeIn == 0 && gpu > gpuAtStep * 0.97f && step > 0)
                {
                    step--;
                    lockFrames = hz * 20;
                    cooldown = 30;
                    Log("renderer: scene share back to %.0f%%: the GPU time did not fall (%.1f -> %.1f ms), the scene's pixels are not the cost", kSteps[step] * 100, gpuAtStep, gpu);
                }
                else if (cooldown == 0 && judgeIn == 0)
                {
                    const bool down2 = gpu > budget * 1.12f && step < 5, down1 = gpu > budget * 0.97f && step < 6;
                    if ((down2 || down1) && lockFrames == 0)
                    {
                        step = std::min(6, step + (down2 ? 2 : 1)); goodRun = 0; cooldown = 30; judgeIn = 30; gpuAtStep = gpu;
                        Log("renderer: scene share %.0f%% (GPU %.1f ms of %.1f)", kSteps[step] * 100, gpu, budget);
                    }
                    else if (gpu < budget * 0.80f && step > 0)
                    {
                        if (++goodRun >= int(hz * 1.5f)) { step--; goodRun = 0; cooldown = 30; judgeIn = 0; Log("renderer: scene share %.0f%% (GPU %.1f ms of %.1f)", kSteps[step] * 100, gpu, budget); }
                    }
                    else goodRun = 0;
                }
            }
            g_sceneShareGoal = kSteps[step];
        }
        s_frameShare = g_sceneShareGoal.load();
    }
    uint32_t ps6 = g_pendingScale.exchange(0);
    int psq = g_pendingShadows.exchange(-1);
    bool scaleChange = ps6 && std::fabs(float(ps6) / 60.0f - g_scale) > 0.01f, shadowChange = psq >= 0 && psq != g_shadowQuality;
    if (scaleChange || shadowChange)
    {
        // New internal resolution: drop every EDRAM render target and resolve image (their
        // contents are rebuilt by the next frames).
        QueueSync();
        vkDeviceWaitIdle(g_vk.device);
        TextureCacheClearResolves();
        for (auto& [k, rt] : r.rts) { TextureCacheForgetImage(rt.img.image); RendererForgetView(rt.img.view); VkDestroyImage(rt.img); }
        for (auto& [k, res] : r.resolved) { TextureCacheForgetImage(res.img.image); VkDestroyImage(res.img); }
        for (auto& [k, res] : r.resolvedDepth) { TextureCacheForgetImage(res.img.image); VkDestroyImage(res.img); }
        r.rts.clear();
        for (auto& m : r.rtMemo) m = {};
        r.resolved.clear();
        r.resolvedDepth.clear();
        r.inPass = false;
        r.passPending = false;
        if (scaleChange)
        {
            float ps = float(ps6) / 60.0f;
            Log("renderer: internal resolution x%g -> x%g", g_scale, ps);
            g_scale = ps;
        }
        if (shadowChange) { Log("renderer: shadow quality %d -> %d", g_shadowQuality, psq); g_shadowQuality = psq; }
    }
    {
        static const uint64_t logFrame = getenv("BO3_FRAME_LOG") ? strtoull(getenv("BO3_FRAME_LOG"), nullptr, 10) : 0;
        if (g_frameLog) Log("frame: ===== end of frame %llu =====", (unsigned long long)r.swapCount - 1);
        g_frameLog = logFrame && r.swapCount == logFrame;
        // BO3_FRAME_LOG_FILE=path: log (and dump) the next frame whenever that file appears (it is removed)
        static const char* logFile = getenv("BO3_FRAME_LOG_FILE");
        if (logFile && (r.swapCount & 15) == 0 && access(logFile, F_OK) == 0) { unlink(logFile); g_frameLog = true; }
        if (g_frameLog) Log("frame: ===== frame %llu =====", (unsigned long long)r.swapCount);
    }
    static auto last = std::chrono::steady_clock::now();
    static auto lastSwap = std::chrono::steady_clock::now();
    {
        auto now = std::chrono::steady_clock::now();
        double frameMs = std::chrono::duration<double, std::milli>(now - lastSwap).count();
        r.worstFrameMs = std::max(r.worstFrameMs, frameMs);
        // BO3_SPIKE_LOG=<ms>: every frame longer than that, with what happened in it
        static const double spikeMs = getenv("BO3_SPIKE_LOG") ? atof(getenv("BO3_SPIKE_LOG")) : 0;
        if (spikeMs > 0)
        {
            extern uint32_t g_tcNew[8];
            extern double g_cpIdleTotalMs;
            uint64_t TextureCacheUploadedSoFar();
            static uint32_t prevNew[8];
            static uint64_t prevDraws = 0, prevUp = 0, prevPipe = 0;
            static double prevShader = 0, prevIdle = 0;
            uint64_t up = TextureCacheUploadedSoFar();
            if (frameMs > spikeMs)
                Log("spike: frame %llu %.1f ms: %llu draws, %.0f KB uploads, %u images %u views %u sets %u pools, shader load %.2f ms, cp idle %.2f ms, %llu draws waiting for pipelines",
                    (unsigned long long)r.swapCount, frameMs, (unsigned long long)(r.drawCount - prevDraws), (up - prevUp) / 1024.0,
                    g_tcNew[6] + g_tcNew[2] - prevNew[6] - prevNew[2], g_tcNew[0] - prevNew[0], g_tcNew[7] - prevNew[7], g_tcNew[3] - prevNew[3],
                    r.shaderMs - prevShader, g_cpIdleTotalMs - prevIdle, (unsigned long long)(r.pipelinePendingSkips - prevPipe));
            memcpy(prevNew, g_tcNew, sizeof(prevNew));
            prevDraws = r.drawCount; prevUp = up; prevShader = r.shaderMs; prevIdle = g_cpIdleTotalMs; prevPipe = r.pipelinePendingSkips;
        }
        lastSwap = now;
    }
    if (r.swapCount % 120 == 0)
    {
        auto now = std::chrono::steady_clock::now();
        {
            // trend over a long session (slowdowns, leaks): real fps, process memory, cache sizes
            static auto prevStatus = now;
            double sec = std::chrono::duration<double>(now - prevStatus).count();
            prevStatus = now;
            long rssPages = 0;
            if (FILE* f = fopen("/proc/self/statm", "r")) { long vm; if (fscanf(f, "%ld %ld", &vm, &rssPages) != 2) rssPages = 0; fclose(f); }
            extern size_t TextureCacheEntries(), TextureCacheGraveyard();
            extern size_t HostAvailableMemoryMB(), HostFootprintMB();
#ifdef BO3_IOS
            rssPages = long(HostFootprintMB() * 1024 * 1024 / sysconf(_SC_PAGESIZE));   // (iOS: the footprint jetsam looks at)
#endif
            // CPU temperature (Linux hwmon: k10temp / coretemp / cpu_thermal): laptops slow down when hot
            static std::string tempPath = [] {
                for (int i = 0; i < 16; i++)
                {
                    char p[96], name[64] = {};
                    snprintf(p, sizeof(p), "/sys/class/hwmon/hwmon%d/name", i);
                    if (FILE* f = fopen(p, "r")) { if (!fgets(name, sizeof(name), f)) name[0] = 0; fclose(f); } else continue;
                    if (!strncmp(name, "k10temp", 7) || !strncmp(name, "coretemp", 8) || !strncmp(name, "cpu_thermal", 11))
                    {
                        snprintf(p, sizeof(p), "/sys/class/hwmon/hwmon%d/temp1_input", i);
                        return std::string(p);
                    }
                }
                return std::string();
            }();
            int tempC = -1;
            if (!tempPath.empty()) if (FILE* f = fopen(tempPath.c_str(), "r")) { int mc; if (fscanf(f, "%d", &mc) == 1) tempC = mc / 1000; fclose(f); }
            ThreadCpuReport();
        Log("status: CPU %d C, frame %llu, %.1f fps, RSS %ld MB, %zu textures, %zu pipelines, %zu shaders, %zu RTs, %zu resolves, graveyard %zu",
                tempC, (unsigned long long)r.swapCount, sec > 0 ? 120.0 / sec : 0.0, rssPages * (sysconf(_SC_PAGESIZE) / 1024) / 1024,
                TextureCacheEntries(), r.pipelines.size(), r.shaders.size(), r.rts.size(), r.resolved.size() + r.resolvedDepth.size(),
                TextureCacheGraveyard());
#ifdef BO3_IOS
            Log("status: memory footprint %zu MB, %zu MB still available to the app", HostFootprintMB(), HostAvailableMemoryMB());
#endif
            {
                extern uint64_t TextureCacheUploadFailures();
                static uint64_t prevFail = 0, prevSkip = 0;
                uint64_t fails = TextureCacheUploadFailures(), skipP = r.skip[6];
                Log("status: %llu texture uploads did not fit this interval (frame buffers full), %llu draws skipped for pipelines not ready (%.0f per frame)",
                    (unsigned long long)(fails - prevFail), (unsigned long long)(skipP - prevSkip), double(skipP - prevSkip) / 120.0);
                prevFail = fails; prevSkip = skipP;
            }
            if (g_vk.guestCopy) Log("status: copy mode, %.2f MB/frame uploaded", WatchCopyTakeStats() / 1048576.0 / 120.0);
        }
        Log("renderer: worst frame %.1f ms, shader load %.1f ms (cp thread), pipeline creation %.1f ms (background), %d shaders + %d pipelines compiling, %llu + %llu draws skipped for them",
            r.worstFrameMs, r.shaderMs, g_pipelineUs.exchange(0) / 1000.0, s_jobsPending.load(), s_pipeJobsPending.load(),
            (unsigned long long)r.shadersPendingSkips, (unsigned long long)r.pipelinePendingSkips);
        r.shadersPendingSkips = r.pipelinePendingSkips = 0;
        extern double g_cpIdleMs, g_cpWaitMs, g_cpIntrMs;
        r.presentMs += s_presentUs.exchange(0) / 1000.0;   // (async present: on the submit thread)
        Log("renderer: CP thread per frame: idle %.2f ms, WAIT_REG_MEM %.2f ms, interrupts %.2f ms, acquire+present %.2f ms (acquire %.2f)%s", g_cpIdleMs / 120, g_cpWaitMs / 120, g_cpIntrMs / 120, r.presentMs / 120, r.acquireMs / 120,
            getenv("BO3_AB_TOGGLE") ? (g_ab ? " [B]" : " [A]") : "");
        static const uint32_t abEvery = getenv("BO3_AB_TOGGLE") ? uint32_t(atoi(getenv("BO3_AB_TOGGLE"))) : 0;
        if (abEvery && (r.swapCount / 120) % abEvery == 0) g_ab = !g_ab;
        r.presentMs = 0;
        r.acquireMs = 0;
        g_cpIdleMs = g_cpWaitMs = g_cpIntrMs = 0;
        Log("renderer: %.0f vertices/frame", r.vertCount / 120.0);
        r.vertCount = 0;
        Log("renderer: GPU busy %.2f ms/frame, %.1f barriers/frame, %.1f passes/frame", r.gpuBusyMs / 120.0, (g_vkBarrierCount - r.barriers) / 120.0, r.passCount / 120.0);
        r.gpuBusyMs = 0; r.barriers = g_vkBarrierCount;
        Log("renderer: %.1f mid-frame submits/frame, %.1f fence batches/frame, %.1f interrupt waits/frame, %.0f constant blocks/frame", r.submits / 120.0, r.fenceBatches / 120.0, r.interruptWaits / 120.0, r.blockPushes / 120.0);
        r.blockPushes = 0;
        if (getenv("BO3_STATE_STATS"))
        {
            static const char* kNames[] = { "BindPipeline", "PushConstants", "BindDescriptorSets", "BindDescriptorSets", "SetViewport", "SetScissor", "SetBlendConstants", "SetCullMode", "SetFrontFace", "SetPrimitiveTopology", "SetDepthTestEnable", "SetDepthWriteEnable", "SetDepthCompareOp", "SetStencilTestEnable", "SetDepthBias", "SetStencilOp", "SetStencilCompareMask", "SetStencilWriteMask", "SetStencilReference", "FragmentShadingRate" };
            std::string st;
            for (size_t k = 0; k < sizeof(kNames) / sizeof(kNames[0]); k++) { char b[64]; snprintf(b, sizeof(b), " %s %.0f", kNames[k], r.stateChanges[k] / 120.0); st += b; }
            Log("renderer: state commands per frame:%s", st.c_str());
        }
        memset(r.stateChanges, 0, sizeof(r.stateChanges));
        extern uint32_t g_tcNew[8];
        Log("renderer: texture cache created %u views, %u samplers, %u 3D images, %u set pools, %u fit copies, %u remaps, %u images, %u sets",
            g_tcNew[0], g_tcNew[1], g_tcNew[2], g_tcNew[3], g_tcNew[4], g_tcNew[5], g_tcNew[6], g_tcNew[7]);
        memset(g_tcNew, 0, sizeof(g_tcNew));
        r.submits = r.fenceBatches = r.interruptWaits = 0;
        r.worstFrameMs = r.shaderMs = r.pipelineMs = 0;
        Log("renderer: %llu swaps, %.1f fps, %llu draws, %llu resolves, %zu shaders, %zu pipelines, %zu RTs, %zu resolve targets",
            (unsigned long long)r.swapCount, 120.0 / std::chrono::duration<double>(now - last).count(),
            (unsigned long long)r.drawCount, (unsigned long long)r.resolveCount, r.shaders.size(), r.pipelines.size(),
            r.rts.size(), r.resolved.size());
        if (r.skip[11]) { Log("renderer: effects low: %.0f blended draws/frame skipped", r.skip[11] / 120.0); r.skip[11] = 0; }
        Log("renderer: %.1f passes/frame, %.2f MB/frame texture uploads, %llu memexport draws, %llu guest-write flushes", r.passCount / 120.0, TextureCacheUploadedBytes() / 120.0 / 1048576.0, (unsigned long long)r.memexportDraws, (unsigned long long)r.guestWriteFlushes);
        r.passCount = 0;
        if (getenv("BO3_PASS_STATS"))
        {
            std::string st;
            for (int k = 0; k < 10; k++) if (s_passEnd[k]) { char b[64]; snprintf(b, sizeof(b), " %s %.1f (%.2f Ms)", kPassEndWhy[k], s_passEnd[k] / 120.0, s_passEndMpx[k] / 120.0); st += b; }
            Log("renderer: passes ended per frame by:%s; clears: %.1f rect draws, %.1f fast, %.1f with the pass not begun, %.1f folded into load ops", st.c_str(), s_clearCand / 120.0, s_clearFast / 120.0, s_clearPending / 120.0, s_clearFolded / 120.0);
        }
        memset(s_passEnd, 0, sizeof(s_passEnd));
        memset(s_passEndMpx, 0, sizeof(s_passEndMpx));
        s_clearFolded = s_clearFast = s_clearPending = s_clearCand = 0;
        if (uint32_t vs[4]; (TextureCacheVideoStats(vs), vs[0] + vs[1] + vs[2] + vs[3]) > 0)
            Log("renderer: video textures (last interval): %u uploaded, %u waits for the decoder to hold still, %u dropped (changed while read), %u forced although torn", vs[0], vs[1], vs[2], vs[3]);
        Log("renderer: index cache: %llu reused, %llu converted, %llu through the frame ring", (unsigned long long)s_idxHits,
            (unsigned long long)s_idxMisses, (unsigned long long)s_idxFallbacks);
        s_idxHits = s_idxMisses = s_idxFallbacks = 0;
        Log("renderer: skipped draws: mode %llu, empty %llu, prim %llu, shader %llu, pitch %llu, no-target %llu, pipeline %llu, textures %llu, uniforms %llu, scissor %llu",
            (unsigned long long)r.skip[0], (unsigned long long)r.skip[1], (unsigned long long)r.skip[2], (unsigned long long)r.skip[3],
            (unsigned long long)r.skip[4], (unsigned long long)r.skip[5], (unsigned long long)r.skip[6], (unsigned long long)r.skip[7],
            (unsigned long long)r.skip[8], (unsigned long long)r.skip[9]);
        last = now;
    }
}

void RendererSwap(uint32_t frontBufferPhys, uint32_t width, uint32_t height)
{
    if (!r.ready) return;
    PrewarmStep();
    PreloadStep();
    BeginFrame();
    EndPass(9);
    Frame& f = Cur();

    // 1) Submit the frame's rendering right away: it must not wait for the swapchain.
    auto it = r.resolved.find(frontBufferPhys & 0x1FFFFFFF);
    Resolved* res = it != r.resolved.end() ? &it->second : nullptr;
    if (res) VkTransition(f.cmd, res->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    uint32_t sw = 0, sh = 0;
    if (res)
    {
        sw = std::min(width ? uint32_t(R(width * res->scale)) : res->width, res->width);
        sh = std::min(height ? uint32_t(R(height * res->scale)) : res->height, res->height);
        if (s_frontWidth.load() != sw || s_frontHeight.load() != sh)
        {
            s_frontWidth = sw; s_frontHeight = sh;
            Log("renderer: guest swap %ux%u, resolved front %ux%u, display %ux%u", width, height, sw, sh, g_vk.swapExtent.width, g_vk.swapExtent.height);
        }
        // BO3_SCREENSHOT=path.ppm, BO3_SCREENSHOT_FRAME=n[,n...] (several frames: path_<n>.ppm)
        static const char* shotPath = getenv("BO3_SCREENSHOT");
        static const std::vector<uint64_t> shotFrames = [] {
            std::vector<uint64_t> v;
            const char* e = getenv("BO3_SCREENSHOT_FRAME");
            for (const char* p = e ? e : "600"; *p;)
            {
                char* end;
                v.push_back(strtoull(p, &end, 10));
                p = *end ? end + 1 : end;
            }
            return v;
        }();
        // BO3_SCREENSHOT_AT=<seconds>,<count>: <count> consecutive frames from that time (diagnostics)
        static const char* shotAt = getenv("BO3_SCREENSHOT_AT");
        static double atT = shotAt ? atof(shotAt) : -1;
        static int atN = shotAt && strchr(shotAt, ',') ? atoi(strchr(shotAt, ',') + 1) : 0;
        static const auto t0s = std::chrono::steady_clock::now();
        bool atNow = shotPath && atT >= 0 && atN > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0s).count() >= atT;
        if (atNow) atN--;
        bool shotNow = shotPath && (atNow || std::find(shotFrames.begin(), shotFrames.end(), r.swapCount) != shotFrames.end());
        // BO3_SHOT_FILE=<request file>: when it appears, a screenshot is saved to the path it holds (testing)
        static const char* shotReq = getenv("BO3_SHOT_FILE");
        std::string reqPath;
        if (shotReq && r.swapCount % 15 == 0)
            if (FILE* qf = fopen(shotReq, "r"))
            {
                char buf[512] = {};
                fgets(buf, sizeof(buf), qf);
                fclose(qf);
                remove(shotReq);
                buf[strcspn(buf, "\r\n")] = 0;
                if (buf[0]) { reqPath = buf; shotNow = true; }
            }
        if (shotNow && res->img.format == VK_FORMAT_R8G8B8A8_UNORM)
        {
            if (g_overlayMode.load() || PlatformTouchUi() || OverlayProgressVisible())   // normally drawn on the swapchain image only
            {
                UpdateOverlay();
                VkTransition(f.cmd, res->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                if (g_overlayMode.load()) OverlayRecord(f.cmd, res->img.image, { sw, sh });
                if (PlatformTouchUi()) OverlayButtonRecord(f.cmd, res->img.image, { sw, sh });
                OverlayProgressRecord(f.cmd, res->img.image, { sw, sh });
                OverlayBannerRecord(f.cmd, res->img.image, { sw, sh });
                VkTransition(f.cmd, res->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            }
            static VkBufferObj rb = VkCreateBuffer(uint64_t(4096) * 4096 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkBufferImageCopy bic{};
            bic.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            bic.imageExtent = { sw, sh, 1 };
            vkCmdCopyImageToBuffer(f.cmd, res->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &bic);
            r.pendingShot = true;
            r.shotW = sw; r.shotH = sh; r.shotBuf = &rb;
            r.shotPath = !reqPath.empty() ? reqPath : shotPath;
            if (reqPath.empty() && (shotFrames.size() > 1 || atT >= 0))
            {
                size_t dot = r.shotPath.rfind('.');
                std::string suffix = "_" + std::to_string(r.swapCount);
                r.shotPath.insert(dot == std::string::npos ? r.shotPath.size() : dot, suffix);
            }
        }
    }
    else if (r.swapCount % 600 == 0)
        LogWarn("renderer: front buffer 0x%08X was never resolved (%zu resolve targets)", frontBufferPhys, r.resolved.size());
    BusyMark(f, true);
    VK_CHECK(vkEndCommandBuffer(f.cmd));
    f.recording = false;
    f.timingPending = f.queryCount > 0;
    {
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &f.cmd;
        SubmitDeferredBatch(&si);
    }
    if (r.guestWritesRecorded) { r.guestWritesRecorded = false; r.guestWritesInFlight = true; }

    // 2) Acquire + blit + present (only this waits for the compositor).
    uint32_t imageIndex = 0;
    auto ta = std::chrono::steady_clock::now();
    VkResult ar;
    {
        std::lock_guard swapLock(s_swapLock);
#ifdef __APPLE__
        // (not while the app is in the background; and never for ever: a layer that no longer gives drawables ends as a stale swapchain)
        VkWaitForeground();
        ar = vkAcquireNextImageKHR(g_vk.device, g_vk.swapchain, 1000000000ull, f.acquired, VK_NULL_HANDLE, &imageIndex);
        if (ar == VK_TIMEOUT || ar == VK_NOT_READY) { LogWarn("vk: no drawable in 1 s - the swapchain is made again"); ar = VK_ERROR_OUT_OF_DATE_KHR; }
#else
        ar = vkAcquireNextImageKHR(g_vk.device, g_vk.swapchain, UINT64_MAX, f.acquired, VK_NULL_HANDLE, &imageIndex);
#endif
    }
    {
        double ams = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
        r.presentMs += ams;
        r.acquireMs += ams;
    }
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(f.presentCmd, &bi));
    if (ar == VK_ERROR_OUT_OF_DATE_KHR || ar == VK_ERROR_SURFACE_LOST_KHR)
    {
        VK_CHECK(vkEndCommandBuffer(f.presentCmd));
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &f.presentCmd;
        QueueSync();
        VK_CHECK(vkResetFences(g_vk.device, 1, &f.fence));
        WatchFlushForGpu();
        VK_CHECK(VkQueueSubmitFg(g_vk.queue, 1, &si, f.fence));
        VkRecreateSwapchain();
        CreatePresentSemaphores();
        r.frameIndex = (r.frameIndex + 1) % kFrames;
        return;
    }
    VkImage img = g_vk.swapImages[imageIndex];
    VkCommandBuffer pc = f.presentCmd;
    VkTransitionRaw(pc, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue black{};
    VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdClearColorImage(pc, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    if (res)
    {
        float sx = float(g_vk.swapExtent.width) / sw, sy = float(g_vk.swapExtent.height) / sh, sc = std::min(sx, sy);
        int dw = int(sw * sc), dh = int(sh * sc), dx = (int(g_vk.swapExtent.width) - dw) / 2, dy = (int(g_vk.swapExtent.height) - dh) / 2;
        // FSR 1 (EASU + RCAS) when upscaling and asked for: the upscaled image is then copied 1:1
        VkImage fsrOut = VK_NULL_HANDLE;
        if (g_fsr.load() && dw > int(sw) && dh > int(sh))
            fsrOut = FsrRecord(pc, res->img, sw, sh, uint32_t(dw), uint32_t(dh), r.frameIndex, 0.25f);
        VkImageBlit b{};
        b.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        b.srcOffsets[1] = fsrOut ? VkOffset3D{ dw, dh, 1 } : VkOffset3D{ int(sw), int(sh), 1 };
        b.dstSubresource = b.srcSubresource;
        b.dstOffsets[0] = { dx, dy, 0 };
        b.dstOffsets[1] = { dx + dw, dy + dh, 1 };
        vkCmdBlitImage(pc, fsrOut ? fsrOut : res->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b,
                       fsrOut ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    }
    UpdateOverlay();
    if (g_overlayMode.load()) OverlayRecord(pc, img, g_vk.swapExtent);
    if (PlatformTouchUi()) OverlayButtonRecord(pc, img, g_vk.swapExtent);
    OverlayProgressRecord(pc, img, g_vk.swapExtent);
    OverlayBannerRecord(pc, img, g_vk.swapExtent);
    VkTransitionRaw(pc, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    VK_CHECK(vkEndCommandBuffer(pc));
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &f.acquired;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &pc;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &r.presentReady[imageIndex];
    if (res) res->img.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    // Android: off unless BO3_ASYNC_PRESENT=1 - no gain there (the GPU is the limit) and a phone run lost
    // the device in this submit once (cause not found); desktops: on (BO3_SYNC_PRESENT=1 turns it off)
#ifdef __ANDROID__
    static const bool syncPresent = getenv("BO3_ASYNC_PRESENT") == nullptr;
#else
    static const bool syncPresent = getenv("BO3_SYNC_PRESENT") != nullptr;
#endif
    if (!r.pendingShot && !syncPresent)
    {
        // The submit thread submits and presents, after the frame's other work (its queue is in
        // order): vkQueuePresentKHR blocks for the GPU (4.5 ms a frame on an Adreno 618 / Turnip),
        // which the command processor spent waiting - now it records the next frame meanwhile.
        VK_CHECK(vkResetFences(g_vk.device, 1, &f.fence));
        WriteDumps();
        const VkSemaphore acquired = f.acquired, ready = r.presentReady[imageIndex];
        const VkFence fence = f.fence;
        QueueOp([pc, acquired, ready, fence, imageIndex] {
            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo psi{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            psi.waitSemaphoreCount = 1;
            psi.pWaitSemaphores = &acquired;
            psi.pWaitDstStageMask = &ws;
            psi.commandBufferCount = 1;
            psi.pCommandBuffers = &pc;
            psi.signalSemaphoreCount = 1;
            psi.pSignalSemaphores = &ready;
            WatchFlushForGpu();
            VK_CHECK(VkQueueSubmitFg(g_vk.queue, 1, &psi, fence));
            uint32_t idx = imageIndex;
            VkPresentInfoKHR ppi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
            ppi.waitSemaphoreCount = 1;
            ppi.pWaitSemaphores = &ready;
            ppi.swapchainCount = 1;
            ppi.pSwapchains = &g_vk.swapchain;
            ppi.pImageIndices = &idx;
            auto tp = std::chrono::steady_clock::now();
            VkResult pr;
            {
                std::lock_guard swapLock(s_swapLock);
                pr = VkQueuePresentFg(g_vk.queue, &ppi);
            }
            s_presentUs += uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp).count());
#ifdef __ANDROID__
            static uint32_t presented = 0;
            if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR)
                if (presented == 8) OverlayMarkReady();
                if (++presented == 40) { VkWriteGpuState("ok"); Log("renderer: 40 frames presented"); }   // (the first start compiles shaders at 4-7 fps: 300 frames took over a minute, and a start closed before that was counted as "no picture" and moved the driver down the recovery ladder)
            static bool warned = false;
            if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR && !warned) { warned = true; LogError("renderer: vkQueuePresentKHR returned %d", int(pr)); }
            if (pr == VK_SUBOPTIMAL_KHR) pr = VK_SUCCESS;   // (identity preTransform in landscape: see below)
#endif
            if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR || pr == VK_ERROR_SURFACE_LOST_KHR) s_presentStale = true;
        });
        if (s_presentStale.exchange(false) || g_vk.swapchainDirty)
        {
            QueueSync();
            VkRecreateSwapchain();
            CreatePresentSemaphores();
        }
        r.frameIndex = (r.frameIndex + 1) % kFrames;
        r.swapCount++;
        AfterPresent();
        return;
    }
    QueueSync();   // (the frame's last submit may still be on the submit thread)
    VK_CHECK(vkResetFences(g_vk.device, 1, &f.fence));
    WatchFlushForGpu();
        VK_CHECK(VkQueueSubmitFg(g_vk.queue, 1, &si, f.fence));
    WriteDumps();
    if (r.pendingShot)
    {
        r.pendingShot = false;
        vkQueueWaitIdle(g_vk.queue);
        if (FILE* out = fopen(r.shotPath.c_str(), "wb"))
        {
            fprintf(out, "P6\n%u %u\n255\n", r.shotW, r.shotH);
            const uint8_t* px = (const uint8_t*)r.shotBuf->mapped;
            for (uint32_t i = 0; i < r.shotW * r.shotH; i++) fwrite(px + i * 4, 1, 3, out);
            fclose(out);
            Log("renderer: screenshot written to %s", r.shotPath.c_str());
        }
    }

    VkPresentInfoKHR pi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &r.presentReady[imageIndex];
    pi.swapchainCount = 1;
    pi.pSwapchains = &g_vk.swapchain;
    pi.pImageIndices = &imageIndex;
    auto tp = std::chrono::steady_clock::now();
    VkResult pr;
    {
        std::lock_guard swapLock(s_swapLock);
        pr = VkQueuePresentFg(g_vk.queue, &pi);
    }
#ifdef __ANDROID__
    {
        static uint32_t presented = 0;
        if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR)
            if (presented == 8) OverlayMarkReady();
                if (++presented == 300) { VkWriteGpuState("ok"); Log("renderer: 300 frames presented"); }
        static bool warned = false;
        if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR && !warned) { warned = true; LogError("renderer: vkQueuePresentKHR returned %d", int(pr)); }
    }
#endif
    r.presentMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
#ifdef __ANDROID__
    // identity preTransform in landscape is always "suboptimal" (the compositor rotates): keep it
    if (pr == VK_SUBOPTIMAL_KHR) pr = VK_SUCCESS;
#endif
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR || pr == VK_ERROR_SURFACE_LOST_KHR || g_vk.swapchainDirty)
    {
        VkRecreateSwapchain();
        CreatePresentSemaphores();
    }
    r.frameIndex = (r.frameIndex + 1) % kFrames;
    r.swapCount++;
    AfterPresent();
}

// The guest learns that GPU work is done from fences the command processor writes (memory
// writes, scratch writeback, interrupts) - but our Vulkan work runs later. When that work
// writes guest memory (resolves to memory, memexport), the guest could reuse the memory
// before the GPU writes land (e.g. the fastfile loader reusing a zone's memory). So before
// any CPU-visible fence, finish such work.
void RendererFlushGuestWrites()
{
    static const bool noFlush = getenv("BO3_DBG_NO_FLUSH") != nullptr;
    if (noFlush || !r.ready || (!r.guestWritesRecorded && !r.guestWritesInFlight)) return;
    Frame& f = Cur();
    if (r.guestWritesRecorded && f.recording)
    {
        EndPass(7);
        VK_CHECK(vkEndCommandBuffer(f.cmd));
        f.recording = false;
        f.timingPending = false;
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &f.cmd;
        QueueSync();
        VK_CHECK(vkResetFences(g_vk.device, 1, &f.fence));
        WatchFlushForGpu();
        VK_CHECK(VkQueueSubmitFg(g_vk.queue, 1, &si, f.fence));
        r.midFrameRestart = true;
    }
    QueueSync();
    vkQueueWaitIdle(g_vk.queue);
    r.guestWritesRecorded = r.guestWritesInFlight = false;
    r.guestWriteFlushes++;
}

// ---------------------------------------------------------------- deferred fence writes
// The guest learns that the GPU is done with memory from fence values the command processor
// writes. Our Vulkan work runs after the CP has processed the commands, so writing fences
// at processing time lets the guest reuse memory (bone matrices, dynamic vertex buffers, a
// fastfile zone, ...) that the GPU has not read - or written - yet. Fence writes are queued
// and applied by a completion thread once the GPU work submitted before them has finished.
namespace
{
struct DeferredBatch { VkFence fence; std::vector<std::function<void()>> writes; std::vector<std::pair<uint32_t, uint32_t>> words; };
std::vector<VkFence> s_freeFences;   // recycled batch fences (s_deferLock)
std::mutex s_deferLock;
std::condition_variable s_deferCv;
std::deque<DeferredBatch> s_deferQueue;
std::atomic<int> s_deferInFlight{ 0 };
std::condition_variable s_deferDoneCv;   // signalled when a batch's writes are applied
std::deque<std::pair<uint32_t, uint32_t>> s_inFlightWords;   // 32-bit writes of submitted batches, FIFO (s_deferLock)

void CompletionThread()
{
    pthread_setname_np(pthread_self(), "gpu-fences");
    ProfilerAttachHostThread("gpu-fences");
    for (;;)
    {
        DeferredBatch b;
        {
            std::unique_lock lock(s_deferLock);
            s_deferCv.wait(lock, [] { return !s_deferQueue.empty(); });
            b = std::move(s_deferQueue.front());
            s_deferQueue.pop_front();
        }
        if (b.fence) vkWaitForFences(g_vk.device, 1, &b.fence, VK_TRUE, UINT64_MAX);
        for (auto& w : b.writes) w();
        {
            std::lock_guard lock(s_deferLock);
            if (b.fence) { vkResetFences(g_vk.device, 1, &b.fence); s_freeFences.push_back(b.fence); }
            s_inFlightWords.erase(s_inFlightWords.begin(), s_inFlightWords.begin() + std::min(b.words.size(), s_inFlightWords.size()));
            s_deferInFlight--;
        }
        s_deferDoneCv.notify_all();
    }
}

// vkQueueSubmit costs ~70 us of kernel time: the command processor hands its command
// buffers to this thread (in order) and keeps recording. Anything else that uses the queue
// directly (present, waits) calls QueueSync() first - a queue is used by one thread at a time.
std::mutex s_subLock;
std::condition_variable s_subCv, s_subIdleCv;
std::deque<std::function<void()>> s_subQueue;
bool s_subBusy = false;

void SubmitThread()
{
    pthread_setname_np(pthread_self(), "gpu-submit");
    ProfilerAttachHostThread("gpu-submit");
    for (;;)
    {
        std::function<void()> job;
        {
            std::unique_lock lock(s_subLock);
            s_subCv.wait(lock, [] { return !s_subQueue.empty(); });
            job = std::move(s_subQueue.front());
            s_subQueue.pop_front();
            s_subBusy = true;
        }
        job();
        {
            std::lock_guard lock(s_subLock);
            s_subBusy = false;
            if (s_subQueue.empty()) s_subIdleCv.notify_all();
        }
    }
}

void QueueOp(std::function<void()> fn)
{
    static const bool sync = getenv("BO3_SYNC_SUBMIT") != nullptr;   // diagnostics
    static const bool ab = getenv("BO3_AB_TOGGLE") != nullptr;
    if (sync || (ab && AbOld("submit"))) { QueueSync(); fn(); return; }
    {
        std::lock_guard lock(s_subLock);
        s_subQueue.push_back(std::move(fn));
    }
    s_subCv.notify_one();
}

void QueueSync()
{
    std::unique_lock lock(s_subLock);
    s_subIdleCv.wait(lock, [] { return s_subQueue.empty() && !s_subBusy; });
}

void SubmitOne(VkCommandBuffer cb, VkFence fence)
{
    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    WatchFlushForGpu();
        VK_CHECK(VkQueueSubmitFg(g_vk.queue, cb ? 1 : 0, cb ? &si : nullptr, fence));
}

// After submitting work: the pending writes become visible when it completes.
// Submit `si` (one command buffer, or nothing); pending deferred writes become a batch
// signalled by the same submission (one vkQueueSubmit for both).
void SubmitDeferredBatch(const VkSubmitInfo* si)
{
    VkCommandBuffer cb = si ? si->pCommandBuffers[0] : VK_NULL_HANDLE;
    if (r.deferred.empty())
    {
        if (cb) QueueOp([cb] { SubmitOne(cb, VK_NULL_HANDLE); });
        return;
    }
    VkFence fence = VK_NULL_HANDLE;
    {
        std::lock_guard lock(s_deferLock);
        if (!s_freeFences.empty()) { fence = s_freeFences.back(); s_freeFences.pop_back(); }
    }
    if (!fence)
    {
        VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VK_CHECK(vkCreateFence(g_vk.device, &fi, nullptr, &fence));
    }
    r.fenceBatches++;
    s_deferInFlight++;
    {
        std::lock_guard lock(s_deferLock);
        s_inFlightWords.insert(s_inFlightWords.end(), r.deferredWrites.begin(), r.deferredWrites.end());
    }
    // The completion thread gets the batch once its fence is really submitted (the fence
    // signals after this and all prior submissions).
    auto batch = std::make_shared<DeferredBatch>(DeferredBatch{ fence, std::move(r.deferred), std::move(r.deferredWrites) });
    r.deferred.clear();
    r.deferredWrites.clear();
    QueueOp([cb, batch] {
        SubmitOne(cb, batch->fence);
        {
            std::lock_guard lock(s_deferLock);
            s_deferQueue.push_back(std::move(*batch));
        }
        s_deferCv.notify_one();
    });
}
}


// Submit and wait until every deferred write is visible (before a CP interrupt: its handler
// reads what the CP wrote before it).
void RendererWaitPendingWrites()
{
    if (!r.ready) return;
    RendererSubmitPending();
    {
        std::unique_lock lock(s_deferLock);
        s_deferDoneCv.wait(lock, [] { return s_deferInFlight.load() == 0; });
    }
    r.interruptWaits++;
}

void RendererDeferGuestWrite32(uint32_t addr, uint32_t hostBytes)
{
    auto w = [addr, hostBytes] { memcpy(g_base + addr, &hostBytes, 4); };
    if (!r.ready || (!Cur().recording && r.deferred.empty() && s_deferInFlight == 0)) { w(); return; }
    r.deferred.push_back(w);
    r.deferredWrites.push_back({ addr, hostBytes });
}

// The latest pending (not yet visible) 32-bit write to `addr`, if any. The command processor
// uses it for WAIT_REG_MEM on its own fences: the Vulkan queue is in order, so waiting for
// the GPU there would only serialize the CPU and the GPU.
bool RendererPendingGuestWrite(uint32_t addr, uint32_t& hostBytes)
{
    for (auto it = r.deferredWrites.rbegin(); it != r.deferredWrites.rend(); ++it)
        if (it->first == addr) { hostBytes = it->second; return true; }
    std::lock_guard lock(s_deferLock);
    for (auto it = s_inFlightWords.rbegin(); it != s_inFlightWords.rend(); ++it)
        if (it->first == addr) { hostBytes = it->second; return true; }
    return false;
}

void RendererDeferGuestWrite(std::function<void()> write)
{
    if (!r.ready) { write(); return; }
    // nothing recorded and nothing in flight: the GPU is idle, write now (keeps order)
    if (!Cur().recording && r.deferred.empty() && s_deferInFlight == 0) { write(); return; }
    r.deferred.push_back(std::move(write));
}

// Submit what has been recorded so far (no wait) so pending fence writes can complete - the
// CP is about to idle or to wait on memory the guest updates after such a fence.
// Submit the recorded part of the frame (no wait) and keep recording in a new command buffer.
namespace {
void SubmitRecorded()
{
    Frame& f = Cur();
    r.drawsSinceSubmit = 0;
    if (f.recording)
    {
        // Submit the recorded part and keep recording this frame in a fresh command buffer
        // of the same pool: no wait, and the frame's uniform ring / descriptor pool / staging
        // stay valid (they are recycled when the frame slot's fence - the present - signals).
        EndPass(8);
        BusyMark(f, true);
        VK_CHECK(vkEndCommandBuffer(f.cmd));
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &f.cmd;
        SubmitDeferredBatch(&si);
        r.submits++;
        if (++f.cmdIndex >= f.cmds.size())
        {
            VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            ai.commandPool = f.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer nc;
            VK_CHECK(vkAllocateCommandBuffers(g_vk.device, &ai, &nc));
            f.cmds.push_back(nc);
        }
        f.cmd = f.cmds[f.cmdIndex];
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(f.cmd, &bi));
        g_idxBound = -1; g_idxBoundBuf = VK_NULL_HANDLE;
        BusyMark(f, false);
    }
}
}

void RendererSubmitPending()
{
    if (!r.ready || r.deferred.empty()) return;
    if (Cur().recording) SubmitRecorded();   // (attaches the batch)
    else SubmitDeferredBatch();
}

float RendererScale() { return g_scale; }
void RendererSetShadowQuality(int q) { g_pendingShadows = std::clamp(q, 0, 2); }   // (0 low = half size, 1 high, 2 off = the shadow maps are not drawn)
void RendererSetScale(float s) { g_userScale = std::clamp(s, 0.25f, 4.0f); g_dynScale = 0; g_pendingScale = uint32_t(R(std::clamp(s, 0.25f, 4.0f) * 60)); Log("renderer: scale request x%g (now x%g)", s, g_scale); }   // (1/60 steps: 0.25 = 180p, 0.35 = 252p, 0.5 = 360p)

bool g_ab = false;
bool AbOld(const char* name)
{
    static const char* want = getenv("BO3_AB_FEATURE");
    return g_ab && (!want || !strcmp(want, name));
}
bool g_computeDispatched = false;   // a compute dispatch may have disturbed graphics push constants

// cumulative vertices, presented frames and GPU busy time (diagnostics: BO3_DVAR_FUZZ)
void RendererTotals(uint64_t* verts, uint64_t* swaps, double* gpuMs) { *verts = g_vertTotal; *swaps = r.swapCount; *gpuMs = g_gpuMsTotal; }
