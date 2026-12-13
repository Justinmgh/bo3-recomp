// Video options: internal rendering resolution, output (window / screen mode) size and
// fullscreen on/off.
//
// F1 opens the options dialog; the choice is applied right away and saved to bo3recomp.ini
// (next to the executable's working directory), which is read at startup.
//   [video]
//   width=1920
//   height=1080
//   fullscreen=1
//   render_scale=1
// width/height = 0 means "native" (the desktop resolution): the size of the window / screen
// mode. render_scale is the internal resolution the game is drawn at: 0.25, 0.35, 0.5, 0.75 or
// 1 (the console's 1280x720, the maximum).
#include "video_options.h"
#include "ui.h"
#include "gpu/vk.h"
#include "gpu/renderer.h"
#include "gpu/shader_translator.h"
#include "host_input.h"
#include "gpu/overlay.h"
#include "log.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int RendezvousOnlineCount();   // rendezvous.cpp: accounts seen online lately, -1 = unknown
std::string ConfigValue(const char* key);   // xam.cpp: bo3recomp.ini

namespace
{
const char* kConfigPath = "bo3recomp.ini";

int s_idleMinutes = 5, s_idleFps = 30, s_idleSecondsOverride = 0;   // (idle_minutes / idle_fps: see VideoOptionsIdleTick)

struct VideoConfig
{
    int width = 1280, height = 720;   // 0 = native
    bool fullscreen = false;
    float renderScale = 1.0f;          // internal resolution: 0.25 / 0.35 / 0.5 / 0.75 / 1 (= 1280x720, console, the maximum)
    int fpsOverlay = 0;                // 0 off, 1 FPS, 2 detailed
    int fpsLimit = 60;                 // frame rate limit (the console runs at 60)
    float mouseSens = 1.0f;
    float mouseRatio = 2.0f;           // horizontal / vertical mouse sensitivity
    int fov = 0;                       // field of view (0 = game default)
    bool virtualPad = false;           // on-screen controller (Android)
    int fsr = 0;                       // upscaling: 0 linear, 1 AMD FSR 1 (EASU + RCAS)
    int lod = 0;                       // distant models: 0 the game's own detail distances, 1 simplified earlier (r_lodScaleRigid 4: ~10% fewer vertices)
#ifdef __ANDROID__
    int shadows = 0;                   // shadow quality: 1 high (full resolution always), 0 low (half: the phone default)
    bool liteShaders = true;           // light shaders: plain float math (Adreno 618: main pass -29%; applies at the next start)
#else
    int shadows = 1;                   // shadow quality: 1 high (full resolution always), 0 low (half)
    bool liteShaders = false;          // light shaders: plain float math (faster on weak GPUs; applies at the next start)
#endif
    std::string gamertag, xuid, peers; // [network] (read by xam.cpp / net.cpp themselves; kept on save)
    std::string supaUrl, supaKey, email, password;   // [online] (cloud.cpp; kept on save)
};
const char* kOverlayNames[] = { "OFF", "FPS", "Detallado" };
VideoConfig s_cfg;
std::atomic<int> s_fovLive{ 0 };

bool s_scaleSet = false;   // bo3recomp.ini already had a render_scale (the player or a previous start chose it)

void Load()
{
    FILE* f = fopen(kConfigPath, "r");
    if (!f) return;
    char line[1024];
    while (fgets(line, sizeof(line), f))
    {
        int v;
        if (sscanf(line, "width=%d", &v) == 1) s_cfg.width = std::max(0, v);
        else if (sscanf(line, "height=%d", &v) == 1) s_cfg.height = std::max(0, v);
        else if (sscanf(line, "fullscreen=%d", &v) == 1) s_cfg.fullscreen = v != 0;
        else if (float sv; sscanf(line, "render_scale=%f", &sv) == 1) { s_cfg.renderScale = std::clamp(sv, 0.25f, 1.0f); s_scaleSet = true; }   // (100% max: above the console resolution it adds nothing)
        else if (sscanf(line, "fps_overlay=%d", &v) == 1) s_cfg.fpsOverlay = std::clamp(v, 0, 2);
        else if (sscanf(line, "fps_limit=%d", &v) == 1) s_cfg.fpsLimit = std::clamp(v, 30, 480);
        else if (sscanf(line, "virtual_pad=%d", &v) == 1) s_cfg.virtualPad = v != 0;
        else if (sscanf(line, "fsr=%d", &v) == 1) s_cfg.fsr = 0;   // FSR 1 is parked for a later update (BO3_FSR=1 still forces it for tests)
        else if (sscanf(line, "shadows=%d", &v) == 1) s_cfg.shadows = std::clamp(v, 0, 2);
        else if (sscanf(line, "lite_shaders=%d", &v) == 1) s_cfg.liteShaders = v != 0;
        else if (float lv; sscanf(line, "lod_scale=%f", &lv) == 1) s_cfg.lod = lv > 1.0f ? 1 : 0;
        else if (sscanf(line, "fov=%d", &v) == 1) s_cfg.fov = v == 0 ? 0 : std::clamp(v, 55, 120);
        else if (float fv; sscanf(line, "mouse_sens=%f", &fv) == 1) s_cfg.mouseSens = std::clamp(fv, 0.05f, 10.0f);
        else if (float rv; sscanf(line, "mouse_ratio=%f", &rv) == 1) s_cfg.mouseRatio = std::clamp(rv, 0.25f, 4.0f);
        else
        {
            std::string l = line;
            while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
            if (!l.compare(0, 9, "gamertag=")) s_cfg.gamertag = l.substr(9);
            else if (!l.compare(0, 5, "xuid=")) s_cfg.xuid = l.substr(5);
            else if (!l.compare(0, 6, "peers=")) s_cfg.peers = l.substr(6);
            else if (!l.compare(0, 13, "supabase_url=")) s_cfg.supaUrl = l.substr(13);
            else if (!l.compare(0, 13, "supabase_key=")) s_cfg.supaKey = l.substr(13);
            else if (!l.compare(0, 6, "email=")) s_cfg.email = l.substr(6);
            else if (!l.compare(0, 9, "password=")) s_cfg.password = l.substr(9);
        }
    }
    fclose(f);
    if (s_cfg.width == 0 || s_cfg.height == 0) s_cfg.width = s_cfg.height = 0;
}

// Writes [video] and [input] (ours); every other section of the file ([network], [online]: live,
// account and cloud settings...) is kept exactly as it was.
void Save()
{
    std::string others, extraVideo, extraInput;   // (extra*: keys of those sections that this file does not write - the launcher's)
    if (FILE* in = fopen(kConfigPath, "r"))
    {
        char line[1024];
        bool keep = false;
        int sect = 0;   // 1 [video], 2 [input]
        static const char* kOwn[] = { "width", "height", "fullscreen", "render_scale", "fps_overlay", "fps_limit", "fov", "shadows",
                                      "lite_shaders", "lod_scale", "fsr", "mouse_sens", "mouse_ratio", "virtual_pad" };
        while (fgets(line, sizeof(line), in))
        {
            std::string l = line;
            size_t p = l.find_first_not_of(" \t");
            if (p != std::string::npos && l[p] == '[')
            {
                keep = l.compare(p, 7, "[video]") != 0 && l.compare(p, 7, "[input]") != 0;
                sect = l.compare(p, 7, "[video]") == 0 ? 1 : l.compare(p, 7, "[input]") == 0 ? 2 : 0;
            }
            else if (sect && p != std::string::npos && l[p] != '#')
            {
                size_t eq = l.find('=');
                std::string k = eq == std::string::npos ? std::string() : l.substr(p, eq - p);
                while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
                bool own = k.empty();
                for (const char* o : kOwn) own |= k == o;
                own |= !k.compare(0, 4, "hud_");   // (keys of a HUD layout feature that was removed: dropped)
                if (!own) (sect == 1 ? extraVideo : extraInput) += l;
            }
            if (keep) others += l;
        }
        fclose(in);
    }
    FILE* f = fopen(kConfigPath, "w");
    if (!f) { LogWarn("options: can't write %s", kConfigPath); return; }
    fprintf(f, "# BO3 Recomp - video options (F1 in game)\n[video]\nwidth=%d\nheight=%d\nfullscreen=%d\n"
               "# internal rendering resolution: 0.25, 0.35, 0.5, 0.75 or 1 (= 1280x720, console, the maximum)\nrender_scale=%.4g\n"
               "# performance overlay: 0 off, 1 FPS, 2 detailed (F2 cycles)\nfps_overlay=%d\n"
               "# frame rate limit 30..480 (the game speed does not depend on it)\nfps_limit=%d\n# field of view (0 = game default)\nfov=%d\n"
               "# shadow quality: 2 off (not drawn: weak GPUs), 1 high (full resolution at any internal resolution), 0 low (half)\nshadows=%d\n"
               "# light shaders: 1 = simpler float math, faster on weak GPUs / phones (rarely, a few black dots); next start\nlite_shaders=%d\n"
               "# distant models: 1 = the game's own detail distances, 4 = lower detail levels sooner (fewer vertices, ~5%% faster)\nlod_scale=%d\n"
               "# upscaling below the screen's resolution: 0 linear, 1 AMD FidelityFX Super Resolution 1\nfsr=%d\n%s"
               "[input]\nmouse_sens=%.2f\n# horizontal / vertical mouse sensitivity\nmouse_ratio=%.2f\n"
               "# on-screen controller (phone): 1 on, 0 off\nvirtual_pad=%d\n%s",
            s_cfg.width, s_cfg.height, s_cfg.fullscreen ? 1 : 0, s_cfg.renderScale, s_cfg.fpsOverlay, s_cfg.fpsLimit, s_cfg.fov,
            s_cfg.shadows, s_cfg.liteShaders ? 1 : 0, s_cfg.lod ? 4 : 1, s_cfg.fsr, extraVideo.c_str(), s_cfg.mouseSens, s_cfg.mouseRatio, s_cfg.virtualPad ? 1 : 0,
            extraInput.c_str());
    if (!others.empty()) fputs(others.c_str(), f);
    else if (!s_cfg.gamertag.empty() || !s_cfg.xuid.empty() || !s_cfg.peers.empty())   // (first save of a file without them)
        fprintf(f, "[network]\ngamertag=%s\nxuid=%s\npeers=%s\n", s_cfg.gamertag.c_str(), s_cfg.xuid.c_str(), s_cfg.peers.c_str());
    fclose(f);
}

// Desktop size in pixels.
void DesktopPixels(SDL_Window* w, int& pw, int& ph)
{
    SDL_DisplayID d = SDL_GetDisplayForWindow(w);
    const SDL_DisplayMode* m = d ? SDL_GetDesktopDisplayMode(d) : nullptr;
    if (!m) { pw = 1920; ph = 1080; return; }
    pw = int(std::lround(m->w * m->pixel_density));
    ph = int(std::lround(m->h * m->pixel_density));
}

void TargetPixels(SDL_Window* w, int& pw, int& ph)
{
    if (s_cfg.width && s_cfg.height) { pw = s_cfg.width; ph = s_cfg.height; }
    else DesktopPixels(w, pw, ph);
}

std::string ResName(SDL_Window* w)
{
    int pw, ph;
    TargetPixels(w, pw, ph);
    char b[64];
    snprintf(b, sizeof(b), s_cfg.width ? "%dx%d" : "Nativa (%dx%d)", pw, ph);
    return b;
}

void Apply(SDL_Window* w)
{
#ifdef __ANDROID__
    // always the whole screen (system bars hidden); the resolution option only changes scaling
    SDL_SetWindowFullscreen(w, true);
    return;
#endif
    int pw, ph, dw, dh;
    TargetPixels(w, pw, ph);
    DesktopPixels(w, dw, dh);
    if (s_cfg.fullscreen)
    {
        // native size: borderless desktop fullscreen; otherwise the matching screen mode
        const SDL_DisplayMode* pick = nullptr;
        SDL_DisplayMode** modes = nullptr;
        if (pw != dw || ph != dh)
        {
            int n = 0;
            modes = SDL_GetFullscreenDisplayModes(SDL_GetDisplayForWindow(w), &n);
            for (int i = 0; modes && i < n; i++)
                if (std::lround(modes[i]->w * modes[i]->pixel_density) == pw && std::lround(modes[i]->h * modes[i]->pixel_density) == ph)
                {
                    if (!pick || modes[i]->refresh_rate > pick->refresh_rate) pick = modes[i];
                }
            if (!pick) LogWarn("options: no %dx%d screen mode, using the desktop resolution", pw, ph);
        }
        SDL_SetWindowFullscreenMode(w, pick);
        SDL_SetWindowFullscreen(w, true);
        SDL_free(modes);
        Log("options: fullscreen %dx%d", pick ? pw : dw, pick ? ph : dh);
    }
    else
    {
        SDL_SetWindowFullscreen(w, false);
        // the window size is in points; HiDPI desktops scale it
        float scale = SDL_GetWindowDisplayScale(w);
        if (scale <= 0) scale = 1;
        int ww = std::min(pw, dw), wh = std::min(ph, dh);
        SDL_SetWindowSize(w, int(std::lround(ww / scale)), int(std::lround(wh / scale)));
        SDL_SetWindowPosition(w, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
        Log("options: windowed %dx%d", ww, wh);
    }
    SDL_SyncWindow(w);
}

int Ask(SDL_Window* w, const std::string& title, const std::string& text, const std::vector<std::string>& buttons)
{
    std::vector<SDL_MessageBoxButtonData> bd;
    for (size_t i = 0; i < buttons.size(); i++)
        bd.push_back({ 0, int(i), buttons[i].c_str() });
    bd.back().flags = SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT;
    SDL_MessageBoxData md{};
    md.flags = SDL_MESSAGEBOX_INFORMATION | SDL_MESSAGEBOX_BUTTONS_LEFT_TO_RIGHT;
    md.window = s_cfg.fullscreen ? nullptr : w;
    md.title = title.c_str();
    md.message = text.c_str();
    md.numbuttons = int(bd.size());
    md.buttons = bd.data();
    int id = -1;
    if (!SDL_ShowMessageBox(&md, &id)) { LogWarn("options: message box failed: %s", SDL_GetError()); return -1; }
    return id;
}

std::string ScaleName(float sc)
{
    char b[64];
    snprintf(b, sizeof(b), "%d%% (%dx%d)", int(sc * 100 + 0.5f), int(1280 * sc + 0.5f), int(720 * sc + 0.5f));
    return b;
}

// the same choices in every port: 25 / 35 / 50 / 75 / 100 % (100% = 1280x720, the console's)
const float kScales[] = { 0.25f, 0.35f, 0.5f, 0.75f, 1.0f };

// shadows and light shaders
void GraphicsDialog(SDL_Window* w)
{
    for (;;)
    {
        std::string text = std::string("Sombras: ") + (s_cfg.shadows == 2 ? "Apagadas" : s_cfg.shadows ? "Altas" : "Bajas") +
                           "\n  Altas: siempre a resolución completa, aunque bajes la resolución interna."
                           "\n  Bajas: a la mitad (más FPS en GPUs débiles)."
                           "\n  Apagadas: no se dibujan (lo más rápido).\n\n"
                           "Shaders: " + (s_cfg.liteShaders ? "Livianos" : "Normales") +
                           "\n  Livianos: matemática simplificada, más rápida en GPUs débiles y teléfonos;"
                           "\n  en algún efecto pueden aparecer puntos negros. Se aplica al reiniciar el juego."
                           "\n\nModelos lejanos: " + (s_cfg.lod ? "Simplificados" : "Normales") +
                           "\n  Simplificados: los objetos lejanos usan antes sus versiones de menos detalle"
                           "\n  (~10% menos vértices, ~5% más rápido; se nota poco). Se aplica al instante.";
        int id = Ask(w, "Gráficos", text,
                     { std::string("Sombras: ") + (s_cfg.shadows == 2 ? "Apagadas" : s_cfg.shadows ? "Altas" : "Bajas"), std::string("Shaders: ") + (s_cfg.liteShaders ? "Livianos" : "Normales"), std::string("Modelos lejanos: ") + (s_cfg.lod ? "Simplificados" : "Normales"), "Volver" });
        if (id == 0)
        {
            s_cfg.shadows = (s_cfg.shadows + 1) % 3;
            RendererSetShadowQuality(s_cfg.shadows);
            Log("options: shadows %s", s_cfg.shadows == 2 ? "off" : s_cfg.shadows ? "high" : "low");
        }
        else if (id == 1)
        {
            s_cfg.liteShaders = !s_cfg.liteShaders;
            Log("options: %s shaders at the next start", s_cfg.liteShaders ? "light" : "normal");
        }
        else if (id == 2)
        {
            s_cfg.lod = !s_cfg.lod;
            HostInputSetLodScale(s_cfg.lod ? 4.0f : 1.0f);
            Log("options: distant models %s", s_cfg.lod ? "simplified" : "normal");
        }
        else return;
        Save();
    }
}

void RenderScaleDialog(SDL_Window* w)
{
    std::vector<std::string> buttons;
    for (float sc : kScales) buttons.push_back(ScaleName(sc) + (sc == 1.0f ? " consola" : ""));
    buttons.push_back("Volver");
    int id = Ask(w, "Resolución interna",
                 "Resolución interna actual: " + ScaleName(s_cfg.renderScale) +
                     "\n\nEs la resolución a la que se dibuja el juego (más baja = más FPS)."
                     "\nSe aplica en el próximo cuadro.",
                 buttons);
    if (id < 0 || id >= int(std::size(kScales))) return;
    s_cfg.renderScale = kScales[id];
    RendererSetScale(s_cfg.renderScale);
    Log("options: internal resolution %s", ScaleName(s_cfg.renderScale).c_str());
    Save();
}

void ResolutionDialog(SDL_Window* w)
{
    int dw, dh;
    DesktopPixels(w, dw, dh);
    static const int kSizes[][2] = { { 1280, 720 }, { 1366, 768 }, { 1600, 900 }, { 1920, 1080 }, { 2560, 1440 }, { 3840, 2160 } };
    std::vector<std::pair<int, int>> sizes;
    for (auto& s : kSizes)
        if (s[0] <= dw && s[1] <= dh && !(s[0] == dw && s[1] == dh)) sizes.push_back({ s[0], s[1] });
    std::vector<std::string> buttons;
    for (auto& s : sizes) buttons.push_back(std::to_string(s.first) + "x" + std::to_string(s.second));
    buttons.push_back("Nativa (" + std::to_string(dw) + "x" + std::to_string(dh) + ")");
    buttons.push_back("Volver");
    int id = Ask(w, "Resolución", "Resolución actual: " + ResName(w) + "\n\nElegí la resolución de salida.", buttons);
    if (id < 0 || id == int(buttons.size()) - 1) return;
    if (id < int(sizes.size())) { s_cfg.width = sizes[id].first; s_cfg.height = sizes[id].second; }
    else s_cfg.width = s_cfg.height = 0;
    Apply(w);
    Save();
}
}

#ifdef __ANDROID__
#include <jni.h>
#include <SDL3/SDL_system.h>
// com.bo3recomp.VirtualPad.show(on): shows / hides the on-screen controller
static void ShowVirtualPad(bool on)
{
    JNIEnv* env = (JNIEnv*)SDL_GetAndroidJNIEnv();
    if (!env) return;
    jclass cls = env->FindClass("com/bo3recomp/VirtualPad");
    if (!cls) { env->ExceptionClear(); LogWarn("options: no VirtualPad class"); return; }
    jmethodID mid = env->GetStaticMethodID(cls, "show", "(Z)V");
    if (mid) env->CallStaticVoidMethod(cls, mid, jboolean(on));
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(cls);
    Log("options: on-screen controller %s", on ? "on" : "off");
}
#endif

#ifdef __ANDROID__
// First start (no render_scale in bo3recomp.ini yet): a resolution that the phone's GPU can run, with FSR 1 making up
// for it, instead of the full 720p everywhere (a fresh install opened at 100% and crawled on most phones). Measured:
// Adreno 618 about 20 FPS in a busy Zombies scene at 50%, the GPU being the limit; Adreno 650 near 60 FPS lowered.
// The player's changes (OPCIONES / the launcher) are saved over it and kept.
static void AutoPreset()
{
    const auto& p = g_vk.props;
    float scale = 0.5f;
    const char* why = "unknown GPU";
    if (p.vendorID == 0x5143)   // Qualcomm: "Adreno (TM) 618"
    {
        int n = 0;
        for (const char* c = p.deviceName; *c; c++) if (*c >= '0' && *c <= '9') n = n * 10 + (*c - '0'); else if (n) break;
        scale = n >= 800 ? 1.0f : n >= 700 || (n >= 640 && n < 700) ? 0.75f : 0.5f;
        why = "Adreno";
    }
    else if (p.vendorID == 0x13B5 || p.vendorID == 0x1010 || p.vendorID == 0x144D) { scale = 0.35f; why = "Mali / PowerVR / Xclipse"; }
    s_cfg.renderScale = scale;
    s_cfg.fsr = 0;   // FSR 1 parked: no visible gain on the phones tried
    Log("options: first start on %s (%s): internal resolution %s, upscaling %s", p.deviceName, why, ScaleName(scale).c_str(), s_cfg.fsr ? "FSR 1" : "linear");
}
#endif

#ifndef __ANDROID__
static void IniSetVideoKey(const char* key, const std::string& value);
// First start on a PC / Mac with a weak integrated GPU (Intel UHD 6xx / HD Graphics: a Celeron N4020 ran the game at 15-18 fps at 100 % and 35 fps at
// 35 %, GPU-bound): a resolution and quality it can run. Other GPUs keep the 100 % default; the player's changes are saved over it.
static void DesktopPreset()
{
    const auto& p = g_vk.props;
    if (p.vendorID != 0x8086 || p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return;
    const std::string n = p.deviceName;
    if (n.find("UHD Graphics 6") == std::string::npos && n.find("HD Graphics") == std::string::npos) return;   // (Iris Xe / Arc / newer UHD: fine as they are)
    s_cfg.renderScale = 0.35f;
    s_cfg.shadows = 2;   // (off: 12 of 40 passes a frame gone; the UHD 600 is bound by passes and vertices)
    s_cfg.liteShaders = true;
    IniSetVideoKey("dynamic_res", "1");   // (holds ~30 fps by itself, see renderer.cpp)
    Log("options: first start on %s (weak integrated GPU): internal resolution %s, shadows off, light shaders", p.deviceName, ScaleName(s_cfg.renderScale).c_str());
}
#endif

void VideoOptionsInit(SDL_Window* w)
{
    Load();
#ifdef __ANDROID__
    if (!s_scaleSet && !getenv("BO3_RENDER_SCALE")) { AutoPreset(); Save(); }
#else
    if (!s_scaleSet && !getenv("BO3_RENDER_SCALE")) { DesktopPreset(); if (s_cfg.renderScale < 0.99f) Save(); }
#endif
    if (const char* e = getenv("BO3_RENDER_SCALE")) s_cfg.renderScale = std::clamp(float(atof(e)), 0.25f, 1.0f);
    RendererSetScale(s_cfg.renderScale);
    if (const char* e = getenv("BO3_SHADOWS")) s_cfg.shadows = std::clamp(atoi(e), 0, 2);
    RendererSetShadowQuality(s_cfg.shadows);
    if (const char* e = getenv("BO3_FSR")) s_cfg.fsr = std::clamp(atoi(e), 0, 1);
    RendererSetFsr(s_cfg.fsr);
    if (s_cfg.lod) HostInputSetLodScale(4.0f);
    ShaderTranslatorSetLite(s_cfg.liteShaders);   // (BO3_SHADER_LITE=1/0 overrides it)
    Log("options: shadows %s, %s shaders", s_cfg.shadows == 2 ? "off" : s_cfg.shadows ? "high" : "low", ShaderTranslatorLite() ? "light" : "normal");
    if (const char* e = getenv("BO3_FPS")) s_cfg.fpsOverlay = std::clamp(atoi(e), 0, 2);
    RendererSetOverlay(s_cfg.fpsOverlay);
    if (const char* e = getenv("BO3_FPS_LIMIT")) s_cfg.fpsLimit = std::clamp(atoi(e), 30, 480);
    GpuSetFrameLimit(s_cfg.fpsLimit);
    {
        std::string im = ConfigValue("idle_minutes"), iff = ConfigValue("idle_fps");
        s_idleMinutes = im.empty() ? 5 : std::clamp(atoi(im.c_str()), 0, 240);
        int fps = iff.empty() ? 30 : atoi(iff.c_str());
        s_idleFps = fps <= 15 ? 15 : fps <= 30 ? 30 : 60;
        if (const char* e = getenv("BO3_IDLE_MINUTES")) s_idleMinutes = std::clamp(atoi(e), 0, 240);   // (tests: fractions of a minute are not needed, 0 = off)
        if (const char* e = getenv("BO3_IDLE_SECONDS")) s_idleSecondsOverride = std::max(0, atoi(e));
        Log("options: idle frame rate %d min -> %d fps", s_idleMinutes, s_idleFps);
    }
    if (const char* e = getenv("BO3_FOV")) s_cfg.fov = std::clamp(atoi(e), 0, 120);
    s_fovLive = s_cfg.fov;
    if (const char* e = getenv("BO3_MOUSE_SENS")) s_cfg.mouseSens = std::clamp(float(atof(e)), 0.05f, 10.0f);
    HostInputSetMouseSens(s_cfg.mouseSens);
    HostInputSetMouseRatio(s_cfg.mouseRatio);
    if (getenv("BO3_FULLSCREEN")) s_cfg.fullscreen = atoi(getenv("BO3_FULLSCREEN")) != 0 || !*getenv("BO3_FULLSCREEN");
    Apply(w);
#ifdef __ANDROID__
    if (s_cfg.virtualPad) ShowVirtualPad(true);
#endif
}

bool VideoOptionsFullscreen() { return s_cfg.fullscreen; }

void VideoOptionsCycleOverlay()
{
    s_cfg.fpsOverlay = (s_cfg.fpsOverlay + 1) % 3;
    RendererSetOverlay(s_cfg.fpsOverlay);
    Save();
}

namespace
{
void FovDialog(SDL_Window* w)
{
    static const int kFovs[] = { 0, 75, 80, 90, 100, 110 };
    std::vector<std::string> buttons;
    for (int v : kFovs) buttons.push_back(v == 0 ? std::string("juego") : std::to_string(v));
    buttons.push_back("Volver");
    int id = Ask(w, "Campo de visión (FOV)",
                 "FOV actual: " + (s_cfg.fov ? std::to_string(s_cfg.fov) : std::string("juego")) +
                     "\n\nSe aplica al instante (puede tardar un cuadro en notarse).",
                 buttons);
    if (id < 0 || id >= int(std::size(kFovs))) return;
    s_cfg.fov = kFovs[id];
    s_fovLive = s_cfg.fov;
    Save();
}

void FpsLimitDialog(SDL_Window* w)
{
    // Two pages: the system message box does not open with more than ~8 buttons.
    static const int kPage1[] = { 30, 60, 120, 144, 165 };
    static const int kPage2[] = { 240, 360, 480 };
    const std::string text = "Límite actual: " + std::to_string(s_cfg.fpsLimit) +
                             " FPS\n\nLa velocidad del juego no cambia (la simulación usa tiempo real). Por encima de 60 los FPS"
                             "\ndependen también de la CPU: las escenas pesadas pueden no llegar al límite.";
    std::vector<std::string> buttons;
    for (int v : kPage1) buttons.push_back(std::to_string(v) + (v == 60 ? " (consola)" : ""));
    buttons.push_back("Más...");
    buttons.push_back("Volver");
    int id = Ask(w, "Límite de FPS", text, buttons);
    int limit;
    if (id >= 0 && id < int(std::size(kPage1))) limit = kPage1[id];
    else if (id == int(std::size(kPage1)))
    {
        buttons.clear();
        for (int v : kPage2) buttons.push_back(std::to_string(v));
        buttons.push_back("Volver");
        id = Ask(w, "Límite de FPS (alto)", text, buttons);
        if (id < 0 || id >= int(std::size(kPage2))) return;
        limit = kPage2[id];
    }
    else return;
    s_cfg.fpsLimit = limit;
    GpuSetFrameLimit(s_cfg.fpsLimit);
    Save();
}

void MouseDialog(SDL_Window* w)
{
    static const float kSens[] = { 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f };
    std::vector<std::string> buttons;
    for (float v : kSens) { char b[16]; snprintf(b, sizeof(b), "%.2g", v); buttons.push_back(b); }
    buttons.push_back("Volver");
    char cur[64];
    snprintf(cur, sizeof(cur), "%.2g", s_cfg.mouseSens);
    int id = Ask(w, "Sensibilidad del mouse",
                 std::string("Sensibilidad actual: ") + cur + "\n\nEl mouse mueve la cámara directamente (1.0 ~ 0.055 grados por punto;"
                 "\napuntando con clic derecho se reduce a la mitad). También: mouse_sens en bo3recomp.ini.",
                 buttons);
    if (id < 0 || id >= int(std::size(kSens))) return;
    s_cfg.mouseSens = kSens[id];
    HostInputSetMouseSens(s_cfg.mouseSens);
    Save();
}
}

void VideoOptionsSetFullscreen(SDL_Window* w, bool on)
{
    s_cfg.fullscreen = on;
    Apply(w);
    Save();
}

#ifdef __ANDROID__
// com.bo3recomp.OptionsPanel.show(scale, overlay, limit, pad, online, shadows, lite, fsr, lod) -> { scale, overlay, limit, pad, shadows, lite, fsr, lod }, or false
static bool AndroidOptionsPanel()
{
    JNIEnv* env = (JNIEnv*)SDL_GetAndroidJNIEnv();
    if (!env) return false;
    jclass cls = env->FindClass("com/bo3recomp/OptionsPanel");
    if (!cls) { env->ExceptionClear(); return false; }
    jmethodID mid = env->GetStaticMethodID(cls, "show", "(FIIZIIZII)[F");
    if (!mid) { env->ExceptionClear(); env->DeleteLocalRef(cls); return false; }
    auto res = (jfloatArray)env->CallStaticObjectMethod(cls, mid, jfloat(s_cfg.renderScale), jint(s_cfg.fpsOverlay), jint(s_cfg.fpsLimit),
                                                         jboolean(s_cfg.virtualPad), jint(RendezvousOnlineCount()), jint(s_cfg.shadows),
                                                         jboolean(s_cfg.liteShaders), jint(s_cfg.fsr), jint(s_cfg.lod));
    if (env->ExceptionCheck()) { env->ExceptionClear(); res = nullptr; }
    env->DeleteLocalRef(cls);
    if (!res || env->GetArrayLength(res) < 8) return false;
    float v[8];
    env->GetFloatArrayRegion(res, 0, 8, v);
    if (int(v[7]) != s_cfg.lod) { s_cfg.lod = v[7] != 0; HostInputSetLodScale(s_cfg.lod ? 4.0f : 1.0f); Log("options: distant models %s", s_cfg.lod ? "simplified" : "normal"); }
    if (int(v[6]) != s_cfg.fsr) { s_cfg.fsr = std::clamp(int(v[6]), 0, 1); RendererSetFsr(s_cfg.fsr); Log("options: upscaling %s", s_cfg.fsr ? "FSR 1" : "linear"); }
    if (int(v[4]) != s_cfg.shadows) { s_cfg.shadows = std::clamp(int(v[4]), 0, 2); RendererSetShadowQuality(s_cfg.shadows); Log("options: shadows %s", s_cfg.shadows == 2 ? "off" : s_cfg.shadows ? "high" : "low"); }
    if ((v[5] != 0) != s_cfg.liteShaders) { s_cfg.liteShaders = v[5] != 0; Log("options: %s shaders at the next start", s_cfg.liteShaders ? "light" : "normal"); }
    env->DeleteLocalRef(res);
    if (std::fabs(v[0] - s_cfg.renderScale) > 0.01f)
    {
        s_cfg.renderScale = std::clamp(v[0], 0.25f, 3.0f);
        RendererSetScale(s_cfg.renderScale);
        Log("options: internal resolution %s", ScaleName(s_cfg.renderScale).c_str());
    }
    if (int(v[1]) != s_cfg.fpsOverlay) { s_cfg.fpsOverlay = std::clamp(int(v[1]), 0, 2); RendererSetOverlay(s_cfg.fpsOverlay); }
    if (int(v[2]) != s_cfg.fpsLimit) { s_cfg.fpsLimit = std::clamp(int(v[2]), 30, 480); GpuSetFrameLimit(s_cfg.fpsLimit); }
    if ((v[3] != 0) != s_cfg.virtualPad) { s_cfg.virtualPad = v[3] != 0; ShowVirtualPad(s_cfg.virtualPad); }
    Save();
    return true;
}
#endif

#ifdef BO3_IOS
#include "ios_support.h"
// The in-game options on iOS (OPCIONES button / F1): a glass UIKit panel (ios_support.mm); applied and saved like Android's.
static std::string IniGetKey(const char* key)
{
    std::string v;
    if (FILE* f = fopen(kConfigPath, "r"))
    {
        char line[512];
        while (fgets(line, sizeof(line), f))
        {
            std::string l = line;
            size_t eq = l.find('=');
            if (eq == std::string::npos) continue;
            std::string k = l.substr(0, eq);
            k.erase(0, k.find_first_not_of(" \t"));
            k.erase(k.find_last_not_of(" \t") + 1);
            if (k == key) { v = l.substr(eq + 1); while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back(); }
        }
        fclose(f);
    }
    return v;
}
static void IniSetInput(const char* key, const std::string& value)   // (a key of the [input] section; the others are left alone)
{
    std::string out, l;
    bool inInput = false, wrote = false;
    if (FILE* f = fopen(kConfigPath, "r"))
    {
        char line[512];
        while (fgets(line, sizeof(line), f))
        {
            l = line;
            size_t p = l.find_first_not_of(" \t");
            if (p != std::string::npos && l[p] == '[')
            {
                if (inInput && !wrote) { out += std::string(key) + "=" + value + "\n"; wrote = true; }
                inInput = l.compare(p, 7, "[input]") == 0;
            }
            else if (inInput && l.compare(p == std::string::npos ? 0 : p, strlen(key), key) == 0 && l.find('=') != std::string::npos)
            {
                out += std::string(key) + "=" + value + "\n";
                wrote = true;
                continue;
            }
            out += l;
        }
        fclose(f);
    }
    if (!wrote) out += std::string(inInput ? "" : "[input]\n") + key + "=" + value + "\n";
    if (FILE* f = fopen(kConfigPath, "w")) { fputs(out.c_str(), f); fclose(f); }
}
static bool IosOptionsDialog()
{
    std::string pm = IniGetKey("onscreen_pad");
    int padMode = pm == "1" ? 1 : pm == "0" ? 2 : 0;
    const int padLayout = IniGetKey("pad_layout") == "0" ? 1 : 0;   // (competitive unless the classic one is chosen)
    float v[9] = { s_cfg.renderScale, float(s_cfg.fpsOverlay), float(s_cfg.fpsLimit), float(padMode), float(s_cfg.shadows), s_cfg.liteShaders ? 1.0f : 0.0f, float(s_cfg.fsr), float(padLayout), float(s_cfg.lod) };
    Log("options: panel opened");
    if (!IosOptionsPanel(v, padMode, RendezvousOnlineCount())) return false;
    Log("options: panel closed");
    if (int(v[8]) != s_cfg.lod) { s_cfg.lod = v[8] != 0; HostInputSetLodScale(s_cfg.lod ? 4.0f : 1.0f); Log("options: distant models %s", s_cfg.lod ? "simplified" : "normal"); }
    if (int(v[6]) != s_cfg.fsr) { s_cfg.fsr = std::clamp(int(v[6]), 0, 1); RendererSetFsr(s_cfg.fsr); Log("options: upscaling %s", s_cfg.fsr ? "FSR 1" : "linear"); }
    if (int(v[4]) != s_cfg.shadows) { s_cfg.shadows = std::clamp(int(v[4]), 0, 2); RendererSetShadowQuality(s_cfg.shadows); Log("options: shadows %s", s_cfg.shadows == 2 ? "off" : s_cfg.shadows ? "high" : "low"); }
    if (std::fabs(v[0] - s_cfg.renderScale) > 0.01f)
    {
        s_cfg.renderScale = std::clamp(v[0], 0.25f, 3.0f);
        RendererSetScale(s_cfg.renderScale);
        Log("options: internal resolution %s", ScaleName(s_cfg.renderScale).c_str());
    }
    if (int(v[1]) != s_cfg.fpsOverlay) { s_cfg.fpsOverlay = std::clamp(int(v[1]), 0, 2); RendererSetOverlay(s_cfg.fpsOverlay); }
    if (int(v[2]) != s_cfg.fpsLimit) { s_cfg.fpsLimit = std::clamp(int(v[2]), 30, 480); GpuSetFrameLimit(s_cfg.fpsLimit); }
    Save();
    int pmNew = std::clamp(int(v[3]), 0, 2);
    if (pmNew != padMode) IniSetInput("onscreen_pad", pmNew == 1 ? "1" : pmNew == 2 ? "0" : "auto");
    if (int(v[7]) != padLayout) IniSetInput("pad_layout", int(v[7]) ? "0" : "1");
    return true;
}
#endif

void VideoOptionsDialog(SDL_Window* w)
{
    HostInputReleaseMouse();
#ifdef BO3_IOS
    if (IosOptionsDialog()) return;
#endif
#ifdef __ANDROID__
    if (AndroidOptionsPanel()) return;   // (the message boxes below only if the panel is missing)
#endif
    for (;;)
    {
        // online players (refreshed every 10 s by the rendezvous): shown on every page of the menu
        const int online = RendezvousOnlineCount();
        const std::string onlineLine = online >= 0 ? "Jugadores online: " + std::to_string(online)
                                                   : std::string("Jugadores online: (solo con cuenta online)");
        std::string text = "Resolución interna: " + ScaleName(s_cfg.renderScale) + "\nVentana / pantalla: " + ResName(w) +
                           "\nPantalla completa: " + (s_cfg.fullscreen ? "ON" : "OFF") +
                           "\nContador de FPS: " + kOverlayNames[s_cfg.fpsOverlay] +
                           "\nLímite de FPS: " + std::to_string(s_cfg.fpsLimit) + "\n" + onlineLine +
                           "\n\nLos cambios se guardan en bo3recomp.ini.\nAtajos: F1 opciones, F2 contador de FPS, F11 o Alt+Enter pantalla completa.";
#ifdef __ANDROID__
        // always full screen, gamepad only: just the options that apply on a phone
        text = "Resolución interna: " + ScaleName(s_cfg.renderScale) + "\nContador de FPS: " + kOverlayNames[s_cfg.fpsOverlay] +
               "\nLímite de FPS: " + std::to_string(s_cfg.fpsLimit) + "\n" + onlineLine + "\n\nLos cambios se guardan en bo3recomp.ini.";
        int a = Ask(w, "Opciones - BO3 Recomp", text,
                    { "Resolución interna...", std::string("Contador de FPS: ") + kOverlayNames[s_cfg.fpsOverlay], "Límite de FPS...",
                      std::string("Mando virtual: ") + (s_cfg.virtualPad ? "ON" : "OFF"), "Cerrar" });
        if (a == 3)
        {
            s_cfg.virtualPad = !s_cfg.virtualPad;
            ShowVirtualPad(s_cfg.virtualPad);
            Save();
            continue;
        }
        static const int kMap[] = { 1, 3, 4, 6, 6 };
        int id = a >= 0 && a < 5 ? kMap[a] : -1;
#else
        int id = Ask(w, "Opciones - BO3 Recomp", text,
                     { std::string("Pantalla completa: ") + (s_cfg.fullscreen ? "ON" : "OFF"), "Resolución interna...", "Tamaño de ventana...",
                       std::string("Contador de FPS: ") + kOverlayNames[s_cfg.fpsOverlay], "Límite de FPS...", "Mouse...", "Gráficos...", "Cerrar" });
#endif
        if (id == 0) VideoOptionsSetFullscreen(w, !s_cfg.fullscreen);
        else if (id == 1) RenderScaleDialog(w);
        else if (id == 2) ResolutionDialog(w);
        else if (id == 3) VideoOptionsCycleOverlay();
        else if (id == 4) FpsLimitDialog(w);
        else if (id == 5) MouseDialog(w);
#ifndef __ANDROID__
        else if (id == 6) GraphicsDialog(w);
#endif
        else break;
    }
}

int VideoOptionsFov() { return s_fovLive.load(); }

// Writes key=value into the [video] section of bo3recomp.ini, leaving the rest alone.
static void IniSetVideoKey(const char* key, const std::string& value)
{
    std::string out, l;
    bool inVideo = false, wrote = false;
    if (FILE* f = fopen(kConfigPath, "r"))
    {
        char line[512];
        while (fgets(line, sizeof(line), f))
        {
            l = line;
            const size_t p = l.find_first_not_of(" \t");
            if (p != std::string::npos && l[p] == '[')
            {
                if (inVideo && !wrote) { out += std::string(key) + "=" + value + "\n"; wrote = true; }
                inVideo = l.compare(p, 7, "[video]") == 0;
            }
            else if (inVideo && p != std::string::npos && l.compare(p, strlen(key), key) == 0 && l.size() > p + strlen(key) && l[p + strlen(key)] == '=')
            {
                out += std::string(key) + "=" + value + "\n";
                wrote = true;
                continue;
            }
            out += l;
        }
        fclose(f);
    }
    if (!wrote) out += std::string(inVideo ? "" : "[video]\n") + key + "=" + value + "\n";
    if (FILE* f = fopen(kConfigPath, "w")) { fputs(out.c_str(), f); fclose(f); }
}

// First start: asks once whether to share this device's shader lists (and receive the ones other devices of the same model sent). Either answer
// receives; only "Aceptar" sends. Not asked without the online backend or in automated runs.
void ShaderShareAsk()
{
    if (getenv("BO3_NO_ACCOUNT_PROMPT") || getenv("BO3_NO_COMMUNITY_LISTS")) return;
    if (ConfigValue("supabase_url").empty() || ConfigValue("supabase_key").empty() || !ConfigValue("share_shader_lists").empty()) return;
    const int c = UiChoice("BO3 Recomp - shaders",
                           "Would you like to help the game load faster on other devices?\n\n"
                           "If you agree, shader lists used by your device are shared with the community database (only identifiers and render state, no game content or personal data), "
                           "and you receive lists from other devices of the same model.\n\n"
                           "If you choose \"Receive only\", nothing is sent, but you still receive lists.",
                           { "Agree (send and receive)", "Receive only" });
    if (c < 0) return;   // (closed: asked again next time)
    IniSetVideoKey("share_shader_lists", c == 0 ? "1" : "0");
    Log("options: shader lists: %s", c == 0 ? "share and receive" : "receive only");
}

bool VideoOptionsSkipIntro()
{
    static const bool on = getenv("BO3_SKIP_INTRO") != nullptr || ConfigValue("skip_intro") == "1";
    return on;
}

void VideoOptionsIdleTick(bool inputActive)
{
    static auto lastActive = std::chrono::steady_clock::now();
    static bool idle = false;
    auto now = std::chrono::steady_clock::now();
    if (inputActive)
    {
        lastActive = now;
        if (idle) { idle = false; GpuSetFrameLimit(s_cfg.fpsLimit); }
        return;
    }
    const double after = s_idleSecondsOverride ? double(s_idleSecondsOverride) : s_idleMinutes * 60.0;
    if (idle || after <= 0 || s_idleFps >= s_cfg.fpsLimit) return;   // (never raises the limit)
    if (std::chrono::duration<double>(now - lastActive).count() >= after)
    {
        idle = true;
        Log("options: no input for %.0f s: frame rate limit %d -> %d", after, s_cfg.fpsLimit, s_idleFps);
        GpuSetFrameLimit(s_idleFps);
    }
}
