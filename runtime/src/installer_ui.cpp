// Linux first-run installer window: the AppImage's "Installation" screen, the same look and steps as the
// Android one (InstallerActivity). The player picks the disc image, the Title Update and the
// Compatibility Packs 1 and 2 (files, .zip or folders, with the desktop's file dialogs) and optional
// DLC; "Install" installs them (setup.cpp, on a worker thread) with a progress bar.
// Drawn with SDL_Renderer + stb_truetype and a system font (fc-match); no font or renderer = the
// dialog wizard instead (setup.cpp RunWizard).
// Tests: BO3_UI_TEST="disc|tu|cp1|cp2[|dlc...]" picks those, BO3_UI_TEST_CONVERT=1 starts right away,
// BO3_UI_SHOT=<file.bmp> saves the window's own image (BO3_UI_SHOT_FRAME = after that many frames).
#ifndef __ANDROID__
#include "setup.h"
#include "app_icon.h"
#include "ios_support.h"
#include "account.h"
#include "http.h"
#include "log.h"

#include <SDL3/SDL.h>

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "stb_truetype.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"
#include "assets.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace
{
struct Rgb { uint8_t r, g, b, a = 255; };
const Rgb BG{ 11, 13, 16 }, CARD{ 24, 27, 32 }, CARD_DONE{ 22, 32, 26 }, CARD_DONE_LINE{ 46, 92, 62 }, LINE{ 44, 49, 57 },
    TEXT{ 236, 238, 241 }, SUB{ 150, 156, 165 }, ACCENT{ 242, 107, 29 }, OK{ 76, 196, 120 }, ERR{ 255, 120, 100 },
    BTN{ 34, 38, 45 }, TRACK{ 40, 45, 53 }, CHIP{ 32, 36, 42 }, WHITE{ 255, 255, 255 };

enum FontId { F_KICK, F_SMALL, F_STATUS, F_BODY, F_CARD, F_BTN, F_TITLE, F_BIG, F_COUNT };
const struct { float size; bool bold; } kSpecs[F_COUNT] = {
    { 12, true }, { 13, false }, { 14, false }, { 15, false }, { 17, true }, { 14, true }, { 28, true }, { 34, true } };

struct Font
{
    stbtt_packedchar latin[224];   // U+0020..U+00FF
    stbtt_packedchar punct[32];    // U+2010..U+202F (dashes, quotes, ellipsis)
    stbtt_packedchar cyr[64];      // U+0410..U+044F (Russian letters; Ð / Ñ draw as Ð / Ðµ)
    float ascent = 0, lineH = 0;
};

// ------------------------------------------------------------------------------ fonts
std::string Run(const std::string& cmd)
{
    std::string out;
#ifndef BO3_IOS   // (no processes to run on iOS)
    if (FILE* p = popen(cmd.c_str(), "r"))
    {
        char b[1024];
        size_t n;
        while ((n = fread(b, 1, sizeof(b), p)) > 0) out.append(b, n);
        pclose(p);
    }
#else
    (void)cmd;
#endif
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}

bool ReadAll(const std::string& p, std::vector<uint8_t>& out)
{
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(n > 0 ? size_t(n) : 0);
    bool ok = n > 0 && fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

// a sans-serif TrueType font of the system (regular or bold)
std::string FindFont(bool bold)
{
#ifdef BO3_IOS
    return IosFontPath(bold);
#endif
#ifdef _WIN32
    {
        const char* wd = getenv("WINDIR");
        std::string dir = std::string(wd ? wd : "C:/Windows") + "/Fonts/";
        std::error_code wec;
        const char* names[] = { bold ? "segoeuib.ttf" : "segoeui.ttf", bold ? "arialbd.ttf" : "arial.ttf", bold ? "tahomabd.ttf" : "tahoma.ttf",
                                bold ? "calibrib.ttf" : "calibri.ttf", bold ? "verdanab.ttf" : "verdana.ttf" };
        for (const char* n : names)
            if (fs::exists(dir + n, wec)) return dir + n;
        // (under Wine, a prefix without Windows fonts: the host's - harmless on a real Windows)
        const char* host[] = { bold ? "Z:/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf" : "Z:/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                               bold ? "Z:/usr/share/fonts/google-noto/NotoSans-Bold.ttf" : "Z:/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
                               bold ? "Z:/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf" : "Z:/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf" };
        for (const char* n : host)
            if (fs::exists(n, wec)) return n;
        return bold ? FindFont(false) : std::string();
    }
#endif
    std::string p = Run(std::string("fc-match -f '%{file}' 'sans-serif:style=") + (bold ? "Bold" : "Regular") + "' 2>/dev/null");
    std::error_code ec;
    if (!p.empty() && fs::exists(p, ec) && (p.ends_with(".ttf") || p.ends_with(".otf") || p.ends_with(".TTF"))) return p;
    const char* regular[] = { "/usr/share/fonts/google-noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf" };
    const char* boldf[] = { "/usr/share/fonts/google-noto/NotoSans-Bold.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" };
    for (const char* c : bold ? boldf : regular)
        if (fs::exists(c, ec)) return c;
    return bold ? FindFont(false) : std::string();
}

uint32_t NextCp(const std::string& s, size_t& i)
{
    uint8_t c = uint8_t(s[i++]);
    if (c < 0x80) return c;
    int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    uint32_t cp = c & (0x3F >> extra);
    for (int k = 0; k < extra && i < s.size(); k++) cp = cp << 6 | (uint8_t(s[i++]) & 0x3F);
    return cp;
}

// ------------------------------------------------------------------------------ the window
struct Pick
{
    std::string path, name, err, via;   // via: chosen in another card (a folder with both packs)
    bool folder = false, zip = false, ok = false, installed = false;
};

const char* kTitles[4] = { "Disc image", "Title Update", "Compatibility Pack 1", "Compatibility Pack 2" };
const char* kHints[4] = {
    "Your Xbox 360 Black Ops III disc: .iso, .zar or .zip.",
    "TU 8 (file tu00000001_00000000), its .zip or extracted folder.",
    "Free Xbox Live pack: file, .zip or folder. The 00000002 folder installs all DLC it contains.",
    "The other free pack (or the same 00000002 folder)." };
const char* kWrong[4] = { "Not a Black Ops III disc image (.iso or .zar).", "Not the Black Ops III Title Update.",
    "Not Compatibility Pack 1.", "Not Compatibility Pack 2." };

// file dialog results (SDL may call back from another thread)
std::mutex g_dlgMutex;
std::vector<std::pair<int, std::vector<std::string>>> g_dlgResults;
std::atomic<bool> g_dlgOpen{ false };

void SDLCALL OnDialog(void* user, const char* const* list, int)
{
    int slot = int(reinterpret_cast<intptr_t>(user));
    std::vector<std::string> got;
    if (!list) LogWarn("installer: file dialog failed: %s", SDL_GetError());
    else for (; *list; list++) got.push_back(*list);
    std::lock_guard<std::mutex> l(g_dlgMutex);
    g_dlgResults.push_back({ slot, std::move(got) });
    g_dlgOpen = false;
}

// installation progress (worker thread -> window)
std::mutex g_progMutex;
int g_pct = 0;
std::string g_status, g_message;
void Progress(const char* text, int pct)
{
    std::lock_guard<std::mutex> l(g_progMutex);
    if (pct < 0) g_message = text;
    else { g_pct = pct; g_status = text; }
}
void Status(const std::string& text)
{
    std::lock_guard<std::mutex> l(g_progMutex);
    g_status = text;
}

std::string Quote(const std::string& s)
{
    std::string q = "'";
    for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

// a .zip into dst (unzip, 7z or Python - one of them is on any desktop)
bool Unzip(const std::string& zip, const std::string& dst)
{
    std::error_code ec;
    fs::create_directories(dst, ec);
#ifdef BO3_IOS
    return IosUnzip(zip, dst);
#else
#ifdef _WIN32
    // tar.exe (bsdtar, in Windows 10 1803+) reads zips natively and fast; Expand-Archive crawls (its progress bar
    // alone makes a zip of many small files take many minutes on a slow PC): .NET's ZipFile without progress is the fallback
    std::string d = dst, z = zip;
    for (char& c : d) if (c == '/') c = '\\';
    for (char& c : z) if (c == '/') c = '\\';
    if (system(("tar -xf \"" + z + "\" -C \"" + d + "\"").c_str()) == 0) return true;
    return system(("powershell -NoProfile -Command \"$ProgressPreference='SilentlyContinue'; Add-Type -AssemblyName System.IO.Compression.FileSystem; "
                   "[IO.Compression.ZipFile]::ExtractToDirectory('" + z + "', '" + d + "')\"").c_str()) == 0;
#endif
    if (system("command -v unzip >/dev/null 2>&1") == 0) return system(("unzip -q -o " + Quote(zip) + " -d " + Quote(dst)).c_str()) == 0;
    if (system("command -v 7z >/dev/null 2>&1") == 0) return system(("7z x -y -bd " + Quote("-o" + dst) + " " + Quote(zip) + " >/dev/null").c_str()) == 0;
    return system(("python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' " + Quote(zip) + " " + Quote(dst)).c_str()) == 0;
#endif
}

bool IsZip(const std::string& p)
{
    std::string e = fs::path(p).extension().string();
    for (char& c : e) c = char(tolower((unsigned char)c));
    return e == ".zip";
}

class InstallerWindow
{
public:
    SDL_Window* win = nullptr;
    SDL_Renderer* ren = nullptr;
    SDL_Texture* atlas = nullptr;
    int atlasDim = 2048;   // (square, set when the fonts are baked)
    Font f[F_COUNT];
    float k = 1;                 // pixels per design unit
    float mx = -1, my = -1;      // mouse, pixels
    bool click = false;
    float cx = 0, cy = 0;        // click position, pixels
    float scroll = 0, contentH = 0, outW = 0, outH = 0;
    bool zombies = false;
    int initW = 700, initH = 900;   // window size in design units (the launcher is wider)

    Pick picks[4];
    std::vector<Pick> extra;
    std::string lastDir;
    enum { IDLE, RUNNING, DONE, FAILED } state = IDLE;
    std::thread worker;
    std::atomic<int> result{ -1 };
    uint64_t doneAt = 0;

    bool Init()
    {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) { LogWarn("installer: SDL video: %s", SDL_GetError()); return false; }
        std::string reg = FindFont(false), bold = FindFont(true);
        if (reg.empty()) { LogWarn("installer: no system font found"); return false; }
        float cs = SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay());
        if (cs <= 0) cs = 1;
        SDL_Rect usable{};
        SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &usable);
        int w = int(initW * cs), h = int(initH * cs);
        if (usable.h > 0) h = std::min(h, usable.h - int(60 * cs));
        win = SDL_CreateWindow("BO3 Recomp - Installation", w, h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
        if (!win) { LogWarn("installer: window: %s", SDL_GetError()); return false; }
        SetAppIcon(win);
        ren = SDL_CreateRenderer(win, nullptr);
        if (!ren) { LogWarn("installer: renderer: %s", SDL_GetError()); return false; }
        SDL_SetRenderVSync(ren, 1);
        k = SDL_GetWindowDisplayScale(win);
        if (k <= 0) k = 1;
        if (!BakeFonts(reg, bold)) return false;
        Log("installer: window %dx%d, scale %.2f, fonts %s / %s, renderer %s", w, h, k, reg.c_str(), bold.c_str(), SDL_GetRendererName(ren));
        return true;
    }

    bool BakeFonts(const std::string& reg, const std::string& bold)
    {
        std::vector<uint8_t> data[2];
        if (!ReadAll(reg, data[0]) || !ReadAll(bold, data[1])) return false;
#ifdef BO3_IOS
        const int W = 4096, H = 4096;   // (a phone's pixel density makes the glyphs large: 2048 does not hold them)
#else
        const int W = 2048, H = 2048;
#endif
        atlasDim = W;
        std::vector<uint8_t> alpha(size_t(W) * H);
        stbtt_pack_context pc;
        if (!stbtt_PackBegin(&pc, alpha.data(), W, H, 0, 1, nullptr)) return false;
        stbtt_PackSetOversampling(&pc, 2, 1);
        for (int i = 0; i < F_COUNT; i++)
        {
            const uint8_t* d = data[kSpecs[i].bold ? 1 : 0].data();
            float px = kSpecs[i].size * k * 1.15f;   // (Android sp ~ a bit larger than the em size)
            stbtt_pack_range r[3] = {};
            r[0].font_size = px; r[0].first_unicode_codepoint_in_range = 0x20; r[0].num_chars = 224; r[0].chardata_for_range = f[i].latin;
            r[1].font_size = px; r[1].first_unicode_codepoint_in_range = 0x2010; r[1].num_chars = 32; r[1].chardata_for_range = f[i].punct;
            r[2].font_size = px; r[2].first_unicode_codepoint_in_range = 0x410; r[2].num_chars = 64; r[2].chardata_for_range = f[i].cyr;
            if (!stbtt_PackFontRanges(&pc, d, 0, r, 3)) { LogWarn("installer: font atlas full"); stbtt_PackEnd(&pc); return false; }
            stbtt_fontinfo fi;
            stbtt_InitFont(&fi, d, stbtt_GetFontOffsetForIndex(d, 0));
            int asc, desc, gap;
            stbtt_GetFontVMetrics(&fi, &asc, &desc, &gap);
            float sc = stbtt_ScaleForPixelHeight(&fi, px);
            f[i].ascent = asc * sc;
            f[i].lineH = (asc - desc + gap) * sc;
        }
        stbtt_PackEnd(&pc);
        std::vector<uint32_t> rgba(size_t(W) * H);
        for (size_t i = 0; i < rgba.size(); i++) rgba[i] = 0x00FFFFFFu | uint32_t(alpha[i]) << 24;
        atlas = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STATIC, W, H);
        if (!atlas) return false;
        SDL_UpdateTexture(atlas, nullptr, rgba.data(), W * 4);
        SDL_SetTextureBlendMode(atlas, SDL_BLENDMODE_BLEND);
        return true;
    }

    // ---------------------------------------------------------------- drawing
    static SDL_FColor FC(Rgb c) { return { c.r / 255.f, c.g / 255.f, c.b / 255.f, c.a / 255.f }; }

    void FillRound(float x, float y, float w, float h, float r, Rgb c)
    {
        r = std::min({ r, w / 2, h / 2 });
        std::vector<SDL_Vertex> v;
        std::vector<int> idx;
        SDL_FColor col = FC(c);
        v.push_back({ { x + w / 2, y + h / 2 }, col, { 0, 0 } });
        const int seg = 8;
        const float cxs[4] = { x + w - r, x + r, x + r, x + w - r }, cys[4] = { y + r, y + r, y + h - r, y + h - r };
        for (int q = 0; q < 4; q++)
            for (int s = 0; s <= seg; s++)
            {
                float a = (q * 90 + s * 90.f / seg) * float(M_PI) / 180;
                v.push_back({ { cxs[q] + std::cos(a) * r, cys[q] - std::sin(a) * r }, col, { 0, 0 } });
            }
        int n = int(v.size()) - 1;
        for (int i = 1; i <= n; i++) { idx.push_back(0); idx.push_back(i); idx.push_back(i % n + 1); }
        SDL_RenderGeometry(ren, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
    }

    void Panel(float x, float y, float w, float h, float r, Rgb fill, Rgb line)
    {
        FillRound(x, y, w, h, r, line);
        FillRound(x + k, y + k, w - 2 * k, h - 2 * k, r - k, fill);
    }

    const stbtt_packedchar* Glyph(FontId id, uint32_t cp)
    {
        if (cp >= 0x20 && cp < 0x100) return &f[id].latin[cp - 0x20];
        if (cp >= 0x2010 && cp < 0x2030) return &f[id].punct[cp - 0x2010];
        if (cp >= 0x410 && cp < 0x450) return &f[id].cyr[cp - 0x410];
        if (cp == 0x401) return &f[id].cyr[0x415 - 0x410];
        if (cp == 0x451) return &f[id].cyr[0x435 - 0x410];
        return &f[id].latin['?' - 0x20];
    }

    float Measure(FontId id, const std::string& s)
    {
        float w = 0;
        for (size_t i = 0; i < s.size();) w += Glyph(id, NextCp(s, i))->xadvance;
        return w;
    }

    void Text(FontId id, float x, float y, const std::string& s, Rgb c)
    {
        std::vector<SDL_Vertex> v;
        std::vector<int> idx;
        SDL_FColor col = FC(c);
        float px = x, py = y + f[id].ascent;
        for (size_t i = 0; i < s.size();)
        {
            stbtt_aligned_quad q;
            const stbtt_packedchar* g = Glyph(id, NextCp(s, i));
            stbtt_packedchar tmp = *g;
            float ox = px, oy = py;
            stbtt_GetPackedQuad(&tmp, atlasDim, atlasDim, 0, &ox, &oy, &q, 0);
            px += g->xadvance;
            int b = int(v.size());
            v.push_back({ { q.x0, q.y0 }, col, { q.s0, q.t0 } });
            v.push_back({ { q.x1, q.y0 }, col, { q.s1, q.t0 } });
            v.push_back({ { q.x1, q.y1 }, col, { q.s1, q.t1 } });
            v.push_back({ { q.x0, q.y1 }, col, { q.s0, q.t1 } });
            int t[6] = { b, b + 1, b + 2, b, b + 2, b + 3 };
            idx.insert(idx.end(), t, t + 6);
        }
        if (!v.empty()) SDL_RenderGeometry(ren, atlas, v.data(), int(v.size()), idx.data(), int(idx.size()));
    }

    std::vector<std::string> Wrap(FontId id, const std::string& s, float maxW)
    {
        std::vector<std::string> lines;
        size_t start = 0;
        while (start <= s.size())
        {
            size_t nl = s.find('\n', start);
            std::string para = s.substr(start, nl == std::string::npos ? std::string::npos : nl - start);
            std::string line;
            size_t p = 0;
            while (p < para.size())
            {
                size_t sp = para.find(' ', p);
                std::string word = para.substr(p, sp == std::string::npos ? std::string::npos : sp - p);
                std::string tryLine = line.empty() ? word : line + " " + word;
                if (!line.empty() && Measure(id, tryLine) > maxW) { lines.push_back(line); line = word; }
                else line = tryLine;
                if (sp == std::string::npos) break;
                p = sp + 1;
            }
            lines.push_back(line);
            if (nl == std::string::npos) break;
            start = nl + 1;
        }
        return lines;
    }

    float TextBlock(FontId id, float x, float y, float maxW, const std::string& s, Rgb c, bool draw = true)
    {
        auto lines = Wrap(id, s, maxW);
        float lh = f[id].lineH * 1.12f;
        if (draw)
            for (size_t i = 0; i < lines.size(); i++) Text(id, x, y + i * lh, lines[i], c);
        return lines.size() * lh;
    }

    bool Inside(float x, float y, float w, float h, float px, float py) { return px >= x && px < x + w && py >= y && py < y + h; }

    // button: true when clicked this frame
    virtual void OnWidget(float, float, float, float) {}   // (the launcher: a widget for pad / keyboard navigation)
    bool Button(float x, float y, float w, float h, const std::string& label, bool primary, bool enabled)
    {
        if (enabled) OnWidget(x, y, w, h);
        bool hover = enabled && Inside(x, y, w, h, mx, my);
        Rgb fill = primary ? ACCENT : BTN;
        if (!enabled) fill = primary ? Rgb{ 90, 60, 44 } : Rgb{ 28, 31, 36 };
        else if (hover) fill = primary ? Rgb{ 255, 130, 60 } : Rgb{ 46, 51, 60 };
        if (primary) FillRound(x, y, w, h, 14 * k, fill);
        else Panel(x, y, w, h, h / 2, fill, LINE);
        Rgb tc = !enabled ? Rgb{ 110, 114, 120 } : primary ? WHITE : TEXT;
        FontId fid = primary ? F_CARD : F_BTN;
        Text(fid, x + (w - Measure(fid, label)) / 2, y + (h - f[fid].lineH) / 2, label, tc);
        return enabled && click && Inside(x, y, w, h, cx, cy);
    }

    void Check(float x, float y, float s, Rgb c)
    {
        // a check mark from two thick strokes
        auto stroke = [&](float x0, float y0, float x1, float y1) {
            float dx = x1 - x0, dy = y1 - y0, l = std::sqrt(dx * dx + dy * dy), t = s * 0.09f;
            float nx = -dy / l * t, ny = dx / l * t;
            SDL_FColor col = FC(c);
            SDL_Vertex v[4] = { { { x0 + nx, y0 + ny }, col, {} }, { { x1 + nx, y1 + ny }, col, {} },
                                { { x1 - nx, y1 - ny }, col, {} }, { { x0 - nx, y0 - ny }, col, {} } };
            int i[6] = { 0, 1, 2, 0, 2, 3 };
            SDL_RenderGeometry(ren, nullptr, v, 4, i, 6);
        };
        stroke(x + s * 0.25f, y + s * 0.52f, x + s * 0.43f, y + s * 0.70f);
        stroke(x + s * 0.43f, y + s * 0.70f, x + s * 0.76f, y + s * 0.32f);
    }

    // ---------------------------------------------------------------- picking
    void OpenDialog(int slot, bool folder, bool many)
    {
        if (g_dlgOpen || state == RUNNING) return;
        g_dlgOpen = true;
        const char* loc = lastDir.empty() ? (getenv("HOME") ? getenv("HOME") : getenv("USERPROFILE")) : lastDir.c_str();
        static const SDL_DialogFileFilter discFilter[] = { { "Xbox 360 disc (.iso, .zar, .zip)", "iso;zar;zip" }, { "All files", "*" } };
#ifdef BO3_IOS
        (void)loc; (void)discFilter;
        IosPickFiles(folder, many, OnDialog, reinterpret_cast<void*>(intptr_t(slot)));
        return;
#endif
        if (folder) SDL_ShowOpenFolderDialog(OnDialog, reinterpret_cast<void*>(intptr_t(slot)), win, loc, false);
        else if (slot == 0) SDL_ShowOpenFileDialog(OnDialog, reinterpret_cast<void*>(intptr_t(slot)), win, discFilter, 2, loc, false);
        else SDL_ShowOpenFileDialog(OnDialog, reinterpret_cast<void*>(intptr_t(slot)), win, nullptr, 0, loc, many);
    }

    void Choose(int i, const std::string& path)
    {
        Pick p;
        p.path = path;
        p.folder = fs::is_directory(path);
        p.name = fs::path(path).filename().string() + (p.folder ? " (folder)" : "");
        lastDir = (p.folder ? fs::path(path).parent_path() : fs::path(path).parent_path()).string();
        if (IsZip(path)) { p.zip = true; p.ok = true; picks[i] = p; return; }
        SetupProbe pr = SetupProbePath(path);
        bool good = i == 0 ? pr.discs > 0 : i == 1 ? pr.updates > 0 : i == 2 ? pr.cp1 : pr.cp2;
        if (!good)
        {
            // the other pack (or the other card's kind): put it where it belongs
            if (i >= 2 && (pr.cp1 || pr.cp2)) { Choose(pr.cp1 ? 2 : 3, path); picks[i].err = kWrong[i]; picks[i].ok = false; return; }
            p.err = kWrong[i];
            picks[i] = p;
            return;
        }
        p.ok = true;
        picks[i] = p;
        // a folder (00000002) with both packs fills both cards
        int other = i == 2 ? 3 : i == 3 ? 2 : -1;
        if (other >= 0 && (other == 2 ? pr.cp1 : pr.cp2) && !picks[other].ok)
        {
            Pick o = p;
            o.via = p.name;
            picks[other] = o;
        }
        Log("installer: card %d <- %s (discs %d, updates %d, dlcs %d%s%s)", i, path.c_str(), pr.discs, pr.updates, pr.dlcs, pr.cp1 ? ", CP1" : "", pr.cp2 ? ", CP2" : "");
    }

    void AddExtra(const std::string& path)
    {
        Pick p;
        p.path = path;
        p.folder = fs::is_directory(path);
        p.name = fs::path(path).filename().string() + (p.folder ? " (folder)" : "");
        lastDir = fs::path(path).parent_path().string();
        if (IsZip(path)) p.zip = p.ok = true;
        else
        {
            SetupProbe pr = SetupProbePath(path);
            p.ok = pr.dlcs > 0;
            if (!p.ok) p.err = "\"" + p.name + "\" is not a Black Ops III content package.";
        }
        for (auto& e : extra) if (e.path == path) return;
        extra.push_back(p);
    }

    void HandleDialogs()
    {
        std::vector<std::pair<int, std::vector<std::string>>> res;
        {
            std::lock_guard<std::mutex> l(g_dlgMutex);
            res.swap(g_dlgResults);
        }
        for (auto& [slot, files] : res)
        {
            if (files.empty()) continue;
            if (slot >= 20) for (auto& p : files) AddExtra(p);
            else Choose(slot % 10, files[0]);
        }
    }

    bool AllChosen()
    {
        for (auto& p : picks) if (!p.ok && !p.installed) return false;
        for (auto& e : extra) if (!e.ok) return false;
        return true;
    }

    // ---------------------------------------------------------------- installing
    void Start()
    {
        if (state == RUNNING || !AllChosen()) return;
        state = RUNNING;
        {
            std::lock_guard<std::mutex> l(g_progMutex);
            g_pct = 0; g_status = "Preparing"; g_message.clear();
        }
        std::vector<Pick> todo;
        for (auto& p : picks) if (p.ok) todo.push_back(p);
        for (auto& e : extra) todo.push_back(e);
        if (worker.joinable()) worker.join();
        worker = std::thread([todo]() {
            std::vector<std::pair<std::string, std::string>> files;
            std::vector<std::string> seen;
            std::error_code ec;
            int n = 0;
            bool ok = true;
            for (auto& p : todo)
            {
                if (std::find(seen.begin(), seen.end(), p.path) != seen.end()) continue;   // (one folder for both packs)
                seen.push_back(p.path);
                std::string path = p.path;
                if (p.zip)
                {
                    // into "instalar-carpetas": the installer moves what is there instead of copying it
                    std::string dst = "instalar-carpetas/zip" + std::to_string(n++);
                    fs::remove_all(dst, ec);
                    Status("Descomprimiendo " + p.name + "...");
                    Log("installer: unzipping %s", p.path.c_str());
                    if (!Unzip(p.path, dst))
                    {
                        Progress(("Could not extract \"" + p.name + "\" (check free space and archive integrity).").c_str(), -1);
                        ok = false;
                        break;
                    }
                    path = dst;
                }
                files.push_back({ path, p.name });
            }
            if (ok) ok = SetupGameDataFrom(files, Progress);
            fs::remove_all("instalar-carpetas", ec);
            g_result.store(ok ? 1 : 0);
        });
    }
    static std::atomic<int> g_result;

    // ---------------------------------------------------------------- one frame
    void Frame()
    {
        int ow, oh;
        SDL_GetRenderOutputSize(ren, &ow, &oh);
        outW = float(ow); outH = float(oh);
        // background: dark, warm at the top
        {
            SDL_FColor top = FC({ 28, 20, 16 }), bot = FC(BG);
            float gh = outH * 0.45f;
            SDL_Vertex v[4] = { { { 0, 0 }, top, {} }, { { outW, 0 }, top, {} }, { { outW, gh }, bot, {} }, { { 0, gh }, bot, {} } };
            int i[6] = { 0, 1, 2, 0, 2, 3 };
            SDL_SetRenderDrawColor(ren, BG.r, BG.g, BG.b, 255);
            SDL_RenderClear(ren);
            SDL_RenderGeometry(ren, nullptr, v, 4, i, 6);
        }
        float pad = 20 * k;
        float colW = std::min(outW - 2 * pad, 640 * k);
        float x0 = (outW - colW) / 2;
        float y = 28 * k - scroll;
        bool busy = state == RUNNING || state == DONE;

        // header
        Text(F_KICK, x0, y, zombies ? "BO3 RECOMP · ZOMBIES" : "BO3 RECOMP · MULTIPLAYER", ACCENT);
        y += f[F_KICK].lineH + 2 * k;
        Text(F_TITLE, x0, y, "Installation", TEXT);
        y += f[F_TITLE].lineH + 12 * k;
        y += TextBlock(F_BODY, x0, y, colW,
                       "Select the files from your copy of Call of Duty: Black Ops III for Xbox 360. Once all four are selected, "
                       "tap Install to prepare them in the game folder.", SUB);
        y += 8 * k;
        {
            float cxp = x0;
            for (const char* c : { "A few minutes", "8 GB free" })
            {
                float w = Measure(F_SMALL, c) + 24 * k, h = f[F_SMALL].lineH + 12 * k;
                FillRound(cxp, y, w, h, h / 2, CHIP);
                Text(F_SMALL, cxp + 12 * k, y + 6 * k, c, TEXT);
                cxp += w + 8 * k;
            }
            y += f[F_SMALL].lineH + 12 * k;
        }

        // the four steps + optional DLC
        for (int i = 0; i < 5; i++)
        {
            y += 12 * k;
            bool isExtra = i == 4;
            Pick* p = isExtra ? nullptr : &picks[i];
            bool done = isExtra ? (!extra.empty() && std::all_of(extra.begin(), extra.end(), [](const Pick& e) { return e.ok; }))
                                : (p->ok || p->installed);
            std::string title = isExtra ? "Other DLC (optional)" : kTitles[i];
            std::string hint = isExtra ? "Map packs and other content: select multiple files (or .zip archives), or a folder." : kHints[i];
            std::string label;
            Rgb lc = SUB;
            if (isExtra)
            {
                int bad = 0;
                std::string err;
                for (auto& e : extra) if (!e.ok) { bad++; err = e.err; }
                if (extra.empty()) label = "None";
                else if (bad) { label = err + (bad > 1 ? " (and " + std::to_string(bad - 1) + " more)" : ""); lc = ERR; }
                else { label = std::to_string(extra.size()) + " selected"; lc = OK; }
            }
            else if (!p->err.empty()) { label = (p->name.empty() ? "" : p->name + ": ") + p->err; lc = ERR; }
            else if (!p->via.empty()) { label = "Included in " + p->via; lc = OK; }
            else if (p->ok) { label = p->name + (p->zip ? " (checked during installation)" : ""); lc = OK; }
            else if (p->installed) { label = "Already installed"; lc = OK; }
            else label = "Not selected";

            float ip = 16 * k, badge = 32 * k;
            float tx = x0 + ip + badge + 12 * k, tw = colW - (tx - x0) - ip;
            // label on the left of the buttons' row
            const char* b1 = isExtra ? "Files" : i == 0 ? "Select" : "File";
            float w2 = Measure(F_BTN, "Folder") + 36 * k, w1 = Measure(F_BTN, b1) + 36 * k, w3 = Measure(F_BTN, "Remove") + 36 * k;
            float bw = w1 + (i > 0 ? w2 + 8 * k : 0) + (isExtra && !extra.empty() ? w3 + 8 * k : 0);
            float lw = std::max(colW - (tx - x0) - ip - bw - 16 * k, 120 * k);
            float th = f[F_CARD].lineH, hh = TextBlock(F_SMALL, 0, 0, tw, hint, SUB, false), lh = TextBlock(F_SMALL, 0, 0, lw, label, lc, false);
            float bh = 36 * k;
            float row = std::max(lh, bh);
            float h = ip + th + 4 * k + hh + 12 * k + row + ip;
            Panel(x0, y, colW, h, 16 * k, done ? CARD_DONE : CARD, done ? CARD_DONE_LINE : LINE);
            // badge
            float bx = x0 + ip, by = y + ip;
            FillRound(bx, by, badge, badge, badge / 2, done ? OK : TRACK);
            if (done) Check(bx, by, badge, Rgb{ 10, 30, 16 });
            else
            {
                std::string n = isExtra ? "+" : std::to_string(i + 1);
                Text(F_CARD, bx + (badge - Measure(F_CARD, n)) / 2, by + (badge - f[F_CARD].lineH) / 2, n, TEXT);
            }
            float ty = y + ip;
            Text(F_CARD, tx, ty, title, TEXT);
            ty += th + 4 * k;
            ty += TextBlock(F_SMALL, tx, ty, tw, hint, SUB);
            ty += 12 * k;
            TextBlock(F_SMALL, tx, ty + (row - lh) / 2, lw, label, lc);
            // buttons, right-aligned
            float by2 = ty + (row - bh) / 2, bxr = x0 + colW - ip;
            bool can = !busy && !g_dlgOpen;
            if (i > 0)
            {
                if (Button(bxr - w2, by2, w2, bh, "Folder", false, can)) OpenDialog(isExtra ? 21 : 10 + i, true, false);
                bxr -= w2 + 8 * k;
            }
            if (Button(bxr - w1, by2, w1, bh, b1, false, can)) OpenDialog(isExtra ? 20 : i, false, isExtra);
            if (isExtra && !extra.empty())
            {
                if (Button(bxr - w1 - 8 * k - w3, by2, w3, bh, "Remove", false, can)) extra.clear();
            }
            y += h;
        }

        // convert / progress
        y += 22 * k;
        if (state == IDLE)
        {
            if (Button(x0, y, colW, 52 * k, "Install", true, AllChosen() && !g_dlgOpen)) Start();
            y += 52 * k;
        }
        else
        {
            int pct;
            std::string status, msg;
            {
                std::lock_guard<std::mutex> l(g_progMutex);
                pct = g_pct; status = g_status; msg = g_message;
            }
            float ip = 18 * k;
            float iw = colW - 2 * ip;
            std::string big = state == DONE ? "Done" : state == FAILED ? "Installation failed" : std::to_string(pct) + "%";
            Rgb bc = state == DONE ? OK : state == FAILED ? ERR : TEXT;
            std::string line = state == DONE ? "Starting the game..." : state == FAILED ? (msg.empty() ? status : msg) : status;
            FontId bf = state == FAILED ? F_TITLE : F_BIG;
            float lh = TextBlock(F_STATUS, 0, 0, iw, line, SUB, false);
            float h = ip + f[bf].lineH + 8 * k + 10 * k + 12 * k + lh + ip + (state == FAILED ? 52 * k : 0);
            Panel(x0, y, colW, h, 16 * k, CARD, LINE);
            float yy = y + ip;
            if (state == DONE) { Check(x0 + ip - 6 * k, yy + 2 * k, f[bf].lineH * 0.9f, OK); Text(bf, x0 + ip + f[bf].lineH * 0.8f, yy, big, bc); }
            else Text(bf, x0 + ip, yy, big, bc);
            yy += f[bf].lineH + 8 * k;
            FillRound(x0 + ip, yy, iw, 10 * k, 5 * k, TRACK);
            float fw = iw * std::clamp(state == DONE ? 100 : pct, 0, 100) / 100.f;
            if (fw > 1) FillRound(x0 + ip, yy, std::max(fw, 10 * k), 10 * k, 5 * k, state == FAILED ? ERR : state == DONE ? OK : ACCENT);
            yy += 10 * k + 12 * k;
            yy += TextBlock(F_STATUS, x0 + ip, yy, iw, line, state == FAILED ? TEXT : SUB);
            if (state == FAILED)
            {
                yy += 12 * k;
                if (Button(x0 + ip, yy, iw, 40 * k, "Try again", true, true)) state = IDLE;
            }
            y += h;
        }
        y += 28 * k;
        contentH = y + scroll;
        float maxScroll = std::max(0.f, contentH - outH);
        scroll = std::clamp(scroll, 0.f, maxScroll);
        // scroll bar
        if (maxScroll > 0)
        {
            float bh = outH * outH / contentH, by = (outH - bh) * scroll / maxScroll;
            FillRound(outW - 8 * k, by + 2 * k, 4 * k, bh - 4 * k, 2 * k, Rgb{ 70, 76, 86 });
        }
        click = false;
    }

    void Shot(const char* path)
    {
        if (SDL_Surface* s = SDL_RenderReadPixels(ren, nullptr))
        {
            SDL_SaveBMP(s, path);
            SDL_DestroySurface(s);
            Log("installer: window image saved to %s", path);
        }
    }

    int Loop()
    {
        bool part[4];
        SetupInstalledParts(part);
        for (int i = 0; i < 4; i++) picks[i].installed = part[i];
        if (const char* t = getenv("BO3_UI_TEST"))
        {
            std::string s = t;
            int i = 0;
            size_t pos = 0;
            while (pos <= s.size())
            {
                size_t e = s.find('|', pos);
                std::string p = s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
                if (!p.empty()) { if (i < 4) Choose(i, p); else AddExtra(p); }
                i++;
                if (e == std::string::npos) break;
                pos = e + 1;
            }
            if (getenv("BO3_UI_TEST_CONVERT")) Start();
        }
        const char* shot = getenv("BO3_UI_SHOT");
        int shotFrame = getenv("BO3_UI_SHOT_FRAME") ? atoi(getenv("BO3_UI_SHOT_FRAME")) : 10;
        int frames = 0;
        for (;;)
        {
            SDL_Event e;
            bool any = SDL_WaitEventTimeout(&e, state == RUNNING || shot ? 50 : 250);
            while (any)
            {
                float dens = SDL_GetWindowPixelDensity(win);
                switch (e.type)
                {
                case SDL_EVENT_QUIT:
                case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                    if (state != RUNNING) { Close(); return 0; }
                    break;
                case SDL_EVENT_MOUSE_MOTION: mx = e.motion.x * dens; my = e.motion.y * dens; break;
                case SDL_EVENT_MOUSE_BUTTON_UP:
                    if (e.button.button == SDL_BUTTON_LEFT) { click = true; cx = e.button.x * dens; cy = e.button.y * dens; }
                    break;
                case SDL_EVENT_MOUSE_WHEEL: scroll -= e.wheel.y * 60 * k; break;
#ifdef BO3_IOS
                case SDL_EVENT_FINGER_MOTION: { int ww = 0, wh = 0; SDL_GetWindowSizeInPixels(win, &ww, &wh); scroll -= e.tfinger.dy * float(wh); break; }   // (drag to scroll)
#endif
                case SDL_EVENT_KEY_DOWN:
                    if (e.key.key == SDLK_DOWN || e.key.key == SDLK_PAGEDOWN) scroll += (e.key.key == SDLK_DOWN ? 60 : 400) * k;
                    if (e.key.key == SDLK_UP || e.key.key == SDLK_PAGEUP) scroll -= (e.key.key == SDLK_UP ? 60 : 400) * k;
                    break;
                default: break;
                }
                any = SDL_PollEvent(&e);
            }
            HandleDialogs();
            if (state == RUNNING && g_result.load() >= 0)
            {
                if (worker.joinable()) worker.join();
                bool ok = g_result.exchange(-1) == 1;
                state = ok ? DONE : FAILED;
                doneAt = SDL_GetTicks();
                Log("installer: %s", ok ? "installed" : "failed");
                if (!ok) { bool p2[4]; SetupInstalledParts(p2); for (int i = 0; i < 4; i++) picks[i].installed = p2[i]; }
            }
            Frame();
            if (shot && ++frames == shotFrame) Shot(shot);   // (before presenting: the back buffer is undefined after)
            SDL_RenderPresent(ren);
            if (state == DONE && SDL_GetTicks() - doneAt > 1500) { Close(); return 1; }
        }
    }

    void Close()
    {
        if (atlas) SDL_DestroyTexture(atlas);
        if (ren) SDL_DestroyRenderer(ren);
        if (win) SDL_DestroyWindow(win);
        atlas = nullptr; ren = nullptr; win = nullptr;
    }
};
std::atomic<int> InstallerWindow::g_result{ -1 };
}

// ================================================================================================
// The launcher (desktop): what the AppImage opens (AppRun: "bo3_mp --launcher"). Tabs - Jugar, Cuenta, Online,
// Ajustes, Instalación - like the Android launcher; it starts the game as a child process (bo3_mp / bo3_zm
// next to this binary), waits for it, and comes back with the play time added to stats.txt.
// ================================================================================================
std::string ConfigValue(const char* key);   // xam.cpp: bo3recomp.ini value or the compiled-in backend

namespace
{
class LauncherWindow : public InstallerWindow
{
public:
    int tab = 0;
    bool home = true;        // the home screen (key art, PLAY, four tiles); the tabs are its other screens
    int latencyMs = -1;
    int settingsPage = -1;   // Settings: -1 the tiles, else the page of that tile
    // pad / keyboard navigation: the widgets drawn in a frame, the focused one (orange outline once a pad or key was used)
    std::vector<SDL_FRect> wCur, wPrev;
    int focus = 0;
    bool padMode = false, padActivate = false;
    SDL_Gamepad* pad = nullptr;
    bool stickDir[4] = {}, trigDown[2] = {};
    void OnWidget(float x, float y, float w, float h) override { Reg(x, y, w, h); }
    void Reg(float x, float y, float w, float h)
    {
        int i = int(wCur.size());
        wCur.push_back({ x, y, w, h });
        if (padMode && i == focus) Ring(x - 3 * k, y - 3 * k, w + 6 * k, h + 6 * k, 6 * k, 2.4f * k, Rgb{ 255, 150, 50, 255 });
    }
    void Nav(int dx, int dy)
    {
        padMode = true;
        if (wPrev.empty()) return;
        if (focus < 0 || focus >= int(wPrev.size())) { focus = 0; return; }
        const SDL_FRect& c = wPrev[focus];
        float ccx = c.x + c.w / 2, ccy = c.y + c.h / 2, best = 1e30f;
        int bi = -1;
        for (int i = 0; i < int(wPrev.size()); i++)
        {
            if (i == focus) continue;
            float ox = wPrev[i].x + wPrev[i].w / 2 - ccx, oy = wPrev[i].y + wPrev[i].h / 2 - ccy;
            float along = dx ? ox * dx : oy * dy, across = dx ? std::fabs(oy) : std::fabs(ox);
            if (along < 6 * k) continue;
            float sc = along + 2.5f * across;
            if (sc < best) { best = sc; bi = i; }
        }
        if (bi >= 0) focus = bi;
    }
    void SwitchTab(int d) { if (home) return; tab = (tab - 1 + 4 + d) % 4 + 1; scroll = 0; settingsPage = -1; focus = 0; wPrev.clear(); }   // (1..4: the home screen is the play screen)
    void GoBack() { if (home) return; if (tab == 3 && settingsPage >= 0) { settingsPage = -1; focus = 0; wPrev.clear(); } else GoHome(); }
    void GoHome() { home = true; scroll = 0; settingsPage = -1; focus = 0; wPrev.clear(); }
    void GoTab(int t) { home = false; tab = t; scroll = 0; settingsPage = -1; focus = 0; wPrev.clear(); }
    bool iosGo = false;   // iOS: "Jugar" pressed
    uint64_t exitAt = 0;  // iOS: the mode was changed, the app ends then
    float maxBottom = 0, dragged = 0;   // bottom edge of the cards (scroll range); finger travel (a drag is no tap)
    std::string selfDir;
    std::mutex mtx;
    std::string serverText = "...";
    Rgb serverColor = SUB;
    int players = -1, games = -1;
    std::atomic<bool> polling{ false };
    uint64_t lastPoll = 0;
    std::string toast;
    uint64_t toastAt = 0;
    int launch = 0;   // 1 = Multijugador, 2 = Zombies (requested by a button this frame)

    // ---- files in the data folder (the working directory)
    static std::string ReadText(const char* p)
    {
        std::vector<uint8_t> d;
        if (!ReadAll(p, d)) return "";
        return std::string(d.begin(), d.end());
    }
    static std::string IniGet(const std::string& key, const std::string& def)
    {
        std::string s = ReadText("bo3recomp.ini");
        size_t pos = 0;
        while (pos < s.size())
        {
            size_t e = s.find('\n', pos);
            std::string line = s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.compare(0, key.size() + 1, key + "=") == 0) return line.substr(key.size() + 1);
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        return def;
    }
    // changes (or adds, inside [section]) one key; everything else in the file stays as it was
    static void IniSet(const std::string& key, const std::string& section, const std::string& value)
    {
        std::string s = ReadText("bo3recomp.ini"), out;
        bool done = false, inSec = false, hadSec = false;
        size_t pos = 0;
        while (pos < s.size())
        {
            size_t e = s.find('\n', pos);
            std::string line = s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            std::string t = line;
            while (!t.empty() && (t.back() == '\r' || t.back() == ' ')) t.pop_back();
            if (!t.empty() && t[0] == '[')
            {
                if (inSec && !done) { out += key + "=" + value + "\n"; done = true; }
                inSec = t == "[" + section + "]";
                hadSec |= inSec;
            }
            if (!done && line.compare(0, key.size() + 1, key + "=") == 0) { out += key + "=" + value + "\n"; done = true; }
            else out += line + "\n";
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        if (!done)
        {
            if (!hadSec) out += "[" + section + "]\n";
            out += key + "=" + value + "\n";
        }
        if (FILE* f = fopen("bo3recomp.ini", "wb")) { fwrite(out.data(), 1, out.size(), f); fclose(f); }
    }
    static std::string Account()   // "" signed out, "\x01" skipped
    {
        std::string name, s = ReadText("account.txt");
        bool skip = false;
        size_t pos = 0;
        while (pos < s.size())
        {
            size_t e = s.find('\n', pos);
            std::string l = s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l.compare(0, 9, "username=") == 0) name = l.substr(9);
            if (l == "skip=1") skip = true;
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        return skip ? "\x01" : name;
    }
    static long long StatGet(const std::string& key)
    {
        std::string s = ReadText("stats.txt");
        size_t p = s.find(key + "=");
        return p == std::string::npos ? 0 : atoll(s.c_str() + p + key.size() + 1);
    }
    static void StatAdd(const std::string& mode, long long ms)
    {
        const char* keys[4] = { "mp_ms", "zm_ms", "mp_runs", "zm_runs" };
        long long v[4];
        for (int i = 0; i < 4; i++) v[i] = StatGet(keys[i]);
        int m = mode == "mp" ? 0 : 1;
        v[m] += ms;
        v[m + 2] += 1;
        if (FILE* f = fopen("stats.txt", "wb"))
        {
            for (int i = 0; i < 4; i++) fprintf(f, "%s=%lld\n", keys[i], v[i]);
            fclose(f);
        }
    }
    static std::string Hours(long long ms)
    {
        long long m = ms / 60000;
        return m < 60 ? std::to_string(m) + " min" : std::to_string(m / 60) + " h " + std::to_string(m % 60) + " min";
    }
    static bool Have(const char* rel) { return fs::exists(rel); }

    // ---- the server (a worker thread; the numbers need public.launcher_stats, tools/supabase_launcher.sql)
    void Poll()
    {
        uint64_t now = SDL_GetTicks();
        if (polling || (lastPoll && now - lastPoll < 20000)) return;
        lastPoll = now;
        polling = true;
        std::thread([this] {
            std::string url = ConfigValue("supabase_url"), key = ConfigValue("supabase_key");
            std::string text;
            Rgb col = SUB;
            int pl = -1, gm = -1, lat = -1;
            if (url.empty()) text = T("No server (build without online)", "Sin servidor (versión sin online)");
            else
            {
                auto t0 = std::chrono::steady_clock::now();
                HttpResponse r = HttpRequest("GET", url + "/auth/v1/health", { { "apikey", key } }, "", 8000);
                long ms = long(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                if (r.status == 200)
                {
                    lat = int(ms);
                    text = std::string(T("Online (", "En línea (")) + std::to_string(ms) + " ms)";
                    col = OK;
                    HttpResponse s = HttpRequest("POST", url + "/rest/v1/rpc/launcher_stats", { { "apikey", key }, { "Content-Type", "application/json" } }, "{}", 8000);
                    if (s.status == 200)
                    {
                        auto num = [&](const char* k) {
                            size_t p = s.body.find(std::string("\"") + k + "\"");
                            if (p == std::string::npos) return -1;
                            p = s.body.find(':', p);
                            return p == std::string::npos ? -1 : atoi(s.body.c_str() + p + 1);
                        };
                        pl = num("players");
                        gm = num("games");
                    }
                    // the rankings (tools/supabase_leaderboard.sql): [{"username":"..","value":n},...]
                    for (int m = 0; m < 2; m++)
                    {
                        HttpResponse lb = HttpRequest("POST", url + "/rest/v1/rpc/leaderboard_top", { { "apikey", key }, { "Content-Type", "application/json" } },
                                                      m == 0 ? "{\"p_mode\":\"mp\"}" : "{\"p_mode\":\"zm\"}", 8000);
                        Board nb;
                        if (lb.status == 200)
                        {
                            nb.state = 1;
                            size_t at = 0;
                            for (;;)
                            {
                                size_t u = lb.body.find("\"username\"", at);
                                if (u == std::string::npos) break;
                                size_t q1 = lb.body.find('"', lb.body.find(':', u) + 1), q2 = q1 == std::string::npos ? q1 : lb.body.find('"', q1 + 1);
                                size_t vp = lb.body.find("\"value\"", u);
                                if (q2 == std::string::npos || vp == std::string::npos) break;
                                nb.rows.push_back({ lb.body.substr(q1 + 1, q2 - q1 - 1), atoll(lb.body.c_str() + lb.body.find(':', vp) + 1) });
                                at = vp + 7;
                            }
                        }
                        else nb.state = 2;
                        std::lock_guard<std::mutex> l2(mtx);
                        (m == 0 ? boardMp : boardZm) = std::move(nb);
                    }
                }
                else { text = r.status == 0 ? T("No connection", "Sin conexión") : std::string(T("Unavailable (", "No disponible (")) + std::to_string(r.status) + ")"; col = ERR; }
            }
            std::lock_guard<std::mutex> l(mtx);
            serverText = text; serverColor = col; players = pl; games = gm; latencyMs = col.g == OK.g && col.r == OK.r ? lat : -1;
            polling = false;
        }).detach();
    }

    // ---- widgets
    bool Chip(float x, float y, const std::string& label, bool sel, float* wOut)
    {
        float w = Measure(F_BTN, label) + 28 * k, h = f[F_BTN].lineH + 14 * k;
        OnWidget(x, y, w, h);
        bool hover = Inside(x, y, w, h, mx, my);
        if (sel) FillRound(x, y, w, h, h / 2, ACCENT);
        else Panel(x, y, w, h, h / 2, hover ? Rgb{ 46, 51, 60 } : CHIP, LINE);
        Text(F_BTN, x + 14 * k, y + 7 * k, label, sel ? WHITE : TEXT);
        *wOut = w;
        return click && Inside(x, y, w, h, cx, cy);
    }
    // a titled row of options; returns the picked index or -1
    int Chips(float x, float& y, float colW, const std::string& title, const std::vector<std::string>& labels, int sel)
    {
        Text(F_SMALL, x, y, title, SUB);
        y += f[F_SMALL].lineH + 6 * k;
        float px = x, rowH = f[F_BTN].lineH + 14 * k;
        int picked = -1;
        for (size_t i = 0; i < labels.size(); i++)
        {
            float w = Measure(F_BTN, labels[i]) + 28 * k;
            if (px + w > x + colW) { px = x; y += rowH + 6 * k; }
            float ww;
            if (Chip(px, y, labels[i], int(i) == sel, &ww)) picked = int(i);
            px += ww + 8 * k;
        }
        y += rowH + 14 * k;
        return picked;
    }
    void Row(float x, float& y, float colW, const std::string& a, const std::string& b, Rgb bc = TEXT)
    {
        Text(F_STATUS, x, y, a, SUB);
        Text(F_STATUS, x + colW - Measure(F_STATUS, b), y, b, bc);
        y += f[F_STATUS].lineH + 8 * k;
    }
    void Say(const std::string& s) { toast = s; toastAt = SDL_GetTicks(); }

    // ---- the launcher's language (English first, Spanish second; the game's own language is the disc's)

    // ---- the launcher's language: 0 English, 1 Spanish (the strings in the code), 2 Portuguese, 3 Russian (looked up by the English text)
    int lang = 0;
    bool es = false;
    static const char* TrLookup(const char* en, int lg)
    {
        struct E { const char* en; const char* pt; const char* ru; };
        static const E kTr[] = {
            { "No server (build without online)", "Sem servidor (vers\xC3\xA3o sem online)", "\xD0\x9D\xD0\xB5\xD1\x82 \xD1\x81\xD0\xB5\xD1\x80\xD0\xB2\xD0\xB5\xD1\x80\xD0\xB0 (\xD0\xB2\xD0\xB5\xD1\x80\xD1\x81\xD0\xB8\xD1\x8F \xD0\xB1\xD0\xB5\xD0\xB7 \xD0\xBE\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD\xD0\xB0)" },
            { "Online (", "Online (", "\xD0\x9E\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD (" },
            { "No connection", "Sem conex\xC3\xA3o", "\xD0\x9D\xD0\xB5\xD1\x82 \xD1\x81\xD0\xBE\xD0\xB5\xD0\xB4\xD0\xB8\xD0\xBD\xD0\xB5\xD0\xBD\xD0\xB8\xD1\x8F" },
            { "Unavailable (", "Indispon\xC3\xADvel (", "\xD0\x9D\xD0\xB5\xD0\xB4\xD0\xBE\xD1\x81\xD1\x82\xD1\x83\xD0\xBF\xD0\xBD\xD0\xBE (" },
            { "No account", "Sem conta", "\xD0\x91\xD0\xB5\xD0\xB7 \xD0\xB0\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82\xD0\xB0" },
            { "Not signed in", "Sem login", "\xD0\x92\xD1\x8B \xD0\xBD\xD0\xB5 \xD0\xB2\xD0\xBE\xD1\x88\xD0\xBB\xD0\xB8" },
            { "This link has not been set yet.", "Este link ainda n\xC3\xA3o foi configurado.", "\xD0\xAD\xD1\x82\xD0\xB0 \xD1\x81\xD1\x81\xD1\x8B\xD0\xBB\xD0\xBA\xD0\xB0 \xD0\xB5\xD1\x89\xD1\x91 \xD0\xBD\xD0\xB5 \xD0\xB7\xD0\xB0\xD0\xB4\xD0\xB0\xD0\xBD\xD0\xB0." },
            { "The game is not installed yet", "O jogo ainda n\xC3\xA3o est\xC3\xA1 instalado", "\xD0\x98\xD0\xB3\xD1\x80\xD0\xB0 \xD0\xB5\xD1\x89\xD1\x91 \xD0\xBD\xD0\xB5 \xD1\x83\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xB0" },
            { "Done once: pick the files of your own copy of Black Ops III and they are converted.", "Feito uma vez: escolha os arquivos da sua c\xC3\xB3pia de Black Ops III e eles s\xC3\xA3o convertidos.", "\xD0\x94\xD0\xB5\xD0\xBB\xD0\xB0\xD0\xB5\xD1\x82\xD1\x81\xD1\x8F \xD0\xBE\xD0\xB4\xD0\xB8\xD0\xBD \xD1\x80\xD0\xB0\xD0\xB7: \xD0\xB2\xD1\x8B\xD0\xB1\xD0\xB5\xD1\x80\xD0\xB8\xD1\x82\xD0\xB5 \xD1\x84\xD0\xB0\xD0\xB9\xD0\xBB\xD1\x8B \xD1\x81\xD0\xB2\xD0\xBE\xD0\xB5\xD0\xB9 \xD0\xBA\xD0\xBE\xD0\xBF\xD0\xB8\xD0\xB8 Black Ops III, \xD0\xB8 \xD0\xBE\xD0\xBD\xD0\xB8 \xD0\xB1\xD1\x83\xD0\xB4\xD1\x83\xD1\x82 \xD0\xBF\xD1\x80\xD0\xB5\xD0\xBE\xD0\xB1\xD1\x80\xD0\xB0\xD0\xB7\xD0\xBE\xD0\xB2\xD0\xB0\xD0\xBD\xD1\x8B." },
            { "Install now", "Instalar agora", "\xD0\xA3\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C" },
            { "Co-op, 1 to 4 players", "Cooperativo, 1 a 4 jogadores", "\xD0\x9A\xD0\xBE\xD0\xBE\xD0\xBF\xD0\xB5\xD1\x80\xD0\xB0\xD1\x82\xD0\xB8\xD0\xB2, 1\xE2\x80\x93" "4 \xD0\xB8\xD0\xB3\xD1\x80\xD0\xBE\xD0\xBA\xD0\xB0" },
            { "MULTIPLAYER", "MULTIJOGADOR", "\xD0\x9C\xD0\xA3\xD0\x9B\xD0\xAC\xD0\xA2\xD0\x98\xD0\x9F\xD0\x9B\xD0\x95\xD0\x95\xD0\xA0" },
            { "Public matches, custom games, freerun", "Partidas p\xC3\xBA" "blicas, personalizadas, freerun", "\xD0\x9E\xD0\xB1\xD1\x89\xD0\xB8\xD0\xB5 \xD0\xBC\xD0\xB0\xD1\x82\xD1\x87\xD0\xB8, \xD0\xBF\xD0\xBE\xD0\xBB\xD1\x8C\xD0\xB7\xD0\xBE\xD0\xB2\xD0\xB0\xD1\x82\xD0\xB5\xD0\xBB\xD1\x8C\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB5 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B, \xD1\x84\xD1\x80\xD0\xB8\xD1\x80\xD0\xB0\xD0\xBD" },
            { "Click or A to play  \xC2\xB7  Q / E or L1 / R1 change section  \xC2\xB7  L2 Discord  \xC2\xB7  R2 YouTube  \xC2\xB7  Esc closes",
              "Clique ou A para jogar  \xC2\xB7  Q / E ou L1 / R1 mudam de se\xC3\xA7\xC3\xA3o  \xC2\xB7  L2 Discord  \xC2\xB7  R2 YouTube  \xC2\xB7  Esc fecha",
              "\xD0\x9A\xD0\xBB\xD0\xB8\xD0\xBA \xD0\xB8\xD0\xBB\xD0\xB8 A \xE2\x80\x94 \xD0\xB8\xD0\xB3\xD1\x80\xD0\xB0\xD1\x82\xD1\x8C  \xC2\xB7  Q / E \xD0\xB8\xD0\xBB\xD0\xB8 L1 / R1 \xE2\x80\x94 \xD1\x80\xD0\xB0\xD0\xB7\xD0\xB4\xD0\xB5\xD0\xBB  \xC2\xB7  L2 Discord  \xC2\xB7  R2 YouTube  \xC2\xB7  Esc \xE2\x80\x94 \xD0\xB7\xD0\xB0\xD0\xBA\xD1\x80\xD1\x8B\xD1\x82\xD1\x8C" },
            { "Your name in the game. Your progress is saved in the cloud.", "Seu nome no jogo. Seu progresso fica salvo na nuvem.", "\xD0\x92\xD0\xB0\xD1\x88\xD0\xB5 \xD0\xB8\xD0\xBC\xD1\x8F \xD0\xB2 \xD0\xB8\xD0\xB3\xD1\x80\xD0\xB5. \xD0\x9F\xD1\x80\xD0\xBE\xD0\xB3\xD1\x80\xD0\xB5\xD1\x81\xD1\x81 \xD1\x85\xD1\x80\xD0\xB0\xD0\xBD\xD0\xB8\xD1\x82\xD1\x81\xD1\x8F \xD0\xB2 \xD0\xBE\xD0\xB1\xD0\xBB\xD0\xB0\xD0\xBA\xD0\xB5." },
            { "With an account you play online and your progress is saved in the cloud. The username is your name in the game.", "Com uma conta voc\xC3\xAA joga online e seu progresso fica salvo na nuvem. O nome de usu\xC3\xA1rio \xC3\xA9 o seu nome no jogo.", "\xD0\xA1 \xD0\xB0\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82\xD0\xBE\xD0\xBC \xD0\xB2\xD1\x8B \xD0\xB8\xD0\xB3\xD1\x80\xD0\xB0\xD0\xB5\xD1\x82\xD0\xB5 \xD0\xBE\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD, \xD0\xB8 \xD0\xBF\xD1\x80\xD0\xBE\xD0\xB3\xD1\x80\xD0\xB5\xD1\x81\xD1\x81 \xD1\x85\xD1\x80\xD0\xB0\xD0\xBD\xD0\xB8\xD1\x82\xD1\x81\xD1\x8F \xD0\xB2 \xD0\xBE\xD0\xB1\xD0\xBB\xD0\xB0\xD0\xBA\xD0\xB5. \xD0\x98\xD0\xBC\xD1\x8F \xD0\xBF\xD0\xBE\xD0\xBB\xD1\x8C\xD0\xB7\xD0\xBE\xD0\xB2\xD0\xB0\xD1\x82\xD0\xB5\xD0\xBB\xD1\x8F \xE2\x80\x94 \xD0\xB2\xD0\xB0\xD1\x88\xD0\xB5 \xD0\xB8\xD0\xBC\xD1\x8F \xD0\xB2 \xD0\xB8\xD0\xB3\xD1\x80\xD0\xB5." },
            { "This version has no online server.", "Esta vers\xC3\xA3o n\xC3\xA3o tem servidor online.", "\xD0\x92 \xD1\x8D\xD1\x82\xD0\xBE\xD0\xB9 \xD0\xB2\xD0\xB5\xD1\x80\xD1\x81\xD0\xB8\xD0\xB8 \xD0\xBD\xD0\xB5\xD1\x82 \xD0\xBE\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD-\xD1\x81\xD0\xB5\xD1\x80\xD0\xB2\xD0\xB5\xD1\x80\xD0\xB0." },
            { "Signed out", "Sess\xC3\xA3o encerrada", "\xD0\x92\xD1\x8B \xD0\xB2\xD1\x8B\xD1\x88\xD0\xBB\xD0\xB8" },
            { "Playing without an account", "Jogando sem conta", "\xD0\x98\xD0\xB3\xD1\x80\xD0\xB0 \xD0\xB1\xD0\xB5\xD0\xB7 \xD0\xB0\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82\xD0\xB0" },
            { "Signed in", "Sess\xC3\xA3o iniciada", "\xD0\x92\xD1\x8B \xD0\xB2\xD0\xBE\xD1\x88\xD0\xBB\xD0\xB8" },
            { "Switch account / sign out", "Trocar de conta / sair", "\xD0\xA1\xD0\xBC\xD0\xB5\xD0\xBD\xD0\xB8\xD1\x82\xD1\x8C \xD0\xB0\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82 / \xD0\xB2\xD1\x8B\xD0\xB9\xD1\x82\xD0\xB8" },
            { "Sign in", "Entrar", "\xD0\x92\xD0\xBE\xD0\xB9\xD1\x82\xD0\xB8" },
            { "Create account", "Criar conta", "\xD0\xA1\xD0\xBE\xD0\xB7\xD0\xB4\xD0\xB0\xD1\x82\xD1\x8C \xD0\xB0\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82" },
            { "Play without an account", "Jogar sem conta", "\xD0\x98\xD0\xB3\xD1\x80\xD0\xB0\xD1\x82\xD1\x8C \xD0\xB1\xD0\xB5\xD0\xB7 \xD0\xB0\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82\xD0\xB0" },
            { "Statistics of this device", "Estat\xC3\xADsticas deste dispositivo", "\xD0\xA1\xD1\x82\xD0\xB0\xD1\x82\xD0\xB8\xD1\x81\xD1\x82\xD0\xB8\xD0\xBA\xD0\xB0 \xD1\x8D\xD1\x82\xD0\xBE\xD0\xB3\xD0\xBE \xD1\x83\xD1\x81\xD1\x82\xD1\x80\xD0\xBE\xD0\xB9\xD1\x81\xD1\x82\xD0\xB2\xD0\xB0" },
            { "Time in Zombies", "Tempo em Zombies", "\xD0\x92\xD1\x80\xD0\xB5\xD0\xBC\xD1\x8F \xD0\xB2 Zombies" },
            { "Time in Multiplayer", "Tempo em Multijogador", "\xD0\x92\xD1\x80\xD0\xB5\xD0\xBC\xD1\x8F \xD0\xB2 \xD0\xBC\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB8\xD0\xBF\xD0\xBB\xD0\xB5\xD0\xB5\xD1\x80\xD0\xB5" },
            { "Times you opened Zombies", "Vezes que abriu Zombies", "\xD0\x97\xD0\xB0\xD0\xBF\xD1\x83\xD1\x81\xD0\xBA\xD0\xBE\xD0\xB2 Zombies" },
            { "Times you opened Multiplayer", "Vezes que abriu o Multijogador", "\xD0\x97\xD0\xB0\xD0\xBF\xD1\x83\xD1\x81\xD0\xBA\xD0\xBE\xD0\xB2 \xD0\xBC\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB8\xD0\xBF\xD0\xBB\xD0\xB5\xD0\xB5\xD1\x80\xD0\xB0" },
            { "Last 30 days \xC2\xB7 online games only", "\xC3\x9A" "ltimos 30 dias \xC2\xB7 s\xC3\xB3 partidas online", "\xD0\x9F\xD0\xBE\xD1\x81\xD0\xBB\xD0\xB5\xD0\xB4\xD0\xBD\xD0\xB8\xD0\xB5 30 \xD0\xB4\xD0\xBD\xD0\xB5\xD0\xB9 \xC2\xB7 \xD1\x82\xD0\xBE\xD0\xBB\xD1\x8C\xD0\xBA\xD0\xBE \xD0\xBE\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD-\xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B" },
            { "Loading...", "Carregando...", "\xD0\x97\xD0\xB0\xD0\xB3\xD1\x80\xD1\x83\xD0\xB7\xD0\xBA\xD0\xB0..." },
            { "The ranking is not available on this server yet.", "O ranking ainda n\xC3\xA3o est\xC3\xA1 dispon\xC3\xADvel neste servidor.", "\xD0\xA0\xD0\xB5\xD0\xB9\xD1\x82\xD0\xB8\xD0\xBD\xD0\xB3 \xD0\xBD\xD0\xB0 \xD1\x8D\xD1\x82\xD0\xBE\xD0\xBC \xD1\x81\xD0\xB5\xD1\x80\xD0\xB2\xD0\xB5\xD1\x80\xD0\xB5 \xD0\xBF\xD0\xBE\xD0\xBA\xD0\xB0 \xD0\xBD\xD0\xB5\xD0\xB4\xD0\xBE\xD1\x81\xD1\x82\xD1\x83\xD0\xBF\xD0\xB5\xD0\xBD." },
            { "No results yet. Play online to appear here.", "Ainda n\xC3\xA3o h\xC3\xA1 resultados. Jogue online para aparecer aqui.", "\xD0\x9F\xD0\xBE\xD0\xBA\xD0\xB0 \xD0\xBD\xD0\xB5\xD1\x82 \xD1\x80\xD0\xB5\xD0\xB7\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB0\xD1\x82\xD0\xBE\xD0\xB2. \xD0\x98\xD0\xB3\xD1\x80\xD0\xB0\xD0\xB9\xD1\x82\xD0\xB5 \xD0\xBE\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD, \xD1\x87\xD1\x82\xD0\xBE\xD0\xB1\xD1\x8B \xD0\xBF\xD0\xBE\xD1\x8F\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C\xD1\x81\xD1\x8F \xD0\xB7\xD0\xB4\xD0\xB5\xD1\x81\xD1\x8C." },
            { "Account", "Conta", "\xD0\x90\xD0\xBA\xD0\xBA\xD0\xB0\xD1\x83\xD0\xBD\xD1\x82" },
            { "Server", "Servidor", "\xD0\xA1\xD0\xB5\xD1\x80\xD0\xB2\xD0\xB5\xD1\x80" },
            { "Players online", "Jogadores online", "\xD0\x98\xD0\xB3\xD1\x80\xD0\xBE\xD0\xBA\xD0\xBE\xD0\xB2 \xD0\xBE\xD0\xBD\xD0\xBB\xD0\xB0\xD0\xB9\xD0\xBD" },
            { "Open games", "Jogos abertos", "\xD0\x9E\xD1\x82\xD0\xBA\xD1\x80\xD1\x8B\xD1\x82\xD1\x8B\xD1\x85 \xD0\xB8\xD0\xB3\xD1\x80" },
            { "Most kills \xC2\xB7 Multiplayer", "Mais abates \xC2\xB7 Multijogador", "\xD0\x9D\xD0\xB0\xD0\xB8\xD0\xB1\xD0\xBE\xD0\xBB\xD1\x8C\xD1\x88\xD0\xB5 \xD1\x83\xD0\xB1\xD0\xB8\xD0\xB9\xD1\x81\xD1\x82\xD0\xB2 \xC2\xB7 \xD0\x9C\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB8\xD0\xBF\xD0\xBB\xD0\xB5\xD0\xB5\xD1\x80" },
            { "kills", "abates", "\xD1\x83\xD0\xB1\xD0\xB8\xD0\xB9\xD1\x81\xD1\x82\xD0\xB2" },
            { "Highest round \xC2\xB7 Zombies", "Maior rodada \xC2\xB7 Zombies", "\xD0\x9B\xD1\x83\xD1\x87\xD1\x88\xD0\xB8\xD0\xB9 \xD1\x80\xD0\xB0\xD1\x83\xD0\xBD\xD0\xB4 \xC2\xB7 Zombies" },
            { "round", "rodada", "\xD1\x80\xD0\xB0\xD1\x83\xD0\xBD\xD0\xB4" },
            { "Refresh", "Atualizar", "\xD0\x9E\xD0\xB1\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C" },
            { "Resolution, FPS limit, fullscreen", "Resolu\xC3\xA7\xC3\xA3o, limite de FPS, tela cheia", "\xD0\xA0\xD0\xB0\xD0\xB7\xD1\x80\xD0\xB5\xD1\x88\xD0\xB5\xD0\xBD\xD0\xB8\xD0\xB5, \xD0\xBB\xD0\xB8\xD0\xBC\xD0\xB8\xD1\x82 FPS, \xD0\xBF\xD0\xBE\xD0\xBB\xD0\xBD\xD1\x8B\xD0\xB9 \xD1\x8D\xD0\xBA\xD1\x80\xD0\xB0\xD0\xBD" },
            { "PERFORMANCE", "DESEMPENHO", "\xD0\x9F\xD0\xA0\xD0\x9E\xD0\x98\xD0\x97\xD0\x92\xD0\x9E\xD0\x94\xD0\x98\xD0\xA2\xD0\x95\xD0\x9B\xD0\xAC\xD0\x9D\xD0\x9E\xD0\xA1\xD0\xA2\xD0\xAC" },
            { "Shadows, light shaders, FPS counter", "Sombras, shaders leves, contador de FPS", "\xD0\xA2\xD0\xB5\xD0\xBD\xD0\xB8, \xD0\xBB\xD1\x91\xD0\xB3\xD0\xBA\xD0\xB8\xD0\xB5 \xD1\x88\xD0\xB5\xD0\xB9\xD0\xB4\xD0\xB5\xD1\x80\xD1\x8B, \xD1\x81\xD1\x87\xD1\x91\xD1\x82\xD1\x87\xD0\xB8\xD0\xBA FPS" },
            { "CONTROLS", "CONTROLES", "\xD0\xA3\xD0\x9F\xD0\xA0\xD0\x90\xD0\x92\xD0\x9B\xD0\x95\xD0\x9D\xD0\x98\xD0\x95" },
            { "Controller buttons", "Bot\xC3\xB5" "es do controle", "\xD0\x9A\xD0\xBD\xD0\xBE\xD0\xBF\xD0\xBA\xD0\xB8 \xD0\xB3\xD0\xB5\xD0\xB9\xD0\xBC\xD0\xBF\xD0\xB0\xD0\xB4\xD0\xB0" },
            { "LANGUAGE", "IDIOMA", "\xD0\xAF\xD0\x97\xD0\xAB\xD0\x9A" },
            { "Language of this launcher (not of the game)", "Idioma deste launcher (n\xC3\xA3o do jogo)", "\xD0\xAF\xD0\xB7\xD1\x8B\xD0\xBA \xD0\xBB\xD0\xB0\xD1\x83\xD0\xBD\xD1\x87\xD0\xB5\xD1\x80\xD0\xB0 (\xD0\xBD\xD0\xB5 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B)" },
            { "Changes apply the next time you open the game (inside it they change with F1).", "As mudan\xC3\xA7" "as valem na pr\xC3\xB3xima vez que abrir o jogo (dentro dele mudam com F1).", "\xD0\x98\xD0\xB7\xD0\xBC\xD0\xB5\xD0\xBD\xD0\xB5\xD0\xBD\xD0\xB8\xD1\x8F \xD0\xBF\xD1\x80\xD0\xB8\xD0\xBC\xD0\xB5\xD0\xBD\xD1\x8F\xD1\x82\xD1\x81\xD1\x8F \xD0\xBF\xD1\x80\xD0\xB8 \xD1\x81\xD0\xBB\xD0\xB5\xD0\xB4\xD1\x83\xD1\x8E\xD1\x89\xD0\xB5\xD0\xBC \xD0\xB7\xD0\xB0\xD0\xBF\xD1\x83\xD1\x81\xD0\xBA\xD0\xB5 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B (\xD0\xB2\xD0\xBD\xD1\x83\xD1\x82\xD1\x80\xD0\xB8 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B \xE2\x80\x94 \xD0\xBA\xD0\xBB\xD0\xB0\xD0\xB2\xD0\xB8\xD1\x88\xD0\xB0 F1)." },
            { "< Back", "< Voltar", "< \xD0\x9D\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xB4" },
            { "Internal resolution", "Resolu\xC3\xA7\xC3\xA3o interna", "\xD0\x92\xD0\xBD\xD1\x83\xD1\x82\xD1\x80\xD0\xB5\xD0\xBD\xD0\xBD\xD0\xB5\xD0\xB5 \xD1\x80\xD0\xB0\xD0\xB7\xD1\x80\xD0\xB5\xD1\x88\xD0\xB5\xD0\xBD\xD0\xB8\xD0\xB5" },
            { "FPS limit", "Limite de FPS", "\xD0\x9B\xD0\xB8\xD0\xBC\xD0\xB8\xD1\x82 FPS" },
            { "Fullscreen", "Tela cheia", "\xD0\x9F\xD0\xBE\xD0\xBB\xD0\xBD\xD1\x8B\xD0\xB9 \xD1\x8D\xD0\xBA\xD1\x80\xD0\xB0\xD0\xBD" },
            { "No", "N\xC3\xA3o", "\xD0\x9D\xD0\xB5\xD1\x82" },
            { "Yes", "Sim", "\xD0\x94\xD0\xB0" },
            { "Shadows", "Sombras", "\xD0\xA2\xD0\xB5\xD0\xBD\xD0\xB8" },
            { "Distant models", "Modelos distantes", "Distant models" },
            { "Simplified (faster)", "Simplificados (mais r\xC3\xA1pido)", "Simplified (faster)" },
            { "Low (faster)", "Baixas (mais r\xC3\xA1pido)", "\xD0\x9D\xD0\xB8\xD0\xB7\xD0\xBA\xD0\xB8\xD0\xB5 (\xD0\xB1\xD1\x8B\xD1\x81\xD1\x82\xD1\x80\xD0\xB5\xD0\xB5)" },
            { "High", "Altas", "\xD0\x92\xD1\x8B\xD1\x81\xD0\xBE\xD0\xBA\xD0\xB8\xD0\xB5" },
            { "Intro video", "\x56\xC3\xAD\x64\x65\x6F\x20\x64\x65\x20\x69\x6E\x74\x72\x6F\x64\x75\xC3\xA7\xC3\xA3\x6F", "\xD0\x92\xD1\x81\xD1\x82\xD1\x83\xD0\xBF\xD0\xB8\xD1\x82\xD0\xB5\xD0\xBB\xD1\x8C\xD0\xBD\xD0\xBE\xD0\xB5\x20\xD0\xB2\xD0\xB8\xD0\xB4\xD0\xB5\xD0\xBE" },
            { "Play", "Reproduzir", "\xD0\x9F\xD0\xBE\xD0\xBA\xD0\xB0\xD0\xB7\xD1\x8B\xD0\xB2\xD0\xB0\xD1\x82\xD1\x8C" },
            { "Skip", "Pular", "\xD0\x9F\xD1\x80\xD0\xBE\xD0\xBF\xD1\x83\xD1\x81\xD0\xBA\xD0\xB0\xD1\x82\xD1\x8C" },
            { "Lower the FPS when idle (no input for)", "Reduzir FPS sem atividade (sem tocar por)", "\xD0\xA1\xD0\xBD\xD0\xB8\xD0\xB6\xD0\xB0\xD1\x82\xD1\x8C FPS \xD0\xBF\xD1\x80\xD0\xB8 \xD0\xB1\xD0\xB5\xD0\xB7\xD0\xB4\xD0\xB5\xD0\xB9\xD1\x81\xD1\x82\xD0\xB2\xD0\xB8\xD0\xB8" },
            { "FPS when idle", "FPS sem atividade", "FPS \xD0\xBF\xD1\x80\xD0\xB8 \xD0\xB1\xD0\xB5\xD0\xB7\xD0\xB4\xD0\xB5\xD0\xB9\xD1\x81\xD1\x82\xD0\xB2\xD0\xB8\xD0\xB8" },
            { "Shader loading", "Carregamento de shaders", "\xD0\x97\xD0\xB0\xD0\xB3\xD1\x80\xD1\x83\xD0\xB7\xD0\xBA\xD0\xB0\x20\xD1\x88\xD0\xB5\xD0\xB9\xD0\xB4\xD0\xB5\xD1\x80\xD0\xBE\xD0\xB2" },
            { "Dynamic (as you play)", "\x44\x69\x6E\xC3\xA2\x6D\x69\x63\x6F\x20\x28\x65\x6E\x71\x75\x61\x6E\x74\x6F\x20\x6A\x6F\x67\x61\x29", "\xD0\x94\xD0\xB8\xD0\xBD\xD0\xB0\xD0\xBC\xD0\xB8\xD1\x87\xD0\xB5\xD1\x81\xD0\xBA\xD0\xB0\xD1\x8F\x20\x28\xD0\xB2\xD0\xBE\x20\xD0\xB2\xD1\x80\xD0\xB5\xD0\xBC\xD1\x8F\x20\xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B\x29" },
            { "Preload (before the match)", "\x50\x72\xC3\xA9\x2D\x63\x61\x72\x67\x61\x20\x28\x61\x6E\x74\x65\x73\x20\x64\x61\x20\x70\x61\x72\x74\x69\x64\x61\x29", "\xD0\x9F\xD1\x80\xD0\xB5\xD0\xB4\xD0\xB7\xD0\xB0\xD0\xB3\xD1\x80\xD1\x83\xD0\xB7\xD0\xBA\xD0\xB0\x20\x28\xD0\xBF\xD0\xB5\xD1\x80\xD0\xB5\xD0\xB4\x20\xD0\xBC\xD0\xB0\xD1\x82\xD1\x87\xD0\xB5\xD0\xBC\x29" },
            { "Share shaders", "Compartilhar shaders", "\xD0\x94\xD0\xB5\xD0\xBB\xD0\xB8\xD1\x82\xD1\x8C\xD1\x81\xD1\x8F\x20\xD1\x88\xD0\xB5\xD0\xB9\xD0\xB4\xD0\xB5\xD1\x80\xD0\xB0\xD0\xBC\xD0\xB8" },
            { "Share and receive", "Enviar e receber", "\xD0\x9E\xD1\x82\xD0\xBF\xD1\x80\xD0\xB0\xD0\xB2\xD0\xBB\xD1\x8F\xD1\x82\xD1\x8C\x20\xD0\xB8\x20\xD0\xBF\xD0\xBE\xD0\xBB\xD1\x83\xD1\x87\xD0\xB0\xD1\x82\xD1\x8C" },
            { "Receive only", "\x53\xC3\xB3\x20\x72\x65\x63\x65\x62\x65\x72", "\xD0\xA2\xD0\xBE\xD0\xBB\xD1\x8C\xD0\xBA\xD0\xBE\x20\xD0\xBF\xD0\xBE\xD0\xBB\xD1\x83\xD1\x87\xD0\xB0\xD1\x82\xD1\x8C" },
            { "Dynamic resolution", "\x52\x65\x73\x6F\x6C\x75\xC3\xA7\xC3\xA3\x6F\x20\x64\x69\x6E\xC3\xA2\x6D\x69\x63\x61", "\xD0\x94\xD0\xB8\xD0\xBD\xD0\xB0\xD0\xBC\xD0\xB8\xD1\x87\xD0\xB5\xD1\x81\xD0\xBA\xD0\xBE\xD0\xB5\x20\xD1\x80\xD0\xB0\xD0\xB7\xD1\x80\xD0\xB5\xD1\x88\xD0\xB5\xD0\xBD\xD0\xB8\xD0\xB5" },
            { "Hold ~30 FPS", "Manter ~30 FPS", "\xD0\x94\xD0\xB5\xD1\x80\xD0\xB6\xD0\xB0\xD1\x82\xD1\x8C\x20\x7E\x33\x30\x20\x46\x50\x53" },
            { "Off (fastest)", "Desligadas (mais r\xC3\xA1pido)", "\xD0\x92\xD1\x8B\xD0\xBA\xD0\xBB\x20\x28\xD0\xB1\xD1\x8B\xD1\x81\xD1\x82\xD1\x80\xD0\xB5\xD0\xB5\x20\xD0\xB2\xD1\x81\xD0\xB5\xD0\xB3\xD0\xBE\x29" },
            { "Light shaders (weak GPUs)", "Shaders leves (GPUs fracas)", "\xD0\x9B\xD1\x91\xD0\xB3\xD0\xBA\xD0\xB8\xD0\xB5 \xD1\x88\xD0\xB5\xD0\xB9\xD0\xB4\xD0\xB5\xD1\x80\xD1\x8B (\xD1\x81\xD0\xBB\xD0\xB0\xD0\xB1\xD1\x8B\xD0\xB5 GPU)" },
            { "Off", "Desligado", "\xD0\x92\xD1\x8B\xD0\xBA\xD0\xBB" },
            { "On", "Ligado", "\xD0\x92\xD0\xBA\xD0\xBB" },
            { "FPS counter", "Contador de FPS", "\xD0\xA1\xD1\x87\xD1\x91\xD1\x82\xD1\x87\xD0\xB8\xD0\xBA FPS" },
            { "Detailed", "Detalhado", "\xD0\x9F\xD0\xBE\xD0\xB4\xD1\x80\xD0\xBE\xD0\xB1\xD0\xBD\xD1\x8B\xD0\xB9" },
            { "Controller: A/B and X/Y buttons", "Controle: bot\xC3\xB5" "es A/B e X/Y", "\xD0\x93\xD0\xB5\xD0\xB9\xD0\xBC\xD0\xBF\xD0\xB0\xD0\xB4: \xD0\xBA\xD0\xBD\xD0\xBE\xD0\xBF\xD0\xBA\xD0\xB8 A/B \xD0\xB8 X/Y" },
            { "Normal", "Normal", "\xD0\x9E\xD0\xB1\xD1\x8B\xD1\x87\xD0\xBD\xD1\x8B\xD0\xB5" },
            { "Swapped", "Trocados", "\xD0\x9F\xD0\xBE\xD0\xBC\xD0\xB5\xD0\xBD\xD1\x8F\xD0\xBD\xD1\x8B" },
            { "On-screen controller", "Controle na tela", "\xD0\xA1\xD0\xB5\xD0\xBD\xD1\x81\xD0\xBE\xD1\x80\xD0\xBD\xD1\x8B\xD0\xB9 \xD0\xB3\xD0\xB5\xD0\xB9\xD0\xBC\xD0\xBF\xD0\xB0\xD0\xB4" },
            { "Automatic", "Autom\xC3\xA1tico", "\xD0\x90\xD0\xB2\xD1\x82\xD0\xBE" },
            { "Always", "Sempre", "\xD0\x92\xD1\x81\xD0\xB5\xD0\xB3\xD0\xB4\xD0\xB0" },
            { "Launcher language", "Idioma do launcher", "\xD0\xAF\xD0\xB7\xD1\x8B\xD0\xBA \xD0\xBB\xD0\xB0\xD1\x83\xD0\xBD\xD1\x87\xD0\xB5\xD1\x80\xD0\xB0" },
            { "Game installed", "Jogo instalado", "\xD0\x98\xD0\xB3\xD1\x80\xD0\xB0 \xD1\x83\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xB0" },
            { "Not installed yet", "Ainda n\xC3\xA3o instalado", "\xD0\x95\xD1\x89\xD1\x91 \xD0\xBD\xD0\xB5 \xD1\x83\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xB0" },
            { "installed", "instalado", "\xD1\x83\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xBE" },
            { "missing", "falta", "\xD0\xBE\xD1\x82\xD1\x81\xD1\x83\xD1\x82\xD1\x81\xD1\x82\xD0\xB2\xD1\x83\xD0\xB5\xD1\x82" },
            { "Actions", "A\xC3\xA7\xC3\xB5" "es", "\xD0\x94\xD0\xB5\xD0\xB9\xD1\x81\xD1\x82\xD0\xB2\xD0\xB8\xD1\x8F" },
            { "Repair or reinstall", "Reparar ou reinstalar", "\xD0\x98\xD1\x81\xD0\xBF\xD1\x80\xD0\xB0\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C \xD0\xB8\xD0\xBB\xD0\xB8 \xD0\xBF\xD0\xB5\xD1\x80\xD0\xB5\xD1\x83\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C" },
            { "Install", "Instalar", "\xD0\xA3\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C" },
            { "To reinstall, delete the extracted/ folder and open the game.", "Para reinstalar, apague a pasta extracted/ e abra o jogo.", "\xD0\xA7\xD1\x82\xD0\xBE\xD0\xB1\xD1\x8B \xD0\xBF\xD0\xB5\xD1\x80\xD0\xB5\xD1\x83\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xB8\xD1\x82\xD1\x8C, \xD1\x83\xD0\xB4\xD0\xB0\xD0\xBB\xD0\xB8\xD1\x82\xD0\xB5 \xD0\xBF\xD0\xB0\xD0\xBF\xD0\xBA\xD1\x83 extracted/ \xD0\xB8 \xD0\xB7\xD0\xB0\xD0\xBF\xD1\x83\xD1\x81\xD1\x82\xD0\xB8\xD1\x82\xD0\xB5 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x83." },
            { "About", "Sobre", "\xD0\x9E \xD0\xBF\xD1\x80\xD0\xBE\xD0\xB3\xD1\x80\xD0\xB0\xD0\xBC\xD0\xBC\xD0\xB5" },
            { "Data folder", "Pasta de dados", "\xD0\x9F\xD0\xB0\xD0\xBF\xD0\xBA\xD0\xB0 \xD0\xB4\xD0\xB0\xD0\xBD\xD0\xBD\xD1\x8B\xD1\x85" },
            { "Free space", "Espa\xC3\xA7o livre", "\xD0\xA1\xD0\xB2\xD0\xBE\xD0\xB1\xD0\xBE\xD0\xB4\xD0\xBD\xD0\xBE \xD0\xBC\xD0\xB5\xD1\x81\xD1\x82\xD0\xB0" },
            { "PLAY", "JOGAR", "\xD0\x98\xD0\x93\xD0\xA0\xD0\x90\xD0\xA2\xD0\xAC" },
            { "ACCOUNT", "CONTA", "\xD0\x90\xD0\x9A\xD0\x9A\xD0\x90\xD0\xA3\xD0\x9D\xD0\xA2" },
            { "ONLINE", "ONLINE", "\xD0\x9E\xD0\x9D\xD0\x9B\xD0\x90\xD0\x99\xD0\x9D" },
            { "SETTINGS", "AJUSTES", "\xD0\x9D\xD0\x90\xD0\xA1\xD0\xA2\xD0\xA0\xD0\x9E\xD0\x99\xD0\x9A\xD0\x98" },
            { "INSTALL", "INSTALA\xC3\x87\xC3\x83O", "\xD0\xA3\xD0\xA1\xD0\xA2\xD0\x90\xD0\x9D\xD0\x9E\xD0\x92\xD0\x9A\xD0\x90" },
            { "VIDEO", "V\xC3\x8D" "DEO", "\xD0\x92\xD0\x98\xD0\x94\xD0\x95\xD0\x9E" },
            { "Base game (multiplayer)", "Jogo base (multijogador)", "\xD0\x91\xD0\xB0\xD0\xB7\xD0\xBE\xD0\xB2\xD0\xB0\xD1\x8F \xD0\xB8\xD0\xB3\xD1\x80\xD0\xB0 (\xD0\xBC\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB8\xD0\xBF\xD0\xBB\xD0\xB5\xD0\xB5\xD1\x80)" },
            { "Base game (zombies)", "Jogo base (zombies)", "\xD0\x91\xD0\xB0\xD0\xB7\xD0\xBE\xD0\xB2\xD0\xB0\xD1\x8F \xD0\xB8\xD0\xB3\xD1\x80\xD0\xB0 (zombies)" },
            { "Title update (multiplayer)", "Atualiza\xC3\xA7\xC3\xA3o do t\xC3\xADtulo (multijogador)", "\xD0\x9E\xD0\xB1\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xB8\xD0\xB5 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B (\xD0\xBC\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB8\xD0\xBF\xD0\xBB\xD0\xB5\xD0\xB5\xD1\x80)" },
            { "Title update (zombies)", "Atualiza\xC3\xA7\xC3\xA3o do t\xC3\xADtulo (zombies)", "\xD0\x9E\xD0\xB1\xD0\xBD\xD0\xBE\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xB8\xD0\xB5 \xD0\xB8\xD0\xB3\xD1\x80\xD1\x8B (zombies)" },
        };
        if (lg < 2) return en;
        for (auto& e : kTr)
            if (!strcmp(e.en, en)) return lg == 2 ? e.pt : e.ru;
        return en;
    }
    const char* T(const char* en, const char* sp) const { return lang == 0 ? en : lang == 1 ? sp : TrLookup(en, lang); }
    static int LangFromCode(const std::string& c) { return c == "es" ? 1 : c == "pt" ? 2 : c == "ru" ? 3 : 0; }
    static const char* LangCode(int l) { return l == 1 ? "es" : l == 2 ? "pt" : l == 3 ? "ru" : "en"; }

    // ---- ranking of the last 30 days (public.leaderboard_top, tools/supabase_leaderboard.sql)
    struct Board { std::vector<std::pair<std::string, long long>> rows; int state = 0; };   // state 0 loading, 1 ok, 2 not available
    Board boardMp, boardZm;

    // ---- liquid glass: translucent panels over a slowly moving glow, light borders and a sheen on top
    void Orb(float cx, float cy, float rad, Rgb c)
    {
        std::vector<SDL_Vertex> v;
        std::vector<int> idx;
        SDL_FColor in = FC(c), out = in;
        out.a = 0;
        v.push_back({ { cx, cy }, in, {} });
        const int seg = 40;
        for (int i = 0; i <= seg; i++)
        {
            float a = float(i) * 2.0f * float(M_PI) / seg;
            v.push_back({ { cx + std::cos(a) * rad, cy + std::sin(a) * rad }, out, {} });
        }
        for (int i = 1; i <= seg; i++) { idx.push_back(0); idx.push_back(i); idx.push_back(i + 1); }
        SDL_RenderGeometry(ren, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
    }
    void Ring(float x, float y, float w, float h, float r, float t, Rgb c)
    {
        r = std::min({ r, w / 2, h / 2 });
        std::vector<SDL_Vertex> v;
        std::vector<int> idx;
        SDL_FColor col = FC(c);
        const int seg = 8;
        const float cxs[4] = { x + w - r, x + r, x + r, x + w - r }, cys[4] = { y + r, y + r, y + h - r, y + h - r };
        for (int q = 0; q < 4; q++)
            for (int sgm = 0; sgm <= seg; sgm++)
            {
                float a = (q * 90 + sgm * 90.f / seg) * float(M_PI) / 180;
                v.push_back({ { cxs[q] + std::cos(a) * r, cys[q] - std::sin(a) * r }, col, {} });
                v.push_back({ { cxs[q] + std::cos(a) * (r - t), cys[q] - std::sin(a) * (r - t) }, col, {} });
            }
        int n = int(v.size()) / 2;
        for (int i = 0; i < n; i++)
        {
            int a = i * 2, b = (i + 1) % n * 2;
            int t6[6] = { a, a + 1, b, a + 1, b + 1, b };
            idx.insert(idx.end(), t6, t6 + 6);
        }
        SDL_RenderGeometry(ren, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
    }
    void Glass(float x, float y, float w, float h, float r, float strength = 1.0f, bool hot = false)
    {
        auto A = [&](float a) { return uint8_t(std::clamp(a * strength, 0.f, 255.f)); };
        FillRound(x, y, w, h, r, Rgb{ 255, 255, 255, A(20) });
        {   // sheen: a soft gradient from the top edge, fading out
            SDL_FColor s0{ 1, 1, 1, std::min(1.f, 0.075f * strength) }, s1{ 1, 1, 1, 0 };
            float sx0 = x + r * 0.55f, sx1 = x + w - r * 0.55f, sy0 = y + 2 * k, sy1 = y + std::min(h * 0.55f, 120 * k);
            SDL_Vertex sv[4] = { { { sx0, sy0 }, s0, {} }, { { sx1, sy0 }, s0, {} }, { { sx1, sy1 }, s1, {} }, { { sx0, sy1 }, s1, {} } };
            int si[6] = { 0, 1, 2, 0, 2, 3 };
            SDL_RenderGeometry(ren, nullptr, sv, 4, si, 6);
        }
        Ring(x, y, w, h, r, 1.3f * k, hot ? Rgb{ 255, 176, 96, 190 } : Rgb{ 255, 255, 255, 64 });
        // a specular line along the top edge, fading out at both ends
        SDL_FColor mid{ 1, 1, 1, std::min(1.f, 0.55f * strength) }, edge{ 1, 1, 1, 0 };
        float lx0 = x + r * 0.6f, lx1 = x + w - r * 0.6f, lm = (lx0 + lx1) / 2, ly = y + 1.2f * k, lt = 1.2f * k;
        SDL_Vertex lv[6] = { { { lx0, ly }, edge, {} }, { { lm, ly }, mid, {} }, { { lx1, ly }, edge, {} },
                             { { lx0, ly + lt }, edge, {} }, { { lm, ly + lt }, mid, {} }, { { lx1, ly + lt }, edge, {} } };
        int li[12] = { 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4 };
        SDL_RenderGeometry(ren, nullptr, lv, 6, li, 12);
    }
    // black with orange halftone dots: concentric rings around two corners, the dots big near the center and shrinking outward
    std::vector<SDL_Vertex> dotV;
    std::vector<int> dotI;
    float dotKey[3] = { 0, 0, 0 };
    void BuildDots()
    {
        dotV.clear();
        dotI.clear();
        auto field = [&](float fx, float fy, float maxR, float baseDot, float alpha) {
            const float step = 30 * k;
            for (float rr = step * 2.4f; rr < maxR; rr += step)   // (nothing closer to the focus than 2.4 rings: the dots would pile up)
            {
                float fall = 1.0f - rr / maxR;
                int n = std::max(8, int(2.0f * float(M_PI) * rr / (step * 0.95f)));
                float dot = std::min(baseDot * (0.12f + 0.88f * fall * fall), 2.0f * float(M_PI) * rr / n * 0.36f);   // (never wider than the gap to the next dot)
                if (dot < 0.7f * k) continue;
                uint8_t al = uint8_t(std::clamp(alpha * (0.30f + 0.70f * fall), 0.f, 255.f));
                SDL_FColor col{ 0.86f, 0.34f, 0.08f, al / 255.f };
                float off = (int(rr / step) & 1) ? float(M_PI) / n : 0.f;   // (every other ring is shifted: a honeycomb)
                for (int i = 0; i < n; i++)
                {
                    float a = float(i) * 2.0f * float(M_PI) / n + off, px = fx + std::cos(a) * rr, py = fy + std::sin(a) * rr;
                    if (px < -dot || py < -dot || px > outW + dot || py > outH + dot) continue;
                    int b0 = int(dotV.size());
                    dotV.push_back({ { px, py }, col, {} });
                    for (int sg = 0; sg < 6; sg++)
                    {
                        float aa = float(sg) * float(M_PI) / 3.0f;
                        dotV.push_back({ { px + std::cos(aa) * dot, py + std::sin(aa) * dot }, col, {} });
                    }
                    for (int sg = 1; sg <= 6; sg++) { dotI.push_back(b0); dotI.push_back(b0 + sg); dotI.push_back(b0 + (sg % 6) + 1); }
                }
            }
        };
        float m = std::max(outW, outH);
        field(outW * 0.97f, outH * 0.02f, m * 1.05f, 8.5f * k, 150);
        field(outW * 0.03f, outH * 1.02f, m * 0.62f, 6.0f * k, 95);
    }
    void Backdrop()
    {
        SDL_SetRenderDrawColor(ren, 5, 6, 8, 255);
        SDL_RenderClear(ren);
        LoadBg();
        if (bgTex)   // the key art covering the window, darkened: the backdrop of the account / settings screens
        {
            float sc = std::max(outW / bgW, outH / bgH), dw = bgW * sc, dh = bgH * sc;
            SDL_FRect dst{ (outW - dw) / 2, 0, dw, dh };
            SDL_RenderTexture(ren, bgTex, nullptr, &dst);
            SDL_SetRenderDrawColor(ren, 5, 6, 8, 208);
            SDL_FRect all{ 0, 0, outW, outH };
            SDL_RenderFillRect(ren, &all);
            return;
        }
        if (dotKey[0] != outW || dotKey[1] != outH || dotKey[2] != k) { dotKey[0] = outW; dotKey[1] = outH; dotKey[2] = k; BuildDots(); }
        if (!dotV.empty()) SDL_RenderGeometry(ren, nullptr, dotV.data(), int(dotV.size()), dotI.data(), int(dotI.size()));
    }


    // ---------------------------------------------------------------- home screen: the key art, PLAY, four tiles
    static constexpr const char* kAppVersion = "0.2";
    SDL_Texture* bgTex = nullptr;
    int bgW = 0, bgH = 0;
    bool bgTried = false;
    void LoadBg()
    {
        if (bgTried) return;
        bgTried = true;
        std::vector<uint8_t> d;
        if (!HostLoadAsset("launcher_bg.png", d) && !ReadAll("assets/launcher/launcher_bg.png", d)) return;
        int w = 0, h = 0, n = 0;
        uint8_t* px = stbi_load_from_memory(d.data(), int(d.size()), &w, &h, &n, 4);
        if (!px) return;
        bgTex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STATIC, w, h);
        if (bgTex)
        {
            SDL_UpdateTexture(bgTex, nullptr, px, w * 4);
            SDL_SetTextureScaleMode(bgTex, SDL_SCALEMODE_LINEAR);
            SDL_SetTextureBlendMode(bgTex, SDL_BLENDMODE_BLEND);
            bgW = w; bgH = h;
        }
        stbi_image_free(px);
    }
    void Disc(float cx, float cy, float r, Rgb c)
    {
        std::vector<SDL_Vertex> v;
        std::vector<int> idx;
        SDL_FColor col = FC(c);
        v.push_back({ { cx, cy }, col, {} });
        const int seg = 32;
        for (int i = 0; i <= seg; i++) { float a = float(i) * 2.0f * float(M_PI) / seg; v.push_back({ { cx + std::cos(a) * r, cy + std::sin(a) * r }, col, {} }); }
        for (int i = 1; i <= seg; i++) { idx.push_back(0); idx.push_back(i); idx.push_back(i + 1); }
        SDL_RenderGeometry(ren, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
    }
    // a convex polygon filled from its centre, with an optional outline
    void Poly(const std::vector<SDL_FPoint>& p, Rgb fill, bool doFill, Rgb line, float t)
    {
        if (doFill)
        {
            float mx0 = 0, my0 = 0;
            for (auto& q : p) { mx0 += q.x; my0 += q.y; }
            mx0 /= p.size(); my0 /= p.size();
            std::vector<SDL_Vertex> v;
            std::vector<int> idx;
            SDL_FColor col = FC(fill);
            v.push_back({ { mx0, my0 }, col, {} });
            for (auto& q : p) v.push_back({ q, col, {} });
            for (int i = 1; i <= int(p.size()); i++) { idx.push_back(0); idx.push_back(i); idx.push_back(i % int(p.size()) + 1); }
            SDL_RenderGeometry(ren, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
        }
        if (t > 0) for (size_t i = 0; i < p.size(); i++) Line(p[i].x, p[i].y, p[(i + 1) % p.size()].x, p[(i + 1) % p.size()].y, t, line);
    }
    void RotRect(float cx, float cy, float w, float h, float ang, Rgb c)
    {
        float ca = std::cos(ang), sa = std::sin(ang);
        auto pt = [&](float lx, float ly) { return SDL_FPoint{ cx + lx * ca - ly * sa, cy + lx * sa + ly * ca }; };
        Poly({ pt(-w / 2, -h / 2), pt(w / 2, -h / 2), pt(w / 2, h / 2), pt(-w / 2, h / 2) }, c, true, c, 0);
    }
    // icons: 0 account, 1 rifles, 2 skull, 3 gear, 4 wifi, 5 bars, 6 info, 7 slashes
    void HomeIcon(int type, float cx, float cy, float s, Rgb c)
    {
        const Rgb dark{ 12, 10, 10 };
        switch (type)
        {
        case 0:
        {
            Disc(cx, cy - 0.45f * s, 0.34f * s, c);
            std::vector<SDL_FPoint> d;
            for (int i = 0; i <= 12; i++) { float a = float(M_PI) * i / 12; d.push_back({ cx + 0.8f * s * std::cos(a), cy + 0.9f * s - 0.8f * s * std::sin(a) }); }
            Poly(d, c, true, c, 0);
            break;
        }
        case 1:
            for (int dsg = -1; dsg <= 1; dsg += 2)
            {
                float ang = dsg * 38.f * float(M_PI) / 180, ca = std::cos(ang), sa = std::sin(ang);
                auto at = [&](float lx, float ly) { return SDL_FPoint{ cx + lx * ca - ly * sa, cy + lx * sa + ly * ca }; };
                RotRect(cx, cy, 2.1f * s, 0.24f * s, ang, c);
                SDL_FPoint m = at(-0.43f * s, 0.3f * s), st = at(0.83f * s, -0.1f * s);
                RotRect(m.x, m.y, 0.25f * s, 0.45f * s, ang, c);
                RotRect(st.x, st.y, 0.25f * s, 0.45f * s, ang, c);
            }
            break;
        case 2:
            Disc(cx, cy - 0.2f * s, 0.78f * s, c);
            FillRound(cx - 0.42f * s, cy + 0.3f * s, 0.84f * s, 0.65f * s, 0.12f * s, c);
            Disc(cx - 0.3f * s, cy - 0.1f * s, 0.2f * s, dark);
            Disc(cx + 0.3f * s, cy - 0.1f * s, 0.2f * s, dark);
            Poly({ { cx, cy + 0.12f * s }, { cx - 0.1f * s, cy + 0.34f * s }, { cx + 0.1f * s, cy + 0.34f * s } }, dark, true, dark, 0);
            for (int i = -1; i <= 1; i++) Line(cx + i * 0.2f * s, cy + 0.55f * s, cx + i * 0.2f * s, cy + 0.95f * s, 0.07f * s, dark);
            break;
        case 3:
            for (int i = 0; i < 8; i++)
            {
                float a = i * float(M_PI) / 4;
                RotRect(cx + std::sin(a) * 0.78f * s, cy - std::cos(a) * 0.78f * s, 0.34f * s, 0.45f * s, a, c);
            }
            Disc(cx, cy, 0.72f * s, c);
            Disc(cx, cy, 0.32f * s, dark);
            break;
        case 4:
            for (int i = 1; i <= 3; i++)
            {
                float r = i * 0.62f * s, ccy = cy + 0.9f * s;
                for (int sg = 0; sg < 10; sg++)
                {
                    float a0 = (228.f + 84.f * sg / 10) * float(M_PI) / 180, a1 = (228.f + 84.f * (sg + 1) / 10) * float(M_PI) / 180;
                    Line(cx + r * std::cos(a0), ccy + r * std::sin(a0), cx + r * std::cos(a1), ccy + r * std::sin(a1), 0.2f * s, c);
                }
            }
            Disc(cx, cy + 0.9f * s, 0.13f * s, c);
            break;
        case 5:
            for (int i = 0; i < 4; i++)
            {
                float x = cx - 0.95f * s + i * 0.5f * s, hh = (0.5f + i * 0.45f) * s;
                FillRound(x, cy + 0.9f * s - hh, 0.32f * s, hh, 0, c);
            }
            break;
        case 6:
            for (int sg = 0; sg < 24; sg++)
            {
                float a0 = float(M_PI) * 2 * sg / 24, a1 = float(M_PI) * 2 * (sg + 1) / 24;
                Line(cx + 0.85f * s * std::cos(a0), cy + 0.85f * s * std::sin(a0), cx + 0.85f * s * std::cos(a1), cy + 0.85f * s * std::sin(a1), 0.12f * s, c);
            }
            Disc(cx, cy - 0.38f * s, 0.09f * s, c);
            FillRound(cx - 0.07f * s, cy - 0.15f * s, 0.14f * s, 0.57f * s, 0, c);
            break;
        case 7:
            for (int i = 0; i < 3; i++)
            {
                float x = cx - 1.5f * s + i * 1.05f * s;
                Poly({ { x, cy + 0.8f * s }, { x + 0.55f * s, cy - 0.8f * s }, { x + 1.0f * s, cy - 0.8f * s }, { x + 0.45f * s, cy + 0.8f * s } }, c, true, c, 0);
            }
            break;
        default: break;
        }
    }
    // the part of the window the system leaves free (a notch / Dynamic Island, rounded corners, the home indicator), in pixels: l, t, r, b insets
    void SafeInsets(float& l, float& t, float& r, float& b)
    {
        l = t = r = b = 0;
        SDL_Rect sr;
        if (!win || !SDL_GetWindowSafeArea(win, &sr)) return;
        const float dens = SDL_GetWindowPixelDensity(win);
        int ww = 0, wh = 0;
        SDL_GetWindowSize(win, &ww, &wh);
        if (sr.w <= 0 || sr.h <= 0 || ww <= 0 || wh <= 0) return;
        l = float(sr.x) * dens; t = float(sr.y) * dens;
        r = float(ww - sr.x - sr.w) * dens; b = float(wh - sr.y - sr.h) * dens;
        if (l < 0 || t < 0 || r < 0 || b < 0 || l + r > outW * 0.4f) l = t = r = b = 0;   // (nonsense: ignore)
    }
    std::string SelMode() { return IniGet("sel_mode", "mp") == "zm" ? "zm" : "mp"; }   // the mode PLAY starts: Multiplayer until Zombies is chosen
    // a game mode asked from the home screen: the install screen when there is nothing to start
    void HomeLaunch(int which, bool installed)
    {
        if (!installed) { GoTab(4); Say(T("First the game has to be installed.", "Primero hay que instalar el juego.")); return; }
        IniSet("sel_mode", "launcher", which == 1 ? "mp" : "zm");
        launch = which;
    }

    void HomeFrame(bool installed)
    {
        LoadBg();
        SDL_SetRenderDrawColor(ren, 5, 6, 8, 255);
        SDL_RenderClear(ren);
        const bool zm = SelMode() == "zm";
        const Rgb OR = zm ? Rgb{ 226, 38, 38 } : Rgb{ 255, 104, 24 };   // the colour of the chosen mode: orange (Multiplayer) / red (Zombies)
        const bool land = outW >= outH * 1.15f;
        float il, it, ir, ib;
        SafeInsets(il, it, ir, ib);
        const float rightW = land ? std::max(230 * k, outW * 0.30f) : 0, leftW = outW - rightW;
        // the key art: tall window: 80% of the height from just below the top line; wide window: the whole poster in the part left of the button column
        float posterW = leftW, posterH = 0, posterX = 0, posterY = 0;
        if (bgTex)
        {
            float asp = float(bgW) / bgH;
            posterH = land ? outH * 0.94f : outH * 0.80f; posterW = posterH * asp;
            if (!land && posterW < outW && outW < outH) { posterW = outW; posterH = posterW / asp; }   // (narrow windows: as wide as the window)
            posterX = il + (leftW - il - posterW) / 2; posterY = land ? outH * 0.03f : outH * 0.065f;
            SDL_FRect dst{ posterX, posterY, posterW, posterH };
            SDL_RenderTexture(ren, bgTex, nullptr, &dst);
            if (zm)   // Zombies: a very light red over the art
            {
                SDL_SetRenderDrawColor(ren, 235, 20, 20, 15);
                SDL_RenderFillRect(ren, &dst);
            }
            auto fade = [&](float x0, float y0, float x1, float y1, bool vertical, bool reverse, float a0) {
                SDL_FColor c0{ 5 / 255.f, 6 / 255.f, 8 / 255.f, reverse ? 0.f : a0 }, c1{ 5 / 255.f, 6 / 255.f, 8 / 255.f, reverse ? a0 : 0.f };
                SDL_Vertex v[4];
                if (vertical) { v[0] = { { x0, y0 }, c0, {} }; v[1] = { { x1, y0 }, c0, {} }; v[2] = { { x1, y1 }, c1, {} }; v[3] = { { x0, y1 }, c1, {} }; }
                else { v[0] = { { x0, y0 }, c0, {} }; v[1] = { { x1, y0 }, c1, {} }; v[2] = { { x1, y1 }, c1, {} }; v[3] = { { x0, y1 }, c0, {} }; }
                int gi[6] = { 0, 1, 2, 0, 2, 3 };
                SDL_RenderGeometry(ren, nullptr, v, 4, gi, 6);
            };
            if (posterW < leftW - 2)
            {
                float fw = posterW * 0.12f;
                fade(posterX, posterY, posterX + fw, posterY + posterH, false, false, 1.f);
                fade(posterX + posterW - fw, posterY, posterX + posterW, posterY + posterH, false, true, 1.f);
                FillRound(0, posterY, posterX, posterH, 0, Rgb{ 5, 6, 8, 255 });
                FillRound(posterX + posterW, posterY, outW - posterX - posterW, posterH, 0, Rgb{ 5, 6, 8, 255 });
            }
            fade(0, posterY, leftW, posterY + posterH * 0.10f, true, false, 1.f);
            fade(0, posterY + posterH * 0.62f, leftW, posterY + posterH, true, true, 1.f);
        }
        const float colW = land ? leftW - 36 * k - il : std::min(outW - 36 * k - il - ir, std::max(posterW, 520 * k)), cx0 = land ? 18 * k + il : il + (outW - il - ir - colW) / 2, ip = 8 * k;

        // top line: slashes + version on the left, the connection on the right
        {
            float ty = 20 * k + it;
            HomeIcon(7, cx0 + 20 * k, ty + 9 * k, 9 * k, OR);
            Text(F_STATUS, cx0 + 46 * k, ty + (18 * k - f[F_STATUS].lineH) / 2, std::string("v") + kAppVersion, Rgb{ 190, 194, 200 });
            std::string st;
            Rgb col;
            { std::lock_guard<std::mutex> l(mtx); st = serverColor.r == OK.r && serverColor.g == OK.g ? std::string(T("Connected", "Conectado")) : serverText; col = serverColor; }
            float tw = Measure(F_BTN, st);
            float rx = cx0 + colW;
            HomeIcon(5, rx - 12 * k, ty + 9 * k, 9 * k, Rgb{ 170, 174, 180 });
            rx -= 30 * k + tw;
            Text(F_BTN, rx, ty + (18 * k - f[F_BTN].lineH) / 2, st, col);
            HomeIcon(4, rx - 22 * k, ty + 3 * k, 9 * k, col);
        }

        // bottom line: version (left) and latency (right)
        float by = outH - 16 * k - 30 * k - ib;
        {
            HomeIcon(6, cx0 + 22 * k, by + 15 * k, 11 * k, Rgb{ 150, 154, 160 });
            Text(F_SMALL, cx0 + 44 * k, by + (30 * k - f[F_SMALL].lineH) / 2, std::string(T("Version", "Versi\xC3\xB3n")) + ": " + kAppVersion, Rgb{ 160, 164, 170 });
            std::string lt = std::string(T("Latency", "Latencia")) + ": ", ms = latencyMs >= 0 ? std::to_string(latencyMs) + " ms" : "-";
            float w2 = Measure(F_SMALL, ms), w1 = Measure(F_SMALL, lt), rx = cx0 + colW - 6 * k;
            Text(F_SMALL, rx - w2, by + (30 * k - f[F_SMALL].lineH) / 2, ms, latencyMs >= 0 ? OK : Rgb{ 160, 164, 170 });
            Text(F_SMALL, rx - w2 - w1, by + (30 * k - f[F_SMALL].lineH) / 2, lt, Rgb{ 160, 164, 170 });
            HomeIcon(5, rx - w2 - w1 - 18 * k, by + 12 * k, 8 * k, Rgb{ 170, 174, 180 });
        }

        // the four buttons: a row under PLAY (tall window) or a column on the right (wide window)
        const char* names[4] = { T("ACCOUNT", "CUENTA"), T("MULTIPLAYER", "MULTIJUGADOR"), T("ZOMBIES", "ZOMBIS"), T("SETTINGS", "AJUSTES") };
        const int icons[4] = { 0, 1, 2, 3 };
        const bool sel[4] = { false, !zm, zm, false };
        auto tile = [&](int i, float x, float y, float tw, float th, bool horizontal) {
            float cut = std::min(tw, th) * 0.14f, m = 1.5f * k;
            bool hover = Inside(x, y, tw, th, mx, my);
            std::vector<SDL_FPoint> sh = { { x + m + cut, y + m }, { x + tw - m, y + m }, { x + tw - m, y + th - m - cut }, { x + tw - m - cut, y + th - m },
                                           { x + m, y + th - m }, { x + m, y + m + cut } };
            Rgb fill = hover ? Rgb{ 44, 26, 14, 235 } : sel[i] ? Rgb{ uint8_t(18 + OR.r / 12), uint8_t(14 + OR.g / 12), uint8_t(14 + OR.b / 12), 235 } : Rgb{ 18, 16, 16, 225 };
            Poly(sh, fill, true, hover ? Rgb{ 255, 140, 60, 255 } : sel[i] ? OR : Rgb{ OR.r, OR.g, OR.b, 140 }, (sel[i] ? 3.2f : 1.8f) * k);
            if (sel[i]) FillRound(x + m + cut, y + th - m - 5 * k, tw - 2 * m - 2.2f * cut, 4 * k, 0, OR);
            if (horizontal)
            {
                HomeIcon(icons[i], x + th * 0.62f, y + th / 2, th * 0.26f, OR);
                Text(F_BTN, x + th * 1.12f, y + (th - f[F_BTN].lineH) / 2, names[i], Rgb{ 236, 238, 241 });
            }
            else
            {
                HomeIcon(icons[i], x + tw / 2, y + th * 0.36f, std::min(tw, th) * 0.2f, OR);
                float lw = Measure(F_SMALL, names[i]);
                Text(F_SMALL, x + (tw - lw) / 2, y + th - th * 0.14f - f[F_SMALL].lineH, names[i], Rgb{ 236, 238, 241 });
            }
            Reg(x, y, tw, th);
            if (click && Inside(x, y, tw, th, cx, cy))
            {
                click = false;
                if (i == 0) GoTab(1);
                else if (i == 1) IniSet("sel_mode", "launcher", "mp");
                else if (i == 2) IniSet("sel_mode", "launcher", "zm");
                else GoTab(3);
            }
        };
        float tilesTop;
        if (land)
        {
            float top = 70 * k + it, avail = outH - top - 24 * k - ib, th = std::min(88 * k, avail / 4 - 8 * k), tx = leftW + 8 * k, tw = rightW - 26 * k - ir;
            float y0 = top + (avail - 4 * th - 3 * 8 * k) / 2;
            for (int i = 0; i < 4; i++) tile(i, tx, y0 + i * (th + 8 * k), tw, th, true);
            tilesTop = by - 4 * k;
        }
        else
        {
            float th = std::clamp(outH * 0.15f, 74 * k, 104 * k), ty2 = by - 12 * k - th, gap = 8 * k, tw = (colW - 2 * ip - 3 * gap) / 4;
            for (int i = 0; i < 4; i++) tile(i, cx0 + ip + i * (tw + gap), ty2, tw, th, false);
            tilesTop = ty2;
        }

        // PLAY: the big edged button, in the middle at the bottom; it starts the chosen mode
        {
            float ph = std::clamp(outH * (land ? 0.15f : 0.11f), 54 * k, 84 * k), pw = land ? std::min(colW - 2 * ip, 440 * k) : colW - 2 * ip;
            float px = land ? cx0 + (colW - pw) / 2 : cx0 + ip, py = tilesTop - (land ? 14 : 16) * k - ph, cut = ph * 0.28f, m = 2.5f * k;
            bool hover = Inside(px, py, pw, ph, mx, my);
            std::vector<SDL_FPoint> sh = { { px + m + cut, py + m }, { px + pw - m - cut, py + m }, { px + pw - m, py + ph / 2 }, { px + pw - m - cut, py + ph - m },
                                           { px + m + cut, py + ph - m }, { px + m, py + ph / 2 } };
            Poly(sh, hover ? Rgb{ uint8_t(OR.r / 4), uint8_t(OR.g / 4), uint8_t(OR.b / 4), 235 } : Rgb{ uint8_t(22 + OR.r / 30), 14, 10, 225 }, true, Rgb{ OR.r, OR.g, OR.b, 70 }, ph * 0.13f);
            Poly(sh, Rgb{}, false, hover ? Rgb{ 255, 150, 70, 255 } : OR, std::max(2.f, ph * 0.035f));
            for (int i = 0; i < 3; i++) { float x = px + pw - cut * 2.6f + i * ph * 0.17f; Line(x, py + ph - m, x + ph * 0.3f, py + ph - m - ph * 0.42f, ph * 0.07f, OR); }
            std::string label = T("PLAY", "JUGAR");
            float tw2 = Measure(F_BIG, label), cxl = px + pw / 2 + ph * 0.2f;
            Poly({ { cxl - tw2 / 2 - ph * 0.55f, py + ph / 2 - ph * 0.17f }, { cxl - tw2 / 2 - ph * 0.2f, py + ph / 2 }, { cxl - tw2 / 2 - ph * 0.55f, py + ph / 2 + ph * 0.17f } }, OR, true, OR, 0);
            Text(F_BIG, cxl - tw2 / 2, py + (ph - f[F_BIG].lineH) / 2, label, Rgb{ 236, 238, 241 });
            Reg(px, py, pw, ph);
            if (click && Inside(px, py, pw, ph, cx, cy)) { click = false; HomeLaunch(zm ? 2 : 1, installed); }
        }
    }

    // ---- one frame
    void LFrame()
    {
        SDL_GetCurrentRenderOutputSize(ren, reinterpret_cast<int*>(&dummyW), reinterpret_cast<int*>(&dummyH));
        outW = float(dummyW); outH = float(dummyH);
        SDL_SetRenderDrawBlendMode(ren, SDL_BLENDMODE_BLEND);
        if (padActivate)
        {
            padActivate = false;
            if (focus >= 0 && focus < int(wPrev.size())) { click = true; cx = wPrev[focus].x + wPrev[focus].w / 2; cy = wPrev[focus].y + wPrev[focus].h / 2; }
        }
        wCur.clear();
        SDL_SetRenderDrawColor(ren, BG.r, BG.g, BG.b, 255);
        SDL_RenderClear(ren);
        if (home)
        {
            Poll();
            HomeFrame(SetupInstalled());
            if (!toast.empty() && SDL_GetTicks() - toastAt < 3500)
            {
                float w = Measure(F_BTN, toast) + 40 * k, h = f[F_BTN].lineH + 24 * k;
                Glass((outW - w) / 2, outH - h - 24 * k, w, h, h / 2, 1.6f, true);
                Text(F_BTN, (outW - w) / 2 + 20 * k, outH - h - 24 * k + 12 * k, toast, TEXT);
            }
            click = false;
            wPrev.swap(wCur);
            if (focus >= int(wPrev.size())) focus = std::max(0, int(wPrev.size()) - 1);
            return;
        }
        Backdrop();
        Poll();
        scroll = std::clamp(scroll, 0.f, std::max(0.f, contentH - outH));
        maxBottom = 0;
        float pad = 22 * k, wide = std::min(outW - 2 * pad, 1040 * k);
        float colW = wide;   // (the same width in every section)
        float x0 = (outW - colW) / 2, y = 20 * k - scroll;

        // header (name, account and server chips) and the section bar: flat dark strip, the active section in orange, the
        // Q / E keys (L1 / R1 of the console menu) at its ends - the layout of the game's own menu
        static const char* kTabsEn[5] = { "PLAY", "ACCOUNT", "ONLINE", "SETTINGS", "INSTALL" };
        static const char* kTabsEs[5] = { "JUGAR", "CUENTA", "ONLINE", "AJUSTES", "INSTALACI\xC3\x93N" };
        {
            float hh = f[F_TITLE].lineH;
            const float chH = f[F_BTN].lineH + 20 * k;
            float dx0 = x0;
            {   // back to the home screen
                std::string bl = std::string("\xC2\xAB ") + T("HOME", "INICIO");
                float bw = Measure(F_BTN, bl) + 36 * k, by0 = y + (hh - chH) / 2;
                bool hv = Inside(x0, by0, bw, chH, mx, my);
                FillRound(x0, by0, bw, chH, chH / 2, hv ? Rgb{ 52, 58, 70 } : Rgb{ 34, 39, 49 });
                Text(F_BTN, x0 + 18 * k, by0 + (chH - f[F_BTN].lineH) / 2, bl, TEXT);
                Reg(x0, by0, bw, chH);
                if (click && Inside(x0, by0, bw, chH, cx, cy)) { GoHome(); click = false; return; }
                dx0 = x0 + bw + 8 * k;
            }
            LinkChip(dx0, y + (hh - chH) / 2, chH, "DISCORD", 0, LinkUrl("discord_url", kDiscordUrl), false);
            {
                std::lock_guard<std::mutex> l(mtx);
                std::string acc = Account();
                std::string who = acc == "\x01" ? T("No account", "Sin cuenta") : acc.empty() ? T("Not signed in", "Sin iniciar sesi\xC3\xB3n") : acc;
                std::string st = "\xE2\x80\xA2 " + serverText;
                float w1 = Measure(F_SMALL, who) + 28 * k, w2 = Measure(F_SMALL, st) + 28 * k, ch = f[F_SMALL].lineH + 14 * k, cyy = y + (hh - ch) / 2;
                float rx = x0 + colW - LinkChip(x0 + colW, y + (hh - chH) / 2, chH, "YOUTUBE", 1, LinkUrl("youtube_url", kYoutubeUrl), true) - 8 * k - w2;
                FillRound(rx, cyy, w2, ch, ch / 2, Rgb{ 34, 39, 49 });
                Text(F_SMALL, rx + 14 * k, cyy + 7 * k, st, serverColor);
                rx -= w1 + 8 * k;
                FillRound(rx, cyy, w1, ch, ch / 2, Rgb{ 34, 39, 49 });
                Text(F_SMALL, rx + 14 * k, cyy + 7 * k, who, TEXT);
            }
            y += hh + 14 * k;
            float bh = f[F_BTN].lineH + 24 * k;
            FillRound(x0, y, colW, bh, 4 * k, Rgb{ 6, 8, 12, 232 });
            Ring(x0, y, colW, bh, 4 * k, 1.1f * k, Rgb{ 255, 255, 255, 40 });
            auto key = [&](float kx, const char* t) {
                float kw = Measure(F_SMALL, t) + 22 * k, kh = f[F_SMALL].lineH + 8 * k;
                Ring(kx, y + (bh - kh) / 2, kw, kh, 5 * k, 1.2f * k, Rgb{ 200, 206, 216, 150 });
                Text(F_SMALL, kx + 11 * k, y + (bh - f[F_SMALL].lineH) / 2, t, Rgb{ 200, 206, 216 });
                return kw;
            };
            float px = x0 + 12 * k;
            px += key(px, pad ? "L1" : "Q") + 12 * k;
            for (int i = 1; i < 5; i++)
            {
                const char* label = T(kTabsEn[i], kTabsEs[i]);
                float tw = Measure(F_BTN, label) + 44 * k;
                bool hover = Inside(px, y, tw, bh, mx, my);
                if (i == tab)
                {
                    FillRound(px, y, tw, bh, 3 * k, Rgb{ 255, 104, 24, 255 });
                    SDL_FColor t0{ 1, 1, 1, 0.28f }, t1{ 1, 1, 1, 0 };
                    SDL_Vertex gv[4] = { { { px, y }, t0, {} }, { { px + tw, y }, t0, {} }, { { px + tw, y + bh * 0.6f }, t1, {} }, { { px, y + bh * 0.6f }, t1, {} } };
                    int gi[6] = { 0, 1, 2, 0, 2, 3 };
                    SDL_RenderGeometry(ren, nullptr, gv, 4, gi, 6);
                }
                else if (hover) FillRound(px, y, tw, bh, 3 * k, Rgb{ 255, 255, 255, 22 });
                Text(F_BTN, px + 22 * k, y + (bh - f[F_BTN].lineH) / 2, label, i == tab ? WHITE : Rgb{ 190, 196, 206 });
                if (click && Inside(px, y, tw, bh, cx, cy)) { tab = i; scroll = 0; settingsPage = -1; focus = 0; wPrev.clear(); }
                px += tw + 4 * k;
            }
            key(x0 + colW - 12 * k - (Measure(F_SMALL, pad ? "R1" : "E") + 22 * k), pad ? "R1" : "E");
            y += bh + 20 * k;
        }

        const bool installed = SetupInstalled();
        if (tab == 0) PlayTab(x0, y, colW, installed);
        else if (tab == 1) AccountTab(x0, y, colW);
        else if (tab == 2) OnlineTab(x0, y, colW);
        else if (tab == 3) SettingsTab(x0, y, colW);
        else InstallTab(x0, y, colW, installed);
        contentH = maxBottom + scroll + 28 * k;   // (maxBottom was measured with the scroll offset applied)

        if (!toast.empty() && SDL_GetTicks() - toastAt < 3500)
        {
            float w = Measure(F_BTN, toast) + 40 * k, h = f[F_BTN].lineH + 24 * k;
            Glass((outW - w) / 2, outH - h - 24 * k, w, h, h / 2, 1.6f, true);
            Text(F_BTN, (outW - w) / 2 + 20 * k, outH - h - 24 * k + 12 * k, toast, TEXT);
        }
        click = false;
        wPrev.swap(wCur);
        if (focus >= int(wPrev.size())) focus = std::max(0, int(wPrev.size()) - 1);
    }
    int dummyW = 0, dummyH = 0;

    // links of the header: Discord (left, in place of the name) and YouTube (right). The addresses are in bo3recomp.ini ([launcher]
    // discord_url, youtube_url) or the defaults below; a Discord invite that never expires is the one to use
    static constexpr const char* kDiscordUrl = "https://discord.gg/KK5T2fVcZy";
    static constexpr const char* kYoutubeUrl = "https://www.youtube.com/@aritti";
    std::string LinkUrl(const char* key, const char* def) { std::string u = IniGet(key, ""); return u.empty() ? std::string(def) : u; }
    // a pill filled with the brand's solid color (kind 0 Discord, 1 YouTube) and its name; opens the address when clicked. Returns its width.
    float LinkChip(float x, float y, float h, const char* label, int kind, const std::string& url, bool rightAlign)
    {
        float w = Measure(F_BTN, label) + 44 * k;
        if (rightAlign) x -= w;
        bool hover = Inside(x, y, w, h, mx, my);
        Rgb c = kind == 0 ? Rgb{ 88, 101, 242 } : Rgb{ 230, 33, 33 };
        if (hover) c = kind == 0 ? Rgb{ 112, 124, 255 } : Rgb{ 255, 62, 62 };
        FillRound(x, y, w, h, h / 2, c);
        Text(F_BTN, x + (w - Measure(F_BTN, label)) / 2, y + (h - f[F_BTN].lineH) / 2, label, WHITE);
        if (click && Inside(x, y, w, h, cx, cy)) OpenLink(url);
        return w;
    }
    void OpenLink(const std::string& url)
    {
        if (url.empty()) Say(T("This link has not been set yet.", "Este enlace todav\xC3\xAD" "a no est\xC3\xA1 configurado."));
        else SDL_OpenURL(url.c_str());
    }

    // a flat dark panel (the same look as the tiles): used by every card of every section
    void Flat(float x, float y, float w, float h, float r)
    {
        (void)r;
        float cut = std::min(std::min(w, h) * 0.10f, 14 * k);
        std::vector<SDL_FPoint> sh = { { x + cut, y }, { x + w, y }, { x + w, y + h - cut }, { x + w - cut, y + h }, { x, y + h }, { x, y + cut } };
        Poly(sh, Rgb{ 15, 17, 21, 228 }, true, Rgb{ 255, 104, 24, 130 }, 1.4f * k);
    }
    float BeginCard(float x, float y, float w, float h)
    {
        maxBottom = std::max(maxBottom, y + h);
        Flat(x, y, w, h, 4 * k);
        FillRound(x + std::min(std::min(w, h) * 0.10f, 14 * k), y, 44 * k, 3.5f * k, 0, Rgb{ 255, 104, 24, 255 });   // (the orange mark of every card)
        return 18 * k;
    }

    // ---- tiles (the game menu's look: dark glass, an icon in the middle, the name at the bottom left on a dark label;
    // hovering one puts the orange lines on its top and bottom edges)
    void Line(float x0, float y0, float x1, float y1, float t, Rgb c)
    {
        float dx = x1 - x0, dy = y1 - y0, l = std::sqrt(dx * dx + dy * dy);
        if (l < 0.01f) return;
        float nx = -dy / l * t / 2, ny = dx / l * t / 2;
        SDL_FColor col = FC(c);
        SDL_Vertex v[4] = { { { x0 + nx, y0 + ny }, col, {} }, { { x1 + nx, y1 + ny }, col, {} }, { { x1 - nx, y1 - ny }, col, {} }, { { x0 - nx, y0 - ny }, col, {} } };
        int i[6] = { 0, 1, 2, 0, 2, 3 };
        SDL_RenderGeometry(ren, nullptr, v, 4, i, 6);
    }
    enum { IC_ZM, IC_MP, IC_VIDEO, IC_PERF, IC_PAD, IC_LANG };
    void Icon(int id, float cx0, float cy0, float s, Rgb c)
    {
        float t = std::max(2.5f * k, s * 0.045f);
        switch (id)
        {
        case IC_ZM:   // a tombstone with a cross
            FillRound(cx0 - s * 0.26f, cy0 - s * 0.40f, s * 0.52f, s * 0.80f, s * 0.26f, Rgb{ c.r, c.g, c.b, 60 });
            Ring(cx0 - s * 0.26f, cy0 - s * 0.40f, s * 0.52f, s * 0.80f, s * 0.26f, t, c);
            Line(cx0, cy0 - s * 0.22f, cx0, cy0 + s * 0.10f, t, c);
            Line(cx0 - s * 0.11f, cy0 - s * 0.10f, cx0 + s * 0.11f, cy0 - s * 0.10f, t, c);
            break;
        case IC_MP:   // a crosshair
            Ring(cx0 - s * 0.32f, cy0 - s * 0.32f, s * 0.64f, s * 0.64f, s * 0.32f, t, c);
            Ring(cx0 - s * 0.05f, cy0 - s * 0.05f, s * 0.10f, s * 0.10f, s * 0.05f, t, c);
            Line(cx0, cy0 - s * 0.46f, cx0, cy0 - s * 0.18f, t, c);
            Line(cx0, cy0 + s * 0.18f, cx0, cy0 + s * 0.46f, t, c);
            Line(cx0 - s * 0.46f, cy0, cx0 - s * 0.18f, cy0, t, c);
            Line(cx0 + s * 0.18f, cy0, cx0 + s * 0.46f, cy0, t, c);
            break;
        case IC_VIDEO:   // a monitor
            Ring(cx0 - s * 0.46f, cy0 - s * 0.34f, s * 0.92f, s * 0.58f, 4 * k, t, c);
            Line(cx0 - s * 0.14f, cy0 + s * 0.42f, cx0 + s * 0.14f, cy0 + s * 0.42f, t, c);
            Line(cx0, cy0 + s * 0.24f, cx0, cy0 + s * 0.42f, t, c);
            break;
        case IC_PERF:   // a gauge
            Ring(cx0 - s * 0.40f, cy0 - s * 0.40f, s * 0.80f, s * 0.80f, s * 0.40f, t, c);
            Line(cx0, cy0 + s * 0.04f, cx0 + s * 0.22f, cy0 - s * 0.22f, t * 1.4f, c);
            Ring(cx0 - s * 0.05f, cy0 - s * 0.01f, s * 0.10f, s * 0.10f, s * 0.05f, t, c);
            break;
        case IC_PAD:   // a game controller
            Ring(cx0 - s * 0.50f, cy0 - s * 0.26f, s * 1.0f, s * 0.52f, s * 0.22f, t, c);
            Line(cx0 - s * 0.30f, cy0 - s * 0.10f, cx0 - s * 0.30f, cy0 + s * 0.10f, t, c);
            Line(cx0 - s * 0.40f, cy0, cx0 - s * 0.20f, cy0, t, c);
            Ring(cx0 + s * 0.16f, cy0 - s * 0.10f, s * 0.10f, s * 0.10f, s * 0.05f, t, c);
            Ring(cx0 + s * 0.28f, cy0 + s * 0.02f, s * 0.10f, s * 0.10f, s * 0.05f, t, c);
            break;
        case IC_LANG:   // a globe
            Ring(cx0 - s * 0.40f, cy0 - s * 0.40f, s * 0.80f, s * 0.80f, s * 0.40f, t, c);
            Ring(cx0 - s * 0.16f, cy0 - s * 0.40f, s * 0.32f, s * 0.80f, s * 0.16f, t, c);
            Line(cx0 - s * 0.40f, cy0, cx0 + s * 0.40f, cy0, t, c);
            break;
        }
    }
    // halftone art inside a rectangle: concentric rings of dots around (fx, fy) (fractions of the rectangle), big near the center and
    // smaller outward; dots that would stick out of the rectangle are left out
    void DotArt(float x, float y, float w, float h, float fx, float fy, Rgb c, float boost)
    {
        std::vector<SDL_Vertex> v;
        std::vector<int> idx;
        float ccx = x + w * fx, ccy = y + h * fy, step = 13 * k, maxR = std::sqrt(w * w + h * h) * 1.02f, baseDot = 4.8f * k;
        for (float rr = step * 2.2f; rr < maxR; rr += step)
        {
            float fall = 1.0f - rr / maxR;
            int n = std::max(8, int(2.0f * float(M_PI) * rr / (step * 0.95f)));
            float dot = std::min(baseDot * (0.14f + 0.86f * fall * fall), 2.0f * float(M_PI) * rr / n * 0.36f);
            if (dot < 0.7f * k) continue;
            SDL_FColor col{ c.r / 255.f, c.g / 255.f, c.b / 255.f, std::clamp((0.35f + 0.65f * fall) * boost, 0.f, 1.f) };
            float off = (int(rr / step) & 1) ? float(M_PI) / n : 0.f;
            for (int i = 0; i < n; i++)
            {
                float a = float(i) * 2.0f * float(M_PI) / n + off, px = ccx + std::cos(a) * rr, py = ccy + std::sin(a) * rr;
                if (px + dot < x || px - dot > x + w || py + dot < y || py - dot > y + h) continue;   // (partly outside is fine: the clip rectangle cuts it)
                int b0 = int(v.size());
                v.push_back({ { px, py }, col, {} });
                for (int sg = 0; sg < 6; sg++)
                {
                    float aa = float(sg) * float(M_PI) / 3.0f;
                    v.push_back({ { px + std::cos(aa) * dot, py + std::sin(aa) * dot }, col, {} });
                }
                for (int sg = 1; sg <= 6; sg++) { idx.push_back(b0); idx.push_back(b0 + sg); idx.push_back(b0 + (sg % 6) + 1); }
            }
        }
        if (!v.empty())
        {
            SDL_Rect clip{ int(x + 1), int(y + 1), int(w - 2), int(h - 2) };
            SDL_SetRenderClipRect(ren, &clip);
            SDL_RenderGeometry(ren, nullptr, v.data(), int(v.size()), idx.data(), int(idx.size()));
            SDL_SetRenderClipRect(ren, nullptr);
        }
    }
    bool Tile(float x, float y, float w, float h, const char* label, const char* sub, int icon, bool enabled = true)
    {
        maxBottom = std::max(maxBottom, y + h);
        if (enabled) Reg(x, y, w, h);
        bool hover = enabled && Inside(x, y, w, h, mx, my);
        {
            float cut = std::min(w, h) * 0.12f;
            std::vector<SDL_FPoint> sh = { { x + cut, y }, { x + w, y }, { x + w, y + h - cut }, { x + w - cut, y + h }, { x, y + h }, { x, y + cut } };
            Poly(sh, hover ? Rgb{ 44, 26, 14, 235 } : Rgb{ 18, 16, 16, 225 }, true, hover ? Rgb{ 255, 140, 60, 255 } : Rgb{ 255, 104, 24, 150 }, (hover ? 3.f : 1.6f) * k);
        }
        const bool mode = icon == IC_ZM || icon == IC_MP;
        if (icon == IC_ZM) DotArt(x, y, w, h, 1.0f, 1.0f, Rgb{ 235, 40, 40 }, hover ? 1.3f : 1.0f);          // Zombies: red dots from the bottom right corner
        else if (icon == IC_MP) DotArt(x, y, w, h, 1.0f, 1.0f, Rgb{ 255, 205, 40 }, hover ? 1.3f : 1.0f);   // Multiplayer: yellow dots
        else Icon(icon, x + w / 2, y + h * 0.40f, std::min(w, h) * 0.46f, hover ? Rgb{ 255, 150, 70, 255 } : Rgb{ 255, 104, 24, 235 });
        if (mode)
        {
            float tw = Measure(F_BIG, label) + 28 * k, th = f[F_BIG].lineH + 14 * k;
            FillRound(x + 14 * k, y + 14 * k, tw, th, 3 * k, Rgb{ 0, 0, 0, 215 });
            Text(F_BIG, x + 28 * k, y + 21 * k, label, WHITE);
            if (sub && *sub)
            {
                float sh = f[F_SMALL].lineH + 8 * k, sw = Measure(F_SMALL, sub) + 20 * k;
                FillRound(x + 14 * k, y + 14 * k + th + 6 * k, sw, sh, 3 * k, Rgb{ 0, 0, 0, 215 });
                Text(F_SMALL, x + 24 * k, y + 14 * k + th + 6 * k + 4 * k, sub, Rgb{ 215, 220, 228 });
            }
            return enabled && click && Inside(x, y, w, h, cx, cy);
        }
        float ty = y + h - 16 * k - f[F_BTN].lineH - 4 * k;
        if (sub && *sub)
        {
            float sh = f[F_SMALL].lineH + 6 * k, sy = y + h - 14 * k - sh, sw = Measure(F_SMALL, sub) + 16 * k;
            FillRound(x + 12 * k, sy, sw, sh, 2 * k, Rgb{ 0, 0, 0, 215 });
            Text(F_SMALL, x + 20 * k, sy + 3 * k, sub, Rgb{ 210, 215, 223 });
            ty = sy - 6 * k - f[F_BTN].lineH - 4 * k;
        }
        float lw = Measure(F_BTN, label) + 18 * k;
        FillRound(x + 12 * k, ty - 4 * k, lw, f[F_BTN].lineH + 8 * k, 2 * k, Rgb{ 0, 0, 0, 215 });
        Text(F_BTN, x + 21 * k, ty, label, WHITE);
        return enabled && click && Inside(x, y, w, h, cx, cy);
    }

    void PlayTab(float x0, float y, float colW, bool installed)
    {
        if (!installed)
        {
            float h = 100 * k;
            float ip = BeginCard(x0, y, colW, h);
            Text(F_CARD, x0 + ip, y + ip, T("The game is not installed yet", "Falta instalar el juego"), TEXT);
            TextBlock(F_SMALL, x0 + ip, y + ip + f[F_CARD].lineH + 4 * k, colW - 2 * ip - 190 * k,
                      T("Done once: pick the files of your own copy of Black Ops III and they are converted.",
                        "Se hace una sola vez: elegís los archivos de tu copia de Black Ops III y se convierten."), SUB);
            if (Button(x0 + colW - ip - 170 * k, y + (h - 42 * k) / 2, 170 * k, 42 * k, T("Install now", "Instalar ahora"), true, true)) { tab = 4; scroll = 0; }
            y += h + 14 * k;
        }
        const bool sideBySide = colW >= 600 * k;
        float gap = 10 * k, cw = sideBySide ? (colW - gap) / 2 : colW;
        float avail = outH - (y + scroll) - 80 * k;
        float ch = std::clamp(avail, 220 * k, 380 * k);
        if (Tile(x0, y, cw, ch, "ZOMBIES", T("Co-op, 1 to 4 players", "Cooperativo, 1 a 4 jugadores"), IC_ZM, installed)) launch = 2;
        float bx = sideBySide ? x0 + cw + gap : x0, by = sideBySide ? y : y + ch + gap;
        if (Tile(bx, by, cw, ch, T("MULTIPLAYER", "MULTIJUGADOR"), T("Public matches, custom games, freerun", "Partidas públicas, personalizadas, freerun"), IC_MP, installed)) launch = 1;
        y = (sideBySide ? y + ch : by + ch) + 14 * k;
        Text(F_SMALL, x0, y, T("Click or A to play  \xC2\xB7  Q / E or L1 / R1 change section  \xC2\xB7  L2 Discord  \xC2\xB7  R2 YouTube  \xC2\xB7  Esc closes", "Click o A para jugar  \xC2\xB7  Q / E o L1 / R1 cambian de sección  \xC2\xB7  L2 Discord  \xC2\xB7  R2 YouTube  \xC2\xB7  Esc cierra"), SUB);
        maxBottom = std::max(maxBottom, y + f[F_SMALL].lineH);
    }

    void AccountTab(float x0, float y, float colW)
    {
        std::string acc = Account();
        bool signedIn = !acc.empty() && acc != "\x01";
        const bool two = colW >= 640 * k;
        float gap = 10 * k, wl = two ? (colW - gap) * 0.58f : colW, wr = two ? colW - gap - wl : colW;
        float h = 170 * k + (signedIn ? 0 : 2 * 50 * k + (acc != "\x01" ? 50 * k : 0));
        float ip = BeginCard(x0, y, wl, h);
        float yy = y + ip;
        Text(F_BIG, x0 + ip, yy, signedIn ? acc : acc == "\x01" ? T("No account", "Sin cuenta") : T("Not signed in", "Sin iniciar sesi\xC3\xB3n"), TEXT);
        yy += f[F_BIG].lineH + 6 * k;
        yy += TextBlock(F_SMALL, x0 + ip, yy, wl - 2 * ip,
                        signedIn ? T("Your name in the game. Your progress is saved in the cloud.", "Tu nombre en el juego. Tu progreso se guarda en la nube.")
                                 : T("With an account you play online and your progress is saved in the cloud. The username is your name in the game.",
                                     "Con una cuenta jugás online y se guarda tu progreso en la nube. El nombre de usuario es tu nombre en el juego."), SUB);
        yy += 12 * k;
        std::string url = ConfigValue("supabase_url"), key = ConfigValue("supabase_key");
        auto act = [&](int a) {
            if (url.empty() && a < 2) { Say(T("This version has no online server.", "Esta versi\xC3\xB3n no tiene servidor online.")); return; }
            bool ok = AccountLauncherAction(a, url, key);
            if (ok) Say(a == 2 ? T("Signed out", "Sesi\xC3\xB3n cerrada") : a == 3 ? T("Playing without an account", "Jug\xC3\xA1s sin cuenta") : T("Signed in", "Sesi\xC3\xB3n iniciada"));
        };
        float bw = wl - 2 * ip;
        if (signedIn)
        {
            if (Button(x0 + ip, yy, bw, 42 * k, T("Switch account / sign out", "Cambiar de cuenta / cerrar sesi\xC3\xB3n"), false, true)) act(2);
        }
        else
        {
            if (Button(x0 + ip, yy, bw, 42 * k, T("Sign in", "Iniciar sesi\xC3\xB3n"), true, true)) act(0);
            yy += 50 * k;
            if (Button(x0 + ip, yy, bw, 42 * k, T("Create account", "Crear cuenta"), false, true)) act(1);
            yy += 50 * k;
            if (acc != "\x01" && Button(x0 + ip, yy, bw, 42 * k, T("Play without an account", "Jugar sin cuenta"), false, true)) act(3);
        }
        float h2 = 4 * (f[F_STATUS].lineH + 8 * k) + 30 * k + f[F_CARD].lineH;
        float rx = two ? x0 + wl + gap : x0, ry = two ? y : y + h + 10 * k;
        ip = BeginCard(rx, ry, wr, h2);
        yy = ry + 14 * k;
        Text(F_CARD, rx + ip, yy, T("Statistics of this device", "Estad\xC3\xADsticas de este equipo"), TEXT);
        yy += f[F_CARD].lineH + 10 * k;
        Row(rx + ip, yy, wr - 2 * ip, T("Time in Zombies", "Tiempo en Zombies"), Hours(StatGet("zm_ms")));
        Row(rx + ip, yy, wr - 2 * ip, T("Time in Multiplayer", "Tiempo en Multijugador"), Hours(StatGet("mp_ms")));
        Row(rx + ip, yy, wr - 2 * ip, T("Times you opened Zombies", "Veces que abriste Zombies"), std::to_string(StatGet("zm_runs")));
        Row(rx + ip, yy, wr - 2 * ip, T("Times you opened Multiplayer", "Veces que abriste Multijugador"), std::to_string(StatGet("mp_runs")));
    }

    // a ranking card: rank, name, value
    void BoardCard(float x, float y, float w, float h, const char* title, const char* valueName, const Board& b)
    {
        float ip = BeginCard(x, y, w, h);
        float yy = y + 16 * k;
        Text(F_CARD, x + ip, yy, title, TEXT);
        yy += f[F_CARD].lineH + 2 * k;
        Text(F_SMALL, x + ip, yy, T("Last 30 days \xC2\xB7 online games only", "Últimos 30 días \xC2\xB7 solo partidas online"), SUB);
        yy += f[F_SMALL].lineH + 10 * k;
        if (b.rows.empty())
        {
            const char* msg = b.state == 0 ? T("Loading...", "Cargando...")
                : b.state == 2 ? T("The ranking is not available on this server yet.", "El ranking todavía no esta disponible en este servidor.")
                               : T("No results yet. Play online to appear here.", "Todavía no hay resultados. Jugá online para aparecer acá.");
            TextBlock(F_SMALL, x + ip, yy, w - 2 * ip, msg, Rgb{ 205, 210, 218 });
            return;
        }
        Text(F_SMALL, x + w - ip - Measure(F_SMALL, valueName), yy, valueName, SUB);
        yy += f[F_SMALL].lineH + 6 * k;
        int rank = 1;
        for (auto& r : b.rows)
        {
            Rgb c = rank == 1 ? Rgb{ 255, 190, 90 } : rank <= 3 ? Rgb{ 235, 238, 243 } : Rgb{ 190, 196, 205 };
            Text(F_STATUS, x + ip, yy, std::to_string(rank), c);
            std::string nm = r.first;
            float maxName = w - 2 * ip - 90 * k;
            while (nm.size() > 3 && Measure(F_STATUS, nm) > maxName) nm.pop_back();
            Text(F_STATUS, x + ip + 28 * k, yy, nm, c);
            std::string val = std::to_string(r.second);
            Text(F_STATUS, x + w - ip - Measure(F_STATUS, val), yy, val, c);
            yy += f[F_STATUS].lineH + 6 * k;
            if (++rank > 10) break;
        }
    }

    void OnlineTab(float x0, float y, float colW)
    {
        std::string st; Rgb sc; int pl, gm;
        Board bm, bz;
        { std::lock_guard<std::mutex> l(mtx); st = serverText; sc = serverColor; pl = players; gm = games; bm = boardMp; bz = boardZm; }
        // account and server, in one card
        {
            std::string acc = Account();
            bool signedIn = !acc.empty() && acc != "\x01";
            float h = f[F_BIG].lineH + 3 * (f[F_STATUS].lineH + 8 * k) + 36 * k;
            float ip = BeginCard(x0, y, colW, h);
            float yy = y + 16 * k;
            Text(F_BIG, x0 + ip, yy, signedIn ? acc : T("Not signed in", "Sin iniciar sesión"), TEXT);
            if (!signedIn && Button(x0 + colW - ip - 190 * k, yy + 2 * k, 190 * k, 40 * k, T("Account", "Cuenta"), true, true)) { tab = 1; scroll = 0; }
            yy += f[F_BIG].lineH + 12 * k;
            Row(x0 + ip, yy, colW - 2 * ip, T("Server", "Servidor"), st, sc);
            Row(x0 + ip, yy, colW - 2 * ip, T("Players online", "Jugadores en línea"), pl < 0 ? "-" : std::to_string(pl));
            Row(x0 + ip, yy, colW - 2 * ip, T("Open games", "Juegos abiertos"), gm < 0 ? "-" : std::to_string(gm));
            y += h + 16 * k;
        }
        bool two = colW >= 640 * k;
        float gap = 16 * k, cw = two ? (colW - gap) / 2 : colW;
        float h = f[F_CARD].lineH + f[F_SMALL].lineH * 2 + 10 * (f[F_STATUS].lineH + 6 * k) + 40 * k;
        BoardCard(x0, y, cw, h, T("Most kills \xC2\xB7 Multiplayer", "Más bajas \xC2\xB7 Multijugador"), T("kills", "bajas"), bm);
        float bx = two ? x0 + cw + gap : x0, by = two ? y : y + h + 16 * k;
        BoardCard(bx, by, cw, h, T("Highest round \xC2\xB7 Zombies", "Ronda más alta \xC2\xB7 Zombies"), T("round", "ronda"), bz);
        y = (two ? y + h : by + h) + 16 * k;
        if (Button(x0, y, colW, 40 * k, T("Refresh", "Actualizar"), false, true)) lastPoll = 0;
        maxBottom = std::max(maxBottom, y + 40 * k);
    }

    void SettingsTab(float x0, float y, float colW)
    {
        if (settingsPage < 0)
        {
            float gap = 10 * k, th = std::clamp((outH - (y + scroll) - 90 * k) / 2, 150 * k, 230 * k);
            float w1 = (colW - gap) * 0.6f, w2 = colW - gap - w1;
            if (Tile(x0, y, w1, th, "VIDEO", T("Resolution, FPS limit, fullscreen", "Resolución, límite de FPS, pantalla completa"), IC_VIDEO)) settingsPage = 0;
            if (Tile(x0 + w1 + gap, y, w2, th, T("PERFORMANCE", "RENDIMIENTO"), T("Shadows, light shaders, FPS counter", "Sombras, shaders livianos, contador"), IC_PERF)) settingsPage = 1;
            y += th + gap;
            if (Tile(x0, y, w2, th, T("CONTROLS", "CONTROLES"), T("Controller buttons", "Botones del mando"), IC_PAD)) settingsPage = 2;
            if (Tile(x0 + w2 + gap, y, w1, th, T("LANGUAGE", "IDIOMA"), T("Language of this launcher (not of the game)", "Idioma de este lanzador (no del juego)"), IC_LANG)) settingsPage = 3;
            y += th + 14 * k;
            Text(F_SMALL, x0, y, T("Changes apply the next time you open the game (inside it they change with F1).",
                                   "Los cambios se aplican la próxima vez que abras el juego (también se cambian dentro, con F1)."), SUB);
            maxBottom = std::max(maxBottom, y + f[F_SMALL].lineH);
            return;
        }
        // a settings page: a Back button and the title, then the options of that tile
        static const char* kTitlesEn[4] = { "VIDEO", "PERFORMANCE", "CONTROLS", "LANGUAGE" };
        static const char* kTitlesEs[4] = { "VIDEO", "RENDIMIENTO", "CONTROLES", "IDIOMA" };
        if (Button(x0, y, 130 * k, 40 * k, T("< Back", "< Atrás"), false, true)) { settingsPage = -1; return; }
        Text(F_BIG, x0 + 150 * k, y + (40 * k - f[F_BIG].lineH) / 2, T(kTitlesEn[settingsPage], kTitlesEs[settingsPage]), WHITE);
        y += 52 * k;
        float ip = 18 * k;
        #ifdef BO3_IOS
        const bool kIosBuild = true;
#else
        const bool kIosBuild = false;
#endif
        float h = settingsPage == 0 ? (330 + (kIosBuild ? 90 : 0)) * k : settingsPage == 1 ? 330 * k + 170 * k : settingsPage == 2 ? 120 * k + (kIosBuild ? 110 * k : 0) : 120 * k;
        BeginCard(x0, y, colW, h);
        float xx = x0 + ip, yy = y + ip, w = colW - 2 * ip;
        int p;
        if (settingsPage == 0)
        {
            static const float kScales[5] = { 0.25f, 0.35f, 0.5f, 0.75f, 1.0f };
            float cur = float(atof(IniGet("render_scale", "1").c_str()));
            int si = 4;
            for (int i = 0; i < 5; i++) if (std::fabs(kScales[i] - cur) < 0.01f) si = i;
            p = Chips(xx, yy, w, T("Internal resolution", "Resolución interna"), { "25%", "35%", "50%", "75%", "100%" }, si);
            if (p >= 0) { char b[16]; snprintf(b, sizeof(b), "%g", kScales[p]); IniSet("render_scale", "video", b); }
            static const int kLim[6] = { 30, 60, 120, 144, 165, 240 };
            int curL = atoi(IniGet("fps_limit", "60").c_str()), li = 1;
            std::vector<std::string> ll;
            for (int i = 0; i < 6; i++) { ll.push_back(std::to_string(kLim[i])); if (kLim[i] == curL) li = i; }
            p = Chips(xx, yy, w, T("FPS limit", "Límite de FPS"), ll, li);
            if (p >= 0) IniSet("fps_limit", "video", std::to_string(kLim[p]));
            p = Chips(xx, yy, w, T("Fullscreen", "Pantalla completa"), { T("No", "No"), T("Yes", "Sí") }, IniGet("fullscreen", "0") == "1" ? 1 : 0);
            if (p >= 0) IniSet("fullscreen", "video", std::to_string(p));
#ifdef BO3_IOS
            const std::string hudMode = IniGet("hud_aspect_fix", "0");
            int aspectMode = 0;
            if (IniGet("native_aspect", "0") == "1")
                aspectMode = hudMode == "2" ? 3 : (hudMode == "1" ? 2 : 1);
            p = Chips(xx, yy, w, T("Game aspect ratio (experimental)", "Relación de aspecto (experimental)"), { "16:9", "4:3", "4:3 + HUD fix", "4:3 + Native UI" }, aspectMode);
            if (p >= 0)
            {
                IniSet("native_aspect", "video", p == 0 ? "0" : "1");
                IniSet("hud_aspect_fix", "video", std::to_string(std::max(0, p - 1)));
            }
#endif
        }
        else if (settingsPage == 1)
        {
            p = Chips(xx, yy, w, T("Shadows", "Sombras"), { T("Low (faster)", "Bajas (más rápido)"), T("High", "Altas"), T("Off (fastest)", "Apagadas (lo más rápido)") }, std::clamp(atoi(IniGet("shadows", "1").c_str()), 0, 2));
            if (p >= 0) IniSet("shadows", "video", std::to_string(p));
            p = Chips(xx, yy, w, T("Light shaders (weak GPUs)", "Shaders livianos (GPUs débiles)"), { T("Off", "Apagado"), T("On", "Encendido") }, IniGet("lite_shaders", "0") == "1" ? 1 : 0);
            if (p >= 0) IniSet("lite_shaders", "video", std::to_string(p));
            p = Chips(xx, yy, w, T("Distant models", "Modelos lejanos"), { T("Normal", "Normales"), T("Simplified (faster)", "Simplificados (más rápido)") }, atof(IniGet("lod_scale", "1").c_str()) > 1.0 ? 1 : 0);
            if (p >= 0) IniSet("lod_scale", "video", p ? "4" : "1");
            p = Chips(xx, yy, w, T("FPS counter", "Contador de FPS"), { T("Off", "Apagado"), "FPS", T("Detailed", "Detallado") }, std::clamp(atoi(IniGet("fps_overlay", "0").c_str()), 0, 2));
            if (p >= 0) IniSet("fps_overlay", "video", std::to_string(p));
            p = Chips(xx, yy, w, T("Dynamic resolution", "Resolución dinámica"), { T("Off", "Apagada"), T("Hold ~30 FPS", "Mantener ~30 FPS") }, IniGet("dynamic_res", "0") == "1" ? 1 : 0);
            if (p >= 0) IniSet("dynamic_res", "video", std::to_string(p));
            p = Chips(xx, yy, w, T("Intro video", "Video de introducción"), { T("Play", "Reproducir"), T("Skip", "Omitir") }, IniGet("skip_intro", "0") == "1" ? 1 : 0);
            if (p >= 0) IniSet("skip_intro", "video", std::to_string(p));
            p = Chips(xx, yy, w, T("Share shaders", "Compartir shaders"), { T("Share and receive", "Enviar y recibir"), T("Receive only", "Solo recibir") }, IniGet("share_shader_lists", "0") == "1" ? 0 : 1);
            if (p >= 0) IniSet("share_shader_lists", "video", p == 0 ? "1" : "0");
            p = Chips(xx, yy, w, T("Shader loading", "Carga de shaders"), { T("Dynamic (as you play)", "Dinámica (mientras jugás)"), T("Preload (before the match)", "Precarga (antes de la partida)") }, IniGet("shader_preload", "0") == "1" ? 1 : 0);
            if (p >= 0) IniSet("shader_preload", "video", std::to_string(p));
            static const int kIdleMin[6] = { 0, 1, 2, 5, 10, 15 };
            int curIm = atoi(IniGet("idle_minutes", "5").c_str()), imi = 3;
            std::vector<std::string> iml;
            for (int i = 0; i < 6; i++) { iml.push_back(i == 0 ? T("Off", "Apagado") : std::to_string(kIdleMin[i]) + " min"); if (kIdleMin[i] == curIm) imi = i; }
            p = Chips(xx, yy, w, T("Lower the FPS when idle (no input for)", "Bajar los FPS sin actividad (sin tocar nada por)"), iml, imi);
            if (p >= 0) IniSet("idle_minutes", "video", std::to_string(kIdleMin[p]));
            static const int kIdleFps[3] = { 15, 30, 60 };
            int curIf = atoi(IniGet("idle_fps", "30").c_str()), ifi = 1;
            std::vector<std::string> ifl;
            for (int i = 0; i < 3; i++) { ifl.push_back(std::to_string(kIdleFps[i])); if (kIdleFps[i] == curIf) ifi = i; }
            p = Chips(xx, yy, w, T("FPS when idle", "FPS sin actividad"), ifl, ifi);
            if (p >= 0) IniSet("idle_fps", "video", std::to_string(kIdleFps[p]));
        }
        else if (settingsPage == 2)
        {
#ifdef BO3_IOS
            const bool swapDef = true;
#else
            const bool swapDef = false;
#endif
            std::string sv = IniGet("swap_face_buttons", swapDef ? "1" : "0");
            p = Chips(xx, yy, w, T("Controller: A/B and X/Y buttons", "Mando: botones A/B y X/Y"), { T("Normal", "Normal"), T("Swapped", "Invertidos") }, sv == "1" ? 1 : 0);
            if (p >= 0) IniSet("swap_face_buttons", "input", std::to_string(p));
            {   // gyro aiming (a pad with a gyroscope turns the view): optional, off unless chosen
                std::string gy = IniGet("gyro_aim", "0");
                p = Chips(xx, yy, w, T("Gyro aiming (pads with a gyroscope)", "Apuntar con giroscopio (mandos con giroscopio)"), { T("Off", "Apagado"), T("On", "Activado") }, gy == "1" ? 1 : 0);
                if (p >= 0) IniSet("gyro_aim", "input", std::to_string(p));
            }
#ifdef BO3_IOS
            std::string pm = IniGet("onscreen_pad", "auto");
            p = Chips(xx, yy, w, T("On-screen controller", "Mando en pantalla"), { T("Automatic", "Automático"), T("Always", "Siempre"), T("Off", "Apagado") }, pm == "1" ? 1 : pm == "0" ? 2 : 0);
            if (p >= 0) IniSet("onscreen_pad", "input", p == 0 ? "auto" : p == 1 ? "1" : "0");
            std::string pl = IniGet("pad_layout", "1");
            p = Chips(xx, yy, w, T("Controller layout", "Disposición del mando"), { T("Competitive", "Competitiva"), T("Classic", "Clásica") }, pl == "0" ? 1 : 0);
            if (p >= 0) IniSet("pad_layout", "input", p == 1 ? "0" : "1");
#endif
        }
        else
        {
            p = Chips(xx, yy, w, T("Launcher language", "Idioma del lanzador"), { "English", "Espa\xC3\xB1ol", "Portugu\xC3\xAAs", "\xD0\xA0\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9" }, lang);
            if (p >= 0) { lang = p; es = lang == 1; IniSet("launcher_language", "launcher", LangCode(lang)); }
        }
    }

    void InstallTab(float x0, float y, float colW, bool installed)
    {
        const std::string base = "content/0000000000000000/4156091D/";
        const struct { const char* en; const char* sp; std::string path; } parts[8] = {
            { "Base game (multiplayer)", "Juego base (multijugador)", "extracted/game/default.xex" },
            { "Base game (zombies)", "Juego base (zombies)", "extracted/game/default_zm.xex" },
            { "Title update (multiplayer)", "Actualizaci\xC3\xB3n del t\xC3\xADtulo (multijugador)", base + "000B0000/tu00000001_00000000/default.xexp" },
            { "Title update (zombies)", "Actualizaci\xC3\xB3n del t\xC3\xADtulo (zombies)", base + "000B0000/tu00000001_00000000/default_zm.xexp" },
            { "Compatibility Pack 1", "Compatibility Pack 1", "private/mp/default_patched.xex" },
            { "Compatibility Pack 2", "Compatibility Pack 2", "private/zm/default_patched.xex" },
            { "DLC 1: Awakening", "DLC 1: Awakening", base + "00000002/A92CACF8DF6D9DB1C32970035A6B8B63B09C2F1641" },
            { "DLC 2: The Giant", "DLC 2: The Giant", base + "00000002/4FD64D1A99FF002F54CEE0FE922808E1D2D21A5341" } };
        const bool two = colW >= 640 * k;
        float gap = 10 * k, wl = two ? (colW - gap) * 0.58f : colW, wr = two ? colW - gap - wl : colW;
        float rowH = f[F_STATUS].lineH + 10 * k;
        float h = 44 * k + 8 * rowH + 24 * k;
        float ip = BeginCard(x0, y, wl, h);
        float yy = y + 14 * k;
        Text(F_BIG, x0 + ip, yy, installed ? T("Game installed", "Juego instalado") : T("Not installed yet", "Falta instalar"), installed ? OK : TEXT);
        yy += f[F_BIG].lineH + 10 * k;
        for (auto& p : parts)
        {
            bool have = Have(p.path.c_str());
            if (have) Check(x0 + ip - 4 * k, yy - 2 * k, 22 * k, OK);
            else Text(F_STATUS, x0 + ip + 4 * k, yy, "\xC3\x97", ERR);
            Text(F_STATUS, x0 + ip + 28 * k, yy, T(p.en, p.sp), have ? TEXT : SUB);
            std::string stt = have ? T("installed", "instalado") : T("missing", "falta");
            Text(F_SMALL, x0 + wl - ip - Measure(F_SMALL, stt), yy + 2 * k, stt, have ? SUB : ERR);
            yy += rowH;
        }
        float rx = two ? x0 + wl + gap : x0, ry = two ? y : y + h + 10 * k;
        float h2 = 100 * k;
        ip = BeginCard(rx, ry, wr, h2);
        Text(F_CARD, rx + ip, ry + 14 * k, T("Actions", "Acciones"), TEXT);
        if (Button(rx + ip, ry + 14 * k + f[F_CARD].lineH + 10 * k, wr - 2 * ip, 40 * k, installed ? T("Repair or reinstall", "Reparar o reinstalar") : T("Install", "Instalar"), !installed, true))
        {
            if (installed) { Say(T("To reinstall, delete the extracted/ folder and open the game.", "Para reinstalar, borr\xC3\xA1 la carpeta extracted/ y abr\xC3\xAD el juego.")); }
            else launch = 1;   // (the game opens its installer when nothing is installed)
        }
        ry += h2 + 10 * k;
        float h3 = 2 * rowH + 56 * k;
        ip = BeginCard(rx, ry, wr, h3);
        yy = ry + 14 * k;
        Text(F_CARD, rx + ip, yy, T("About", "Acerca de"), TEXT);
        yy += f[F_CARD].lineH + 10 * k;
        Row(rx + ip, yy, wr - 2 * ip, T("Data folder", "Carpeta de datos"), fs::current_path().string().size() > 24 ? "..." + fs::current_path().string().substr(fs::current_path().string().size() - 21) : fs::current_path().string());
        long long freeMB = 0;
        { std::error_code ec; auto sp = fs::space(".", ec); if (!ec) freeMB = (long long)(sp.available / (1024 * 1024)); }
        Row(rx + ip, yy, wr - 2 * ip, T("Free space", "Espacio libre"), std::to_string(freeMB / 1024) + " GB");
    }

    // ---- the child process
    void Play(int which)
    {
        const char* mode = which == 1 ? "mp" : "zm";
        std::string exe = selfDir + "bo3_" + mode;
#ifdef _WIN32
        exe += ".exe";
#endif
#ifndef BO3_IOS   // (iOS: the games are frameworks of the app, not files next to it)
        if (!fs::exists(exe)) { Say("No encuentro " + fs::path(exe).filename().string()); return; }
#endif
#ifdef BO3_IOS
        if (FILE* ff = fopen("from_launcher", "wb")) fclose(ff);   // (the launcher handles the account: the game does not ask again)
#endif
        Log("launcher: starting %s", exe.c_str());
        SDL_HideWindow(win);
        uint64_t t0 = SDL_GetTicks();
#ifdef _WIN32
        _spawnl(_P_WAIT, exe.c_str(), exe.c_str(), nullptr);
#elif defined(BO3_IOS)
        // no child processes on iOS: the launcher ends and this same process starts the game
        // (both games are in this app, but a process runs one: the other starts the next time the app is opened, straight
        // into the game - the app loads the game named in mode.txt, see tools/ios/launcher_main.c)
        if ((which == 1) != (BO3_EXE_KIND[0] == 'm'))
        {
            if (FILE* mf = fopen("mode.txt", "w")) { fputs(mode, mf); fclose(mf); }
            if (FILE* af = fopen("mode_autoplay", "w")) fclose(af);
            SDL_ShowWindow(win);
            Say(which == 1 ? T("The app will close. Open it again to start Multiplayer.", "Listo: la app se cierra. Abrila de nuevo y arranca el Multijugador.") : T("The app will close. Open it again to start Zombies.", "Listo: la app se cierra. Abrila de nuevo y arranca Zombies."));
            exitAt = SDL_GetTicks() + 3500;
            return;
        }
        iosGo = true;
        return;
#else
        setenv("BO3_NO_ACCOUNT_PROMPT", "1", 1);   // (the launcher's Cuenta tab handles the account)
        pid_t pid = fork();
        if (pid == 0) { execl(exe.c_str(), exe.c_str(), (char*)nullptr); _exit(127); }
        if (pid > 0) { int st = 0; waitpid(pid, &st, 0); }
#endif
        long long ms = (long long)(SDL_GetTicks() - t0);
        if (ms > 15000) StatAdd(mode, ms);
        SDL_ShowWindow(win);
        SDL_RaiseWindow(win);
        lastPoll = 0;
    }

    int Run()
    {
        lang = LangFromCode(IniGet("launcher_language", "en"));
        if (const char* lg = getenv("BO3_LAUNCHER_LANG")) lang = LangFromCode(lg);   // (tests)
        es = lang == 1;
        SDL_InitSubSystem(SDL_INIT_GAMEPAD);
        { int n = 0; SDL_JoystickID* ids = SDL_GetGamepads(&n); if (ids) { if (n > 0) pad = SDL_OpenGamepad(ids[0]); SDL_free(ids); } }
        const char* bp = SDL_GetBasePath();
        selfDir = bp ? bp : "./";
        const char* shot = getenv("BO3_UI_SHOT");
        int shotFrame = getenv("BO3_UI_SHOT_FRAME") ? atoi(getenv("BO3_UI_SHOT_FRAME")) : 10, frames = 0;
        if (const char* t = getenv("BO3_UI_TAB")) { tab = std::clamp(atoi(t), 0, 4); home = false; }
        if (const char* t = getenv("BO3_UI_PAGE")) settingsPage = std::clamp(atoi(t), -1, 3);   // (tests)
        if (getenv("BO3_UI_PAD")) padMode = true;   // (tests: draw the focus outline)
        for (;;)
        {
            SDL_Event e;
            bool any = SDL_WaitEventTimeout(&e, shot ? 50 : 200);
            while (any)
            {
                float dens = SDL_GetWindowPixelDensity(win);
                switch (e.type)
                {
                case SDL_EVENT_QUIT:
                case SDL_EVENT_WINDOW_CLOSE_REQUESTED: Close(); return 0;
                case SDL_EVENT_MOUSE_MOTION: mx = e.motion.x * dens; my = e.motion.y * dens; padMode = false; break;
                case SDL_EVENT_MOUSE_BUTTON_UP:
                    if (e.button.button == SDL_BUTTON_LEFT) { if (dragged < 30 * k) click = true; cx = e.button.x * dens; cy = e.button.y * dens; }
                    break;
                case SDL_EVENT_MOUSE_WHEEL: scroll -= e.wheel.y * 60 * k; break;
#ifdef BO3_IOS
                case SDL_EVENT_FINGER_DOWN: dragged = 0; break;
                case SDL_EVENT_FINGER_MOTION: { int ww = 0, wh = 0; SDL_GetWindowSizeInPixels(win, &ww, &wh); float d = e.tfinger.dy * float(wh); scroll -= d; dragged += std::fabs(d) + std::fabs(e.tfinger.dx * float(ww)); break; }   // (drag to scroll)
#endif
                case SDL_EVENT_KEY_DOWN:
                    if (e.key.key == SDLK_PAGEDOWN) scroll += 400 * k;
                    if (e.key.key == SDLK_PAGEUP) scroll -= 400 * k;
                    if (e.key.key == SDLK_Q) SwitchTab(-1);
                    if (e.key.key == SDLK_E) SwitchTab(1);
                    if (e.key.key == SDLK_LEFT) Nav(-1, 0);
                    if (e.key.key == SDLK_RIGHT) Nav(1, 0);
                    if (e.key.key == SDLK_UP) Nav(0, -1);
                    if (e.key.key == SDLK_DOWN) Nav(0, 1);
                    if (e.key.key == SDLK_RETURN || e.key.key == SDLK_SPACE) { padMode = true; padActivate = true; }
                    if (e.key.key == SDLK_BACKSPACE) GoBack();
                    if (e.key.key == SDLK_ESCAPE) { if (!home) GoBack(); else { Close(); return 0; } }
                    break;
                case SDL_EVENT_GAMEPAD_ADDED:
                    if (!pad) pad = SDL_OpenGamepad(e.gdevice.which);
                    break;
                case SDL_EVENT_GAMEPAD_REMOVED:
                    if (pad && e.gdevice.which == SDL_GetGamepadID(pad)) { SDL_CloseGamepad(pad); pad = nullptr; }
                    break;
                case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
                    switch (e.gbutton.button)
                    {
                    case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: SwitchTab(-1); break;
                    case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: SwitchTab(1); break;
                    case SDL_GAMEPAD_BUTTON_DPAD_LEFT: Nav(-1, 0); break;
                    case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: Nav(1, 0); break;
                    case SDL_GAMEPAD_BUTTON_DPAD_UP: Nav(0, -1); break;
                    case SDL_GAMEPAD_BUTTON_DPAD_DOWN: Nav(0, 1); break;
                    case SDL_GAMEPAD_BUTTON_SOUTH: padMode = true; padActivate = true; break;
                    case SDL_GAMEPAD_BUTTON_EAST: GoBack(); break;
                    default: break;
                    }
                    break;
                case SDL_EVENT_GAMEPAD_AXIS_MOTION:
                {
                    const int v = e.gaxis.value;
                    if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)
                    {
                        int t = e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER ? 1 : 0;
                        bool down = v > 16000;
                        if (down && !trigDown[t]) OpenLink(LinkUrl(t == 0 ? "discord_url" : "youtube_url", t == 0 ? kDiscordUrl : kYoutubeUrl));   // L2 Discord, R2 YouTube
                        trigDown[t] = down;
                    }
                    else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX || e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY)
                    {
                        int a = e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY ? 2 : 0;   // stickDir: 0 left, 1 right, 2 up, 3 down
                        bool neg = v < -18000, pos = v > 18000;
                        if (neg && !stickDir[a]) Nav(a == 0 ? -1 : 0, a == 2 ? -1 : 0);
                        if (pos && !stickDir[a + 1]) Nav(a == 0 ? 1 : 0, a == 2 ? 1 : 0);
                        stickDir[a] = neg;
                        stickDir[a + 1] = pos;
                    }
                    break;
                }
                default: break;
                }
                any = SDL_PollEvent(&e);
            }
            launch = 0;
            if (const char* ck = getenv("BO3_UI_CLICK")) { float qx = 0, qy = 0; int qf = 8; if (sscanf(ck, "%f,%f@%d", &qx, &qy, &qf) >= 2 && frames == qf) { click = true; cx = qx * k; cy = qy * k; } }   // (test hook: a click at design-unit position)
            LFrame();
            if (const char* pl = getenv("BO3_UI_PLAY")) if (frames == 5) launch = pl[0] == 'm' ? 1 : 2;   // (test hook)
            frames++;
            if (shot && frames == shotFrame) Shot(shot);
            SDL_RenderPresent(ren);
            if (launch) Play(launch);
#ifdef BO3_IOS
            if (iosGo) { Close(); return 1; }
            if (exitAt && SDL_GetTicks() >= exitAt) { Close(); QuickExit(0); }
#endif
        }
    }
};
}

int LauncherUiRun()
{
    static LauncherWindow w;
    w.initW = 1180; w.initH = 700;
    if (!w.Init()) { w.Close(); return -1; }
    SDL_SetWindowTitle(w.win, "BO3 Recomp");
    return w.Run();
}

int InstallerUiRun(bool zombies)
{
    static InstallerWindow w;   // (the worker thread outlives nothing: joined before returning)
    w.zombies = zombies;
    if (!w.Init()) { w.Close(); return -1; }
    return w.Loop();
}
#endif
