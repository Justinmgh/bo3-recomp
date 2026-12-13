#pragma once
#include <cstdint>
#include <string>

std::string ConfigValue(const char* key);

// The guest video mode is fixed for the lifetime of the running game. Select
// it in the launcher before starting MP or ZM. Keep 720p widescreen as the
// default, and let the guest engine decide whether it supports the 4:3 mode.
// Never force a different aspect on the final blit.
struct GuestVideoMode {
    uint32_t width, height;
    bool widescreen;
};
inline const GuestVideoMode& GuestDisplayMode()
{
    static const GuestVideoMode mode = [] {
#ifdef BO3_IOS
        if (ConfigValue("native_aspect") == "1")
            return GuestVideoMode{1024, 768, false};
#endif
        return GuestVideoMode{1280, 720, true};
    }();
    return mode;
}
