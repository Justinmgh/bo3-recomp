// iOS glue: the Files app picker, fonts, the Documents folder. Objective-C++, iOS only.
#include "ios_support.h"
#include "log.h"
#include "http.h"
#include "ui.h"
#ifdef BO3_IOS
#include "host_input.h"
#include "input.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#import <UIKit/UIKit.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <dispatch/dispatch.h>
#include <vector>

@interface Bo3PickerDelegate : NSObject <UIDocumentPickerDelegate>
{
@public
    void (*callback)(void*, const char* const*, int);
    void* user;
}
@end

static Bo3PickerDelegate* s_delegate;   // (the picker keeps only a weak reference)

@implementation Bo3PickerDelegate
- (void)documentPicker:(UIDocumentPickerViewController*)controller didPickDocumentsAtURLs:(NSArray<NSURL*>*)urls
{
    std::vector<std::string> paths;
    for (NSURL* u in urls)
    {
        [u startAccessingSecurityScopedResource];   // (kept open: the installer reads the file later, in place)
        paths.push_back(u.path.UTF8String);
    }
    std::vector<const char*> list;
    for (auto& s : paths) list.push_back(s.c_str());
    list.push_back(nullptr);
    callback(user, list.data(), 0);
}
- (void)documentPickerWasCancelled:(UIDocumentPickerViewController*)controller
{
    const char* none[] = { nullptr };
    callback(user, none, 0);
}
@end

void IosPickFiles(bool folder, bool many, void (*callback)(void*, const char* const*, int), void* user)
{
    dispatch_async(dispatch_get_main_queue(), ^{
        NSArray<UTType*>* types = folder ? @[ UTTypeFolder ] : @[ UTTypeItem ];
        UIDocumentPickerViewController* picker = [[UIDocumentPickerViewController alloc] initForOpeningContentTypes:types asCopy:NO];
        picker.allowsMultipleSelection = many;
        s_delegate = [Bo3PickerDelegate new];
        s_delegate->callback = callback;
        s_delegate->user = user;
        picker.delegate = s_delegate;
        UIViewController* top = nil;
        for (UIScene* sc in UIApplication.sharedApplication.connectedScenes)
            if ([sc isKindOfClass:UIWindowScene.class])
                for (UIWindow* w in ((UIWindowScene*)sc).windows)
                    if (w.isKeyWindow) top = w.rootViewController;
        while (top.presentedViewController) top = top.presentedViewController;
        if (top) [top presentViewController:picker animated:YES completion:nil];
        else { const char* none[] = { nullptr }; callback(user, none, 0); }
    });
}

std::string IosDocumentsDir()
{
    NSArray* dirs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
    return dirs.count ? std::string([dirs[0] UTF8String]) : std::string();
}

std::string IosFontPath(bool bold)
{
    // a font shipped in the app bundle (font.ttf / font-bold.ttf) first
    NSString* b = [NSBundle.mainBundle pathForResource:bold ? @"font-bold" : @"font" ofType:@"ttf"];
    if (b) return b.UTF8String;
    return std::string();
}

// ------------------------------------------------------------------------------ on-screen controller
std::string ConfigValue(const char* key);   // xam.cpp: bo3recomp.ini

namespace
{
struct PadItem
{
    float cx, cy, hw, hh;     // centre, half size (points)
    bool round;
    uint32_t mask;            // XInput button bit (0: none)
    int trigger;              // bits: 1 = LT, 2 = RT (3: both, aim down sights and fire with one finger)
    const char* label;
    unsigned tint;            // 0xRRGGBB
    float font;
    bool toggle = false;      // a tap turns it on, the next one off (aim down sights)
    bool instant = false;     // sliding the finger aims right away (fire buttons); the others after a few points
};
}

@interface Bo3PadView : UIView
@end

@implementation Bo3PadView {
    std::vector<PadItem> items;
    std::vector<bool> down;
    CGPoint stickC, stickKnob;
    CGFloat stickR;
    BOOL stickOn;
    NSMutableDictionary<NSValue*, NSNumber*>* roles;   // touch -> item index, -1 stick, -2 look
    NSValue* lookTouch;
    CGPoint lastLook;
    NSTimer* timer;
    NSTimer* fadeTimer;
    NSTimeInterval lastActive;        // last touch anywhere on the pad (the controls fade out 5 s after it, like Android's)
    CGFloat fade, fadeGoal;           // drawing opacity of the controls (not the view's alpha: a view at alpha 0 gets no touches)
    CGSize laidOut;
    float lookGain;
    BOOL competitive;                 // layout: 1 competitive (floating move stick, fire / aim buttons), 0 classic
    CGRect moveZone, lookZone;        // competitive: where a finger moves / aims
    CGPoint stickHome;                // competitive: the faint ring where the move stick would appear
    NSMutableDictionary<NSValue*, NSValue*>* slideLast;   // button fingers: last position (slide to aim)
    NSMutableSet<NSValue*>* sliding;
    std::string layoutSeen;
}

- (instancetype)initWithFrame:(CGRect)f
{
    if ((self = [super initWithFrame:f]))
    {
        self.backgroundColor = UIColor.clearColor;
        self.opaque = NO;
        self.multipleTouchEnabled = YES;
        self.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
        roles = [NSMutableDictionary new];
        slideLast = [NSMutableDictionary new];
        sliding = [NSMutableSet new];
        std::string sv = ConfigValue("pad_look_sensitivity");
        lookGain = sv.empty() ? 0.2f : float(atof(sv.c_str()));
        if (lookGain <= 0.01f) lookGain = 0.2f;
        lastActive = CACurrentMediaTime();
        fade = fadeGoal = 1;
        timer = [NSTimer scheduledTimerWithTimeInterval:0.5 target:self selector:@selector(refreshVisibility) userInfo:nil repeats:YES];
        [self refreshVisibility];
    }
    return self;
}

- (void)layoutPad
{
    CGFloat W = self.bounds.size.width, H = self.bounds.size.height;
    if (W < 10 || H < 10) return;
    laidOut = self.bounds.size;
    UIEdgeInsets in = self.safeAreaInsets;
    float s = float(H) / 390.0f;
    float L = float(std::max<CGFloat>(in.left, 16 * s)), R = float(std::max<CGFloat>(in.right, 16 * s)), B = float(std::max<CGFloat>(in.bottom, 12 * s));
    float w = float(W), h = float(H);
    items.clear();
    auto round = [&](float x, float y, float r, uint32_t mask, int trig, const char* label, unsigned tint, float font) {
        items.push_back({ x, y, r, r, true, mask, trig, label, tint, font });
    };
    auto pill = [&](float x, float y, float hw, float hh, uint32_t mask, const char* label) {
        items.push_back({ x, y, hw, hh, false, mask, 0, label, 0xFFFFFF, 10 * s });
    };
    layoutSeen = ConfigValue("pad_layout");
    competitive = layoutSeen != "0";   // (Android's default too)
    if (competitive)
    {
        // Android's competitive layout (VirtualPad.java layoutCompetitive), u = a tenth of the screen height
        float u = h / 10.0f, lo = std::max(L - 16 * s, 0.0f), ro = std::max(R - 16 * s, 0.0f);
        auto btn = [&](float x, float y, float r, uint32_t mask, int trig, const char* label, unsigned tint, bool toggle = false, bool instant = false) {
            items.push_back({ x, y, r, r, true, mask, trig, label, tint, r * 0.52f, toggle, instant });
        };
        auto sq = [&](float x, float y, float sz, uint32_t mask, const char* label) {
            items.push_back({ x, y, sz * 0.5f, sz * 0.5f, false, mask, 0, label, 0xFFFFFF, sz * 0.4f });
        };
        const unsigned kDark = 0xA8B0BC, kRed = 0xE63C3C, kOrange = 0xF26B1D;
        float W = w - ro;
        stickR = u * 1.5f;
        stickHome = CGPointMake(lo + u * 3.0f, h - B - u * 2.8f + 12 * s);
        stickC = stickHome; stickKnob = stickC;
        moveZone = CGRectMake(0, h * 0.15f, w * 0.42f, h * 0.85f);
        lookZone = CGRectMake(w * 0.42f, h * 0.15f, w * 0.58f, h * 0.85f);
        // buttons on top of the zones (itemAt runs before the zones)
        btn(W - u * 5.0f, h - u * 4.0f, u * 1.05f, 0, 2, "FUEGO", kRed, false, true);
        btn(W - u * 7.4f, h - u * 3.8f, u * 0.8f, 0, 3, "MIRA+F", kRed, false, true);
        btn(W - u * 2.0f, h - u * 5.6f, u * 0.8f, 0, 1, "MIRA", kDark, true);
        btn(W - u * 1.7f, h - u * 3.3f, u * 0.85f, PAD_A, 0, "SALTO", kDark);
        btn(W - u * 1.7f, h - u * 1.3f, u * 0.75f, PAD_B, 0, "AGACH", kDark);
        btn(W - u * 3.5f, h - u * 1.5f, u * 0.7f, PAD_X, 0, "RECARG", kDark);
        btn(W - u * 6.6f, h - u * 1.3f, u * 0.65f, PAD_Y, 0, "ARMA", kDark);
        btn(W - u * 3.5f, h - u * 6.6f, u * 0.6f, PAD_RTHUMB, 0, "CUCH", kDark);
        btn(W - u * 1.6f, h - u * 7.4f, u * 0.6f, PAD_RB, 0, "LETAL", kDark);
        btn(W - u * 5.2f, h - u * 7.0f, u * 0.6f, PAD_LB, 0, "TACT", kDark);
        btn(W - u * 6.8f, h - u * 6.4f, u * 0.6f, PAD_LB | PAD_RB, 0, "ESP", kOrange);
        btn(lo + u * 2.0f, u * 4.0f, u * 0.75f, 0, 2, "FUEGO", kRed, false, true);
        btn(lo + u * 4.3f, u * 3.2f, u * 0.6f, PAD_LTHUMB, 0, "CORRER", kDark);
        float dxp = lo + u * 8.0f, dyp = u * 3.4f, ds = u * 0.75f;
        sq(dxp, dyp - ds, ds, PAD_DPAD_UP, "▲");
        sq(dxp, dyp + ds, ds, PAD_DPAD_DOWN, "▼");
        sq(dxp - ds, dyp, ds, PAD_DPAD_LEFT, "◀");
        sq(dxp + ds, dyp, ds, PAD_DPAD_RIGHT, "▶");
        items.push_back({ w / 2 - u * 1.2f, u * 0.8f, u * 0.8f, u * 0.375f, false, PAD_BACK, 0, "PUNT", 0xFFFFFF, 10 * s });
        items.push_back({ w / 2 + u * 1.2f, u * 0.8f, u * 0.8f, u * 0.375f, false, PAD_START, 0, "MENU", 0xFFFFFF, 10 * s });
        down.assign(items.size(), false);
        return;
    }
    stickR = 58 * s;
    stickC = CGPointMake(L + 78 * s, h - B - 84 * s);
    stickKnob = stickC;
    float fx = w - R - 104 * s, fy = h - B - 88 * s, d = 45 * s, r = 28 * s;
    round(fx, fy + d, r, PAD_A, 0, "A", 0x60D860, 16 * s);
    round(fx + d, fy, r, PAD_B, 0, "B", 0xF05050, 16 * s);
    round(fx - d, fy, r, PAD_X, 0, "X", 0x5090F0, 16 * s);
    round(fx, fy - d, r, PAD_Y, 0, "Y", 0xF0D040, 16 * s);
    round(L + 36 * s, 40 * s, 29 * s, 0, 1, "LT", 0xFFFFFF, 13 * s);
    round(L + 36 * s + 68 * s, 40 * s, 24 * s, PAD_LB, 0, "LB", 0xFFFFFF, 12 * s);
    round(w - R - 36 * s, 40 * s, 29 * s, 0, 2, "RT", 0xFFFFFF, 13 * s);
    round(w - R - 36 * s - 68 * s, 40 * s, 24 * s, PAD_RB, 0, "RB", 0xFFFFFF, 12 * s);
    float dx = L + 78 * s, dy = 168 * s, dd = 36 * s;
    round(dx, dy - dd, 19 * s, PAD_DPAD_UP, 0, "▲", 0xFFFFFF, 12 * s);
    round(dx, dy + dd, 19 * s, PAD_DPAD_DOWN, 0, "▼", 0xFFFFFF, 12 * s);
    round(dx - dd, dy, 19 * s, PAD_DPAD_LEFT, 0, "◀", 0xFFFFFF, 12 * s);
    round(dx + dd, dy, 19 * s, PAD_DPAD_RIGHT, 0, "▶", 0xFFFFFF, 12 * s);
    pill(w / 2 - 44 * s, 24 * s, 34 * s, 15 * s, PAD_BACK, "BACK");
    pill(w / 2 + 44 * s, 24 * s, 34 * s, 15 * s, PAD_START, "START");
    round(float(stickC.x + stickR + 22 * s), float(stickC.y - stickR + 8 * s), 19 * s, PAD_LTHUMB, 0, "L3", 0xFFFFFF, 11 * s);
    round(w - R - 30 * s, h - B - 28 * s, 19 * s, PAD_RTHUMB, 0, "R3", 0xFFFFFF, 11 * s);
    down.assign(items.size(), false);
}

- (void)layoutSubviews
{
    [super layoutSubviews];
    if (items.empty() || laidOut.width != self.bounds.size.width || laidOut.height != self.bounds.size.height)
    {
        [roles removeAllObjects];
        lookTouch = nil;
        stickOn = NO;
        [self layoutPad];
        [self push];
        [self setNeedsDisplay];
    }
}

// back to full opacity at any touch (the touch also presses what is under it: the controls work while faded)
- (void)wake
{
    lastActive = CACurrentMediaTime();
    if (fadeGoal != 1 || fade != 1) { fadeGoal = 1; fade = 1; [fadeTimer invalidate]; fadeTimer = nil; [self setNeedsDisplay]; }
}

- (void)stepFade
{
    fade = std::max<CGFloat>(fadeGoal, fade - 0.05);
    [self setNeedsDisplay];
    if (fade <= fadeGoal) { [fadeTimer invalidate]; fadeTimer = nil; }
}

- (void)refreshVisibility
{
    // fade out after 5 s without a touch (pad_autohide=0 in bo3recomp.ini turns it off; a finger held on a control keeps it)
    if (ConfigValue("pad_autohide") != "0" && roles.count == 0 && fadeGoal != 0 && CACurrentMediaTime() - lastActive > 5.0)
    {
        fadeGoal = 0;
        [fadeTimer invalidate];
        fadeTimer = [NSTimer scheduledTimerWithTimeInterval:1.0 / 30 target:self selector:@selector(stepFade) userInfo:nil repeats:YES];
    }
    if (!items.empty() && ConfigValue("pad_layout") != layoutSeen) { laidOut = CGSizeZero; [self setNeedsLayout]; }
    std::string mode = ConfigValue("onscreen_pad");
    bool phys = HostInputPadConnected();
    bool want = mode == "1" || (mode != "0" && !phys);
    if (want == (bool)self.hidden)
    {
        self.hidden = !want;
        if (!want)
        {
            [roles removeAllObjects];
            lookTouch = nil;
            stickOn = NO;
            std::fill(down.begin(), down.end(), false);
            stickKnob = stickC;
            HostInputVirtualPad(0, 0, 0, 0, 0, 0, 0);
        }
        [self setNeedsDisplay];
    }
}

- (void)push
{
    uint32_t mask = 0;
    float lt = 0, rt = 0;
    for (size_t i = 0; i < items.size() && i < down.size(); i++)
        if (down[i]) { mask |= items[i].mask; if (items[i].trigger & 1) lt = 1; if (items[i].trigger & 2) rt = 1; }
    float lx = 0, ly = 0;
    if (stickOn && stickR > 1)
    {
        lx = float((stickKnob.x - stickC.x) / stickR);
        ly = float(-(stickKnob.y - stickC.y) / stickR);   // up positive
    }
    HostInputVirtualPad(mask, lx, ly, 0, 0, lt, rt);
}

- (int)itemAt:(CGPoint)p
{
    for (size_t i = 0; i < items.size(); i++)
    {
        const PadItem& it = items[i];
        float ex = it.hw * 1.25f + 4, ey = it.hh * 1.25f + 4;
        if (it.round) { if (hypotf(float(p.x) - it.cx, float(p.y) - it.cy) <= ex) return int(i); }
        else if (fabsf(float(p.x) - it.cx) <= ex && fabsf(float(p.y) - it.cy) <= ey) return int(i);
    }
    return -1;
}

- (void)touchesBegan:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event
{
    [self wake];
    for (UITouch* t in touches)
    {
        CGPoint p = [t locationInView:self];
        NSValue* key = [NSValue valueWithPointer:(__bridge void*)t];
        int idx = [self itemAt:p];
        if (idx >= 0)
        {
            roles[key] = @(idx);
            down[idx] = items[idx].toggle ? !down[idx] : true;
            slideLast[key] = [NSValue valueWithCGPoint:p];
            continue;
        }
        if (competitive)
        {
            if (!stickOn && CGRectContainsPoint(moveZone, p))
            {
                roles[key] = @(-1);
                stickOn = YES;
                stickC = p; stickKnob = p;   // (floating: it appears where the finger lands)
                continue;
            }
            if (!lookTouch && CGRectContainsPoint(lookZone, p)) { roles[key] = @(-2); lookTouch = key; lastLook = p; }
            continue;
        }
        if (!stickOn && hypot(p.x - stickC.x, p.y - stickC.y) <= stickR * 1.8)
        {
            roles[key] = @(-1);
            stickOn = YES;
            CGFloat dx = p.x - stickC.x, dy = p.y - stickC.y, len = hypot(dx, dy);
            stickKnob = len > stickR ? CGPointMake(stickC.x + dx / len * stickR, stickC.y + dy / len * stickR) : p;
            continue;
        }
        if (!lookTouch && p.x > self.bounds.size.width * 0.40)
        {
            roles[key] = @(-2);
            lookTouch = key;
            lastLook = p;
        }
    }
    [self push];
    [self setNeedsDisplay];
}

- (void)touchesMoved:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event
{
    lastActive = CACurrentMediaTime();
    for (UITouch* t in touches)
    {
        NSValue* key = [NSValue valueWithPointer:(__bridge void*)t];
        NSNumber* role = roles[key];
        if (!role) continue;
        CGPoint p = [t locationInView:self];
        if (role.intValue >= 0)
        {
            // a button's finger that slides aims (fire buttons right away, the others after a few points)
            NSValue* lv = slideLast[key];
            if (!lv) continue;
            CGPoint last = lv.CGPointValue;
            bool already = [sliding containsObject:key];
            if (!already && !items[role.intValue].instant && hypot(p.x - last.x, p.y - last.y) < 8) continue;
            if (!already) { [sliding addObject:key]; if (!items[role.intValue].instant) { slideLast[key] = [NSValue valueWithCGPoint:p]; continue; } }
            float k = lookGain;
            for (size_t i = 0; i < items.size() && i < down.size(); i++) if (down[i] && (items[i].trigger & 1)) { k *= 0.6f; break; }   // aiming down sights is slower
            HostInputVirtualLook(float(p.x - last.x) * k, float(p.y - last.y) * k);
            slideLast[key] = [NSValue valueWithCGPoint:p];
            continue;
        }
        if (role.intValue == -1)
        {
            CGFloat dx = p.x - stickC.x, dy = p.y - stickC.y, len = hypot(dx, dy);
            stickKnob = len > stickR ? CGPointMake(stickC.x + dx / len * stickR, stickC.y + dy / len * stickR) : p;
        }
        else if (role.intValue == -2)
        {
            float k = lookGain;   // degrees per point (Android: 0.2 * sensitivity / dp)
            for (size_t i = 0; i < items.size() && i < down.size(); i++) if (down[i] && (items[i].trigger & 1)) { k *= 0.6f; break; }
            HostInputVirtualLook(float(p.x - lastLook.x) * k, float(p.y - lastLook.y) * k);
            lastLook = p;
        }
    }
    [self push];
    [self setNeedsDisplay];
}

- (void)endTouches:(NSSet<UITouch*>*)touches
{
    lastActive = CACurrentMediaTime();
    for (UITouch* t in touches)
    {
        NSValue* key = [NSValue valueWithPointer:(__bridge void*)t];
        NSNumber* role = roles[key];
        if (!role) continue;
        if (role.intValue >= 0) { if (!items[role.intValue].toggle) down[role.intValue] = false; [slideLast removeObjectForKey:key]; [sliding removeObject:key]; }
        else if (role.intValue == -1) { stickOn = NO; stickKnob = stickC; }
        else if (role.intValue == -2) lookTouch = nil;
        [roles removeObjectForKey:key];
    }
    [self push];
    [self setNeedsDisplay];
}
- (void)touchesEnded:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event { [self endTouches:touches]; }
- (void)touchesCancelled:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event { [self endTouches:touches]; }

- (UIView*)hitTest:(CGPoint)point withEvent:(UIEvent*)event
{
    return self.hidden ? nil : [super hitTest:point withEvent:event];
}

- (void)drawRect:(CGRect)rect
{
    if (items.empty()) return;
    CGContextRef g = UIGraphicsGetCurrentContext();
    CGContextSetAlpha(g, fade);
    NSMutableParagraphStyle* ps = [NSMutableParagraphStyle new];
    ps.alignment = NSTextAlignmentCenter;
    auto rgb = [](unsigned c, CGFloat a) { return [UIColor colorWithRed:((c >> 16) & 255) / 255.0 green:((c >> 8) & 255) / 255.0 blue:(c & 255) / 255.0 alpha:a]; };
    for (size_t i = 0; i < items.size(); i++)
    {
        const PadItem& it = items[i];
        bool on = i < down.size() && down[i];
        CGRect r = CGRectMake(it.cx - it.hw, it.cy - it.hh, it.hw * 2, it.hh * 2);
        [rgb(it.tint, on ? 0.55 : 0.16) setFill];
        [rgb(it.tint, on ? 0.95 : 0.60) setStroke];
        CGContextSetLineWidth(g, 1.6);
        if (it.round) { CGContextFillEllipseInRect(g, r); CGContextStrokeEllipseInRect(g, CGRectInset(r, 0.8, 0.8)); }
        else
        {
            UIBezierPath* path = [UIBezierPath bezierPathWithRoundedRect:r cornerRadius:it.hh];
            [path fill];
            path.lineWidth = 1.6;
            [path stroke];
        }
        NSDictionary* attrs = @{ NSFontAttributeName: [UIFont boldSystemFontOfSize:it.font],
                                 NSForegroundColorAttributeName: [UIColor colorWithWhite:1 alpha:on ? 1.0 : 0.85],
                                 NSParagraphStyleAttributeName: ps };
        NSString* text = [NSString stringWithUTF8String:it.label];
        CGSize ts = [text sizeWithAttributes:attrs];
        [text drawInRect:CGRectMake(r.origin.x, it.cy - ts.height / 2, r.size.width, ts.height) withAttributes:attrs];
    }
    // left stick: base ring and knob
    CGPoint bc = competitive && !stickOn ? stickHome : stickC;
    CGRect base = CGRectMake(bc.x - stickR, bc.y - stickR, stickR * 2, stickR * 2);
    [[UIColor colorWithWhite:1 alpha:competitive && !stickOn ? 0.05 : 0.10] setFill];
    [[UIColor colorWithWhite:1 alpha:competitive && !stickOn ? 0.22 : 0.50] setStroke];
    CGContextFillEllipseInRect(g, base);
    CGContextStrokeEllipseInRect(g, CGRectInset(base, 0.8, 0.8));
    CGFloat kr = stickR * 0.45;
    [[UIColor colorWithWhite:1 alpha:stickOn ? 0.55 : 0.28] setFill];
    if (!competitive || stickOn) CGContextFillEllipseInRect(g, CGRectMake(stickKnob.x - kr, stickKnob.y - kr, kr * 2, kr * 2));
}
@end

// Game on an external screen (HDMI / AirPlay): the game window lives on that UIScreen, so the controller and the
// OPTIONS button go to a window of their own on the phone (black background) instead of over the game.
static UIView* PadHostView(SDL_Window* window)
{
    UIWindow* w = (__bridge UIWindow*)SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_UIKIT_WINDOW_POINTER, nullptr);
    if (!w) return nil;
    if (w.screen == UIScreen.mainScreen)
        return w.rootViewController.view ? w.rootViewController.view : (UIView*)w;
    static UIWindow* phone;
    if (!phone)
    {
        UIWindowScene* found = nil;
        for (UIScene* sc in UIApplication.sharedApplication.connectedScenes)
            if ([sc isKindOfClass:UIWindowScene.class] && ((UIWindowScene*)sc).screen == UIScreen.mainScreen) found = (UIWindowScene*)sc;
        phone = found ? [[UIWindow alloc] initWithWindowScene:found] : [[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];
        UIViewController* vc = [UIViewController new];
        vc.view.backgroundColor = UIColor.blackColor;
        phone.rootViewController = vc;
        phone.windowLevel = UIWindowLevelNormal + 1;
        [phone makeKeyAndVisible];
    }
    return phone.rootViewController.view;
}

static Bo3PadView* s_padView;

void IosVirtualPadInit(SDL_Window* window)
{
    dispatch_async(dispatch_get_main_queue(), ^{
        if (s_padView || !window) return;
        UIView* root = PadHostView(window);
        if (!root) return;
        s_padView = [[Bo3PadView alloc] initWithFrame:root.bounds];
        [root addSubview:s_padView];
    });
}


// ------------------------------------------------------------------------------ HTTPS (account, cloud, rankings)
// libcurl does not exist on iOS: NSURLSession, synchronous for the caller (every call runs on a worker thread).
HttpResponse HttpRequest(const std::string& method, const std::string& url,
                         const std::vector<std::pair<std::string, std::string>>& headers, const std::string& body, int timeoutMs)
{
    HttpResponse out;
    @autoreleasepool
    {
        NSURL* u = [NSURL URLWithString:[NSString stringWithUTF8String:url.c_str()]];
        if (!u) { out.error = "bad url"; return out; }
        NSMutableURLRequest* rq = [NSMutableURLRequest requestWithURL:u cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                      timeoutInterval:std::max(1, timeoutMs) / 1000.0];
        rq.HTTPMethod = [NSString stringWithUTF8String:method.c_str()];
        for (auto& kv : headers)
            [rq setValue:[NSString stringWithUTF8String:kv.second.c_str()] forHTTPHeaderField:[NSString stringWithUTF8String:kv.first.c_str()]];
        if (!body.empty()) rq.HTTPBody = [NSData dataWithBytes:body.data() length:body.size()];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block int status = 0;
        __block std::string rbody, rerr;
        NSURLSessionDataTask* task = [NSURLSession.sharedSession dataTaskWithRequest:rq
            completionHandler:^(NSData* data, NSURLResponse* resp, NSError* err) {
                if (err) rerr = err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "network error";
                else
                {
                    status = [resp isKindOfClass:NSHTTPURLResponse.class] ? int(((NSHTTPURLResponse*)resp).statusCode) : 0;
                    if (data.length) rbody.assign((const char*)data.bytes, data.length);
                }
                dispatch_semaphore_signal(sem);
            }];
        [task resume];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        out.status = status;
        out.body = rbody;
        out.error = rerr;
    }
    return out;
}

// ------------------------------------------------------------------------------ in-game options
static UIView* KeyRootView()
{
    for (UIScene* sc in UIApplication.sharedApplication.connectedScenes)
        if ([sc isKindOfClass:UIWindowScene.class])
            for (UIWindow* w in ((UIWindowScene*)sc).windows)
                if (w.isKeyWindow) return w.rootViewController.view ? w.rootViewController.view : (UIView*)w;
    return nil;
}

static bool OptionsInSpanish()
{
    return ConfigValue("launcher_language") == "es";
}

// Liquid Glass (UIGlassEffect, iOS 26+) looked up at run time so the app still builds with older SDKs; the dark blur before iOS 26.
static UIVisualEffect* GlassEffect()
{
    Class gc = NSClassFromString(@"UIGlassEffect");
    if (gc)
    {
        id fx = [[gc alloc] init];
        if (fx)
        {
            if ([fx respondsToSelector:NSSelectorFromString(@"setInteractive:")]) [fx setValue:@YES forKey:@"interactive"];
            if ([fx respondsToSelector:NSSelectorFromString(@"setTintColor:")])
                [fx setValue:[UIColor colorWithRed:242 / 255.0 green:107 / 255.0 blue:29 / 255.0 alpha:0.12] forKey:@"tintColor"];
            return (UIVisualEffect*)fx;
        }
    }
    return [UIBlurEffect effectWithStyle:UIBlurEffectStyleSystemMaterialDark];
}

// a glass button configuration (iOS 26: UIButtonConfiguration.glassButtonConfiguration), nil before
static UIButtonConfiguration* GlassButton(NSString* title)
{
    SEL sel = NSSelectorFromString(@"glassButtonConfiguration");
    if (![UIButtonConfiguration respondsToSelector:sel]) return nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
    UIButtonConfiguration* cfg = [UIButtonConfiguration performSelector:sel];
#pragma clang diagnostic pop
    if (!cfg) return nil;
    cfg.title = title;
    cfg.baseForegroundColor = UIColor.whiteColor;
    return cfg;
}

static UISegmentedControl* MakeSeg(NSArray<NSString*>* names, NSInteger sel, void (^onChange)(NSInteger))
{
    UISegmentedControl* sg = [[UISegmentedControl alloc] initWithItems:names];
    sg.selectedSegmentIndex = sel;
    sg.selectedSegmentTintColor = [UIColor colorWithRed:242 / 255.0 green:107 / 255.0 blue:29 / 255.0 alpha:1];
    [sg setTitleTextAttributes:@{ NSForegroundColorAttributeName : UIColor.whiteColor } forState:UIControlStateNormal];
    [sg setTitleTextAttributes:@{ NSForegroundColorAttributeName : UIColor.whiteColor } forState:UIControlStateSelected];
    [sg addAction:[UIAction actionWithHandler:^(__kindof UIAction* a) { onChange(((UISegmentedControl*)a.sender).selectedSegmentIndex); }]
        forControlEvents:UIControlEventValueChanged];
    return sg;
}

// v = { render scale, FPS counter 0..2, FPS limit, (returned: pad mode 0 auto / 1 on / 2 off), shadows 0..1, light shaders, FSR 0..1,
// (returned: pad layout 0 competitive / 1 classic) }.
// Blocks (a nested run loop on the main thread, the game keeps running) until the panel is closed; v holds the choices.
bool IosOptionsPanel(float* v, int padMode, int online)
{
    UIView* root = KeyRootView();
    if (!root) return false;
    const bool es = OptionsInSpanish();
    __block bool done = false;
    v[3] = float(padMode);

    UIView* shade = [[UIView alloc] initWithFrame:root.bounds];
    shade.backgroundColor = [UIColor colorWithWhite:0 alpha:0.35];
    shade.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;

    UIVisualEffectView* glass = [[UIVisualEffectView alloc] initWithEffect:GlassEffect()];
    glass.translatesAutoresizingMaskIntoConstraints = NO;
    glass.layer.cornerRadius = 22;
    glass.clipsToBounds = YES;
    [shade addSubview:glass];
    UILayoutGuide* g = shade.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [glass.centerXAnchor constraintEqualToAnchor:shade.centerXAnchor],
        [glass.centerYAnchor constraintEqualToAnchor:shade.centerYAnchor],
        [glass.widthAnchor constraintEqualToAnchor:g.widthAnchor multiplier:0.8],
        [glass.heightAnchor constraintEqualToAnchor:g.heightAnchor multiplier:0.9],
    ]];

    UILabel* title = [UILabel new];
    title.text = es ? @"OPCIONES" : @"OPTIONS";
    title.textColor = UIColor.whiteColor;
    title.font = [UIFont systemFontOfSize:20 weight:UIFontWeightHeavy];
    title.translatesAutoresizingMaskIntoConstraints = NO;
    [glass.contentView addSubview:title];

    UIButton* close = [UIButton buttonWithType:UIButtonTypeSystem];
    if (UIButtonConfiguration* gcfg = GlassButton(es ? @"Cerrar" : @"Close")) close.configuration = gcfg;
    else
    {
        [close setTitle:es ? @"Cerrar" : @"Close" forState:UIControlStateNormal];
        [close setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
        close.titleLabel.font = [UIFont systemFontOfSize:16 weight:UIFontWeightBold];
        close.backgroundColor = [UIColor colorWithRed:242 / 255.0 green:107 / 255.0 blue:29 / 255.0 alpha:1];
        close.layer.cornerRadius = 14;
    }
    close.translatesAutoresizingMaskIntoConstraints = NO;
    [close addAction:[UIAction actionWithHandler:^(__kindof UIAction* a) { done = true; }] forControlEvents:UIControlEventTouchUpInside];
    [glass.contentView addSubview:close];

    UIScrollView* scroll = [UIScrollView new];
    scroll.translatesAutoresizingMaskIntoConstraints = NO;
    [glass.contentView addSubview:scroll];
    UIStackView* col = [UIStackView new];
    col.axis = UILayoutConstraintAxisVertical;
    col.spacing = 10;
    col.translatesAutoresizingMaskIntoConstraints = NO;
    [scroll addSubview:col];

    UILayoutGuide* cg = glass.contentView.layoutMarginsGuide;
    [NSLayoutConstraint activateConstraints:@[
        [title.topAnchor constraintEqualToAnchor:cg.topAnchor constant:6],
        [title.leadingAnchor constraintEqualToAnchor:cg.leadingAnchor constant:8],
        [close.centerYAnchor constraintEqualToAnchor:title.centerYAnchor],
        [close.trailingAnchor constraintEqualToAnchor:cg.trailingAnchor constant:-8],
        [close.widthAnchor constraintEqualToConstant:110],
        [close.heightAnchor constraintEqualToConstant:36],
        [scroll.topAnchor constraintEqualToAnchor:title.bottomAnchor constant:10],
        [scroll.leadingAnchor constraintEqualToAnchor:cg.leadingAnchor],
        [scroll.trailingAnchor constraintEqualToAnchor:cg.trailingAnchor],
        [scroll.bottomAnchor constraintEqualToAnchor:cg.bottomAnchor],
        [col.topAnchor constraintEqualToAnchor:scroll.contentLayoutGuide.topAnchor],
        [col.bottomAnchor constraintEqualToAnchor:scroll.contentLayoutGuide.bottomAnchor constant:-8],
        [col.leadingAnchor constraintEqualToAnchor:scroll.contentLayoutGuide.leadingAnchor constant:8],
        [col.trailingAnchor constraintEqualToAnchor:scroll.contentLayoutGuide.trailingAnchor constant:-8],
        [col.widthAnchor constraintEqualToAnchor:scroll.frameLayoutGuide.widthAnchor constant:-16],
    ]];

    auto row = [&](NSString* label, UIView* control) {
        UILabel* l = [UILabel new];
        l.text = label;
        l.textColor = [UIColor colorWithWhite:1 alpha:0.78];
        l.font = [UIFont systemFontOfSize:13 weight:UIFontWeightSemibold];
        [col addArrangedSubview:l];
        [col addArrangedSubview:control];
        [col setCustomSpacing:18 afterView:control];
    };
    static const float kScales[] = { 0.25f, 0.35f, 0.5f, 0.75f, 1.0f };
    NSInteger si = 4;
    for (int i = 0; i < 5; i++) if (fabsf(v[0] - kScales[i]) < 0.02f) si = i;
    row(es ? @"Resolución interna" : @"Internal resolution", MakeSeg(@[ @"25%", @"35%", @"50%", @"75%", @"100%" ], si, ^(NSInteger i) { v[0] = kScales[i]; }));
    row(es ? @"Contador de FPS" : @"FPS counter", MakeSeg(@[ es ? @"No" : @"Off", @"FPS", es ? @"Detallado" : @"Detailed" ], std::clamp(int(v[1]), 0, 2), ^(NSInteger i) { v[1] = float(i); }));
    static const float kLimits[] = { 30, 60, 120 };
    NSInteger li = v[2] >= 100 ? 2 : v[2] >= 45 ? 1 : 0;
    row(es ? @"Límite de FPS" : @"FPS limit", MakeSeg(@[ @"30", @"60", @"120" ], li, ^(NSInteger i) { v[2] = kLimits[i]; }));
    row(es ? @"Sombras" : @"Shadows", MakeSeg(@[ es ? @"Bajas" : @"Low", es ? @"Altas" : @"High", es ? @"Apagadas" : @"Off" ], std::clamp(int(v[4]), 0, 2), ^(NSInteger i) { v[4] = float(i); }));
    row(es ? @"Modelos lejanos" : @"Distant models", MakeSeg(@[ es ? @"Normales" : @"Normal", es ? @"Simplificados" : @"Simplified" ], v[8] > 0.5f ? 1 : 0, ^(NSInteger i) { v[8] = float(i); }));
    row(es ? @"Mando en pantalla" : @"On-screen controller",
        MakeSeg(@[ es ? @"Auto" : @"Auto", es ? @"Siempre" : @"Always", es ? @"Nunca" : @"Never" ], std::clamp(padMode, 0, 2), ^(NSInteger i) { v[3] = float(i); }));
    row(es ? @"Disposición del mando" : @"Controller layout",
        MakeSeg(@[ es ? @"Competitiva" : @"Competitive", es ? @"Clásica" : @"Classic" ], v[7] > 0.5f ? 1 : 0, ^(NSInteger i) { v[7] = float(i); }));
    UILabel* net = [UILabel new];
    net.numberOfLines = 0;
    net.textColor = [UIColor colorWithWhite:1 alpha:0.6];
    net.font = [UIFont systemFontOfSize:12];
    net.text = online >= 0 ? [NSString stringWithFormat:es ? @"Jugadores online: %d" : @"Players online: %d", online]
                           : (es ? @"Jugadores online: (solo con cuenta online)" : @"Players online: (online account only)");
    [col addArrangedSubview:net];

    [root addSubview:shade];
    while (!done)
        [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
    [shade removeFromSuperview];
    return true;
}

// the options gear (a small round button; the pad's own buttons are around it): a tap sends F1, which the main loop turns into the
// options panel (the same path as a keyboard). Holding it for a moment lets it be dragged elsewhere; the spot is remembered.
static UIButton* s_optionsButton;
static NSLayoutConstraint *s_gearX, *s_gearY;   // the button's centre, relative to the screen's left / top edges
@interface GearDrag : NSObject
@property(nonatomic, assign) UIButton* button;
@property(nonatomic, assign) UIView* root;
@end
@implementation GearDrag
- (void)held:(UILongPressGestureRecognizer*)g
{
    UIButton* b = self.button;
    UIView* r = self.root;
    if (!b || !r) return;
    CGPoint p = [g locationInView:r];
    CGSize sz = r.bounds.size;
    if (g.state == UIGestureRecognizerStateBegan)
    {
        [[[UIImpactFeedbackGenerator new] autorelease] impactOccurred];
        [UIView animateWithDuration:0.12 animations:^{ b.transform = CGAffineTransformMakeScale(1.25, 1.25); }];
        s_gearX.active = NO;
        s_gearY.active = NO;
        s_gearX = [b.centerXAnchor constraintEqualToAnchor:r.leadingAnchor constant:p.x];
        s_gearY = [b.centerYAnchor constraintEqualToAnchor:r.topAnchor constant:p.y];
        s_gearX.active = YES;
        s_gearY.active = YES;
    }
    if (g.state == UIGestureRecognizerStateBegan || g.state == UIGestureRecognizerStateChanged)
    {
        s_gearX.constant = MIN(MAX(p.x, 22), sz.width - 22);
        s_gearY.constant = MIN(MAX(p.y, 22), sz.height - 22);
    }
    if (g.state == UIGestureRecognizerStateEnded || g.state == UIGestureRecognizerStateCancelled)
    {
        [UIView animateWithDuration:0.12 animations:^{ b.transform = CGAffineTransformIdentity; }];
        if (sz.width > 0 && sz.height > 0)
        {
            [NSUserDefaults.standardUserDefaults setDouble:s_gearX.constant / sz.width forKey:@"gear_x"];
            [NSUserDefaults.standardUserDefaults setDouble:s_gearY.constant / sz.height forKey:@"gear_y"];
        }
    }
}
@end


void IosOptionsButtonInit(SDL_Window* window)
{
    dispatch_async(dispatch_get_main_queue(), ^{
        if (s_optionsButton || !window) return;
        UIView* root = PadHostView(window);
        if (!root) return;
        UIButton* b = [UIButton buttonWithType:UIButtonTypeSystem];
        UIImage* gear = [UIImage systemImageNamed:@"gearshape.fill"];
        if (UIButtonConfiguration* gcfg = GlassButton(@""))
        {
            gcfg.title = nil;
            gcfg.image = gear;
            b.configuration = gcfg;
        }
        else
        {
            [b setImage:gear forState:UIControlStateNormal];
            b.tintColor = UIColor.whiteColor;
            b.backgroundColor = [UIColor colorWithWhite:0 alpha:0.35];
            b.layer.cornerRadius = 20;
            b.layer.borderWidth = 1;
            b.layer.borderColor = [UIColor colorWithWhite:1 alpha:0.35].CGColor;
        }
        b.translatesAutoresizingMaskIntoConstraints = NO;
        [b addAction:[UIAction actionWithHandler:^(__kindof UIAction* a) {
            SDL_Event e;
            SDL_zero(e);
            e.type = SDL_EVENT_KEY_DOWN;
            e.key.scancode = SDL_SCANCODE_F1;
            e.key.key = SDLK_F1;
            e.key.down = true;
            SDL_PushEvent(&e);
        }] forControlEvents:UIControlEventTouchUpInside];
        [root addSubview:b];
        // centre: the saved spot (fractions of the screen) or the top centre
        NSUserDefaults* ud = NSUserDefaults.standardUserDefaults;
        CGSize rs = root.bounds.size;
        double nx = [ud objectForKey:@"gear_x"] ? [ud doubleForKey:@"gear_x"] : 0.5, ny = [ud objectForKey:@"gear_y"] ? [ud doubleForKey:@"gear_y"] : -1;
        s_gearX = [b.centerXAnchor constraintEqualToAnchor:root.leadingAnchor constant:rs.width > 0 ? nx * rs.width : 0];
        if (ny >= 0 && rs.height > 0) s_gearY = [b.centerYAnchor constraintEqualToAnchor:root.topAnchor constant:ny * rs.height];
        else s_gearY = [b.centerYAnchor constraintEqualToAnchor:root.safeAreaLayoutGuide.topAnchor constant:72];
        if (rs.width <= 0) s_gearX = [b.centerXAnchor constraintEqualToAnchor:root.centerXAnchor];
        [NSLayoutConstraint activateConstraints:@[
            s_gearX, s_gearY,
            [b.widthAnchor constraintEqualToConstant:44],
            [b.heightAnchor constraintEqualToConstant:44],
        ]];
        // hold + drag
        GearDrag* gd = [GearDrag new];
        gd.button = b;
        gd.root = root;
        UILongPressGestureRecognizer* lp = [[UILongPressGestureRecognizer alloc] initWithTarget:gd action:@selector(held:)];
        lp.minimumPressDuration = 0.35;
        lp.allowableMovement = 10000;
        objc_setAssociatedObject(b, "gearDrag", gd, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        [b addGestureRecognizer:lp];
        s_optionsButton = b;
    });
}


// ------------------------------------------------------------------------------ account form (UiForm)
// SDL has no text-input dialog: a UIAlertController with text fields. Callable from any thread: on the main thread (the
// launcher's own loop) it spins a nested run loop, elsewhere it waits for the main thread to present it.
bool UiForm(const std::string& title, const std::string& text, std::vector<UiField>& fields)
{
    __block int result = -1;   // -1 open, 0 cancelled, 1 accepted
    __block std::vector<std::string> values;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    std::vector<UiField> in = fields;
    void (^present)(void) = ^{
        UIViewController* top = nil;
        for (UIScene* sc in UIApplication.sharedApplication.connectedScenes)
            if ([sc isKindOfClass:UIWindowScene.class])
                for (UIWindow* w in ((UIWindowScene*)sc).windows)
                    if (w.isKeyWindow) top = w.rootViewController;
        while (top.presentedViewController) top = top.presentedViewController;
        if (!top) { result = 0; dispatch_semaphore_signal(sem); return; }
        UIAlertController* ac = [UIAlertController alertControllerWithTitle:[NSString stringWithUTF8String:title.c_str()]
                                                                    message:[NSString stringWithUTF8String:text.c_str()]
                                                             preferredStyle:UIAlertControllerStyleAlert];
        for (const UiField& f : in)
        {
            NSString* label = [NSString stringWithUTF8String:f.label.c_str()];
            bool secret = f.secret;
            NSString* value = [NSString stringWithUTF8String:f.value.c_str()];
            [ac addTextFieldWithConfigurationHandler:^(UITextField* tf) {
                tf.placeholder = label;
                tf.text = value;
                tf.secureTextEntry = secret;
                tf.autocapitalizationType = UITextAutocapitalizationTypeNone;
                tf.autocorrectionType = UITextAutocorrectionTypeNo;
                if ([label.lowercaseString containsString:@"mail"]) tf.keyboardType = UIKeyboardTypeEmailAddress;
            }];
        }
        NSString* cancel = OptionsInSpanish() ? @"Cancelar" : @"Cancel";
        [ac addAction:[UIAlertAction actionWithTitle:cancel style:UIAlertActionStyleCancel handler:^(UIAlertAction*) {
            result = 0;
            dispatch_semaphore_signal(sem);
        }]];
        __block UIAlertController* wac = ac;   // (manual reference counting: __block does not retain, so no cycle)
        [ac addAction:[UIAlertAction actionWithTitle:@"OK" style:UIAlertActionStyleDefault handler:^(UIAlertAction*) {
            for (UITextField* tf in wac.textFields) values.push_back(tf.text ? std::string(tf.text.UTF8String) : std::string());
            result = 1;
            dispatch_semaphore_signal(sem);
        }]];
        [top presentViewController:ac animated:YES completion:nil];
    };
    if ([NSThread isMainThread])
    {
        present();
        while (result < 0)
            [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
    }
    else
    {
        dispatch_async(dispatch_get_main_queue(), present);
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    }
    if (result != 1) return false;
    for (size_t i = 0; i < fields.size() && i < values.size(); i++) fields[i].value = values[i];
    return true;
}

#endif


// ---------------------------------------------------------------- Home Screen quick actions
// The observer is registered when this framework is loaded (before the game's main starts SDL's UIApplicationMain): the
// launch notification carries the quick action that started the app, and SDL runs the game's main only after that.
static std::atomic<int> s_shortcutWant{ 0 };   // 1 Zombies, 2 Multiplayer: from a cold start, consumed by IosLaunchShortcut
static std::atomic<bool> s_shortcutConsumed{ false };

static int ShortcutKind(UIApplicationShortcutItem* item)
{
    if (!item) return 0;
    if ([item.type hasSuffix:@".zm"]) return 1;
    if ([item.type hasSuffix:@".mp"]) return 2;
    return 0;
}

static void ShortcutArrived(int want, bool coldStart)
{
    if (!want) return;
    if (coldStart && !s_shortcutConsumed.load()) { s_shortcutWant = want; return; }
    const int cur = BO3_EXE_KIND[0] == 'm' ? 2 : 1;
    if (want == cur) return;   // (already that game)
    // the other game: the next start goes straight into it
    std::string dir = IosDocumentsDir();
    if (FILE* f = fopen((dir + "/mode.txt").c_str(), "w")) { fputs(want == 2 ? "mp" : "zm", f); fclose(f); }
    if (FILE* f = fopen((dir + "/mode_autoplay").c_str(), "w")) fclose(f);
    Log("shortcut: switching to %s, the app ends", want == 2 ? "Multiplayer" : "Zombies");
    dispatch_async(dispatch_get_main_queue(), ^{ exit(0); });
}

int IosLaunchShortcut()
{
    s_shortcutConsumed = true;
    return s_shortcutWant.exchange(0);
}

// The Shortcuts app ("Open URLs" action): bo3recomp://zombies and bo3recomp://multiplayer start the game in that mode like the home-screen quick actions
// (cold start: straight into it; the other game already running: it ends and the next start goes into the chosen one).
static int UrlKind(NSURL* url)
{
    if (!url || ![url.scheme.lowercaseString isEqualToString:@"bo3recomp"]) return 0;
    NSString* w = (url.host.length ? url.host : url.path).lowercaseString;
    if ([w hasPrefix:@"/"]) w = [w substringFromIndex:1];
    if ([w isEqualToString:@"zombies"] || [w isEqualToString:@"zm"] || [w isEqualToString:@"zombie"]) return 1;
    if ([w isEqualToString:@"multiplayer"] || [w isEqualToString:@"mp"] || [w isEqualToString:@"multijugador"]) return 2;
    return 0;
}

static IMP s_origOpenUrl = nullptr;
static BOOL OpenUrlImp(id self, SEL cmd, UIApplication* app, NSURL* url, NSDictionary* options)
{
    if (int want = UrlKind(url)) { Log("shortcut: URL %s", url.absoluteString.UTF8String); ShortcutArrived(want, true); return YES;   /* (true: before the game consumed the cold-start request it only records it) */ }
    return s_origOpenUrl ? ((BOOL (*)(id, SEL, UIApplication*, NSURL*, NSDictionary*))s_origOpenUrl)(self, cmd, app, url, options) : NO;
}

static void ShortcutHandlerImp(id, SEL, UIApplication*, UIApplicationShortcutItem* item, void (^done)(BOOL))
{
    ShortcutArrived(ShortcutKind(item), false);
    if (done) done(YES);
}

__attribute__((constructor)) static void ShortcutInit()
{
    [[NSNotificationCenter defaultCenter] addObserverForName:UIApplicationDidFinishLaunchingNotification object:nil queue:nil
        usingBlock:^(NSNotification* n) {
            UIApplicationShortcutItem* item = n.userInfo[UIApplicationLaunchOptionsShortcutItemKey];
            ShortcutArrived(ShortcutKind(item), true);
            ShortcutArrived(UrlKind(n.userInfo[UIApplicationLaunchOptionsURLKey]), true);   // (started by a bo3recomp:// URL from the Shortcuts app)
            // quick actions while the app is already running: the delegate method (added if SDL's delegate has none)
            // the home-screen quick actions also set from here: the static ones of the Info.plist were not shown on the user's phone
            UIApplicationShortcutItem* zm = [[[UIApplicationShortcutItem alloc] initWithType:@"com.bo3recomp.shortcut.zm" localizedTitle:@"Zombies" localizedSubtitle:@"Start Zombies"
                                                                                        icon:[UIApplicationShortcutIcon iconWithType:UIApplicationShortcutIconTypePlay] userInfo:nil] autorelease];
            UIApplicationShortcutItem* mp = [[[UIApplicationShortcutItem alloc] initWithType:@"com.bo3recomp.shortcut.mp" localizedTitle:@"Multiplayer" localizedSubtitle:@"Start Multiplayer"
                                                                                        icon:[UIApplicationShortcutIcon iconWithType:UIApplicationShortcutIconTypeContact] userInfo:nil] autorelease];
            [UIApplication sharedApplication].shortcutItems = @[ zm, mp ];
            id<UIApplicationDelegate> d = [UIApplication sharedApplication].delegate;
            if (d) class_addMethod([d class], @selector(application:performActionForShortcutItem:completionHandler:), (IMP)ShortcutHandlerImp, "v@:@@@?");
            if (d)
            {
                // URLs while the app is running: SDL's delegate (if it has the method) is wrapped, else the method is added
                SEL sel = @selector(application:openURL:options:);
                if (Method mt = class_getInstanceMethod([d class], sel)) s_origOpenUrl = method_setImplementation(mt, (IMP)OpenUrlImp);
                else class_addMethod([d class], sel, (IMP)OpenUrlImp, "c@:@@@");
            }
        }];
}


// ------------------------------------------------------------------------------ external screen (AirPlay / HDMI)
@interface Bo3MetalView : UIView
@end
@implementation Bo3MetalView
+ (Class)layerClass { return [CAMetalLayer class]; }
@end

static UIWindow* s_extWindow;

bool IosHasExternalScreen()
{
    __block bool has = false;
    void (^work)(void) = ^{ for (UIScreen* sc in UIScreen.screens) if (sc != UIScreen.mainScreen) has = true; };
    if ([NSThread isMainThread]) work(); else dispatch_sync(dispatch_get_main_queue(), work);
    return has;
}

bool IosExternalWindowOk()
{
    __block bool ok = false;
    void (^work)(void) = ^{
        if (s_extWindow && !s_extWindow.hidden)
            for (UIScreen* sc in UIScreen.screens) if (sc == s_extWindow.screen && sc != UIScreen.mainScreen) ok = true;
    };
    if ([NSThread isMainThread]) work(); else dispatch_sync(dispatch_get_main_queue(), work);
    return ok;
}

void IosExternalRelease()
{
    void (^work)(void) = ^{
        if (s_extWindow) { s_extWindow.hidden = YES; [s_extWindow release]; s_extWindow = nil; }
    };
    if ([NSThread isMainThread]) work(); else dispatch_sync(dispatch_get_main_queue(), work);
}

void* IosExternalMetalLayer(int* screens)
{
    __block void* result = nullptr;
    __block int count = 0;
    void (^work)(void) = ^{
        NSArray<UIScreen*>* all = UIScreen.screens;
        count = int(all.count);
        UIScreen* ext = nil;
        for (UIScreen* sc in all) if (sc != UIScreen.mainScreen) { ext = sc; break; }
        if (!ext) return;
        // (a window assigned to the external screen takes it over: mirroring stops and the TV shows this window)
        UIWindow* win = [[UIWindow alloc] initWithFrame:ext.bounds];
        win.screen = ext;
        UIViewController* vc = [[UIViewController alloc] init];
        Bo3MetalView* v = [[Bo3MetalView alloc] initWithFrame:ext.bounds];
        v.backgroundColor = UIColor.blackColor;
        CAMetalLayer* layer = (CAMetalLayer*)v.layer;
        layer.contentsScale = ext.nativeScale;
        layer.drawableSize = CGSizeMake(ext.bounds.size.width * ext.nativeScale, ext.bounds.size.height * ext.nativeScale);
        vc.view = v;
        win.rootViewController = vc;
        win.hidden = NO;   // (not made key: the phone's window keeps the touches)
        if (s_extWindow) { s_extWindow.hidden = YES; [s_extWindow release]; }
        s_extWindow = win;
        result = (__bridge void*)layer;
    };
    if ([NSThread isMainThread]) work(); else dispatch_sync(dispatch_get_main_queue(), work);
    if (screens) *screens = count;
    return result;
}
