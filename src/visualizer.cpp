#include "visualizer.h"

#include <zlib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace trt_bev_occ {

namespace {

struct RGB {
    uint8_t r, g, b;
};

constexpr RGB kDetPalette[10] = {
    {0, 210, 255},    // 0: car
    {180, 90, 255},   // 1: truck
    {0, 245, 190},    // 2: construction_vehicle
    {255, 225, 40},   // 3: bus
    {220, 120, 40},   // 4: trailer
    {255, 130, 60},   // 5: barrier
    {255, 155, 20},   // 6: motorcycle
    {255, 105, 185},  // 7: bicycle
    {255, 55, 65},    // 8: pedestrian
    {255, 245, 130},  // 9: traffic_cone
};

constexpr const char* kDetNames[10] = {
    "car", "truck", "constr", "bus", "trailer",
    "barrier", "moto", "bike", "ped", "cone"
};

// Occ3D-nuScenes 18-class standard palette (class 17 = free)
constexpr RGB kOccPalette[18] = {
    {110, 110, 110},  // 0: others
    {255, 120, 50},   // 1: barrier
    {255, 192, 203},  // 2: bicycle
    {255, 255, 0},    // 3: bus
    {0, 150, 245},    // 4: car
    {0, 255, 255},    // 5: construction_veh
    {255, 127, 0},    // 6: motorcycle
    {255, 0, 0},      // 7: pedestrian
    {255, 240, 150},  // 8: traffic_cone
    {135, 60, 0},     // 9: trailer
    {160, 32, 240},   // 10: truck
    {175, 175, 175},  // 11: driveable_surface (clean asphalt gray)
    {175, 0, 75},     // 12: other_flat
    {75, 0, 115},     // 13: sidewalk
    {150, 240, 80},   // 14: terrain
    {230, 230, 250},  // 15: manmade
    {0, 175, 0},      // 16: vegetation
    {14, 20, 27},     // 17: free
};

constexpr const char* kOccNames[17] = {
    "other", "barrier", "bike", "bus", "car", "constr", "moto", "ped", "cone",
    "trailer", "truck", "road", "flat", "sidewalk", "terrain", "manmade", "veg"
};

inline RGB ScaleColor(RGB c, float s) {
    auto clamp_u8 = [](float v) -> uint8_t {
        return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, v)));
    };
    return {clamp_u8(c.r * s), clamp_u8(c.g * s), clamp_u8(c.b * s)};
}

inline RGB InstanceColor(int32_t inst_id) {
    float h = std::fmod(static_cast<float>(inst_id) * 0.61803398875f + 0.13f, 1.0f);
    float s = 0.85f;
    float v = 0.96f;
    int hi = static_cast<int>(h * 6.0f) % 6;
    float f = h * 6.0f - static_cast<float>(hi);
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);
    float r = 0, g = 0, b = 0;
    switch (hi) {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
    }
    return {static_cast<uint8_t>(r * 255.0f),
            static_cast<uint8_t>(g * 255.0f),
            static_cast<uint8_t>(b * 255.0f)};
}

// Analytical Liang-Barsky line segment clipper against [xmin, xmax] x [ymin, ymax]
static bool LiangBarskyClip(float x0, float y0, float x1, float y1,
                            float xmin, float ymin, float xmax, float ymax,
                            int& ox0, int& oy0, int& ox1, int& oy1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float t0 = 0.0f;
    float t1 = 1.0f;
    const float p[4] = {-dx, dx, -dy, dy};
    const float q[4] = {x0 - xmin, xmax - x0, y0 - ymin, ymax - y0};
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(p[i]) < 1e-9f) {
            if (q[i] < 0.0f) return false;
        } else {
            float r = q[i] / p[i];
            if (p[i] < 0.0f) {
                if (r > t1) return false;
                if (r > t0) t0 = r;
            } else {
                if (r < t0) return false;
                if (r < t1) t1 = r;
            }
        }
    }
    ox0 = static_cast<int>(std::lround(x0 + t0 * dx));
    oy0 = static_cast<int>(std::lround(y0 + t0 * dy));
    ox1 = static_cast<int>(std::lround(x0 + t1 * dx));
    oy1 = static_cast<int>(std::lround(y0 + t1 * dy));
    return true;
}

static const uint8_t* Glyph5x7(char ch) {
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    static const uint8_t kBlank[7]  = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    static const uint8_t kDigits[10][7] = {
        {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},
        {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
        {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F},
        {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E},
        {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},
        {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
        {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
        {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},
        {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},
    };
    static const uint8_t kAlpha[26][7] = {
        {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
        {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E},
        {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E},
        {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C},
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F},
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10},
        {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F},
        {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
        {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E},
        {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C},
        {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},
        {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F},
        {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11},
        {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11},
        {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
        {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10},
        {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D},
        {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11},
        {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},
        {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
        {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
        {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04},
        {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11},
        {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11},
        {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04},
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F},
    };
    static const uint8_t kDot[7]    = {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
    static const uint8_t kColon[7]  = {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00};
    static const uint8_t kDash[7]   = {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
    static const uint8_t kUnder[7]  = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F};
    static const uint8_t kSlash[7]  = {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
    static const uint8_t kPipe[7]   = {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
    static const uint8_t kPlus[7]   = {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00};
    static const uint8_t kEq[7]     = {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00};
    static const uint8_t kLParen[7] = {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02};
    static const uint8_t kRParen[7] = {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08};
    static const uint8_t kComma[7]  = {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08};
    static const uint8_t kPct[7]    = {0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13};
    static const uint8_t kLBrk[7]   = {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E};
    static const uint8_t kRBrk[7]   = {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E};
    static const uint8_t kLt[7]     = {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02};
    static const uint8_t kGt[7]     = {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08};
    static const uint8_t kHash[7]   = {0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00};

    if (ch >= '0' && ch <= '9') return kDigits[ch - '0'];
    if (ch >= 'A' && ch <= 'Z') return kAlpha[ch - 'A'];
    switch (ch) {
        case '.': return kDot;
        case ':': return kColon;
        case '-': return kDash;
        case '_': return kUnder;
        case '/': return kSlash;
        case '|': return kPipe;
        case '+': return kPlus;
        case '=': return kEq;
        case '(': return kLParen;
        case ')': return kRParen;
        case ',': return kComma;
        case '%': return kPct;
        case '[': return kLBrk;
        case ']': return kRBrk;
        case '<': return kLt;
        case '>': return kGt;
        case '#': return kHash;
        default: return kBlank;
    }
}

class Canvas {
public:
    Canvas(int w, int h, RGB bg = {14, 20, 27})
        : w_(w), h_(h), buf_(static_cast<size_t>(w) * h * 3, 0) {
        FillRect(0, 0, w, h, bg);
    }

    int width() const { return w_; }
    int height() const { return h_; }
    const uint8_t* data() const { return buf_.data(); }
    std::vector<uint8_t>&& take_buffer() { return std::move(buf_); }

    inline void SetPixel(int x, int y, RGB c) {
        if (x < 0 || x >= w_ || y < 0 || y >= h_) return;
        size_t idx = (static_cast<size_t>(y) * w_ + x) * 3;
        buf_[idx + 0] = c.r;
        buf_[idx + 1] = c.g;
        buf_[idx + 2] = c.b;
    }

    inline void BlendPixel(int x, int y, RGB c, float alpha) {
        if (x < 0 || x >= w_ || y < 0 || y >= h_) return;
        size_t idx = (static_cast<size_t>(y) * w_ + x) * 3;
        float inv = 1.0f - alpha;
        buf_[idx + 0] = static_cast<uint8_t>(c.r * alpha + buf_[idx + 0] * inv);
        buf_[idx + 1] = static_cast<uint8_t>(c.g * alpha + buf_[idx + 1] * inv);
        buf_[idx + 2] = static_cast<uint8_t>(c.b * alpha + buf_[idx + 2] * inv);
    }

    void FillRect(int x0, int y0, int rw, int rh, RGB c) {
        int x1 = std::min(w_, x0 + rw);
        int y1 = std::min(h_, y0 + rh);
        x0 = std::max(0, x0);
        y0 = std::max(0, y0);
        for (int y = y0; y < y1; ++y) {
            uint8_t* row = buf_.data() + (static_cast<size_t>(y) * w_ + x0) * 3;
            for (int x = x0; x < x1; ++x) {
                row[0] = c.r; row[1] = c.g; row[2] = c.b;
                row += 3;
            }
        }
    }

    void BlendRect(int x0, int y0, int rw, int rh, RGB c, float alpha) {
        int x1 = std::min(w_, x0 + rw);
        int y1 = std::min(h_, y0 + rh);
        x0 = std::max(0, x0);
        y0 = std::max(0, y0);
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                BlendPixel(x, y, c, alpha);
            }
        }
    }

    void DrawRect(int x0, int y0, int rw, int rh, RGB c, int thick = 1) {
        FillRect(x0, y0, rw, thick, c);
        FillRect(x0, y0 + rh - thick, rw, thick, c);
        FillRect(x0, y0, thick, rh, c);
        FillRect(x0 + rw - thick, y0, thick, rh, c);
    }

    void DrawLineClipped(float fx0, float fy0, float fx1, float fy1, RGB c, int thick,
                         int clip_x0, int clip_y0, int clip_x1, int clip_y1,
                         bool dashed = false, float alpha = 1.0f) {
        if (clip_x1 <= clip_x0 || clip_y1 <= clip_y0) return;
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!LiangBarskyClip(fx0, fy0, fx1, fy1,
                             static_cast<float>(clip_x0), static_cast<float>(clip_y0),
                             static_cast<float>(clip_x1 - 1), static_cast<float>(clip_y1 - 1),
                             x0, y0, x1, y1)) {
            return;
        }
        int dx = std::abs(x1 - x0);
        int dy = std::abs(y1 - y0);
        int sx = (x0 < x1) ? 1 : -1;
        int sy = (y0 < y1) ? 1 : -1;
        int err = dx - dy;
        int steps = 0;
        int r = thick / 2;

        while (true) {
            if (!dashed || ((steps / 6) % 2 == 0)) {
                if (r == 0) {
                    if (x0 >= clip_x0 && x0 < clip_x1 && y0 >= clip_y0 && y0 < clip_y1) {
                        if (alpha >= 0.99f) SetPixel(x0, y0, c);
                        else BlendPixel(x0, y0, c, alpha);
                    }
                } else {
                    for (int oy = -r; oy <= r; ++oy) {
                        for (int ox = -r; ox <= r; ++ox) {
                            int px = x0 + ox, py = y0 + oy;
                            if (px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1) {
                                if (alpha >= 0.99f) SetPixel(px, py, c);
                                else BlendPixel(px, py, c, alpha);
                            }
                        }
                    }
                }
            }
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 > -dy) { err -= dy; x0 += sx; }
            if (e2 < dx)  { err += dx; y0 += sy; }
            if (++steps > (clip_x1 - clip_x0) + (clip_y1 - clip_y0) + 16) break;
        }
    }

    void DrawCircleClipped(int cx, int cy, int radius, RGB c,
                           int clip_x0, int clip_y0, int clip_x1, int clip_y1,
                           float alpha = 0.45f) {
        int x = radius, y = 0, err = 1 - radius;
        auto plot = [&](int px, int py) {
            if (px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1) {
                BlendPixel(px, py, c, alpha);
            }
        };
        while (x >= y) {
            plot(cx + x, cy + y); plot(cx + y, cy + x);
            plot(cx - y, cy + x); plot(cx - x, cy + y);
            plot(cx - x, cy - y); plot(cx - y, cy - x);
            plot(cx + y, cy - x); plot(cx + x, cy - y);
            y++;
            if (err < 0) err += 2 * y + 1;
            else { x--; err += 2 * (y - x + 1); }
        }
    }

    void FillPolygonClipped(const std::vector<std::pair<float, float>>& pts, RGB c, float alpha,
                            int clip_x0, int clip_y0, int clip_x1, int clip_y1) {
        if (pts.size() < 3) return;
        float min_y = pts[0].second, max_y = pts[0].second;
        for (const auto& p : pts) {
            min_y = std::min(min_y, p.second);
            max_y = std::max(max_y, p.second);
        }
        int y_start = std::max(clip_y0, static_cast<int>(std::floor(min_y)));
        int y_end   = std::min(clip_y1 - 1, static_cast<int>(std::ceil(max_y)));
        std::vector<float> nodes;
        nodes.reserve(pts.size());
        for (int y = y_start; y <= y_end; ++y) {
            nodes.clear();
            float fy = y + 0.5f;
            size_t j = pts.size() - 1;
            for (size_t i = 0; i < pts.size(); ++i) {
                float yi = pts[i].second, yj = pts[j].second;
                if ((yi < fy && yj >= fy) || (yj < fy && yi >= fy)) {
                    float xi = pts[i].first, xj = pts[j].first;
                    nodes.push_back(xi + (fy - yi) / (yj - yi) * (xj - xi));
                }
                j = i;
            }
            std::sort(nodes.begin(), nodes.end());
            for (size_t k = 0; k + 1 < nodes.size(); k += 2) {
                int x0 = std::max(clip_x0, static_cast<int>(std::ceil(nodes[k])));
                int x1 = std::min(clip_x1 - 1, static_cast<int>(std::floor(nodes[k + 1])));
                for (int x = x0; x <= x1; ++x) {
                    if (alpha >= 0.99f) SetPixel(x, y, c);
                    else BlendPixel(x, y, c, alpha);
                }
            }
        }
    }

    void DrawText(int x, int y, const std::string& text, RGB c, int scale = 1, bool with_bg = false) {
        if (text.empty()) return;
        int char_w = 6 * scale;
        int text_w = static_cast<int>(text.size()) * char_w;
        int text_h = 7 * scale;
        if (with_bg) {
            BlendRect(x - 3, y - 2, text_w + 5, text_h + 4, {10, 14, 20}, 0.78f);
        }
        for (size_t i = 0; i < text.size(); ++i) {
            const uint8_t* g = Glyph5x7(text[i]);
            int gx0 = x + static_cast<int>(i) * char_w;
            for (int row = 0; row < 7; ++row) {
                uint8_t bits = g[row];
                for (int col = 0; col < 5; ++col) {
                    if (bits & (1u << (4 - col))) {
                        FillRect(gx0 + col * scale, y + row * scale, scale, scale, c);
                    }
                }
            }
        }
    }

    void BlitCameraImage(const VisCameraImage& cam, int dst_x, int dst_y, int dst_w, int dst_h) {
        if (!cam.data || cam.width <= 0 || cam.height <= 0 || dst_w <= 0 || dst_h <= 0) {
            FillRect(dst_x, dst_y, dst_w, dst_h, {28, 22, 26});
            DrawLineClipped(static_cast<float>(dst_x), static_cast<float>(dst_y),
                            static_cast<float>(dst_x + dst_w), static_cast<float>(dst_y + dst_h),
                            {95, 45, 50}, 1, dst_x, dst_y, dst_x + dst_w, dst_y + dst_h);
            DrawLineClipped(static_cast<float>(dst_x + dst_w), static_cast<float>(dst_y),
                            static_cast<float>(dst_x), static_cast<float>(dst_y + dst_h),
                            {95, 45, 50}, 1, dst_x, dst_y, dst_x + dst_w, dst_y + dst_h);
            DrawText(dst_x + std::max(8, dst_w / 2 - 36), dst_y + std::max(8, dst_h / 2 - 4),
                     "CAM OFFLINE", {255, 110, 110}, 1, true);
            return;
        }
        const int sw = cam.width;
        const int sh = cam.height;
        const size_t plane = static_cast<size_t>(sw) * sh;
        const float sx_scale = static_cast<float>(sw) / static_cast<float>(dst_w);
        const float sy_scale = static_cast<float>(sh) / static_cast<float>(dst_h);

        for (int dy = 0; dy < dst_h; ++dy) {
            float fy = (dy + 0.5f) * sy_scale - 0.5f;
            int y0 = std::max(0, std::min(sh - 1, static_cast<int>(std::floor(fy))));
            int y1 = std::min(sh - 1, y0 + 1);
            float wy = std::max(0.0f, std::min(1.0f, fy - y0));

            for (int dx = 0; dx < dst_w; ++dx) {
                float fx = (dx + 0.5f) * sx_scale - 0.5f;
                int x0 = std::max(0, std::min(sw - 1, static_cast<int>(std::floor(fx))));
                int x1 = std::min(sw - 1, x0 + 1);
                float wx = std::max(0.0f, std::min(1.0f, fx - x0));

                float w00 = (1.0f - wx) * (1.0f - wy);
                float w01 = wx * (1.0f - wy);
                float w10 = (1.0f - wx) * wy;
                float w11 = wx * wy;

                float r = 0, g = 0, b = 0;
                if (cam.planar_bgr) {
                    size_t i00 = static_cast<size_t>(y0) * sw + x0;
                    size_t i01 = static_cast<size_t>(y0) * sw + x1;
                    size_t i10 = static_cast<size_t>(y1) * sw + x0;
                    size_t i11 = static_cast<size_t>(y1) * sw + x1;
                    const uint8_t* p0 = cam.data;
                    const uint8_t* p1 = cam.data + plane;
                    const uint8_t* p2 = cam.data + 2 * plane;
                    float c0 = w00 * p0[i00] + w01 * p0[i01] + w10 * p0[i10] + w11 * p0[i11];
                    float c1 = w00 * p1[i00] + w01 * p1[i01] + w10 * p1[i10] + w11 * p1[i11];
                    float c2 = w00 * p2[i00] + w01 * p2[i01] + w10 * p2[i10] + w11 * p2[i11];
                    if (cam.is_bgr) { b = c0; g = c1; r = c2; }
                    else { r = c0; g = c1; b = c2; }
                } else {
                    auto sample_inter = [&](int x, int y, int ch) -> float {
                        return static_cast<float>(cam.data[(static_cast<size_t>(y) * sw + x) * 3 + ch]);
                    };
                    float c0 = w00 * sample_inter(x0, y0, 0) + w01 * sample_inter(x1, y0, 0) +
                               w10 * sample_inter(x0, y1, 0) + w11 * sample_inter(x1, y1, 0);
                    float c1 = w00 * sample_inter(x0, y0, 1) + w01 * sample_inter(x1, y0, 1) +
                               w10 * sample_inter(x0, y1, 1) + w11 * sample_inter(x1, y1, 1);
                    float c2 = w00 * sample_inter(x0, y0, 2) + w01 * sample_inter(x1, y0, 2) +
                               w10 * sample_inter(x0, y1, 2) + w11 * sample_inter(x1, y1, 2);
                    if (cam.is_bgr) { b = c0; g = c1; r = c2; }
                    else { r = c0; g = c1; b = c2; }
                }
                SetPixel(dst_x + dx, dst_y + dy, {
                    static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, r))),
                    static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, g))),
                    static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, b)))
                });
            }
        }
    }

private:
    int w_;
    int h_;
    std::vector<uint8_t> buf_;
};

static void QuatToRot3x3(const float q[4], float R[9]) {
    float w = q[0], x = q[1], y = q[2], z = q[3];
    float n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n > 1e-6f) {
        w /= n; x /= n; y /= n; z /= n;
    } else {
        R[0] = 1; R[1] = 0; R[2] = 0;
        R[3] = 0; R[4] = 1; R[5] = 0;
        R[6] = 0; R[7] = 0; R[8] = 1;
        return;
    }
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - z * w);     R[2] = 2 * (x * z + y * w);
    R[3] = 2 * (x * y + z * w);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - x * w);
    R[6] = 2 * (x * z - y * w);     R[7] = 2 * (y * z + x * w);     R[8] = 1 - 2 * (x * x + y * y);
}

static std::array<Point3f, 8> BoxCorners3D(const Detection3D& b) {
    float hl = 0.5f * b.l, hw = 0.5f * b.w;
    float c = std::cos(b.yaw), s = std::sin(b.yaw);
    const float lx[4] = {-hl, hl, hl, -hl};
    const float ly[4] = {-hw, -hw, hw, hw};
    std::array<Point3f, 8> corners;
    for (int i = 0; i < 4; ++i) {
        float ex = b.x + c * lx[i] - s * ly[i];
        float ey = b.y + s * lx[i] + c * ly[i];
        corners[i]     = {ex, ey, b.z};
        corners[i + 4] = {ex, ey, b.z + b.h};
    }
    return corners;
}

static void ProjectBoxesOntoCameraTile(Canvas& cv, const VisCameraImage& cam,
                                       const std::vector<Detection3D>& boxes,
                                       float score_thresh, int tile_x, int tile_y,
                                       int tile_w, int tile_h) {
    if (!cam.has_calib || !cam.data || cam.width <= 0 || cam.height <= 0) return;
    float R_c2e[9];
    QuatToRot3x3(cam.calib.sensor2ego_quat, R_c2e);
    const float* t = cam.calib.sensor2ego_trans;
    const float* K = cam.calib.intrin;
    const float sx = static_cast<float>(tile_w) / static_cast<float>(cam.width);
    const float sy = static_cast<float>(tile_h) / static_cast<float>(cam.height);

    static const int kEdges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    for (const auto& box : boxes) {
        if (box.score < score_thresh) continue;
        auto ego_pts = BoxCorners3D(box);
        Point3f cam_pts[8];
        int in_front = 0;
        for (int i = 0; i < 8; ++i) {
            float dx = ego_pts[i].x - t[0];
            float dy = ego_pts[i].y - t[1];
            float dz = ego_pts[i].z - t[2];
            cam_pts[i].x = R_c2e[0] * dx + R_c2e[3] * dy + R_c2e[6] * dz;
            cam_pts[i].y = R_c2e[1] * dx + R_c2e[4] * dy + R_c2e[7] * dz;
            cam_pts[i].z = R_c2e[2] * dx + R_c2e[5] * dy + R_c2e[8] * dz;
            if (cam_pts[i].z > 0.2f) in_front++;
        }
        if (in_front == 0) continue;

        RGB col = (box.track_id >= 0)
                      ? InstanceColor(box.track_id + 1)
                      : kDetPalette[std::max(0, box.label) % 10];
        float top_u = 0.0f, top_v = 1e9f;
        bool has_top = false;
        for (int e = 0; e < 12; ++e) {
            Point3f a = cam_pts[kEdges[e][0]];
            Point3f b = cam_pts[kEdges[e][1]];
            constexpr float kNearZ = 0.2f;
            if (a.z < kNearZ && b.z < kNearZ) continue;
            if (a.z < kNearZ) {
                float frac = (kNearZ - a.z) / (b.z - a.z);
                a.x += frac * (b.x - a.x);
                a.y += frac * (b.y - a.y);
                a.z = kNearZ;
            } else if (b.z < kNearZ) {
                float frac = (kNearZ - b.z) / (a.z - b.z);
                b.x += frac * (a.x - b.x);
                b.y += frac * (a.y - b.y);
                b.z = kNearZ;
            }
            float ua = (K[0] * a.x + K[1] * a.y + K[2] * a.z) / a.z;
            float va = (K[3] * a.x + K[4] * a.y + K[5] * a.z) / a.z;
            float ub = (K[0] * b.x + K[1] * b.y + K[2] * b.z) / b.z;
            float vb = (K[3] * b.x + K[4] * b.y + K[5] * b.z) / b.z;

            float px0 = static_cast<float>(tile_x) + ua * sx;
            float py0 = static_cast<float>(tile_y) + va * sy;
            float px1 = static_cast<float>(tile_x) + ub * sx;
            float py1 = static_cast<float>(tile_y) + vb * sy;
            if (px0 >= tile_x && px0 < tile_x + tile_w && py0 >= tile_y && py0 < tile_y + tile_h && py0 < top_v) {
                top_u = px0; top_v = py0; has_top = true;
            }
            if (px1 >= tile_x && px1 < tile_x + tile_w && py1 >= tile_y && py1 < tile_y + tile_h && py1 < top_v) {
                top_u = px1; top_v = py1; has_top = true;
            }
            int thick = (e == 1 || e == 5 || e == 9 || e == 10) ? 2 : 1;
            cv.DrawLineClipped(px0, py0, px1, py1, col, thick,
                               tile_x, tile_y, tile_x + tile_w, tile_y + tile_h);
        }
        if (box.track_id >= 0 && has_top) {
            int tx = std::max(tile_x + 4, std::min(tile_x + tile_w - 36, static_cast<int>(top_u)));
            int ty = std::max(tile_y + 18, std::min(tile_y + tile_h - 12, static_cast<int>(top_v) - 10));
            cv.DrawText(tx, ty, "#" + std::to_string(box.track_id), col, 1, true);
        }
    }
}

static void DrawCameraMosaic(Canvas& cv, const VisSceneInput& scene, const VisualizerOptions& opts,
                             int x0, int y0, int panel_w, int panel_h) {
    cv.FillRect(x0, y0, panel_w, panel_h, {18, 25, 34});
    cv.DrawRect(x0, y0, panel_w, panel_h, {44, 58, 76}, 1);
    if (scene.cameras.empty()) {
        cv.DrawText(x0 + 16, y0 + panel_h / 2, "NO CAMERA IMAGES PROVIDED", {140, 155, 170}, 2);
        return;
    }

    const size_t n_cams = std::min<size_t>(12, scene.cameras.size());
    int cols = 3, rows = 2;
    if (n_cams == 1) { cols = 1; rows = 1; }
    else if (n_cams == 2) { cols = 2; rows = 1; }
    else if (n_cams <= 4) { cols = 2; rows = 2; }
    else if (n_cams <= 6) { cols = 3; rows = 2; }
    else if (n_cams <= 8) { cols = 4; rows = 2; }
    else { cols = 4; rows = 3; }

    const int pad = 6;
    int tile_w = (panel_w - (cols + 1) * pad) / cols;
    int tile_h = (panel_h - (rows + 1) * pad) / rows;

    // Preferred nuScenes 6-cam ordering when all 6 standard names match
    std::vector<int> cam_indices;
    if (n_cams == 6) {
        static const char* kOrder[6] = {
            "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
            "CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT"
        };
        for (int k = 0; k < 6; ++k) {
            for (size_t i = 0; i < scene.cameras.size(); ++i) {
                if (scene.cameras[i].name == kOrder[k]) {
                    cam_indices.push_back(static_cast<int>(i));
                    break;
                }
            }
        }
    }
    if (cam_indices.size() != n_cams) {
        cam_indices.clear();
        for (size_t i = 0; i < n_cams; ++i) {
            cam_indices.push_back(static_cast<int>(i));
        }
    }

    for (size_t idx = 0; idx < cam_indices.size(); ++idx) {
        int r = static_cast<int>(idx) / cols;
        int c = static_cast<int>(idx) % cols;
        int tx = x0 + pad + c * (tile_w + pad);
        int ty = y0 + pad + r * (tile_h + pad);
        const auto& cam = scene.cameras[cam_indices[idx]];
        cv.BlitCameraImage(cam, tx, ty, tile_w, tile_h);
        if (opts.draw_cam_boxes && !scene.pred_boxes.empty()) {
            ProjectBoxesOntoCameraTile(cv, cam, scene.pred_boxes, opts.score_thresh, tx, ty, tile_w, tile_h);
        }
        cv.DrawRect(tx, ty, tile_w, tile_h, {55, 72, 92}, 1);
        cv.DrawText(tx + 8, ty + 8, cam.name.empty() ? ("CAM_" + std::to_string(idx)) : cam.name,
                    {235, 244, 255}, 1, true);
    }
}

static void DrawEgoVehicleBev(Canvas& cv, int cx, int cy, float px_per_m,
                              int x0, int y0, int x1, int y1) {
    int half_w = std::max(4, static_cast<int>(std::round(0.95f * px_per_m)));
    int half_l = std::max(8, static_cast<int>(std::round(2.25f * px_per_m)));
    cv.FillRect(cx - half_w, cy - half_l, 2 * half_w, 2 * half_l, {245, 248, 255});
    cv.DrawRect(cx - half_w, cy - half_l, 2 * half_w, 2 * half_l, {0, 210, 255}, 2);
    cv.DrawLineClipped(static_cast<float>(cx), static_cast<float>(cy),
                       static_cast<float>(cx), static_cast<float>(cy - half_l - 10),
                       {0, 235, 255}, 2, x0, y0, x1, y1);
    cv.DrawLineClipped(static_cast<float>(cx), static_cast<float>(cy - half_l - 10),
                       static_cast<float>(cx - 5), static_cast<float>(cy - half_l - 3),
                       {0, 235, 255}, 2, x0, y0, x1, y1);
    cv.DrawLineClipped(static_cast<float>(cx), static_cast<float>(cy - half_l - 10),
                       static_cast<float>(cx + 5), static_cast<float>(cy - half_l - 3),
                       {0, 235, 255}, 2, x0, y0, x1, y1);
}

static void DrawBevDet3DPanel(Canvas& cv, const VisSceneInput& scene, const VisualizerOptions& opts,
                              int x0, int y0, int pw, int ph) {
    const int x1 = x0 + pw;
    const int y1 = y0 + ph;
    cv.FillRect(x0, y0, pw, ph, {12, 18, 26});
    cv.DrawRect(x0, y0, pw, ph, {44, 58, 76}, 1);

    int cx = x0 + pw / 2;
    int cy = y0 + ph / 2 + 12;
    float range_m = std::max(10.0f, opts.bev_range_m);
    float px_per_m = (std::min(pw, ph) * 0.46f) / range_m;

    for (int m = -50; m <= 50; m += 10) {
        float gx = static_cast<float>(cx) - m * px_per_m;
        float gy = static_cast<float>(cy) - m * px_per_m;
        cv.DrawLineClipped(gx, static_cast<float>(y0 + 28), gx, static_cast<float>(y1 - 2),
                           {24, 34, 46}, 1, x0, y0 + 28, x1, y1);
        cv.DrawLineClipped(static_cast<float>(x0 + 2), gy, static_cast<float>(x1 - 2), gy,
                           {24, 34, 46}, 1, x0, y0 + 28, x1, y1);
    }
    for (int r_m = 10; r_m <= static_cast<int>(range_m); r_m += 10) {
        int rad = static_cast<int>(std::round(r_m * px_per_m));
        cv.DrawCircleClipped(cx, cy, rad, {60, 88, 118}, x0, y0 + 28, x1, y1, 0.45f);
        cv.DrawText(cx + 4, cy - rad + 2, std::to_string(r_m) + "M", {95, 125, 155}, 1);
    }

    auto ego_to_px = [&](float ex, float ey) -> std::pair<float, float> {
        return {static_cast<float>(cx) - ey * px_per_m,
                static_cast<float>(cy) - ex * px_per_m};
    };

    for (const auto& pt : scene.lidar_points) {
        if (std::fabs(pt.x) > range_m || std::fabs(pt.y) > range_m) continue;
        auto p = ego_to_px(pt.x, pt.y);
        int px = static_cast<int>(std::round(p.first));
        int py = static_cast<int>(std::round(p.second));
        if (px <= x0 + 1 || px >= x1 - 1 || py <= y0 + 28 || py >= y1 - 1) continue;
        float zn = std::max(0.0f, std::min(1.0f, (pt.z + 1.5f) / 4.5f));
        RGB lc = {
            static_cast<uint8_t>(60 + zn * 165),
            static_cast<uint8_t>(110 + zn * 120),
            static_cast<uint8_t>(190 - zn * 90)
        };
        cv.BlendPixel(px, py, lc, 0.72f);
    }

    for (const auto& gt : scene.gt_boxes) {
        if (std::fabs(gt.x) > range_m + 4.0f || std::fabs(gt.y) > range_m + 4.0f) continue;
        auto c3 = BoxCorners3D(gt);
        std::vector<std::pair<float, float>> poly(4);
        for (int i = 0; i < 4; ++i) poly[i] = ego_to_px(c3[i].x, c3[i].y);
        for (int i = 0; i < 4; ++i) {
            auto a = poly[i], b = poly[(i + 1) % 4];
            cv.DrawLineClipped(a.first, a.second, b.first, b.second,
                               {180, 255, 160}, 1, x0, y0 + 28, x1, y1, true);
        }
    }

    int drawn_pred = 0;
    int tracked_pred = 0;
    for (const auto& box : scene.pred_boxes) {
        if (box.score < opts.score_thresh) continue;
        if (std::fabs(box.x) > range_m + 4.0f || std::fabs(box.y) > range_m + 4.0f) continue;
        drawn_pred++;
        if (box.track_id >= 0) tracked_pred++;

        RGB col = (box.track_id >= 0)
                      ? InstanceColor(box.track_id + 1)
                      : kDetPalette[std::max(0, box.label) % 10];
        auto c3 = BoxCorners3D(box);
        std::vector<std::pair<float, float>> poly(4);
        for (int i = 0; i < 4; ++i) poly[i] = ego_to_px(c3[i].x, c3[i].y);

        cv.FillPolygonClipped(poly, col, 0.24f, x0, y0 + 28, x1, y1);
        for (int i = 0; i < 4; ++i) {
            auto a = poly[i], b = poly[(i + 1) % 4];
            int thick = (i == 1) ? 2 : 1;
            cv.DrawLineClipped(a.first, a.second, b.first, b.second,
                               col, thick, x0, y0 + 28, x1, y1);
        }
        auto center_px = ego_to_px(box.x, box.y);
        float fx = box.x + 0.5f * box.l * std::cos(box.yaw);
        float fy = box.y + 0.5f * box.l * std::sin(box.yaw);
        auto front_px = ego_to_px(fx, fy);
        cv.DrawLineClipped(center_px.first, center_px.second, front_px.first, front_px.second,
                           {255, 255, 255}, 1, x0, y0 + 28, x1, y1);

        if (opts.draw_velocity && std::hypot(box.vx, box.vy) > 0.6f) {
            auto vel_px = ego_to_px(box.x + box.vx, box.y + box.vy);
            cv.DrawLineClipped(center_px.first, center_px.second, vel_px.first, vel_px.second,
                               {255, 235, 90}, 2, x0, y0 + 28, x1, y1);
        }
        if (box.track_id >= 0) {
            int lx = static_cast<int>(center_px.first) + 5;
            int ly = static_cast<int>(center_px.second) - 8;
            if (lx > x0 + 4 && lx < x1 - 36 && ly > y0 + 30 && ly < y1 - 10) {
                cv.DrawText(lx, ly, "#" + std::to_string(box.track_id), col, 1, true);
            }
        }
    }

    DrawEgoVehicleBev(cv, cx, cy, px_per_m, x0, y0 + 28, x1, y1);

    char hdr[160];
    if (tracked_pred > 0 && !scene.gt_boxes.empty()) {
        std::snprintf(hdr, sizeof(hdr), "BEV DET3D+TRACK (+/-%.0fM) | TRACKS: %d (S>=%.2f) | GT: %zu",
                      range_m, tracked_pred, opts.score_thresh, scene.gt_boxes.size());
    } else if (tracked_pred > 0) {
        std::snprintf(hdr, sizeof(hdr), "BEV DET3D+TRACK (+/-%.0fM) | ACTIVE TRACKS: %d (SCORE>=%.2f)",
                      range_m, tracked_pred, opts.score_thresh);
    } else if (!scene.gt_boxes.empty()) {
        std::snprintf(hdr, sizeof(hdr), "BEV DET3D (+/-%.0fM) | PRED: %d (S>=%.2f) | GT(DASHED): %zu",
                      range_m, drawn_pred, opts.score_thresh, scene.gt_boxes.size());
    } else {
        std::snprintf(hdr, sizeof(hdr), "BEV DET3D (+/-%.0fM) | PRED BOXES: %d (SCORE>=%.2f)",
                      range_m, drawn_pred, opts.score_thresh);
    }
    cv.FillRect(x0 + 1, y0 + 1, pw - 2, 26, {20, 30, 42});
    cv.DrawText(x0 + 10, y0 + 9, hdr, {230, 240, 252}, 1);
}

static void DrawBevOccPanel(Canvas& cv, const VisSceneInput& scene, const VisualizerOptions& opts,
                            int x0, int y0, int pw, int ph) {
    cv.FillRect(x0, y0, pw, ph, {12, 18, 26});
    cv.DrawRect(x0, y0, pw, ph, {44, 58, 76}, 1);

    const int ox = scene.occ_w;
    const int oy = scene.occ_h;
    const int oz = scene.occ_z;
    if (!scene.occ_labels || ox <= 0 || oy <= 0 || oz <= 0) return;

    int map_side = std::min(pw - 24, ph - 44);
    int mx0 = x0 + (pw - map_side) / 2;
    int my0 = y0 + 34 + (ph - 44 - map_side) / 2;

    for (int py = 0; py < map_side; ++py) {
        int gx = std::max(0, std::min(ox - 1, ox - 1 - (py * ox) / map_side));
        for (int px = 0; px < map_side; ++px) {
            int gy = std::max(0, std::min(oy - 1, oy - 1 - (px * oy) / map_side));
            int top_z = -1;
            uint8_t top_cls = opts.occ_free_label;
            int32_t top_inst = 0;
            size_t base = (static_cast<size_t>(gx) * oy + gy) * oz;
            for (int gz = oz - 1; gz >= 0; --gz) {
                uint8_t lbl = scene.occ_labels[base + gz];
                if (lbl != opts.occ_free_label && lbl < 18) {
                    top_z = gz;
                    top_cls = lbl;
                    if (scene.panoptic_ids) top_inst = scene.panoptic_ids[base + gz];
                    break;
                }
            }
            if (top_z >= 0) {
                RGB col = (top_inst > 0) ? InstanceColor(top_inst) : kOccPalette[top_cls];
                float h_shade = 0.72f + 0.34f * (static_cast<float>(top_z) / std::max(1, oz - 1));
                cv.SetPixel(mx0 + px, my0 + py, ScaleColor(col, h_shade));
            }
        }
    }

    int cx = mx0 + map_side / 2;
    int cy = my0 + map_side / 2;
    float occ_span_m = std::max(1.0f, opts.occ_x_max - opts.occ_x_min);
    float occ_half_m = 0.5f * occ_span_m;
    float px_per_m = static_cast<float>(map_side) / occ_span_m;
    for (int r_m = 10; r_m <= static_cast<int>(occ_half_m); r_m += 10) {
        cv.DrawCircleClipped(cx, cy, static_cast<int>(r_m * px_per_m), {220, 235, 255},
                             mx0, my0, mx0 + map_side, my0 + map_side, 0.25f);
    }

    // Optional GT & Det3D overlay on OCC BEV (Joint Det3D+OCC support!)
    for (const auto& gt : scene.gt_boxes) {
        auto c3 = BoxCorners3D(gt);
        for (int i = 0; i < 4; ++i) {
            float ax = static_cast<float>(cx) - c3[i].y * px_per_m;
            float ay = static_cast<float>(cy) - c3[i].x * px_per_m;
            float bx = static_cast<float>(cx) - c3[(i + 1) % 4].y * px_per_m;
            float by = static_cast<float>(cy) - c3[(i + 1) % 4].x * px_per_m;
            cv.DrawLineClipped(ax, ay, bx, by, {180, 255, 160}, 1,
                               mx0, my0, mx0 + map_side, my0 + map_side, true);
        }
    }
    int drawn_boxes = 0;
    for (const auto& box : scene.pred_boxes) {
        if (box.score < opts.score_thresh) continue;
        drawn_boxes++;
        auto c3 = BoxCorners3D(box);
        RGB col = kDetPalette[std::max(0, box.label) % 10];
        for (int i = 0; i < 4; ++i) {
            float ax = static_cast<float>(cx) - c3[i].y * px_per_m;
            float ay = static_cast<float>(cy) - c3[i].x * px_per_m;
            float bx = static_cast<float>(cx) - c3[(i + 1) % 4].y * px_per_m;
            float by = static_cast<float>(cy) - c3[(i + 1) % 4].x * px_per_m;
            cv.DrawLineClipped(ax, ay, bx, by, col, 2, mx0, my0, mx0 + map_side, my0 + map_side);
        }
    }

    DrawEgoVehicleBev(cv, cx, cy, px_per_m, mx0, my0, mx0 + map_side, my0 + map_side);
    cv.DrawRect(mx0, my0, map_side, map_side, {60, 78, 98}, 1);

    char hdr[160];
    if (scene.panoptic_ids && scene.panoptic_instances > 0) {
        std::snprintf(hdr, sizeof(hdr), "BEV PANOPTIC OCCUPANCY (%dX%dX%d, +/-%.0fM) | INSTANCES: %d",
                      ox, oy, oz, occ_half_m, scene.panoptic_instances);
    } else if (drawn_boxes > 0) {
        std::snprintf(hdr, sizeof(hdr), "BEV JOINT OCC+DET3D (%dX%dX%d, +/-%.0fM) | BOXES: %d",
                      ox, oy, oz, occ_half_m, drawn_boxes);
    } else {
        std::snprintf(hdr, sizeof(hdr), "BEV SEMANTIC OCCUPANCY (%dX%dX%d, +/-%.0fM)",
                      ox, oy, oz, occ_half_m);
    }
    cv.FillRect(x0 + 1, y0 + 1, pw - 2, 26, {20, 30, 42});
    cv.DrawText(x0 + 10, y0 + 9, hdr, {230, 240, 252}, 1);
}

static void DrawIso3DOccPanel(Canvas& cv, const VisSceneInput& scene, const VisualizerOptions& opts,
                              int x0, int y0, int pw, int ph) {
    cv.FillRect(x0, y0, pw, ph, {11, 16, 23});
    cv.DrawRect(x0, y0, pw, ph, {44, 58, 76}, 1);

    const int ox = scene.occ_w;
    const int oy = scene.occ_h;
    const int oz = scene.occ_z;
    if (!scene.occ_labels || ox <= 0 || oy <= 0 || oz <= 0) return;

    const int clip_x0 = x0 + 2, clip_y0 = y0 + 28, clip_x1 = x0 + pw - 2, clip_y1 = y0 + ph - 2;
    float step_x = static_cast<float>(pw - 36) / static_cast<float>(ox + oy);
    float step_y = step_x * 0.50f;
    float step_z = step_x * 2.15f;
    float origin_x = x0 + pw * 0.5f;
    float origin_y = y0 + ph * 0.5f + 0.5f * (ox + oy) * step_y + 10.0f;

    auto is_occ = [&](int ix, int iy, int iz) -> bool {
        if (ix < 0 || ix >= ox || iy < 0 || iy >= oy || iz < 0 || iz >= oz) return false;
        uint8_t v = scene.occ_labels[(static_cast<size_t>(ix) * oy + iy) * oz + iz];
        return v != opts.occ_free_label && v < 18;
    };

    int drawn_voxels = 0;
    int occupied_total = 0;
    for (int ix = ox - 1; ix >= 0; --ix) {
        for (int iy = oy - 1; iy >= 0; --iy) {
            size_t col_base = (static_cast<size_t>(ix) * oy + iy) * oz;
            for (int iz = 0; iz < oz; ++iz) {
                uint8_t lbl = scene.occ_labels[col_base + iz];
                if (lbl == opts.occ_free_label || lbl >= 18) continue;
                occupied_total++;

                bool top_vis = !is_occ(ix, iy, iz + 1);
                bool left_vis = !is_occ(ix - 1, iy, iz);
                bool right_vis = !is_occ(ix, iy - 1, iz);
                if (!top_vis && !left_vis && !right_vis) continue;
                drawn_voxels++;

                RGB base_c = kOccPalette[lbl];
                if (scene.panoptic_ids) {
                    int32_t iid = scene.panoptic_ids[col_base + iz];
                    if (iid > 0) base_c = InstanceColor(iid);
                }
                RGB c_top   = ScaleColor(base_c, 1.02f);
                RGB c_left  = ScaleColor(base_c, 0.76f);
                RGB c_right = ScaleColor(base_c, 0.56f);

                float cx = origin_x + (ix - iy) * step_x;
                float cy = origin_y - (ix + iy) * step_y - iz * step_z;
                int ix_c = static_cast<int>(std::round(cx));
                int iy_c = static_cast<int>(std::round(cy));
                int rx = std::max(1, static_cast<int>(std::ceil(step_x)));
                int ry = std::max(1, static_cast<int>(std::ceil(step_y)));
                int rz = std::max(2, static_cast<int>(std::ceil(step_z)));

                if (left_vis) {
                    for (int dy = 0; dy <= rz; ++dy) {
                        for (int dx = -rx; dx <= 0; ++dx) {
                            int px = ix_c + dx;
                            int py = iy_c + dy + (dx * ry) / std::max(1, rx);
                            if (px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1) {
                                cv.SetPixel(px, py, c_left);
                            }
                        }
                    }
                }
                if (right_vis) {
                    for (int dy = 0; dy <= rz; ++dy) {
                        for (int dx = 0; dx <= rx; ++dx) {
                            int px = ix_c + dx;
                            int py = iy_c + dy - (dx * ry) / std::max(1, rx);
                            if (px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1) {
                                cv.SetPixel(px, py, c_right);
                            }
                        }
                    }
                }
                if (top_vis) {
                    for (int dx = -rx; dx <= rx; ++dx) {
                        int span = ry - (std::abs(dx) * ry) / std::max(1, rx);
                        for (int dy = -span; dy <= span; ++dy) {
                            int px = ix_c + dx;
                            int py = iy_c - ry + dy;
                            if (px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1) {
                                cv.SetPixel(px, py, c_top);
                            }
                        }
                    }
                }
            }
        }
    }

    int ex = static_cast<int>(std::round(origin_x));
    int ey = static_cast<int>(std::round(origin_y - (ox * 0.5f + oy * 0.5f) * step_y - 2.0f * step_z));
    cv.FillRect(ex - 4, ey - 4, 9, 9, {255, 255, 255});
    cv.DrawLineClipped(static_cast<float>(ex), static_cast<float>(ey),
                       static_cast<float>(ex + 26), static_cast<float>(ey - 13),
                       {0, 230, 255}, 2, clip_x0, clip_y0, clip_x1, clip_y1);
    cv.DrawText(ex + 28, ey - 18, "+X FWD", {0, 230, 255}, 1, true);

    char hdr[160];
    std::snprintf(hdr, sizeof(hdr), "3D ISOMETRIC VOXEL SCENE | OCCUPIED: %d (SURFACE DRAWN: %d)",
                  occupied_total, drawn_voxels);
    cv.FillRect(x0 + 1, y0 + 1, pw - 2, 26, {20, 30, 42});
    cv.DrawText(x0 + 10, y0 + 9, hdr, {230, 240, 252}, 1);
}

static void WriteU32BE(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

static void AppendPngChunk(std::vector<uint8_t>& out, const char type[4],
                           const uint8_t* data, size_t len) {
    WriteU32BE(out, static_cast<uint32_t>(len));
    size_t type_pos = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0 && data) {
        out.insert(out.end(), data, data + len);
    }
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, out.data() + type_pos, static_cast<uInt>(4 + len));
    WriteU32BE(out, static_cast<uint32_t>(crc));
}

}  // namespace

Status WritePngRgb(const std::string& output_path, int width, int height,
                   const uint8_t* rgb_interleaved, int compression_level) {
    if (!rgb_interleaved || width <= 0 || height <= 0) {
        return Status::InvalidArgument("WritePngRgb: invalid dimensions or null buffer");
    }

    int zlevel = (compression_level < 0) ? Z_DEFAULT_COMPRESSION
                                         : std::max(0, std::min(9, compression_level));

    const size_t row_bytes = static_cast<size_t>(width) * 3;
    std::vector<uint8_t> raw(static_cast<size_t>(height) * (row_bytes + 1));
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * (row_bytes + 1);
        dst[0] = 0;  // PNG filter type 0 (None)
        std::memcpy(dst + 1, rgb_interleaved + static_cast<size_t>(y) * row_bytes, row_bytes);
    }

    uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(comp_bound);
    int zret = compress2(comp.data(), &comp_bound, raw.data(),
                         static_cast<uLong>(raw.size()), zlevel);
    if (zret != Z_OK) {
        return Status::InternalError("WritePngRgb: zlib compress2 failed with code " + std::to_string(zret));
    }
    comp.resize(comp_bound);

    std::vector<uint8_t> png;
    png.reserve(comp.size() + 128);
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), kSig, kSig + 8);

    std::vector<uint8_t> ihdr;
    WriteU32BE(ihdr, static_cast<uint32_t>(width));
    WriteU32BE(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // color type 2 = truecolor RGB
    ihdr.push_back(0);  // compression
    ihdr.push_back(0);  // filter
    ihdr.push_back(0);  // interlace
    AppendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());
    AppendPngChunk(png, "IDAT", comp.data(), comp.size());
    AppendPngChunk(png, "IEND", nullptr, 0);

    std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return Status::IoError("WritePngRgb: cannot open output file: " + output_path);
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (out.fail()) {
        return Status::IoError("WritePngRgb: write failed for: " + output_path);
    }
    return Status::Ok();
}

Status RenderPerceptionRgb(const VisSceneInput& scene,
                           const VisualizerOptions& opts,
                           std::vector<uint8_t>& out_rgb,
                           int& out_w, int& out_h) {
    const bool has_occ = (scene.occ_labels != nullptr && scene.occ_w > 0 && scene.occ_h > 0 && scene.occ_z > 0);
    const bool has_det = !scene.pred_boxes.empty() || !scene.gt_boxes.empty();

    if (!has_occ) {
        const int W = 1800;
        const int H = 1020;
        Canvas cv(W, H, {10, 15, 22});

        cv.FillRect(0, 0, W, 62, {18, 27, 38});
        cv.FillRect(0, 61, W, 2, {0, 180, 235});
        cv.DrawText(18, 12, opts.title, {240, 248, 255}, 2);

        char stat_line[160];
        if (opts.infer_ms > 0.0f) {
            std::snprintf(stat_line, sizeof(stat_line),
                          "GPU INFER: %.2f MS (%.1f FPS) | PURE C++ RENDERER (ZERO PYTHON)",
                          opts.infer_ms, 1000.0f / opts.infer_ms);
        } else {
            std::snprintf(stat_line, sizeof(stat_line), "PURE C++ RENDERER (ZLIB PNG, ZERO PYTHON)");
        }
        cv.DrawText(18, 38, stat_line, {135, 195, 230}, 1);

        if (opts.draw_legend) {
            int lx = 900;
            int ly = 14;
            for (int c = 0; c < 10; ++c) {
                int bx = lx + (c % 5) * 172;
                int by = ly + (c / 5) * 20;
                cv.FillRect(bx, by, 14, 12, kDetPalette[c]);
                cv.DrawText(bx + 20, by + 2, kDetNames[c], {220, 232, 245}, 1);
            }
        }

        DrawCameraMosaic(cv, scene, opts, 16, 76, 940, 444);

        const int tx0 = 16, ty0 = 532, tw = 940, th = 470;
        cv.FillRect(tx0, ty0, tw, th, {13, 19, 28});
        cv.DrawRect(tx0, ty0, tw, th, {44, 58, 76}, 1);
        cv.FillRect(tx0 + 1, ty0 + 1, tw - 2, 26, {20, 30, 42});
        cv.DrawText(tx0 + 10, ty0 + 9, "TOP 3D DETECTIONS (EGO FRAME) & CLASS SUMMARY", {230, 240, 252}, 1);

        int cls_counts[10] = {0};
        std::vector<Detection3D> filtered;
        for (const auto& b : scene.pred_boxes) {
            if (b.score >= opts.score_thresh) {
                cls_counts[std::max(0, b.label) % 10]++;
                filtered.push_back(b);
            }
        }
        std::sort(filtered.begin(), filtered.end(),
                  [](const Detection3D& a, const Detection3D& b) { return a.score > b.score; });

        for (int c = 0; c < 10; ++c) {
            int px = tx0 + 12 + (c % 5) * 184;
            int py = ty0 + 38 + (c / 5) * 24;
            cv.FillRect(px, py, 10, 12, kDetPalette[c]);
            char cb[48];
            std::snprintf(cb, sizeof(cb), "%-8s: %2d", kDetNames[c], cls_counts[c]);
            cv.DrawText(px + 16, py + 2, cb, cls_counts[c] > 0 ? RGB{235, 245, 255} : RGB{100, 118, 136}, 1);
        }

        bool has_tracks = false;
        for (const auto& b : filtered) {
            if (b.track_id >= 0) { has_tracks = true; break; }
        }
        cv.FillRect(tx0 + 10, ty0 + 92, tw - 20, 20, {22, 33, 46});
        cv.DrawText(tx0 + 18, ty0 + 98,
                    has_tracks
                        ? "TID    CLASS     SCORE     X(M)     Y(M)     Z(M)    L X W X H (M)     YAW(DEG)  SPEED(M/S)"
                        : "RANK   CLASS     SCORE     X(M)     Y(M)     Z(M)    L X W X H (M)     YAW(DEG)  SPEED(M/S)",
                    {145, 200, 235}, 1);
        const int max_rows = std::min<int>(14, static_cast<int>(filtered.size()));
        for (int i = 0; i < max_rows; ++i) {
            const auto& b = filtered[i];
            int ry = ty0 + 118 + i * 24;
            if (i % 2 == 1) cv.FillRect(tx0 + 10, ry - 3, tw - 20, 22, {16, 24, 34});
            RGB col = (b.track_id >= 0) ? InstanceColor(b.track_id + 1)
                                        : kDetPalette[std::max(0, b.label) % 10];
            cv.FillRect(tx0 + 14, ry, 6, 12, col);
            char row_buf[160];
            float speed = std::hypot(b.vx, b.vy);
            float yaw_deg = b.yaw * 57.2957795f;
            if (has_tracks) {
                char tid_buf[16];
                if (b.track_id >= 0) std::snprintf(tid_buf, sizeof(tid_buf), "#%-4d", b.track_id);
                else std::snprintf(tid_buf, sizeof(tid_buf), "-    ");
                std::snprintf(row_buf, sizeof(row_buf),
                              "%-5s  %-8s  %.3f   %+6.2f   %+6.2f   %+5.2f   %4.2f X %4.2f X %4.2f   %+6.1f     %4.1f",
                              tid_buf, kDetNames[std::max(0, b.label) % 10], b.score,
                              b.x, b.y, b.z, b.l, b.w, b.h, yaw_deg, speed);
            } else {
                std::snprintf(row_buf, sizeof(row_buf),
                              "#%-2d    %-8s  %.3f   %+6.2f   %+6.2f   %+5.2f   %4.2f X %4.2f X %4.2f   %+6.1f     %4.1f",
                              i + 1, kDetNames[std::max(0, b.label) % 10], b.score,
                              b.x, b.y, b.z, b.l, b.w, b.h, yaw_deg, speed);
            }
            cv.DrawText(tx0 + 26, ry + 2, row_buf, {220, 232, 244}, 1);
        }

        DrawBevDet3DPanel(cv, scene, opts, 972, 76, 812, 926);
        out_w = W;
        out_h = H;
        out_rgb = cv.take_buffer();
        return Status::Ok();
    }

    // Occupancy / Panoptic / Joint Det3D+OCC Dashboard: 1860 x 1060
    const int W = 1860;
    const int H = 1060;
    Canvas cv(W, H, {10, 15, 22});

    cv.FillRect(0, 0, W, 74, {18, 27, 38});
    cv.FillRect(0, 73, W, 2, has_det ? RGB{0, 195, 245} : RGB{0, 200, 175});
    cv.DrawText(18, 10, opts.title, {240, 248, 255}, 2);

    const char* mode_tag = scene.panoptic_ids ? " + PANOPTIC" : (has_det ? " + JOINT DET3D" : "");
    char stat_line[200];
    if (opts.infer_ms > 0.0f) {
        std::snprintf(stat_line, sizeof(stat_line),
                      "GPU INFER: %.2f MS (%.1f FPS) | OCC %dX%dX%d%s | ZERO-PYTHON C++",
                      opts.infer_ms, 1000.0f / opts.infer_ms,
                      scene.occ_w, scene.occ_h, scene.occ_z, mode_tag);
    } else {
        std::snprintf(stat_line, sizeof(stat_line),
                      "OCC %dX%dX%d%s | PURE C++ RENDERER (ZLIB PNG, ZERO PYTHON)",
                      scene.occ_w, scene.occ_h, scene.occ_z, mode_tag);
    }
    cv.DrawText(18, 36, stat_line, {135, 220, 205}, 1);

    if (opts.draw_legend) {
        int lx = 18;
        int ly = 54;
        for (int c = 0; c < 17; ++c) {
            int bx = lx + c * 107;
            cv.FillRect(bx, ly, 12, 11, kOccPalette[c]);
            cv.DrawText(bx + 16, ly + 2, kOccNames[c], {215, 228, 242}, 1);
        }
    }

    DrawCameraMosaic(cv, scene, opts, 16, 86, 860, 410);
    DrawBevOccPanel(cv, scene, opts, 16, 508, 860, 536);
    DrawIso3DOccPanel(cv, scene, opts, 892, 86, 952, 958);

    out_w = W;
    out_h = H;
    out_rgb = cv.take_buffer();
    return Status::Ok();
}

Status RenderPerceptionPng(const VisSceneInput& scene,
                           const VisualizerOptions& opts,
                           const std::string& output_path) {
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    TRT_RETURN_IF_ERROR(RenderPerceptionRgb(scene, opts, rgb, w, h));
    return WritePngRgb(output_path, w, h, rgb.data(), opts.png_compression_level);
}

Status LoadLidarBin(const std::string& bin_path,
                    std::vector<Point3f>& out_points,
                    const float* lidar2ego_quat_wxyz,
                    const float* lidar2ego_trans_xyz,
                    int floats_per_point) {
    if (floats_per_point < 3) {
        return Status::InvalidArgument("LoadLidarBin: floats_per_point must be >= 3");
    }
    std::ifstream in(bin_path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return Status::NotFound("LoadLidarBin: cannot open " + bin_path);
    }
    std::streamsize bytes = in.tellg();
    if (bytes <= 0) {
        return Status::IoError("LoadLidarBin: empty file " + bin_path);
    }
    in.seekg(0, std::ios::beg);
    size_t n_floats = static_cast<size_t>(bytes) / sizeof(float);
    size_t n_pts = n_floats / static_cast<size_t>(floats_per_point);
    size_t read_bytes = n_pts * static_cast<size_t>(floats_per_point) * sizeof(float);
    std::vector<float> buf(n_pts * static_cast<size_t>(floats_per_point));
    if (read_bytes > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(read_bytes));
        if (in.fail() || static_cast<size_t>(in.gcount()) != read_bytes) {
            return Status::IoError("LoadLidarBin: truncated read from " + bin_path);
        }
    }

    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float T[3] = {0, 0, 0};
    if (lidar2ego_quat_wxyz) QuatToRot3x3(lidar2ego_quat_wxyz, R);
    if (lidar2ego_trans_xyz) { T[0] = lidar2ego_trans_xyz[0]; T[1] = lidar2ego_trans_xyz[1]; T[2] = lidar2ego_trans_xyz[2]; }

    out_points.clear();
    out_points.reserve(n_pts);
    for (size_t i = 0; i < n_pts; ++i) {
        float lx = buf[i * floats_per_point + 0];
        float ly = buf[i * floats_per_point + 1];
        float lz = buf[i * floats_per_point + 2];
        Point3f p;
        p.x = R[0] * lx + R[1] * ly + R[2] * lz + T[0];
        p.y = R[3] * lx + R[4] * ly + R[5] * lz + T[1];
        p.z = R[6] * lx + R[7] * ly + R[8] * lz + T[2];
        out_points.push_back(p);
    }
    return Status::Ok();
}

Status LoadBoxesTxt(const std::string& txt_path, std::vector<Detection3D>& out_boxes) {
    std::ifstream in(txt_path);
    if (!in.is_open()) {
        return Status::NotFound("LoadBoxesTxt: cannot open " + txt_path);
    }
    out_boxes.clear();
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::vector<float> vals;
        float v = 0.0f;
        while (iss >> v) vals.push_back(v);
        if (vals.size() < 9) continue;
        Detection3D d;
        d.x = vals[0]; d.y = vals[1]; d.z = vals[2];
        d.l = vals[3]; d.w = vals[4]; d.h = vals[5];
        d.yaw = vals[6];
        if (vals.size() >= 12) {
            d.vx = vals[7]; d.vy = vals[8];
            d.score = vals[9]; d.label = static_cast<int32_t>(std::lround(vals[10]));
            d.track_id = static_cast<int32_t>(std::lround(vals[11]));
        } else if (vals.size() >= 11) {
            d.vx = vals[7]; d.vy = vals[8];
            d.score = vals[9]; d.label = static_cast<int32_t>(std::lround(vals[10]));
        } else {
            d.score = vals[7]; d.label = static_cast<int32_t>(std::lround(vals[8]));
        }
        out_boxes.push_back(d);
    }
    return Status::Ok();
}

}  // namespace trt_bev_occ
