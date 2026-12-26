#pragma once

#include <cstdint>

#if defined(__has_include)
#  if __has_include(<nvtx3/nvToolsExt.h>)
#    include <nvtx3/nvToolsExt.h>
#    define TRT_BEV_OCC_HAVE_NVTX3 1
#  endif
#endif

namespace trt_bev_occ {

class ScopedNvtxRange {
public:
    explicit ScopedNvtxRange(const char* name, uint32_t argb = 0xFF2B7CE9u) noexcept {
#ifdef TRT_BEV_OCC_HAVE_NVTX3
        nvtxEventAttributes_t attr{};
        attr.version = NVTX_VERSION;
        attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        attr.colorType = NVTX_COLOR_ARGB;
        attr.color = argb;
        attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
        attr.message.ascii = name;
        nvtxRangePushEx(&attr);
#else
        (void)name;
        (void)argb;
#endif
    }

    ~ScopedNvtxRange() noexcept {
#ifdef TRT_BEV_OCC_HAVE_NVTX3
        nvtxRangePop();
#endif
    }

    ScopedNvtxRange(const ScopedNvtxRange&) = delete;
    ScopedNvtxRange& operator=(const ScopedNvtxRange&) = delete;
};

}  // namespace trt_bev_occ

#define TRT_NVTX_CONCAT_INNER(a, b) a##b
#define TRT_NVTX_CONCAT(a, b) TRT_NVTX_CONCAT_INNER(a, b)
#define TRT_NVTX_SCOPE(name) ::trt_bev_occ::ScopedNvtxRange TRT_NVTX_CONCAT(_nvtx_scope_, __LINE__)(name)
#define TRT_NVTX_SCOPE_COLOR(name, argb) \
    ::trt_bev_occ::ScopedNvtxRange TRT_NVTX_CONCAT(_nvtx_scope_, __LINE__)(name, argb)
