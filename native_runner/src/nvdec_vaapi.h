// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_NVDEC_VAAPI_H
#define RECOMPDECK_NVDEC_VAAPI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NvdecCodec {
    NVDEC_CODEC_H264 = 0,
    NVDEC_CODEC_VP8  = 1,
    NVDEC_CODEC_VP9  = 2,
    NVDEC_CODEC_AV1  = 3
} NvdecCodec;

typedef struct VaapiDmaBufSurface {
    int dmabuf_fd;
    uint32_t width;
    uint32_t height;
    uint32_t drm_fourcc; /* NV12 = 0x3231564E */
    uint64_t pts_us;
} VaapiDmaBufSurface;

typedef struct NvdecVaapiContext {
    bool initialized;
    bool hw_accel_available;
    NvdecCodec active_codec;
    char render_node[64];
    char va_driver_name[32];
    uint64_t decoded_frames;
} NvdecVaapiContext;

int nvdec_vaapi_init(NvdecVaapiContext *ctx, NvdecCodec codec, const char *render_node_override);
int nvdec_vaapi_decode_packet(
    NvdecVaapiContext *ctx,
    const uint8_t *bitstream,
    size_t size,
    uint64_t pts_us,
    uint32_t width,
    uint32_t height,
    VaapiDmaBufSurface *out_surface
);
void nvdec_vaapi_shutdown(NvdecVaapiContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_NVDEC_VAAPI_H */
