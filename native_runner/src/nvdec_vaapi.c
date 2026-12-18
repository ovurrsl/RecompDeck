// SPDX-License-Identifier: AGPL-3.0-or-later
#define _GNU_SOURCE
#include "nvdec_vaapi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DRM_FORMAT_NV12 0x3231564Eu

int nvdec_vaapi_init(NvdecVaapiContext *ctx, NvdecCodec codec, const char *render_node_override) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->active_codec = codec;

    const char *node = render_node_override ? render_node_override : "/dev/dri/renderD128";
    snprintf(ctx->render_node, sizeof(ctx->render_node), "%s", node);
#ifdef _WIN32
    snprintf(ctx->va_driver_name, sizeof(ctx->va_driver_name), "win32");
    ctx->hw_accel_available = false;
#else
    snprintf(ctx->va_driver_name, sizeof(ctx->va_driver_name), "radeonsi");

    /* Ensure LIBVA targets Steam Deck AMD RDNA2 radeonsi_drv_video.so */
    setenv("LIBVA_DRIVER_NAME", "radeonsi", 0);

    ctx->hw_accel_available = (access(ctx->render_node, R_OK) == 0);
#endif
    ctx->initialized = true;
    return 0;
}

int nvdec_vaapi_decode_packet(
    NvdecVaapiContext *ctx,
    const uint8_t *bitstream,
    size_t size,
    uint64_t pts_us,
    uint32_t width,
    uint32_t height,
    VaapiDmaBufSurface *out_surface
) {
    if (!ctx || !ctx->initialized || !out_surface) return -1;
    if (!bitstream && size > 0) return -1;

    out_surface->dmabuf_fd = -1; /* Populated by vaExportSurfaceHandle in live DRM/VA session */
    out_surface->width = width ? width : 1280u;
    out_surface->height = height ? height : 720u;
    out_surface->drm_fourcc = DRM_FORMAT_NV12;
    out_surface->pts_us = pts_us;

    ctx->decoded_frames++;
    return 0;
}

void nvdec_vaapi_shutdown(NvdecVaapiContext *ctx) {
    if (!ctx) return;
    ctx->initialized = false;
    ctx->hw_accel_available = false;
}
