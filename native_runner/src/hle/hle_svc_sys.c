/* SPDX-License-Identifier: AGPL-3.0-or-later */
#define _POSIX_C_SOURCE 200809L
#include "hle_services.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define HLE_AOC_MAX_INDICES   256u
#define HLE_AOC_MAX_DIR_SCAN  4096u
#define HLE_AOC_PATH_CAP      512u

static const uint64_t g_default_user_uid[2] = {
    HLE_DEFAULT_USER_UID_LO,
    HLE_DEFAULT_USER_UID_HI
};

static const HleIpcBuf *sys_nth_out_buf(const HleCmifCtx *ctx, uint32_t idx) {
    uint32_t seen = 0u;
    for (uint32_t i = 0u; i < ctx->nb; i++) {
        if (ctx->b_bufs[i].addr != 0ULL && ctx->b_bufs[i].size > 0ULL) {
            if (seen == idx) return &ctx->b_bufs[i];
            seen++;
        }
    }
    for (uint32_t i = 0u; i < ctx->nc; i++) {
        if (ctx->c_bufs[i].addr != 0ULL && ctx->c_bufs[i].size > 0ULL) {
            if (seen == idx) return &ctx->c_bufs[i];
            seen++;
        }
    }
    return NULL;
}

static const HleIpcBuf *sys_first_out_buf(const HleCmifCtx *ctx) {
    return sys_nth_out_buf(ctx, 0u);
}

static void sys_write_user_uid_list(const HleCmifCtx *ctx) {
    const HleIpcBuf *ob = sys_first_out_buf(ctx);
    if (!ob || ob->size < 16ULL) return;
    uint8_t uid_list[160];
    memset(uid_list, 0, sizeof(uid_list));
    memcpy(uid_list, g_default_user_uid, sizeof(g_default_user_uid));
    size_t n = (ob->size < sizeof(uid_list)) ? (size_t)ob->size : sizeof(uid_list);
    (void)hle_ipc_buf_write(ob, uid_list, n);
}

static void fill_calendar_from_posix(int64_t posix_sec, uint8_t out32[32]) {
    time_t t = (time_t)posix_sec;
    struct tm tm_val;
    memset(out32, 0, 32);
    if (gmtime_r(&t, &tm_val) == NULL) {
        return;
    }
    int16_t year = (int16_t)(tm_val.tm_year + 1900);
    int8_t month = (int8_t)(tm_val.tm_mon + 1);
    int8_t day = (int8_t)tm_val.tm_mday;
    int8_t hour = (int8_t)tm_val.tm_hour;
    int8_t minute = (int8_t)tm_val.tm_min;
    int8_t second = (int8_t)tm_val.tm_sec;
    uint8_t pad = 0;
    memcpy(out32 + 0, &year, 2);
    memcpy(out32 + 2, &month, 1);
    memcpy(out32 + 3, &day, 1);
    memcpy(out32 + 4, &hour, 1);
    memcpy(out32 + 5, &minute, 1);
    memcpy(out32 + 6, &second, 1);
    memcpy(out32 + 7, &pad, 1);

    uint32_t wday = (uint32_t)tm_val.tm_wday;
    uint32_t yday = (uint32_t)tm_val.tm_yday;
    int32_t is_dst = 0;
    int32_t utc_offset = 0;
    memcpy(out32 + 8, &wday, 4);
    memcpy(out32 + 12, &yday, 4);
    memcpy(out32 + 16, "UTC\0\0\0\0\0", 8);
    memcpy(out32 + 24, &is_dst, 4);
    memcpy(out32 + 28, &utc_offset, 4);
}

static int lm_read_uleb128(const uint8_t *buf, size_t end, size_t *pos, uint64_t *out) {
    uint64_t val = 0ULL;
    uint32_t shift = 0u;
    size_t p = *pos;
    while (p < end) {
        uint8_t byte = buf[p++];
        if (shift < 64u) {
            uint64_t bits = (uint64_t)(byte & 0x7Fu);
            if (shift == 63u && bits > 1ULL) {
                *pos = p;
                return 0;
            }
            val |= (bits << shift);
        }
        if ((byte & 0x80u) == 0u) {
            *pos = p;
            *out = val;
            return 1;
        }
        shift += 7u;
        if (shift >= 70u) {
            *pos = p;
            return 0;
        }
    }
    *pos = p;
    return 0;
}

static void lm_copy_sanitized(char *dst, size_t cap, const uint8_t *src, size_t len) {
    if (cap == 0u) return;
    size_t n = (len < cap - 1u) ? len : (cap - 1u);
    for (size_t i = 0u; i < n; i++) {
        uint8_t c = src[i];
        dst[i] = (c >= 0x20u && c <= 0x7Eu) ? (char)c : ' ';
    }
    dst[n] = '\0';
}

static void sys_log_lm_packet(const HleCmifCtx *ctx) {
    const HleIpcBuf *in_buf = NULL;
    if (ctx->nx > 0u && ctx->x_bufs[0].addr != 0ULL && ctx->x_bufs[0].size > 0ULL) {
        in_buf = &ctx->x_bufs[0];
    } else if (ctx->na > 0u && ctx->a_bufs[0].addr != 0ULL && ctx->a_bufs[0].size > 0ULL) {
        in_buf = &ctx->a_bufs[0];
    }
    if (!in_buf) return;

    uint8_t pkt[1024];
    size_t got = hle_ipc_buf_read(in_buf, pkt, sizeof(pkt));
    if (got <= 24u) return;

    uint64_t tid = 0ULL;
    uint32_t payload_size = 0u;
    memcpy(&tid, pkt + 8u, 8u);
    uint8_t severity = pkt[18];
    memcpy(&payload_size, pkt + 20u, 4u);

    size_t end = got;
    if (payload_size > 0u && (size_t)payload_size <= got - 24u) {
        end = 24u + (size_t)payload_size;
    }

    char msg[512] = "";
    char file[128] = "";
    char func[128] = "";
    char mod[128] = "";
    uint32_t line = 0u;
    int has_line = 0;

    size_t pos = 24u;
    while (pos < end) {
        uint64_t key = 0ULL, flen = 0ULL;
        if (!lm_read_uleb128(pkt, end, &pos, &key)) break;
        if (!lm_read_uleb128(pkt, end, &pos, &flen)) break;
        if (flen > (uint64_t)(end - pos)) break;
        const uint8_t *fdata = pkt + pos;
        pos += (size_t)flen;
        if (key == 0ULL && flen == 0ULL) break;

        if (key == 2ULL) {
            lm_copy_sanitized(msg, sizeof(msg), fdata, (size_t)flen);
        } else if (key == 3ULL) {
            if (flen >= 4u) {
                memcpy(&line, fdata, 4u);
                has_line = 1;
            }
        } else if (key == 4ULL) {
            lm_copy_sanitized(file, sizeof(file), fdata, (size_t)flen);
        } else if (key == 5ULL) {
            lm_copy_sanitized(func, sizeof(func), fdata, (size_t)flen);
        } else if (key == 6ULL) {
            lm_copy_sanitized(mod, sizeof(mod), fdata, (size_t)flen);
        }
    }

    fprintf(stderr, "[LM] sev=%u tid=0x%llx", (unsigned)severity, (unsigned long long)tid);
    if (mod[0] != '\0') fprintf(stderr, " mod=%s", mod);
    if (file[0] != '\0') {
        if (has_line) fprintf(stderr, " %s:%u", file, (unsigned)line);
        else fprintf(stderr, " %s", file);
    } else if (has_line) {
        fprintf(stderr, " line=%u", (unsigned)line);
    }
    if (func[0] != '\0') fprintf(stderr, " %s()", func);
    if (msg[0] != '\0') fprintf(stderr, ": %s", msg);
    fputc('\n', stderr);
    fflush(stderr);
}

/*
 * Supported DLC entry names inside RECOMPDECK_DLC_DIR (or <RECOMPDECK_DATA_DIR>/dlc):
 *   - Decimal index: "1", "2", "0003"
 *   - Hex index: "0x1", "0x0A"
 *   - Title-prefixed: "<title_id>_dlc_<idx>" (e.g. "01007EF00011E000_dlc_1" or "..._dlc_0x2")
 */
static int aoc_parse_uint_token(const char *s, int32_t *out_idx) {
    if (!s || s[0] == '\0' || !out_idx) return 0;
    if (s[0] == '+' || s[0] == '-' || isspace((unsigned char)s[0])) return 0;
    int base = 10;
    const char *p = s;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        base = 16;
        p += 2;
        if (p[0] == '\0' || !isxdigit((unsigned char)p[0])) return 0;
    } else if (!isdigit((unsigned char)p[0])) {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long val = strtoul(p, &end, base);
    if (errno != 0 || end == p || *end != '\0' || val > 0x7FFFFFFFUL) {
        return 0;
    }
    *out_idx = (int32_t)val;
    return 1;
}

static int aoc_parse_dlc_index(const char *name, int32_t *out_idx) {
    if (!name || name[0] == '\0' || strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return 0;
    }
    if (aoc_parse_uint_token(name, out_idx)) {
        return 1;
    }
    for (const char *p = name + 1; *p != '\0'; p++) {
        if (p[0] == '_' &&
            (p[1] == 'd' || p[1] == 'D') &&
            (p[2] == 'l' || p[2] == 'L') &&
            (p[3] == 'c' || p[3] == 'C') &&
            p[4] == '_') {
            if (aoc_parse_uint_token(p + 5, out_idx)) {
                return 1;
            }
        }
    }
    return 0;
}

static int aoc_cmp_i32(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va > vb) - (va < vb);
}

static int aoc_resolve_dlc_dir(char *out, size_t cap) {
    if (!out || cap == 0u) return 0;
    const char *dlc_dir = getenv("RECOMPDECK_DLC_DIR");
    if (dlc_dir && dlc_dir[0] != '\0') {
        int n = snprintf(out, cap, "%s", dlc_dir);
        return (n > 0 && (size_t)n < cap) ? 1 : 0;
    }
    const char *data_dir = getenv("RECOMPDECK_DATA_DIR");
    if (data_dir && data_dir[0] != '\0') {
        int n = snprintf(out, cap, "%s/dlc", data_dir);
        return (n > 0 && (size_t)n < cap) ? 1 : 0;
    }
    return 0;
}

static uint32_t aoc_scan_dlc_indices(int32_t *out_indices, uint32_t max_out) {
    char dlc_dir[HLE_AOC_PATH_CAP];
    if (!aoc_resolve_dlc_dir(dlc_dir, sizeof(dlc_dir))) {
        return 0u;
    }
    DIR *d = opendir(dlc_dir);
    if (!d) {
        return 0u;
    }
    int32_t tmp[HLE_AOC_MAX_INDICES];
    uint32_t count = 0u;
    uint32_t scanned = 0u;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && scanned < HLE_AOC_MAX_DIR_SCAN) {
        scanned++;
        int32_t idx = 0;
        if (!aoc_parse_dlc_index(ent->d_name, &idx)) {
            continue;
        }
        int dup = 0;
        for (uint32_t i = 0u; i < count; i++) {
            if (tmp[i] == idx) {
                dup = 1;
                break;
            }
        }
        if (!dup && count < HLE_AOC_MAX_INDICES) {
            tmp[count++] = idx;
        }
    }
    closedir(d);
    if (count > 1u) {
        qsort(tmp, count, sizeof(tmp[0]), aoc_cmp_i32);
    }
    uint32_t copy_n = (out_indices && max_out > 0u) ? ((count < max_out) ? count : max_out) : 0u;
    for (uint32_t i = 0u; i < copy_n; i++) {
        out_indices[i] = tmp[i];
    }
    return count;
}

static uint64_t aoc_resolve_base_id(void) {
    const char *env_base = getenv("RECOMPDECK_DLC_BASE_ID");
    if (env_base && env_base[0] != '\0') {
        errno = 0;
        char *end = NULL;
        unsigned long long v = strtoull(env_base, &end, 0);
        if (errno == 0 && end != env_base && *end == '\0' && v != 0ULL) {
            return (uint64_t)v;
        }
    }
    const char *env_tid = getenv("RECOMPDECK_TITLE_ID");
    if (env_tid && env_tid[0] != '\0') {
        errno = 0;
        char *end = NULL;
        unsigned long long tid = strtoull(env_tid, &end, 16);
        if (errno == 0 && end != env_tid && *end == '\0' && tid != 0ULL) {
            return ((uint64_t)tid & ~0xFFFULL) + 0x1000ULL;
        }
    }
    return 0x0100000000002000ULL;
}

/* System CMIF services (apm, time, aoc, pctl, set, acc, lm, nifm, pl, nfp, psc). */
int hle_svc_sys_dispatch(HleCmifCtx *ctx) {
    uint32_t handle = ctx->handle;
    uint32_t cmd_id = ctx->cmd_id;
    uint8_t *payload = ctx->payload;

    if (handle == HLE_HANDLE_APM) {
        if (cmd_id == 0u) *ctx->out_handle = HLE_HANDLE_APM_SESSION;
        return 1;
    }

    if (handle == HLE_HANDLE_APM_SESSION) {
        if (cmd_id == 1u) {
            uint32_t cfg = 0x00020003u;
            memcpy(payload, &cfg, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_TIME) {
        if (cmd_id == 0u || cmd_id == 1u || cmd_id == 4u || cmd_id == 5u) {
            *ctx->out_handle = HLE_HANDLE_TIME_CLOCK;
        } else if (cmd_id == 2u) {
            *ctx->out_handle = HLE_HANDLE_TIME_STEADY;
        } else if (cmd_id == 3u) {
            *ctx->out_handle = HLE_HANDLE_TIME_TZ;
        } else if (cmd_id == 20u) {
            *ctx->out_copy_handle = HLE_HANDLE_TIME_SHM;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_TIME_STEADY) {
        if (cmd_id == 0u) {
            struct timespec mts;
            int64_t secs = 3600LL;
            if (clock_gettime(CLOCK_MONOTONIC, &mts) == 0) {
                secs += (int64_t)mts.tv_sec;
            }
            memcpy(payload + 0, &secs, 8);
            memcpy(payload + 8, hle_internal_time_source_uuid(), 16);
            *ctx->payload_sz = 24u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_TIME_CLOCK) {
        time_t t = time(NULL);
        int64_t now = (t < 0) ? 1700000000LL : (int64_t)t;
        if (cmd_id == 0u) {
            memcpy(payload, &now, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 2u) {
            int64_t offset = now - 3600LL;
            int64_t tp = 3600LL;
            memcpy(payload + 0, &offset, 8);
            memcpy(payload + 8, &tp, 8);
            memcpy(payload + 16, hle_internal_time_source_uuid(), 16);
            *ctx->payload_sz = 32u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_TIME_TZ) {
        if (cmd_id == 0u) {
            memcpy(payload, "UTC", 3);
            *ctx->payload_sz = 36u;
        } else if (cmd_id == 2u) {
            int32_t cnt = 1;
            memcpy(payload, &cnt, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 5u) {
            *ctx->payload_sz = 16u;
        } else if (cmd_id == 6u) {
            int64_t updated = 3600LL;
            memcpy(payload + 0, "UTC", 3);
            memcpy(payload + 40, &updated, 8);
            memcpy(payload + 48, hle_internal_time_source_uuid(), 16);
            *ctx->payload_sz = 64u;
        } else if (cmd_id == 101u) {
            int64_t posix = 1700000000LL;
            if (ctx->off + 24u <= ctx->raw_end && ctx->off + 24u <= ctx->tls_len) {
                memcpy(&posix, ctx->tls_buf + ctx->off + 16u, 8);
            }
            fill_calendar_from_posix(posix, payload);
            *ctx->payload_sz = 32u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_AOC) {
        if (cmd_id == 0u || cmd_id == 2u) {
            /* CountAddOnContentByCurrentProcess / CountAddOnContent */
            int32_t count = (int32_t)aoc_scan_dlc_indices(NULL, 0u);
            memcpy(payload, &count, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 1u || cmd_id == 3u) {
            /* ListAddOnContentByCurrentProcess / ListAddOnContent(u32 offset, u32 count) */
            uint32_t offset = 0u;
            uint32_t req_count = 0u;
            if (ctx->off + 24u <= ctx->raw_end && ctx->off + 24u <= ctx->tls_len) {
                memcpy(&offset, ctx->tls_buf + ctx->off + 16u, 4);
                memcpy(&req_count, ctx->tls_buf + ctx->off + 20u, 4);
            }
            int32_t indices[HLE_AOC_MAX_INDICES];
            uint32_t total = aoc_scan_dlc_indices(indices, HLE_AOC_MAX_INDICES);
            const HleIpcBuf *ob = sys_first_out_buf(ctx);
            uint32_t buf_cap = (ob && ob->size >= 4ULL)
                ? (uint32_t)((ob->size / 4ULL) > HLE_AOC_MAX_INDICES ? HLE_AOC_MAX_INDICES : (ob->size / 4ULL))
                : 0u;
            uint32_t written = 0u;
            if (offset < total && req_count > 0u && buf_cap > 0u) {
                uint32_t avail = total - offset;
                written = (avail < req_count) ? avail : req_count;
                if (written > buf_cap) written = buf_cap;
                (void)hle_ipc_buf_write(ob, &indices[offset], (size_t)written * sizeof(int32_t));
            }
            memcpy(payload, &written, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 4u || cmd_id == 5u) {
            /* GetAddOnContentBaseIdByCurrentProcess / GetAddOnContentBaseId */
            uint64_t base_id = aoc_resolve_base_id();
            memcpy(payload, &base_id, 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 8u || cmd_id == 10u) {
            *ctx->out_copy_handle = HLE_HANDLE_AOC_EVENT;
        } else if (cmd_id == 9u) {
            uint64_t ok = 0ULL;
            memcpy(payload, &ok, 8);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_PCTL) {
        if (cmd_id == 0u || cmd_id == 1u) {
            *ctx->out_handle = HLE_HANDLE_PCTL_SVC;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_PCTL_SVC) {
        if (cmd_id == 1207u || cmd_id == 1432u || cmd_id == 1457u || cmd_id == 1473u) {
            *ctx->out_copy_handle = HLE_HANDLE_PCTL_EVENT;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_SET || handle == HLE_HANDLE_SET_SYS) {
        if (cmd_id == 0u) {
            memcpy(payload, "en-US\0\0\0", 8);
            *ctx->payload_sz = 8u;
        } else if (cmd_id == 1u) {
            int32_t cnt = 1;
            memcpy(payload, &cnt, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 4u) {
            int32_t reg = 1;
            memcpy(payload, &reg, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_ACC) {
        if (cmd_id == 0u) {
            int32_t count = 1;
            memcpy(payload, &count, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 1u || cmd_id == 50u) {
            uint8_t yes = 1u;
            memcpy(payload, &yes, 1);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 2u || cmd_id == 3u) {
            sys_write_user_uid_list(ctx);
        } else if (cmd_id == 4u || cmd_id == 51u || cmd_id == 52u) {
            memcpy(payload, g_default_user_uid, 16);
            *ctx->payload_sz = 16u;
            if (cmd_id == 4u) {
                sys_write_user_uid_list(ctx);
            }
        } else if (cmd_id == 5u) {
            *ctx->out_handle = HLE_HANDLE_ACC_PROFILE;
        } else if (cmd_id == 101u || cmd_id == 130u) {
            *ctx->out_handle = HLE_HANDLE_ACC_BAAS;
        } else if (cmd_id == 150u) {
            uint8_t locked = 0u;
            memcpy(payload, &locked, 1);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_ACC_PROFILE) {
        if (cmd_id == 0u || cmd_id == 1u) {
            uint64_t ts = 0ULL;
            memcpy(payload + 0, g_default_user_uid, 16);
            memcpy(payload + 16, &ts, 8);
            memcpy(payload + 24, "Player", 6);
            *ctx->payload_sz = 56u;
        } else if (cmd_id == 10u) {
            uint32_t img_sz = 0u;
            memcpy(payload, &img_sz, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_ACC_BAAS) {
        return 1;
    }

    if (handle == HLE_HANDLE_LM) {
        if (cmd_id == 0u) *ctx->out_handle = HLE_HANDLE_LM_LOGGER;
        return 1;
    }

    if (handle == HLE_HANDLE_LM_LOGGER) {
        if (cmd_id == 0u) {
            sys_log_lm_packet(ctx);
        }
        return 1;
    }

    if (handle == HLE_HANDLE_NIFM) {
        if (cmd_id == 4u || cmd_id == 5u) *ctx->out_handle = HLE_HANDLE_NIFM_REQ;
        return 1;
    }

    if (handle == HLE_HANDLE_PL) {
        if (cmd_id == 0u) {
            /* RequestLoad */
            return 1;
        } else if (cmd_id == 1u) {
            /* GetLoadState -> 1 (Loaded) */
            uint32_t state = 1u;
            memcpy(payload, &state, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 2u) {
            /* GetSize */
            uint32_t sz = hle_pl_get_font_size();
            memcpy(payload, &sz, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 3u) {
            /* GetSharedMemoryAddressOffset */
            uint32_t offset = 0u;
            memcpy(payload, &offset, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 4u) {
            /* GetSharedMemoryNativeHandle */
            *ctx->out_copy_handle = HLE_HANDLE_PL_SHM;
        } else if (cmd_id == 5u) {
            /* GetSharedFontInOrderOfPriority */
            uint8_t loaded = 1u;
            uint32_t count = 1u;
            uint32_t font_code = 0u;
            uint32_t font_offset = 0u;
            uint32_t font_size = hle_pl_get_font_size();
            const HleIpcBuf *b_types = sys_nth_out_buf(ctx, 0u);
            const HleIpcBuf *b_offsets = sys_nth_out_buf(ctx, 1u);
            const HleIpcBuf *b_sizes = sys_nth_out_buf(ctx, 2u);
            if (b_types) (void)hle_ipc_buf_write(b_types, &font_code, sizeof(font_code));
            if (b_offsets) (void)hle_ipc_buf_write(b_offsets, &font_offset, sizeof(font_offset));
            if (b_sizes) (void)hle_ipc_buf_write(b_sizes, &font_size, sizeof(font_size));
            memcpy(payload + 0, &loaded, 1);
            memcpy(payload + 4, &count, 4);
            *ctx->payload_sz = 8u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_NFP) {
        if (cmd_id == 0u) {
            /* CreateUserInterface */
            *ctx->out_handle = HLE_HANDLE_NFP_USER;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_NFP_USER) {
        if (cmd_id == 0u || cmd_id == 1u) {
            /* Initialize / Finalize */
            return 1;
        } else if (cmd_id == 2u) {
            /* ListDevices -> 0 devices */
            uint32_t count = 0u;
            memcpy(payload, &count, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 17u || cmd_id == 18u || cmd_id == 23u) {
            /* AttachActivateEvent / AttachDeactivateEvent / AttachAvailabilityChangeEvent */
            *ctx->out_copy_handle = HLE_HANDLE_NFP_EVENT;
        } else if (cmd_id == 19u) {
            /* GetState -> 1 (Initialized) */
            uint32_t state = 1u;
            memcpy(payload, &state, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 20u) {
            /* GetDeviceState -> 5 (Unavailable) */
            uint32_t dev_state = 5u;
            memcpy(payload, &dev_state, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 21u) {
            /* GetNpadId */
            uint32_t npad_id = 0u;
            memcpy(payload, &npad_id, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 22u) {
            /* GetApplicationAreaSize */
            uint32_t area_sz = 0u;
            memcpy(payload, &area_sz, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_MM) {
        if (cmd_id == 0u || cmd_id == 4u) {
            uint32_t req_id = 1u;
            memcpy(payload, &req_id, 4);
            *ctx->payload_sz = 4u;
        } else if (cmd_id == 3u || cmd_id == 7u) {
            uint32_t clk = 0u;
            memcpy(payload, &clk, 4);
            *ctx->payload_sz = 4u;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_ECTX) {
        if (cmd_id == 0u) {
            /* CreateContextRegistrar -> IContextRegistrar session */
            *ctx->out_handle = HLE_HANDLE_ECTX_REG;
        }
        return 1;
    }

    if (handle == HLE_HANDLE_ECTX_REG) {
        /* Context registration / update commands succeed silently */
        return 1;
    }

    if (handle == HLE_HANDLE_STUB_SVC) {
        return 1;
    }

    if (handle == HLE_HANDLE_PSC) {
        return 1;
    }

    return 0;
}
