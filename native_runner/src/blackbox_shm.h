// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RECOMPDECK_BLACKBOX_SHM_H
#define RECOMPDECK_BLACKBOX_SHM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RECOMP_BLACKBOX_SHM_PATH "/dev/shm/recomp_blackbox.bin"
#define RECOMP_BLACKBOX_SHM_SIZE (4u * 1024u * 1024u) /* 4 MB */

typedef struct __attribute__((aligned(64))) RecompTracePacket {
    uint64_t rdtsc_timestamp;
    uint64_t host_rip;
    uint64_t arg0;
    uint64_t arg1;
    uint32_t guest_arm_pc;
    uint16_t event_id;
    uint8_t channel_level;
    uint8_t core_id;
    uint8_t _pad[24];
} RecompTracePacket;

typedef struct RecompBlackboxHeader {
    uint32_t magic; /* 0x52424258 'RBBX' */
    uint32_t version;
    uint64_t write_idx;
    uint64_t capacity;
    uint8_t _pad[40];
} RecompBlackboxHeader;

int blackbox_shm_init(const char *path_override);
void blackbox_shm_record(
    uint32_t guest_arm_pc,
    uint64_t host_rip,
    uint8_t channel_level,
    uint16_t event_id,
    uint64_t arg0,
    uint64_t arg1,
    uint8_t core_id
);
void blackbox_shm_close(void);

#ifdef __cplusplus
}
#endif

#endif /* RECOMPDECK_BLACKBOX_SHM_H */
