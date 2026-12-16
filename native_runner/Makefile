CC ?= gcc
CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -fPIC -pthread -Iinclude -Ideck_hw -Igpu_edenvk -Isrc
LDFLAGS := -ldl -pthread

SRCS := \
	src/main.c \
	src/blackbox_shm.c \
	src/dual_unwinder.c \
	src/atomic_save.c \
	src/open_sysdata.c \
	src/nvdec_vaapi.c \
	src/uma_memory.c \
	src/hle_kernel.c \
	gpu_edenvk/gpu_edenvk.c \
	deck_hw/lra_haptics.c \
	deck_hw/dock_monitor.c \
	deck_hw/deck_input.c \
	deck_hw/virtual_clock.c \
	deck_hw/swkbd_osk.c

HDRS := \
	include/recomp_host_api.h \
	src/blackbox_shm.h \
	src/dual_unwinder.h \
	src/atomic_save.h \
	src/open_sysdata.h \
	src/nvdec_vaapi.h \
	src/uma_memory.h \
	src/hle_kernel.h \
	gpu_edenvk/gpu_edenvk.h \
	deck_hw/lra_haptics.h \
	deck_hw/dock_monitor.h \
	deck_hw/deck_input.h \
	deck_hw/virtual_clock.h \
	deck_hw/swkbd_osk.h

all: deck-recomp-runner

deck-recomp-runner: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $@ $(LDFLAGS)

clean:
	rm -f deck-recomp-runner

.PHONY: all clean
