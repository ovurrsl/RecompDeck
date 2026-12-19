CC ?= gcc
CXX ?= g++
OBJ_DIR := build_obj
CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -fPIC -pthread -Iinclude -Ideck_hw -Igpu_edenvk -Isrc -isystem third_party -DVK_NO_PROTOTYPES
THIRD_PARTY_CFLAGS := -std=c99 -O3 -fPIC -Ithird_party -DVK_NO_PROTOTYPES
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -pthread -Iinclude -Ideck_hw -Igpu_edenvk -Isrc -isystem third_party -isystem third_party/vma -isystem third_party/sirit/include -isystem third_party/sirit/externals/SPIRV-Headers/include -isystem third_party/eden_common -isystem third_party/fmt -isystem third_party/boost -isystem third_party/xbyak -DFMT_HEADER_ONLY -DVK_NO_PROTOTYPES
THIRD_PARTY_CXXFLAGS := -std=c++20 -O3 -fPIC -DFMT_HEADER_ONLY -Ithird_party/sirit/include -Ithird_party/sirit/src -Ithird_party/sirit/externals/SPIRV-Headers/include -isystem third_party/eden_common -isystem third_party/fmt -isystem third_party/boost -Ithird_party
# -fbracket-depth is clang-only; GCC rejects it.
ifneq (,$(findstring clang,$(shell $(CXX) --version 2>/dev/null)))
THIRD_PARTY_CXXFLAGS += -fbracket-depth=1024
endif
LDFLAGS := -Wl,-s -ldl -pthread -lm

SRCS := \
	src/main.c \
	src/blackbox_shm.c \
	src/dual_unwinder.c \
	src/atomic_save.c \
	src/open_sysdata.c \
	src/nvdec_vaapi.c \
	src/uma_memory.c \
	src/hle_kernel.c \
	src/hle/hle_mem.c \
	src/hle/hle_svc_am.c \
	src/hle/hle_svc_fs.c \
	src/hle/hle_svc_sys.c \
	src/hle/hle_svc_vi.c \
	src/hle/hle_svc_nvdrv.c \
	src/hle/hle_svc_media.c \
	gpu_edenvk/gpu_edenvk.c \
	deck_hw/lra_haptics.c \
	deck_hw/dock_monitor.c \
	deck_hw/deck_input.c \
	deck_hw/deck_audio_out.c \
	deck_hw/virtual_clock.c \
	deck_hw/swkbd_osk.c

THIRD_PARTY_CSRCS := \
	third_party/volk/volk.c \
	third_party/miniaudio/miniaudio_impl.c

CXXSRCS := \
	gpu_edenvk/edenvk_vma_sirit.cpp \
	gpu_edenvk/edenvk_maxwell_recomp.cpp \
	gpu_edenvk/edenvk_maxwell_gpu.cpp

THIRD_PARTY_CXXSRCS := \
	third_party/sirit/src/sirit.cpp \
	third_party/sirit/src/stream.cpp \
	third_party/sirit/src/instructions/annotation.cpp \
	third_party/sirit/src/instructions/arithmetic.cpp \
	third_party/sirit/src/instructions/atomic.cpp \
	third_party/sirit/src/instructions/barrier.cpp \
	third_party/sirit/src/instructions/bit.cpp \
	third_party/sirit/src/instructions/constant.cpp \
	third_party/sirit/src/instructions/conversion.cpp \
	third_party/sirit/src/instructions/debug.cpp \
	third_party/sirit/src/instructions/derivatives.cpp \
	third_party/sirit/src/instructions/extension.cpp \
	third_party/sirit/src/instructions/flow.cpp \
	third_party/sirit/src/instructions/function.cpp \
	third_party/sirit/src/instructions/group.cpp \
	third_party/sirit/src/instructions/image.cpp \
	third_party/sirit/src/instructions/logical.cpp \
	third_party/sirit/src/instructions/memory.cpp \
	third_party/sirit/src/instructions/misc.cpp \
	third_party/sirit/src/instructions/type.cpp \
	$(wildcard third_party/shader_recompiler/backend/spirv/*.cpp third_party/shader_recompiler/frontend/ir/*.cpp third_party/shader_recompiler/frontend/maxwell/*.cpp third_party/shader_recompiler/frontend/maxwell/translate/*.cpp third_party/shader_recompiler/frontend/maxwell/translate/impl/*.cpp third_party/shader_recompiler/ir_opt/*.cpp)

HDRS := \
	include/recomp_host_api.h \
	src/blackbox_shm.h \
	src/dual_unwinder.h \
	src/atomic_save.h \
	src/open_sysdata.h \
	src/nvdec_vaapi.h \
	src/uma_memory.h \
	src/hle_kernel.h \
	src/hle/hle_services.h \
	gpu_edenvk/gpu_edenvk.h \
	gpu_edenvk/edenvk_vma_sirit.h \
	gpu_edenvk/edenvk_maxwell_recomp.h \
	gpu_edenvk/edenvk_maxwell_gpu.h \
	deck_hw/lra_haptics.h \
	deck_hw/dock_monitor.h \
	deck_hw/deck_input.h \
	deck_hw/deck_audio_out.h \
	deck_hw/virtual_clock.h \
	deck_hw/swkbd_osk.h \
	deck_hw/deck_kbm_map.h

C_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(SRCS))
TP_C_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(THIRD_PARTY_CSRCS))
CXX_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(CXXSRCS))
TP_CXX_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(THIRD_PARTY_CXXSRCS))
ALL_OBJS := $(C_OBJS) $(TP_C_OBJS) $(CXX_OBJS) $(TP_CXX_OBJS)

all: deck-recomp-runner

$(OBJ_DIR)/%.o: %.c $(HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/third_party/%.o: third_party/%.c
	@mkdir -p $(dir $@)
	$(CC) $(THIRD_PARTY_CFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: %.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/third_party/%.o: third_party/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(THIRD_PARTY_CXXFLAGS) -c $< -o $@

deck-recomp-runner: $(ALL_OBJS)
	$(CXX) $(ALL_OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf deck-recomp-runner $(OBJ_DIR)

.PHONY: all clean
