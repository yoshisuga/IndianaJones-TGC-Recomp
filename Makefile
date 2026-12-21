# Indiana Jones and the Great Circle on Recomp-Framework (framework/, target win64): a 64-bit Windows game recompiled to native arm64 macOS.
#   make gen           translate orig.exe -> gen/*.c
#   make -j8 build     build build/boot
#   make package       build/IndianaJonesandtheGreatCircle.app
#   make runtime       compile the framework's runtime and src/ without the game (a quick check)
FW        = framework
BUILD     = build
# orig.exe is a link to the player's TheGreatCircle.exe, which is wrapped in SteamStub 3.1 (no encryption), as
# DOOMTheDarkAges.exe is. What is translated and loaded is a copy that starts at the game's own entry point
# (tools/steamstub.py); the app carries it as rt_game.image.
ORIG_EXE  = orig.exe
GAME_EXE  = $(BUILD)/TheGreatCircle.exe
APP_NAME  = IndianaJonesandtheGreatCircle
APP_DISPLAY = Indiana Jones and the Great Circle
BUNDLE_ID = com.nightsight.indianajones-tgc-recomp
GAME_SRC  = src/game.c
NATIVE    = native.txt
PATCHES   = patches.txt
# the game's DLLs that are translated with it: written by `recomp modules`
# Motor (id Tech 7) as built for this game is compiled for AVX2: its ordinary code is VEX-encoded
RECOMP_AVX = 1
# store only the registers something reads at calls and returns
RECOMP_LIVE_REGS = 1
# branch targets the scans took for function starts (not_functions.txt)
NOT_FUNCTIONS = not_functions.txt
-include modules.mk
MODULE_EXE = $(ORIG_EXE)
# the native Metal renderer, force-loaded so its strong I_vulkan_1_dll_* entries replace the translator's stubs.
# It starts from DOOM-The-Dark-Ages-Recomp's (MIT): its Vulkan-level natives work for any id Tech game; its engine-level
# hooks (rn_frame.m, rn_image_native.m, rn_upload.m, rn_descriptor.m's set_write, rn_streamline.m, rn_console.c) name
# Dark Ages addresses and stay unused until native.txt / patches.txt point Indy's own functions at them.
EXTRA_LIBS_FORCE += $(BUILD)/librender.a
# The renderer is Metal 4 only (rn_mtl.h), which needs macOS 26.
MACOS_MIN = 26.0
include $(FW)/win64/win64.mk
LDFLAGS += -mmacosx-version-min=$(MACOS_MIN) -framework CoreImage -framework ImageIO -framework MetalFX

# ---- no Vulkan at all: the framework's loader bridge (runtime/vulkan.c) is left out; every vulkan-1.dll entry is
# src/render's (a native, or a trap that logs the command and its call site) ----
FW_RT_C := $(filter-out vulkan.c,$(FW_RT_C))
RT_OBJ  := $(filter-out $(BUILD)/fw/vulkan.o,$(RT_OBJ))
APP_FLAGS += --no-vulkan --min-macos $(MACOS_MIN)

# ---- the native Metal renderer (src/render): Objective-C and C, one static library ----
RENDER_SRC = $(wildcard src/render/*.m) $(wildcard src/render/*.c)
RENDER_OBJ = $(patsubst %,$(BUILD)/render/%.o,$(notdir $(RENDER_SRC)))
RENDER_HDR = $(wildcard src/render/*.h) $(FW_HDR)
RENDER_CFLAGS = $(CFLAGS) -O2 -Isrc/render -Wall -Wno-unused-function -Wno-unused-variable \
                -Wno-unused-but-set-variable -Werror=implicit-function-declaration
$(BUILD)/render/%.m.o: src/render/%.m $(RENDER_HDR)
	@mkdir -p $(dir $@)
	$(CC) $(RENDER_CFLAGS) -fobjc-arc -c $< -o $@
$(BUILD)/render/%.c.o: src/render/%.c $(RENDER_HDR)
	@mkdir -p $(dir $@)
	$(CC) $(RENDER_CFLAGS) -c $< -o $@
$(BUILD)/librender.a: $(RENDER_OBJ)
	rm -f $@; ar rcs $@ $^
render: $(BUILD)/librender.a
.PHONY: render

# ---- shaders: the game's SPIR-V (a capture run: RT_RN_SHADER_CAPTURE=<folder>) -> MSL through SPIRV-Cross ->
# build/shaders/doom.metallib + manifest.txt (tools/shaders.py, from DOOM-The-Dark-Ages-Recomp). The app also carries
# the tools and SPIRV-Cross, for a shader the engine creates that the library does not have (rn_pipeline.m,
# rn_shader_late).
SPIRV_DIR ?= $(HOME)/Library/Caches/IndianaJonesTGC-recomp/spirv
SPIRV_CROSS ?= $(or $(shell command -v spirv-cross),$(lastword $(sort $(wildcard $(HOME)/VulkanSDK/*/macOS/bin/spirv-cross))))
shaders:
	python3 -I tools/shaders.py "$(SPIRV_DIR)" "$(BUILD)/shaders" --spirv-cross "$(SPIRV_CROSS)"
.PHONY: shaders
$(BUILD)/shadertools: tools/shaders.py tools/rt_shaders.py tools/rt_glue.py tools/minmax_samplers.txt
	mkdir -p $@ && cp tools/shaders.py tools/rt_shaders.py tools/rt_glue.py tools/minmax_samplers.txt $@/
	$(if $(SPIRV_CROSS),cp -f "$(SPIRV_CROSS)" $@/spirv-cross.new && mv -f $@/spirv-cross.new $@/spirv-cross)
app: $(BUILD)/shadertools
APP_FLAGS += --resource $(BUILD)/shadertools
# the converted library, once `make shaders` has made it
ifneq ($(wildcard $(BUILD)/shaders/doom.metallib),)
APP_FLAGS += --resource $(BUILD)/shaders/doom.metallib --resource $(BUILD)/shaders/manifest.txt
endif

# every Vulkan command the exe and NRI.dll can call (src/render/rn_vk_names.h): the traps are generated from it
GAME_DIR = $(shell dirname "$$(readlink $(ORIG_EXE))")
VK_NAME_IMAGES = $(GAME_EXE) "$(GAME_DIR)/NRI.dll"
vk-names: $(GAME_EXE)
	python3 -I tools/vk_names.py src/render/rn_vk_names.h $(FW)/third_party/vulkan/include $(VK_NAME_IMAGES)
.PHONY: vk-names

$(GAME_EXE): $(ORIG_EXE) tools/steamstub.py
	@mkdir -p $(dir $@)
	python3 -I tools/steamstub.py $(ORIG_EXE) $@
gen: $(GAME_EXE)
APP_FLAGS += --resource $(GAME_EXE)
app: $(GAME_EXE)

build: $(BUILD)/boot
package: app
.PHONY: build package
