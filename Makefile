# LLVM build instructions referenced from:
# https://gitcode.com/Ascend/triton-ascend/blob/main/docs/zh/installation_guide.md

SHELL := /bin/bash

.PHONY: all env deps llvm submodules shmem triton run-example clean distclean help

PROJECT_ROOT := $(shell pwd)

CANN_ENV_SCRIPT ?= /usr/local/Ascend/ascend-toolkit/set_env.sh
LLVM_INSTALL_PREFIX ?= $(PROJECT_ROOT)/llvm-install

# Auto-select pinned LLVM commit/patch by current git branch.
# Override on the command line if needed: make llvm LLVM_COMMIT=... LLVM_PATCH_URL=...
GIT_BRANCH ?= $(shell git rev-parse --abbrev-ref HEAD 2>/dev/null)

ifeq ($(GIT_BRANCH),release/3.2.2)
# Empty value means "no patch" (matches gitcode Ascend/triton-ascend install guide).
LLVM_COMMIT_PINNED := b5cc222d7429fe6f18c787f633d5262fac2e676f
LLVM_PATCH_URL_PINNED :=
TRITON_ASCEND_PLUGIN_DIR := $(PROJECT_ROOT)/3rdparty/triton-ascend/third_party/ascend
else
# master / main / default
LLVM_COMMIT_PINNED := f6ded0be897e2878612dd903f7e8bb85448269e5
LLVM_PATCH_URL_PINNED := https://raw.githubusercontent.com/triton-lang/triton-ascend/08b42984236ccf6687cacd3fb9b62c07b722cd9b/third_party/ascend/patch/llvm_patch_f6ded0b.patch
TRITON_ASCEND_PLUGIN_DIR :=
endif

LLVM_COMMIT ?= $(LLVM_COMMIT_PINNED)
LLVM_PATCH_URL ?= $(LLVM_PATCH_URL_PINNED)
LLVM_PATCH_FILE ?= llvm_patch.patch
# Emits "TRITON_PLUGIN_DIRS=<dir>" only for branches that need it (release/3.2.2).
TRITON_PLUGIN_DIRS_FLAG := $(if $(TRITON_ASCEND_PLUGIN_DIR),TRITON_PLUGIN_DIRS=$(TRITON_ASCEND_PLUGIN_DIR))

LLVM_SRC_DIR := $(PROJECT_ROOT)/llvm-project
CLANG_VERSION ?= -15

LLVM_SYSPATH ?=
LLVM_SYSPATH_FLAG := $(if $(LLVM_SYSPATH),LLVM_SYSPATH=$(LLVM_SYSPATH))

SKIP_SUBMODULES ?= 0

GREEN  := \033[0;32m
RED    := \033[0;31m
YELLOW := \033[0;33m
BLUE   := \033[0;34m
CYAN   := \033[0;36m
RESET  := \033[0m

help:
	@printf "$(BLUE)Triton-distributed-ascend build targets:$(RESET)\n"
	@printf "\n"
	@printf "  Recommended build order:\n"
	@printf "    1. make env        - Check environment status\n"
	@printf "    2. make deps       - Install Python dependencies\n"
	@printf "    3. make all        - Build everything (submodules -> shmem -> triton)\n"
	@printf "\n"
	@printf "  By default triton downloads a prebuilt LLVM. To use one you built\n"
	@printf "  yourself, run 'make llvm' and pass the path explicitly:\n"
	@printf "    make all LLVM_SYSPATH=$(LLVM_INSTALL_PREFIX)\n"
	@printf "\n"
	@printf "  Individual targets:\n"
	@printf "  env            Check environment status\n"
	@printf "  deps           Install Python dependencies\n"
	@printf "  llvm           Build and install LLVM from source (optional, takes a long time)\n"
	@printf "  submodules     Initialize git submodules\n"
	@printf "  shmem          Build shmem library and install wheel\n"
	@printf "  triton         Build triton-distributed-ascend\n"
	@printf "  all            Same as 'make triton' (submodules -> shmem -> triton)\n"
	@printf "  run-example    Run AllGather-GEMM tutorial example\n"
	@printf "  clean          Remove build artifacts (keep LLVM install)\n"
	@printf "  distclean      Remove everything including LLVM source and install\n"
	@printf "\n"
	@printf "  Variables:\n"
	@printf "  CANN_ENV_SCRIPT    CANN env script path (default: /usr/local/Ascend/ascend-toolkit/set_env.sh)\n"
	@printf "  LLVM_INSTALL_PREFIX LLVM install path (default: $(PROJECT_ROOT)/llvm-install)\n"
	@printf "  LLVM_SYSPATH       Prebuilt LLVM used by the triton build. Empty (default)\n"
	@printf "                     lets triton download its own. Current: $(if $(LLVM_SYSPATH),$(LLVM_SYSPATH),<empty>)\n"
	@printf "  GIT_BRANCH         Branch used for LLVM auto-select (detected: $(GIT_BRANCH))\n"
	@printf "  LLVM_COMMIT        LLVM git commit hash (auto: $(LLVM_COMMIT))\n"
	@printf "  LLVM_PATCH_URL     LLVM patch URL, empty=skip patch (auto: $(LLVM_PATCH_URL))\n"
	@printf "  CLANG_VERSION      clang/lld version suffix (default: 15, e.g. clang-15)\n"

env:
	@printf "$(BLUE)=== Environment Check ===$(RESET)\n\n"
	@printf "$(CYAN)[CANN]$(RESET)\n"
	@if [ -f "$(CANN_ENV_SCRIPT)" ]; then \
		printf "  Script: $(CANN_ENV_SCRIPT) ($(GREEN)found$(RESET))\n"; \
		if [ -n "$$ASCEND_HOME_PATH" ]; then \
			printf "  Sourced: $(GREEN)yes$(RESET) (ASCEND_HOME_PATH=$$ASCEND_HOME_PATH)\n"; \
		else \
			printf "  Sourced: $(RED)NO$(RESET) -> run: source $(CANN_ENV_SCRIPT)\n"; \
		fi; \
	else \
		printf "  Script: $(CANN_ENV_SCRIPT) ($(RED)NOT found$(RESET))\n"; \
		printf "  $(YELLOW)Set CANN_ENV_SCRIPT to the correct path$(RESET)\n"; \
	fi
	@printf "\n$(CYAN)[LLVM]$(RESET)\n"
	@printf "  Branch pin: $(GIT_BRANCH) -> commit $(LLVM_COMMIT), patch: $(if $(LLVM_PATCH_URL),yes,no)\n"
	@if [ -d "$(LLVM_INSTALL_PREFIX)/bin" ]; then \
		printf "  'make llvm' install path: $(LLVM_INSTALL_PREFIX) ($(GREEN)found$(RESET))\n"; \
	else \
		printf "  'make llvm' install path: $(LLVM_INSTALL_PREFIX) ($(YELLOW)not built$(RESET))\n"; \
	fi
	@if [ -n "$(LLVM_SYSPATH)" ]; then \
		printf "  Used by triton: $(LLVM_SYSPATH)"; \
		if [ -d "$(LLVM_SYSPATH)/bin" ]; then printf " ($(GREEN)found$(RESET))\n"; else printf " ($(RED)NOT found$(RESET))\n"; fi; \
		for t in FileCheck llvm-lit; do \
			if [ -f "$(LLVM_SYSPATH)/bin/$$t" ]; then \
				printf "    $$t: $(GREEN)found$(RESET)\n"; \
			else \
				printf "    $$t: $(RED)NOT found$(RESET)\n"; \
			fi; \
		done; \
	else \
		printf "  Used by triton: $(YELLOW)<empty>$(RESET) (triton will download its own prebuilt LLVM)\n"; \
		if [ -d "$(LLVM_INSTALL_PREFIX)/bin" ]; then \
			printf "    $(YELLOW)hint$(RESET): pass LLVM_SYSPATH=$(LLVM_INSTALL_PREFIX) to use the local build\n"; \
		fi; \
	fi
	@printf "\n$(CYAN)[Python]$(RESET)\n"
	@python3 -c "import sys; print('  Version:', sys.version)" 2>/dev/null || printf "  python3: $(RED)NOT found$(RESET)\n"
	@V=$$(python3 -m pip --version 2>/dev/null); if [ -n "$$V" ]; then printf "  $$V\n"; else printf "  pip3: $(RED)NOT found$(RESET)\n"; fi
	@printf "\n$(CYAN)[Build Tools]$(RESET)\n"
	@V=$$(cmake --version 2>/dev/null | head -1); if [ -n "$$V" ]; then printf "  $$V\n"; else printf "  cmake: $(RED)NOT found$(RESET) (need >= 3.19)\n"; fi
	@V=$$(ninja --version 2>/dev/null); if [ -n "$$V" ]; then printf "  ninja: $$V\n"; else printf "  ninja: $(RED)NOT found$(RESET)\n"; fi
	@V=$$(clang$(CLANG_VERSION) --version 2>/dev/null | head -1); if [ -n "$$V" ]; then printf "  clang$(CLANG_VERSION): $$V\n"; else printf "  clang$(CLANG_VERSION): $(RED)NOT found$(RESET)\n"; fi
	@if command -v ld.lld$(CLANG_VERSION) >/dev/null 2>&1; then \
		printf "  ld.lld$(CLANG_VERSION): $(GREEN)found$(RESET)\n"; \
	elif command -v lld$(CLANG_VERSION) >/dev/null 2>&1; then \
		printf "  lld$(CLANG_VERSION): $(GREEN)found$(RESET)\n"; \
	else \
		printf "  lld$(CLANG_VERSION): $(RED)NOT found$(RESET)\n"; \
	fi
	@printf "\n$(CYAN)[Python Packages]$(RESET)\n"
	@V=$$(python3 -m pip show torch 2>/dev/null | grep Version | cut -d' ' -f2); if [ -n "$$V" ]; then printf "  torch: $$V ($(GREEN)found$(RESET))\n"; else printf "  torch: $(RED)NOT found$(RESET)\n"; fi
	@V=$$(python3 -m pip show torch-npu 2>/dev/null | grep Version | cut -d' ' -f2); if [ -n "$$V" ]; then printf "  torch_npu: $$V ($(GREEN)found$(RESET))\n"; else printf "  torch_npu: $(RED)NOT found$(RESET)\n"; fi
	@V=$$(python3 -m pip show pybind11 2>/dev/null | grep Version | cut -d' ' -f2); if [ -n "$$V" ]; then printf "  pybind11: $$V ($(GREEN)found$(RESET))\n"; else printf "  pybind11: $(RED)NOT found$(RESET)\n"; fi

deps:
	@printf "$(GREEN)==> Installing Python dependencies...$(RESET)\n"
	python3 -m pip install -r requirements.txt

llvm:
	@if [ ! -d "$(LLVM_SRC_DIR)" ]; then \
		printf "$(BLUE)==> Cloning LLVM source...$(RESET)\n"; \
		time git clone --no-checkout https://github.com/llvm/llvm-project.git $(LLVM_SRC_DIR); \
	fi
	@if [ ! -f "$(LLVM_SRC_DIR)/.llvm-patched-$(LLVM_COMMIT)" ]; then \
		printf "$(BLUE)==> Checking out pinned LLVM commit $(LLVM_COMMIT) (branch: $(GIT_BRANCH))...$(RESET)\n"; \
		cd $(LLVM_SRC_DIR) && \
			git checkout $(LLVM_COMMIT) && \
			if [ -n "$(LLVM_PATCH_URL)" ]; then \
				printf "$(BLUE)==> Applying LLVM patch from $(LLVM_PATCH_URL)...$(RESET)\n"; \
				wget -nv -O $(LLVM_PATCH_FILE) $(LLVM_PATCH_URL) && \
				git apply $(LLVM_PATCH_FILE); \
			else \
				printf "$(GREEN)==> No LLVM patch URL set, skipping patch...$(RESET)\n"; \
			fi && \
			touch .llvm-patched-$(LLVM_COMMIT); \
	else \
		printf "$(GREEN)==> LLVM already checked out and patched ($(LLVM_COMMIT)), skipping...$(RESET)\n"; \
	fi
	@if [ ! -f "$(LLVM_INSTALL_PREFIX)/bin/llvm-config" ]; then \
		printf "$(BLUE)==> Configuring LLVM with cmake...$(RESET)\n"; \
		mkdir -p $(LLVM_SRC_DIR)/build; \
		cd $(LLVM_SRC_DIR)/build && \
		cmake ../llvm \
			-G Ninja \
			-DCMAKE_C_COMPILER=clang$(CLANG_VERSION) \
			-DCMAKE_CXX_COMPILER=clang++$(CLANG_VERSION) \
			-DCMAKE_LINKER=lld$(CLANG_VERSION) \
			-DCMAKE_BUILD_TYPE=Release \
			-DLLVM_ENABLE_ASSERTIONS=ON \
			-DLLVM_ENABLE_PROJECTS="mlir;llvm;lld" \
			-DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" \
			-DLLVM_ENABLE_LLD=ON \
			-DCMAKE_INSTALL_PREFIX=$(LLVM_INSTALL_PREFIX) && \
		printf "$(BLUE)==> Building and installing LLVM (this takes a while)...$(RESET)\n" && \
		cd $(LLVM_SRC_DIR)/build && ninja install && \
		printf "$(BLUE)==> Copying FileCheck and llvm-lit...$(RESET)\n" && \
		cp $(LLVM_SRC_DIR)/build/bin/FileCheck $(LLVM_INSTALL_PREFIX)/bin/FileCheck && \
		cp $(LLVM_SRC_DIR)/build/bin/llvm-lit $(LLVM_INSTALL_PREFIX)/bin/llvm-lit && \
		printf "$(GREEN)LLVM build and install complete: $(LLVM_INSTALL_PREFIX)$(RESET)\n"; \
	else \
		printf "$(GREEN)==> LLVM already installed at $(LLVM_INSTALL_PREFIX), skipping...$(RESET)\n"; \
	fi

submodules:
	@if [ "$(SKIP_SUBMODULES)" = "1" ]; then \
		printf "$(GREEN)==> Skipping submodule fetch (manually configured)...$(RESET)\n"; \
	else \
		printf "$(BLUE)==> Initializing submodule...$(RESET)\n"; \
		time git submodule update --init --depth=1 3rdparty/triton-ascend 3rdparty/triton 3rdparty/shmem; \
		printf "$(BLUE)==> Initializing triton-ascend inner submodules...$(RESET)\n"; \
		cd 3rdparty/triton-ascend && time git submodule update --init --depth=1; \
	fi

shmem: submodules
	@printf "$(BLUE)==> Building shmem...$(RESET)\n"
	cd 3rdparty/shmem && \
		[ -f "$(CANN_ENV_SCRIPT)" ] && source $(CANN_ENV_SCRIPT); \
		bash scripts/build.sh -python_extension
	# python3 -m pip install dist/shmem-*.whl

triton: shmem
	@printf "$(BLUE)==> Building triton-distributed-ascend...$(RESET)\n"
	[ -f "$(CANN_ENV_SCRIPT)" ] && source $(CANN_ENV_SCRIPT); \
		time TRITON_PTXAS_PATH= \
		TRITON_PTXAS_BLACKWELL_PATH= \
		TRITON_CUOBJDUMP_PATH= \
		TRITON_NVDISASM_PATH= \
		TRITON_CUDACRT_PATH= \
		TRITON_CUDART_PATH= \
		TRITON_CUPTI_INCLUDE_PATH= \
		TRITON_CUPTI_LIB_PATH= \
		$(LLVM_SYSPATH_FLAG) \
		TRITON_BUILD_WITH_CLANG_LLD=ON \
		TRITON_BUILD_PROTON=OFF \
		TRITON_BUILD_LITTLE_KERNEL=OFF \
		$(TRITON_PLUGIN_DIRS_FLAG) \
		pip wheel ./python --verbose --no-build-isolation
	python -m pip install triton_dist*.whl

all: triton

run-example:
	source $(CANN_ENV_SCRIPT) && torchrun --nproc-per-node=2 tutorials/ascend/allgather-gemm.py
	source $(CANN_ENV_SCRIPT) && torchrun --nproc-per-node=2 tutorials/ascend/gemm-reduce-scatter.py
	source $(CANN_ENV_SCRIPT) && torchrun --nproc-per-node=2 tutorials/ascend/gemm-allreduce-oneshot-notify.py
run-ut:
	@[ -e ascend ] || ln -s python/triton_dist/test/ascend/ ascend
	source $(CANN_ENV_SCRIPT) && pytest ascend -m ci

clean:
	@printf "$(YELLOW)==> Cleaning python build artifacts...$(RESET)\n"
	rm -rf python/build
	rm -rf python/dist
	rm -rf python/*.egg-info
	@printf "$(YELLOW)==> Cleaning cmake build artifacts...$(RESET)\n"
	rm -rf cmake
	@printf "$(YELLOW)==> Cleaning LLVM build artifacts...$(RESET)\n"
	rm -rf $(LLVM_SRC_DIR)/build
	@printf "$(GREEN)==> Clean complete$(RESET)\n"

distclean: clean
	@printf "$(YELLOW)==> Removing LLVM install directory...$(RESET)\n"
	rm -rf $(LLVM_INSTALL_PREFIX)
	@printf "$(YELLOW)==> Removing LLVM patch state...$(RESET)\n"
	rm -rf $(LLVM_SRC_DIR)/.llvm-patched*
	rm -rf $(LLVM_SRC_DIR)/$(LLVM_PATCH_FILE)
	@printf "$(GREEN)==> Distclean complete$(RESET)\n"
