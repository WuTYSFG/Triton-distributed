# Triton-distributed-ascend

<p align="center">
<a href="README.md"><b>English</b></a> | <a href="README_zh.md"><b>中文</b></a>
</p>

## 🎯 Introduction

Triton-distributed-ascend is a distributed computing framework extended from the Triton language and optimized specifically for Ascend AI processors. It enables efficient distributed computing on Ascend NPUs, supports a variety of communication primitives and computation-communication overlap optimizations, and aims to improve the performance of large-scale distributed training and inference.

The project leverages the multi-level abstraction capabilities of MLIR (Multi-Level Intermediate Representation) to provide comprehensive expressiveness for Ascend hardware. Through compiler optimizations, distributed operators written in Triton are efficiently mapped to Ascend AI processors. Fine-grained performance control interfaces are also provided for precise control over on-chip memory, pipeline synchronization, and more.

📚 **Documentation**: [https://triton-distributed-ascend.pages.dev](https://triton-distributed-ascend.pages.dev)

### Key Features

- **Distributed communication primitives**: Common distributed communication operations such as AllReduce, AllGather, ReduceScatter, and All2All
- **Computation-communication overlap**: Overlapped execution of computation and communication for improved overall performance
- **AscendNPU IR-based compiler optimizations**: In-depth optimizations leveraging Ascend hardware features
- **Python-friendly interfaces**: Concise Python APIs that are easy to integrate into existing deep learning frameworks

## 🔍 Repository Structure

The key directories in the Triton-distributed-ascend repository are shown below:

```
├── 3rdparty              // Third-party dependencies
│   └── triton-ascend     // Triton Ascend
├── asset                 // Assets
├── docs                  // Documentation (Upstream repository)
├── docs_ascend           // Ascend Documentation
├── include               // Header files
├── lib                   // Libraries
│   ├── Conversion        // Conversion layer implementation
│   │   └── TritonDistributedToHIVM
│   │       └── ASCEND   // Ascend backend conversion
├── python                // Python bindings and interfaces
│   └── triton_dist       // Main Python module
│       ├── language      // Language extensions
│       │   ├── distributed_ops.py
│       │   └── extra
│       │       └── ascend
│       └── test          // Tests
├── scripts               // Utility scripts
├── tutorials             // Tutorials and examples
├── CMakeLists.txt
├── LICENSE
└── README.md
```

## 📝 Compatibility

### Hardware Requirements

- Supported products: Ascend 950PR&950DT products

### Software Requirements

- **CANN**: CANN 9.1.0 or later
  - See the [CANN Community Edition documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/softwareinst/instg/instg_0000.html?OS=openEuler&InstallType=local)
- **PyTorch**: PyTorch 2.0 or later
- **torch_npu**: Select the torch_npu plugin corresponding to your PyTorch version
  - See the [Ascend Extension for PyTorch](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) documentation
- **Toolchain**:
  - CMake ≥ 3.19
  - GLIBC ≥ 2.28
- **Python**: Python 3.8 or later

## ⚡️ Quick Start

### 1. Install CANN

See [Quick CANN Installation](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.1.0). CANN >= 9.1.0 is required.


### 2. Install Other Software Dependencies

Install the PyTorch framework and torch_npu plugin, selecting versions appropriate for your environment.

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### 3. Build LLVM (Optional)

Follow these steps only when installation reports that a compatible prebuilt LLVM is unavailable, or when a custom LLVM is required. Set `LLVM_SYSPATH` during installation.

#### Prepare the source: check out the specified LLVM revision

   ```bash
   git clone --no-checkout https://github.com/llvm/llvm-project.git
   cd llvm-project
   git checkout f6ded0be897e2878612dd903f7e8bb85448269e5
   wget https://raw.githubusercontent.com/triton-lang/triton-ascend/08b42984236ccf6687cacd3fb9b62c07b722cd9b/third_party/ascend/patch/llvm_patch_f6ded0b.patch
   git apply llvm_patch_f6ded0b.patch
   ```

#### Build and install LLVM with Clang

- Step 1: Install Clang and LLD and specify their versions (Clang >= 15 and LLD >= 15 are recommended). If they are not installed, install Clang, LLD, and ccache with:

  ```bash
  apt-get install -y clang-15 lld-15 ccache
  ```

- Step 2: Set `LLVM_INSTALL_PREFIX` to your target installation path:

   ```bash
   export LLVM_INSTALL_PREFIX={PATH_TO}/llvm-install
   ```

- Step 3: Build and install LLVM:

  ```bash
  cd {PATH_TO}/llvm-project # Adjust this to the path where the LLVM source was cloned
  mkdir build
  cd build
  cmake ../llvm \
    -G Ninja \
    -DCMAKE_C_COMPILER=/usr/bin/clang-15 \
    -DCMAKE_CXX_COMPILER=/usr/bin/clang++-15 \
    -DCMAKE_LINKER=/usr/bin/lld-15 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_ENABLE_PROJECTS="mlir;llvm;lld" \
    -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" \
    -DLLVM_ENABLE_LLD=ON \
    -DCMAKE_INSTALL_PREFIX=${LLVM_INSTALL_PREFIX}
  ninja install
  ```

- Step 4: Copy `FileCheck` and `llvm-lit` to the target installation path:

   ```bash
   cp  {PATH_TO}/llvm-project/build/bin/FileCheck ${LLVM_INSTALL_PREFIX}/bin/FileCheck
   cp  {PATH_TO}/llvm-project/build/bin/llvm-lit ${LLVM_INSTALL_PREFIX}/bin/llvm-lit
   ```

### 4. Build from Source

```bash
# Clone the repository
git clone https://gitcode.com/Ascend/Triton-distributed-ascend.git
cd Triton-distributed-ascend

# Initialize submodules
git submodule update --init --depth=1
cd 3rdparty/triton-ascend
git submodule update --init --depth=1


cd ../../

# Build Triton-distributed-ascend
TRITON_USE_ASCEND=ON TRITON_BUILD_WITH_CLANG_LLD=ON TRITON_BUILD_PROTON=OFF TRITON_BUILD_LITTLE_KERNEL=OFF pip install ./python --no-build-isolation
# If using a custom-built LLVM, prepend the command above with: LLVM_SYSPATH=${LLVM_INSTALL_PREFIX}
```

#### Alternative Build Commands

```bash
# Option 1: Editable install (development mode)
TRITON_USE_ASCEND=ON TRITON_BUILD_WITH_CLANG_LLD=ON TRITON_BUILD_PROTON=OFF TRITON_BUILD_LITTLE_KERNEL=OFF pip install -e ./python --verbose --no-build-isolation

# Option 2: Build a wheel
TRITON_USE_ASCEND=ON TRITON_BUILD_WITH_CLANG_LLD=ON TRITON_BUILD_PROTON=OFF TRITON_BUILD_LITTLE_KERNEL=OFF pip wheel ./python --no-build-isolation
```

**Build options:**

- `TRITON_BUILD_WITH_CLANG_LLD=ON`: Use Clang and LLD for linking
- `TRITON_BUILD_PROTON=OFF`: Disable the Proton build
- `TRITON_BUILD_LITTLE_KERNEL=OFF`: Disable the mega-kernel build
- `TRITON_PLUGIN_DIRS`: Specify the Triton plugin directory path
- `TRITON_USE_ASCEND=ON`: Build with triton-ascend instead of triton

### 5. Build and Install AscendNPU-IR

```bash
# Set the CANN environment variables (using the default installation path as an example)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
git clone https://gitcode.com/Ascend/AscendNPU-IR.git
cd AscendNPU-IR
git submodule update --init --depth=1
mkdir build
./build-tools/build.sh -o ./build -t --build-type Release --apply-patches --bisheng-compiler=$ASCEND_HOME_PATH/bin --build-shmem-template
```

### 6. Build and Install shmem

```bash
# Set the CANN environment variables (using the default installation path as an example)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd Triton-distributed-ascend/3rdparty/shmem/
# Build shmem. To build for Ascend 950PR&950DT products, additionally pass `-soc_type Ascend950`.
bash scripts/build.sh -python_extension
pip install dist/shmem-xxx.whl
```


## Run a Triton-distributed Example

```bash
# Set the CANN environment variables (using the default root installation path `/usr/local/Ascend` as an example)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH={PATH_TO}/AscendNPU-IR/build/bin:$PATH
# Run a tutorial:
torchrun --nproc-per-node=2 tutorials/ascend/allgather-gemm.py
```

## 🤝 Contributing

Community contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed contribution guidelines.

### Contribution Workflow

1. Fork this repository and create your branch from `master`
2. Add corresponding tests when adding code
3. Update the documentation when changing APIs
4. Ensure that the test suite passes
5. Ensure that the code complies with the linting rules
6. Submit a pull request

### Coding Standards

- **C++**: Follow the [Google Style Guide](http://google.github.io/styleguide/), using clang-format and clang-tidy
- **Python**: Follow the Google Python Style Guide, using yapf and ruff for formatting and checks
- **Compiler**: Follow the [MLIR Style Guide](https://mlir.llvm.org/getting_started/DeveloperGuide/#style-guide)

## 📄 License

[Apache License v2.0](LICENSE)

## 📞 Contact

For questions or suggestions:

- Submit an [Issue](https://gitcode.com/Ascend/Triton-distributed-ascend/issues)
- Submit a [Pull Request](https://gitcode.com/Ascend/Triton-distributed-ascend/pulls)

## 🙏 Acknowledgments

Thanks to the following projects for their support:

- [Triton-distributed](https://github.com/ByteDance-Seed/Triton-distributed.git) - ByteDance Triton-distributed community
- [Triton](https://github.com/openai/triton) - OpenAI's Triton language
- [AscendNPU-IR](https://gitcode.com/Ascend/AscendNPU-IR) - Ascend NPU intermediate representation
- [MLIR](https://mlir.llvm.org/) - Multi-Level Intermediate Representation
