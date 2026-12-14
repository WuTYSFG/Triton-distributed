# Ascend Mega-MoE

## Development Background

This directory provides Mega-MoE forward and backward implementations for Ascend NPUs and multi-card expert parallelism. While preserving the PyTorch/autograd calling conventions, the implementation connects routing metadata, dispatch, expert GEMM, SwiGLU, combine, and the corresponding backward passes to reduce the overhead of host-side scheduling, synchronization, and temporary memory allocation.

The implementation uses Triton Ascend kernels, ACLSHMEM, and UDMA. Saved contexts, routing layouts, and workspace management ensure data consistency across repeated forward and backward passes and replica weight/gradient transfers.

## Key Features

- **Fused forward and backward**: Connects routing, dispatch, expert GEMM, SwiGLU, and combine, with support for both direct backward calls and PyTorch autograd.
- **UDMA data transfers**: Uses ACLSHMEM/UDMA for data exchange in the forward and backward passes and in dispatch/FC2, while retaining a store-based reference path.
- **Independent forward snapshots**: Uses saved contexts and saved tensor packing/restoration to support repeated forward passes and interleaved forward/backward execution without shared-state interference.
- **MoonEP replica management**: Supports routing planning, shared replica weight table restoration, weight prefetching, and replica gradient pull/reduction.
- **Unified configuration and resource reuse**: Centrally manages GEMM tiles, hardware core counts, scheduling policies, and workspace lifecycles.
- **Recomputation and memory optimization**: The backward pass can recompute FC1 intermediate activations on demand, reducing the number of saved activations. This trades additional computation for lower activation memory usage in practical training scenarios.
- **Scalability and end-to-end validation**: The `ops/runtime/kernels` layering and configurable routing, scheduling, and workspace management make it easier to scale rank counts, model shapes, and execution policies. The implementation has been tested in **end-to-end training workloads on 64 NPUs**.

## Public API

The top-level `__init__.py` exports:

- `FusedMoEForward`: Fused forward operator with routing and workspace lifecycle management.
- `MegaMoEFunction`: PyTorch autograd entry point for forward and backward execution.
- `moe_backward_triton`: Direct backward execution interface.
- `pack_gate_up_weights`: Packs FC1 gate/up weights.
- `MoEForwardConfig`: Forward, GEMM, and scheduling configuration.

## Production Code Structure

```text
mega_moe/
├── __init__.py                     # Public API
├── config.py                       # Operator configuration and hardware defaults
├── ops/                            # User-facing operators and autograd
│   ├── function.py                 # MegaMoEFunction
│   ├── forward.py                  # FusedMoEForward and the main forward pass
│   ├── backward.py                 # Main backward pass and kernel scheduling
│   ├── _enrich_backward_saved.py   # Saved context completion for backward
│   └── _saved_tensor_tree.py       # Saved tensor packing and restoration
└── runtime/                        # Host-side runtime state and resource management
    ├── device.py                   # NPU devices and core counts
    ├── backward_config.py          # Backward execution and scheduling configuration
    ├── forward_workspace.py        # Forward contexts and workspaces
    ├── backward_workspace.py       # Backward buffers, signals, and gradient storage
    ├── single_kernel_workspace.py  # Single-kernel workspace lifecycle
    ├── routing_layout.py           # Dispatch/combine routing layouts
    ├── weight_layout.py            # Host-side weight layout helpers
    ├── putmem.py                   # ACLSHMEM putmem transport limits
    ├── replica_weight_prefetch.py  # Replica weight prefetching and cache pools
    ├── replica_grad_transport.py   # Replica gradient transport
    └── _plan_pack.py               # Host-to-device packing of routing plans
```

The call flow is:

```text
MegaMoEFunction / FusedMoEForward
              → ops forward or backward pass
              → runtime configuration, routing, and workspaces
              → kernels.ascend.mega_moe device implementations
```

## Kernel Structure

Device implementations are located in `python/triton_dist/kernels/ascend/mega_moe/`:

- `fused_forward.py` and `fused_backward.py`: Main fused forward and backward kernels.
- `fused_moonep.py` and `moonep_planning.py`: MoonEP execution and routing planning.
- `forward_udma.py`, `backward_udma.py`, and `dispatch_fc2_bwd.py`: Data transfers and the FC2 backward pass.
- `replica_weight_prefetch.py` and `replica_grad_reduce.py`: Replica weight prefetching and gradient reduction.
- `saved_layout_check.py`, `common.py`, `local_fence.py`, and `udma.py`: Layout checks and common device helpers.

Production code does not depend on test directories. Each kernel module is imported explicitly by its implementation name.

## Test Organization and Execution Policy

### Routine Smoke Tests

Routine smoke tests use `python/triton_dist/test/ascend/mega-moe-udma.py`, which includes:

- `forward`
- `backward-saved`
- `backward-recompute`
- `backward-saved-store`

These four cases perform both numerical validation and performance measurement. They check the output, five gradients, and actual kernel launch parameters, using 5 warmup iterations and 50 measured iterations. They detect functional regressions and track Triton performance relative to Torch. The shared `prof.py` does not require modification.

### Change-Triggered Full Tests

The full functional test suite is located in `python/triton_dist/test/ascend/mega_moe_full/` and is **change-triggered**: run it only after modifying relevant production code, kernels, scheduling, or shared test logic. It is not part of routine repeated testing when no code has changed.

The full suite covers multi-card forward/backward execution, saved/recompute modes, UDMA/store paths, MoonEP routing and replica weight restoration, replica gradient transport, and edge cases such as empty receives, zero gradients, duplicate routing, and interleaved execution.

```text
python/triton_dist/test/ascend/
├── mega-moe-udma.py                # Routine smoke tests: 4 numerical and performance cases
└── mega_moe_full/                  # Change-triggered full functional tests
    ├── conftest.py                 # Multi-card pytest fixtures
    ├── config.py                   # Functional test registration and selection
    ├── _moe_dist_runner.py         # Multiprocess pytest runner
    ├── _moe_dist_testkit.py        # ACLSHMEM, peer memory, and timing utilities
    ├── _numeric.py                 # Shared numerical tolerances
    ├── layer/                      # Functional and edge-case tests
    └── reference/                  # Torch reference implementations used by current tests
```

Functional tests and routine smoke tests share the common numerical and distributed utilities in `mega_moe_full`, without going through the `tutorials` adaptation layer.
