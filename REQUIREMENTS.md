# Requirements

## Badge Scope

This artifact is prepared for the CODES 2026 Available badge. It provides the
GAS source code, build and run scripts, documentation, the accepted paper, and
reference smoke-test outputs.

Full execution requires specialized GPU-NVMe hardware and system-level
configuration. A standard GPU workstation without BaM/libnvm raw NVMe access is
not sufficient for the NVMe-backed search path.

## Technical Skills

Users should be familiar with:

- Linux system administration;
- C++/CUDA and CMake;
- NVIDIA GPU software environments;
- shell and Python scripts;
- NVMe device binding and Linux kernel modules;
- privileged device access and PCIe topology constraints.

## Hardware Requirements

Full NVMe-backed execution requires:

- an NVIDIA GPU compatible with CUDA 12.3;
- an NVMe SSD exposed through BaM/libnvm, normally as `/dev/libnvm0`;
- a PCIe topology compatible with GPU-NVMe peer access;
- sufficient host memory and storage for SIFT1B-scale data and the Starling
  disk index;
- root or equivalent privileges for libnvm/NVMe setup and, on some systems, GMT
  runtime mapping.

Tested host hardware:

- CPU: 2 x Intel Xeon Platinum 8352V, 72 physical cores / 144 hardware threads.
- GPU: 2 x NVIDIA GeForce RTX 3090, 24 GiB each; 4 x NVIDIA L40, 45 GiB each.
- Host memory: 1.0 TiB RAM.
- NVMe/libnvm devices: `/dev/libnvm0` and `/dev/libnvm1` were present.
- Storage devices visible on the tested host included:
  - Fanxiang S790 4TB;
  - Samsung SSD 980 PRO 2TB;
  - Intel SSDPF2KX076T1 7TB devices mounted under `/mnt/IntelP5520_8T_*`.
- GPU topology on the tested host used PIX/PXB links among the visible GPUs.

## Software Requirements

Required software:

- Linux;
- CUDA Toolkit 12.3;
- NVIDIA driver compatible with CUDA 12.3;
- GCC/G++;
- CMake 3.21 or later;
- Intel oneMKL with `MKLROOT` exported;
- Python 3;
- Python packages: `numpy`, `torch`;
- BaM/libnvm kernel module and NVMe binding workflow.

Tested software environment:

- Operating system: Ubuntu 22.04.5 LTS.
- Linux kernel: 5.19.0-1010-nvidia-lowlatency.
- NVIDIA driver: 550.90.12.
- CUDA Toolkit: 12.3, V12.3.52.
- GCC/G++: 11.4.0.
- CMake: 4.0.0-rc2.
- Intel oneMKL: 2024.2, with `MKLROOT=/opt/intel/oneapi/mkl/2024.2`.
- Python: 3.10.12.
- NumPy: 1.25.0.
- PyTorch: 2.6.0+cu124.

## Required Input Data

This source repository does not redistribute the full public datasets, the
externally built 1B-scale disk index, or large prepared workload inputs. Users
must provide those files locally and point `config/paths.sh` to them.

Public/external inputs:

- SIFT1B base vectors and standard query set;
- Starling-built SIFT1B disk index using `M=512`, `R=64`, `L=100`, `B=32`;
- equivalent Deep1B or SPACEV1B inputs if those workloads are used.

GAS runtime inputs:

- RVQ model for the selected dataset;
- standard query file and groundtruth file;
- hotspot query file and groundtruth file;
- hotspot-shift query file and groundtruth file;
- Starling sidecar files generated from `_partition.bin`:
  `starlingIndex.bin`, `starlingResverIndex.bin`, and
  `starlingBlockPrefix.bin`;
- `pq_vertex_fp16_error.bin` for the default bounded-PQ filter path.

Expected formats and generation commands are documented in `README.md`.

## Execution Constraints

- `/dev/libnvm0` must exist before running the NVMe-backed search path.
- Some systems require `sudo -E` for GMT runtime mapping. Set
  `ANNS_QUERY_LAUNCHER="sudo -E"` if `cudaHostRegister` fails with an
  operation-permitted error.
- `config/paths.sh` is machine-specific and should be edited for the local data,
  index, output, and NVMe device paths.
- Exact QPS depends on GPU model, NVMe device, PCIe topology, kernel/module
  setup, and system load.
