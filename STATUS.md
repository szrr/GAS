# Artifact Status

## Badge Requested

Available.

## Included

This repository includes:

- GAS source code;
- the bundled `GMT/` subtree used by the build;
- configuration templates;
- build and run scripts;
- documentation for environment setup, local paths, workloads, and smoke tests;
- reference smoke-test outputs under `results/`;
- the accepted paper PDF, `GAS_Codes2026_Accepted.pdf`.

## Not Included

This repository does not include:

- the full SIFT1B, Deep1B, or SPACEV1B datasets;
- externally built 1B-scale Starling disk indexes;
- large prepared RVQ models, hotspot query sets, hotspot-shift query sets, or
  their groundtruth files.

Those files must be supplied locally and configured through `config/paths.sh`.

## Rationale for Available

The artifact is intended to make the GAS source code, scripts, documentation,
accepted paper, and reference smoke outputs publicly available as a fixed
research object.

Full reproduction requires specialized hardware and system configuration:
NVIDIA GPUs, BaM/libnvm-compatible raw NVMe access, device binding, kernel
module setup, privileged execution on some systems, and a compatible PCIe
topology. These constraints cannot reasonably be assumed for artifact reviewers.

## Badges Not Requested

Reviewed and Reproducible are not requested. The current artifact does not claim
that reviewers can execute the complete evaluation or reproduce all paper
figures on ordinary hardware.
