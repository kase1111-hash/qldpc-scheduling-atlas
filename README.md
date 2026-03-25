# qLDPC Scheduling Atlas

**Companion repository for:** *"Syndrome Extraction Scheduling for qLDPC Codes on Reconfigurable Neutral-Atom Arrays: Sparsity, Schedulability, and the Layout Barrier"*

**Author:** Kase Branham, Independent Researcher (True North Construction LLC)  
**Date:** March 2026

---

## Overview

This repository contains the complete computational pipeline for benchmarking syndrome extraction scheduling strategies for quantum low-density parity-check (qLDPC) codes on reconfigurable neutral-atom arrays. The central finding is a **two-layer decomposition**: LDPC sparsity solves the scheduling problem (providing sufficient parallelism to avoid atom rearrangement), but the layout problem (embedding the code's Tanner graph into a 2D unit-disk geometry) remains an open barrier to physical realization.

### Key Results

| Finding | Detail |
|---|---|
| Greedy vs Product (code-level) | 6–10× faster cycle time at 50 μs shuttle |
| Crossover formula | `t_shuttle < 5.5 × t_gate` (≈2.8 μs at current gate times) |
| Blockade-aware (R_b = 6–12 μm) | Greedy still wins: 47.5–82 μs vs 112 μs |
| Bivariate bicycle codes | 15–16 layers (comparable to HGP despite 29.6% density) |
| Circuit-level noise (Stim) | Product generates 1.7× more detection events, 3–6× more correction-requiring shots |
| Layout barrier | Min ancilla-data distance = 24 μm in sector layout; 0% executable at R_b = 10 μm |

## Repository Structure

```
qldpc-scheduling-atlas/
├── README.md
├── LICENSE
├── requirements.txt
├── qldpc_codes.py          # HGP code construction + classical LDPC seeds
├── qldpc_scheduler.py      # All scheduling strategies (greedy, product, coloring, logistics)
├── qldpc_validation.py     # Schedule correctness, lower bounds, scaling to 769 qubits
├── qldpc_stress.py         # Parallelism cap, error model, partial rearrangement, breaking point
├── qldpc_blockade.py       # Blockade-aware conflict model, 2D layout, phase diagram
├── qldpc_final.py          # Bivariate bicycle codes + Stim noise simulation
├── qldpc_stim_proper.py    # Multi-round Stim with detector model
├── qldpc_bposd.py          # BP+OSD decoding via ldpc package
└── build_paper.js           # docx paper builder (Node.js + docx library)
```

## Codes Tested

### Hypergraph Product (HGP) Codes
| Code | n_data | k | Greedy depth | Cycle time |
|---|---|---|---|---|
| tiny | 34 | 9 | 14 | 13.0 μs |
| small | 45 | 9 | 10 | 11.0 μs |
| hamming | 58 | 16 | 15 | 13.5 μs |
| target | 208 | 16 | 23 | 17.5 μs |
| medium | 289 | 49 | 23 | 17.5 μs |
| large | 500 | 100 | 25 | 18.5 μs |
| xlarge | 769 | 225 | 23 | 17.5 μs |

### Bivariate Bicycle (BB) Codes
| Code | n_data | k | Density | Greedy depth | Cycle time |
|---|---|---|---|---|---|
| BB[[72,12,6]] | 72 | 12 | 29.6% | 16 | 14.0 μs |
| BB[[90,8,10]] | 90 | 8 | 23.6% | 15 | 13.5 μs |
| BB[[144,12,12]] | 144 | 12 | 14.7% | 15 | 13.5 μs |

## Quick Start

```bash
# Install dependencies
pip install numpy scipy matplotlib

# Optional (for noise simulation)
pip install stim pymatching ldpc

# Run the core scheduling comparison
python qldpc_scheduler.py

# Run validation suite
python qldpc_validation.py

# Run stress tests (parallelism cap, error model, breaking point)
python qldpc_stress.py

# Run blockade-aware analysis
python qldpc_blockade.py

# Run bivariate bicycle codes + Stim noise
python qldpc_final.py

# Run BP+OSD decoding comparison (requires stim + ldpc)
python qldpc_bposd.py
```

## Dependencies

- Python 3.10+
- NumPy, SciPy, Matplotlib
- Stim (optional, for circuit-level noise)
- ldpc (optional, for BP+OSD decoding)
- PyMatching (optional)

## Citation

If you use this code, please cite:

```
K. Branham, "Syndrome Extraction Scheduling for qLDPC Codes on Reconfigurable
Neutral-Atom Arrays: Sparsity, Schedulability, and the Layout Barrier,"
Independent Research (2026).
```

## License

MIT License. See LICENSE file.

## Related Work

- [The Scheduling Gap](https://www.academia.edu/) — Companion paper on zoned architecture scheduling (Reference [8])
- [Multi-Kink Generation Framework](https://www.academia.edu/) — Theoretical physics series by the same author
- [TCGA Curvature Atlas](https://github.com/) — Cancer genomics pipeline by the same author
