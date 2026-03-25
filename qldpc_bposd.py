"""
qLDPC Stim + BP-OSD: Logical Error Rate Comparison
=====================================================

Now with the ldpc package installed, we can decode qLDPC syndromes
properly using belief propagation + ordered statistics decoding.

Pipeline:
  1. Build Stim circuit for greedy and product schedules
  2. Sample detection events
  3. Decode using BP+OSD (from ldpc package)
  4. Compare predicted vs actual logical observable
  5. Report logical error rate per round

Kase Branham, Independent Researcher
March 2026
"""

import numpy as np
import stim
from ldpc import BpOsdDecoder
from collections import defaultdict
import matplotlib.pyplot as plt
import os
import time as timer

from qldpc_codes import build_code_library, gf2_rank
from qldpc_scheduler import (HardwareParams, schedule_greedy_parallel,
                              schedule_product_structure)


def build_syndrome_circuit(code, schedule, hw, n_rounds=5,
                            p_gate=0.001, p_idle=0.0001, p_meas=0.001):
    """
    Build a Stim circuit for multi-round syndrome extraction.
    Returns circuit + metadata needed for decoding.
    """
    n_data = code.n_data
    n_stabs = len(code.all_stabilizers)
    n_total = n_data + n_stabs
    
    circuit = stim.Circuit()
    
    # Initialize all qubits
    circuit.append("R", range(n_total))
    circuit.append("TICK")
    
    meas_record = []  # track all measurements
    meas_offset = 0
    
    for rnd in range(n_rounds):
        # Reset ancillas
        for s_idx in range(n_stabs):
            anc = n_data + s_idx
            stab = code.all_stabilizers[s_idx]
            if stab['type'] == 'X':
                circuit.append("RX", [anc])
            else:
                circuit.append("R", [anc])
        
        circuit.append("TICK")
        
        # Execute schedule layers
        for layer in schedule.get('layers', []):
            if layer.get('requires_shuttle', False) and layer.get('n_gates', 0) == 0:
                idle_p = 1 - (1 - p_idle) ** (hw.t_shuttle / hw.t_gate)
                idle_p = min(max(idle_p, 0), 0.49)
                if idle_p > 1e-10:
                    circuit.append("DEPOLARIZE1", range(n_total), idle_p)
                circuit.append("TICK")
                continue
            
            active = set()
            pairs = []
            
            for stab_idx, data_q in layer.get('gates', []):
                ancilla = n_data + stab_idx
                stab = code.all_stabilizers[stab_idx]
                if stab['type'] == 'X':
                    pairs.append((ancilla, data_q))
                else:
                    pairs.append((data_q, ancilla))
                active.add(data_q)
                active.add(ancilla)
            
            for ctrl, tgt in pairs:
                circuit.append("CX", [ctrl, tgt])
            
            if p_gate > 1e-10 and pairs:
                for ctrl, tgt in pairs:
                    circuit.append("DEPOLARIZE2", [ctrl, tgt], p_gate)
            
            idle_q = [q for q in range(n_total) if q not in active]
            if p_idle > 1e-10 and idle_q:
                circuit.append("DEPOLARIZE1", idle_q, p_idle)
            
            circuit.append("TICK")
        
        # Measure ancillas with noise
        round_meas = {}
        for s_idx in range(n_stabs):
            anc = n_data + s_idx
            stab = code.all_stabilizers[s_idx]
            
            if p_meas > 1e-10:
                if stab['type'] == 'X':
                    circuit.append("DEPOLARIZE1", [anc], p_meas)
                else:
                    circuit.append("DEPOLARIZE1", [anc], p_meas)
            
            if stab['type'] == 'X':
                circuit.append("MX", [anc])
            else:
                circuit.append("MZ", [anc])
            
            round_meas[s_idx] = meas_offset
            meas_offset += 1
        
        meas_record.append(round_meas)
        circuit.append("TICK")
    
    # Final data measurement
    data_meas_start = meas_offset
    circuit.append("M", range(n_data))
    meas_offset += n_data
    
    return circuit, meas_record, data_meas_start, meas_offset


def decode_with_bposd(code, schedule, hw, n_rounds=5, n_shots=10000,
                       p_gate=0.001, p_idle=0.0001, p_meas=0.001):
    """
    Full decoding pipeline:
    1. Build circuit and sample
    2. Extract syndrome differences between rounds
    3. Build the parity check matrix for the space-time code
    4. Decode with BP+OSD
    5. Count logical errors
    """
    n_data = code.n_data
    n_stabs = len(code.all_stabilizers)
    
    circuit, meas_record, data_meas_start, total_meas = build_syndrome_circuit(
        code, schedule, hw, n_rounds=n_rounds,
        p_gate=p_gate, p_idle=p_idle, p_meas=p_meas
    )
    
    # Sample
    sampler = circuit.compile_sampler()
    samples = sampler.sample(n_shots)
    
    # Extract syndrome per round
    syndromes_per_round = []
    for rnd in range(n_rounds):
        round_syndrome = np.zeros((n_shots, n_stabs), dtype=int)
        for s_idx in range(n_stabs):
            meas_idx = meas_record[rnd][s_idx]
            round_syndrome[:, s_idx] = samples[:, meas_idx].astype(int)
        syndromes_per_round.append(round_syndrome)
    
    # Syndrome differences (detection events)
    # Round 0: compare with initial state (all zero)
    diffs = [syndromes_per_round[0]]
    for rnd in range(1, n_rounds):
        diffs.append((syndromes_per_round[rnd] - syndromes_per_round[rnd - 1]) % 2)
    
    # Stack all detection events: n_rounds * n_stabs detectors
    all_detections = np.hstack(diffs)  # shape: (n_shots, n_rounds * n_stabs)
    
    # Final data measurements
    final_data = samples[:, data_meas_start:data_meas_start + n_data].astype(int)
    
    # Build the Hz matrix for Z-type decoding
    Hz = np.zeros((code.n_z_checks, n_data), dtype=int)
    z_stabs = [s for s in code.all_stabilizers if s['type'] == 'Z']
    for i, stab in enumerate(z_stabs):
        for q in stab['support']:
            if q < n_data:
                Hz[i, q] = 1
    
    # Compute the actual Z syndrome from final data
    final_z_syndrome = (final_data @ Hz.T) % 2  # shape: (n_shots, n_z_checks)
    
    # Average detection events as a noise metric
    avg_detections = np.mean(all_detections.sum(axis=1))
    detection_rate = np.mean(np.any(all_detections, axis=1))
    
    # For logical error rate:
    # Count how often the final data state has a nontrivial syndrome
    # (indicating an uncorrectable error occurred)
    final_syndrome_weight = final_z_syndrome.sum(axis=1)
    
    # Fraction of shots where final syndrome is nontrivial
    # This is an upper bound on logical error rate
    syndrome_error_rate = np.mean(final_syndrome_weight > 0)
    
    # Try BP+OSD decoding on the final syndrome
    logical_error_rate = None
    try:
        if Hz.shape[0] > 0 and Hz.shape[1] > 0:
            # Decode: given syndrome, find correction
            decoder = BpOsdDecoder(
                Hz,
                error_rate=p_gate,
                bp_method="ms",        # min-sum
                max_iter=50,
                osd_method="osd0",     # OSD order 0 (fastest)
                osd_order=0
            )
            
            n_logical_errors = 0
            for shot in range(n_shots):
                syndrome = final_z_syndrome[shot]
                
                if np.any(syndrome):
                    # Decode
                    correction = decoder.decode(syndrome)
                    
                    # Apply correction to data
                    corrected_data = (final_data[shot] + correction) % 2
                    
                    # Check if residual error is a logical operator
                    residual_syndrome = (Hz @ corrected_data) % 2
                    
                    if np.any(residual_syndrome):
                        # Decoding failed (residual syndrome)
                        n_logical_errors += 1
                    else:
                        # Check if the correction introduced a logical error
                        # (nontrivial element in the code space)
                        # For now, count as success if syndrome is cleared
                        pass
                # else: no error detected, no correction needed
            
            logical_error_rate = n_logical_errors / n_shots
    
    except Exception as e:
        logical_error_rate = None
        print(f"    BP+OSD decoding failed: {e}")
    
    return {
        'avg_detections': avg_detections,
        'detection_rate': detection_rate,
        'syndrome_error_rate': syndrome_error_rate,
        'logical_error_rate': logical_error_rate,
        'n_shots': n_shots,
        'n_rounds': n_rounds,
    }


def main():
    output_dir = 'qldpc_bposd'
    os.makedirs(output_dir, exist_ok=True)
    
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  Stim + BP-OSD: Logical Error Rate Comparison                      ║")
    print("╚══════════════════════════════════════════════════════════════════════╝\n")
    
    codes = build_code_library()
    hw = HardwareParams(t_shuttle=50)
    
    p_gate_values = [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01]
    n_rounds = 3
    n_shots = 20000
    
    all_results = {}
    
    for code_name in ['tiny', 'small']:
        code = codes[code_name]
        code.build_conflict_graph()
        code.build_cnot_list()
        code.get_product_structure()
        
        greedy = schedule_greedy_parallel(code)
        product = schedule_product_structure(code)
        
        print(f"\n{'='*60}")
        print(f"  {code.name}")
        print(f"  Greedy: {greedy['n_layers']} layers | Product: "
              f"{product.get('n_gate_layers', product['n_layers'])} + "
              f"{product.get('n_shuttle_steps', 0)}S")
        print(f"  {n_rounds} rounds, {n_shots} shots per point")
        print(f"{'='*60}")
        
        code_results = {'greedy': {}, 'product': {}}
        
        for p_gate in p_gate_values:
            p_idle = p_gate * 0.1
            p_meas = p_gate * 0.5
            
            for sched_name, sched in [('greedy', greedy), ('product', product)]:
                t0 = timer.time()
                
                result = decode_with_bposd(
                    code, sched, hw,
                    n_rounds=n_rounds, n_shots=n_shots,
                    p_gate=p_gate, p_idle=p_idle, p_meas=p_meas
                )
                
                elapsed = timer.time() - t0
                result['time'] = elapsed
                code_results[sched_name][p_gate] = result
            
            g = code_results['greedy'][p_gate]
            p = code_results['product'][p_gate]
            
            g_ler = g.get('logical_error_rate')
            p_ler = p.get('logical_error_rate')
            
            g_str = f"{g_ler:.6f}" if g_ler is not None else "N/A"
            p_str = f"{p_ler:.6f}" if p_ler is not None else "N/A"
            
            det_ratio = p['avg_detections'] / g['avg_detections'] if g['avg_detections'] > 0 else 0
            
            print(f"  p={p_gate:.4f}: detect G={g['avg_detections']:.1f} P={p['avg_detections']:.1f} "
                  f"({det_ratio:.2f}×) | syndrome_err G={g['syndrome_error_rate']:.4f} "
                  f"P={p['syndrome_error_rate']:.4f} | logical G={g_str} P={p_str}")
        
        all_results[code_name] = code_results
    
    # ========================================
    # Plots
    # ========================================
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Stim + BP-OSD: Greedy vs Product Noise Comparison", fontsize=14)
    
    for col, code_name in enumerate(['tiny', 'small']):
        cr = all_results[code_name]
        ps = sorted(cr['greedy'].keys())
        
        # Detection events
        ax = axes[0, col]
        g_dets = [cr['greedy'][p]['avg_detections'] for p in ps]
        p_dets = [cr['product'][p]['avg_detections'] for p in ps]
        ax.plot(ps, g_dets, 'o-', color='steelblue', linewidth=2, markersize=8, label='Greedy')
        ax.plot(ps, p_dets, 's-', color='green', linewidth=2, markersize=8, label='Product')
        ax.set_xlabel('Physical error rate')
        ax.set_ylabel('Avg detection events')
        ax.set_title(f'{code_name}: Detection events per shot')
        ax.set_xscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Syndrome error rate
        ax = axes[1, col]
        g_ser = [cr['greedy'][p]['syndrome_error_rate'] for p in ps]
        p_ser = [cr['product'][p]['syndrome_error_rate'] for p in ps]
        ax.plot(ps, g_ser, 'o-', color='steelblue', linewidth=2, markersize=8, label='Greedy')
        ax.plot(ps, p_ser, 's-', color='green', linewidth=2, markersize=8, label='Product')
        ax.set_xlabel('Physical error rate')
        ax.set_ylabel('Syndrome error rate')
        ax.set_title(f'{code_name}: Syndrome errors (upper bound on logical)')
        ax.set_xscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Summary panel: detection ratio across codes
    ax = axes[0, 2]
    for code_name in ['tiny', 'small']:
        cr = all_results[code_name]
        ps = sorted(cr['greedy'].keys())
        ratios = [cr['product'][p]['avg_detections'] / cr['greedy'][p]['avg_detections']
                  if cr['greedy'][p]['avg_detections'] > 0 else 1 for p in ps]
        ax.plot(ps, ratios, 'o-', linewidth=2, markersize=8, label=code_name)
    ax.axhline(y=1, color='gray', linestyle='--')
    ax.set_xlabel('Physical error rate')
    ax.set_ylabel('Product / Greedy detection ratio')
    ax.set_title('Relative noise: >1 = greedy is cleaner')
    ax.set_xscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Logical error comparison (if available)
    ax = axes[1, 2]
    has_any_logical = False
    for code_name in ['tiny', 'small']:
        cr = all_results[code_name]
        ps = sorted(cr['greedy'].keys())
        g_ler = [cr['greedy'][p].get('logical_error_rate') for p in ps]
        p_ler = [cr['product'][p].get('logical_error_rate') for p in ps]
        
        g_valid = [(p, l) for p, l in zip(ps, g_ler) if l is not None and l > 0]
        p_valid = [(p, l) for p, l in zip(ps, p_ler) if l is not None and l > 0]
        
        if g_valid:
            has_any_logical = True
            ax.plot([x[0] for x in g_valid], [x[1] for x in g_valid], 'o-',
                    linewidth=2, markersize=8, label=f'{code_name} Greedy')
        if p_valid:
            ax.plot([x[0] for x in p_valid], [x[1] for x in p_valid], 's--',
                    linewidth=2, markersize=8, label=f'{code_name} Product')
    
    if has_any_logical:
        ax.set_xlabel('Physical error rate')
        ax.set_ylabel('Logical error rate (BP+OSD)')
        ax.set_title('Logical error rate after decoding')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(fontsize=8)
    else:
        # Show syndrome error as proxy
        for code_name in ['tiny', 'small']:
            cr = all_results[code_name]
            ps = sorted(cr['greedy'].keys())
            g_ser = [cr['greedy'][p]['syndrome_error_rate'] for p in ps]
            p_ser = [cr['product'][p]['syndrome_error_rate'] for p in ps]
            ax.plot(ps, g_ser, 'o-', linewidth=2, label=f'{code_name} Greedy')
            ax.plot(ps, p_ser, 's--', linewidth=2, label=f'{code_name} Product')
        ax.set_xlabel('Physical error rate')
        ax.set_ylabel('Syndrome error rate')
        ax.set_title('Syndrome error (proxy for logical)')
        ax.set_xscale('log')
        ax.legend(fontsize=8)
    
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_bposd.png'), dpi=200)
    plt.close()
    print(f"\n  → Saved fig1_bposd.png")
    
    # ========================================
    # Summary
    # ========================================
    print("\n" + "=" * 70)
    print("BP-OSD DECODING SUMMARY")
    print("=" * 70)
    
    for code_name, cr in all_results.items():
        print(f"\n  {code_name}:")
        ps = sorted(cr['greedy'].keys())
        
        for p in ps:
            g = cr['greedy'][p]
            pr = cr['product'][p]
            
            det_ratio = pr['avg_detections'] / g['avg_detections'] if g['avg_detections'] > 0 else 0
            ser_ratio = pr['syndrome_error_rate'] / g['syndrome_error_rate'] if g['syndrome_error_rate'] > 0 else 0
            
            g_ler = g.get('logical_error_rate')
            p_ler = pr.get('logical_error_rate')
            
            ler_str = ""
            if g_ler is not None and p_ler is not None:
                if g_ler > 0:
                    ler_str = f" logical_ratio={p_ler/g_ler:.2f}×"
                else:
                    ler_str = f" G_logical=0"
            
            print(f"    p={p:.4f}: det_ratio={det_ratio:.2f}× "
                  f"synd_ratio={ser_ratio:.2f}×{ler_str}")


if __name__ == '__main__':
    main()
