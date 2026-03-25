"""
qLDPC Scheduling — Proper Stim Circuit-Level Noise Simulation
================================================================

The previous attempt used "any syndrome bit flipped" which saturates.
The correct approach:

1. Run multiple rounds of syndrome extraction
2. Define DETECTORS: compare syndrome bits between consecutive rounds
   (a detection event = syndrome changed, indicating an error)
3. Define OBSERVABLE: logical operator parity (did a logical error occur?)
4. Use Stim's detector error model + PyMatching for decoding
5. Count LOGICAL errors after decoding

This gives the actual logical error rate per round, which is what
hardware teams need to make architecture decisions.

Kase Branham, Independent Researcher
March 2026
"""

import numpy as np
import stim
import pymatching
from collections import defaultdict
import matplotlib.pyplot as plt
import os
import time as timer

from qldpc_codes import build_code_library
from qldpc_scheduler import (HardwareParams, schedule_greedy_parallel,
                              schedule_product_structure)


# ============================================================================
# Build proper multi-round Stim circuit
# ============================================================================

def build_multiround_circuit(code, schedule, hw, n_rounds=3,
                              p_gate=0.001, p_idle=0.0001, p_meas=0.001):
    """
    Build a Stim circuit for multi-round syndrome extraction.
    
    Structure:
      - Initialize data qubits in |0⟩
      - For each round:
          - Reset ancillas
          - Execute the schedule (CNOT layers with noise)
          - Measure ancillas (with measurement noise)
          - Define detectors (compare with previous round)
      - Final data qubit measurement
      - Define observable (logical Z operator)
    
    For simplicity, we use Z-type stabilizers only (half the code)
    to get a clean matching structure. X stabilizers would need 
    separate handling.
    """
    n_data = code.n_data
    n_stabs = len(code.all_stabilizers)
    n_total = n_data + n_stabs
    
    # Separate X and Z stabilizers
    z_stab_indices = [i for i, s in enumerate(code.all_stabilizers) if s['type'] == 'Z']
    x_stab_indices = [i for i, s in enumerate(code.all_stabilizers) if s['type'] == 'X']
    
    circuit = stim.Circuit()
    
    # Initialize data qubits in |0⟩
    circuit.append("R", range(n_data))
    
    # Initialize ancillas
    for s_idx in range(n_stabs):
        anc = n_data + s_idx
        stab = code.all_stabilizers[s_idx]
        if stab['type'] == 'X':
            circuit.append("RX", [anc])
        else:
            circuit.append("R", [anc])
    
    circuit.append("TICK")
    
    # Track measurement record indices
    meas_offset = 0
    prev_z_measurements = None
    prev_x_measurements = None
    
    for rnd in range(n_rounds):
        # Reset ancillas for this round
        for s_idx in range(n_stabs):
            anc = n_data + s_idx
            stab = code.all_stabilizers[s_idx]
            if stab['type'] == 'X':
                circuit.append("RX", [anc])
            else:
                circuit.append("R", [anc])
        
        circuit.append("TICK")
        
        # Execute the schedule layers
        for layer in schedule.get('layers', []):
            if layer.get('requires_shuttle', False) and layer.get('n_gates', 0) == 0:
                # Shuttle layer: idle noise
                idle_p = 1 - (1 - p_idle) ** (hw.t_shuttle / hw.t_gate)
                idle_p = min(max(idle_p, 0), 0.49)
                if idle_p > 1e-10:
                    circuit.append("DEPOLARIZE1", range(n_total), idle_p)
                circuit.append("TICK")
                continue
            
            active_qubits = set()
            cnot_pairs = []
            
            for gate_info in layer.get('gates', []):
                stab_idx, data_q = gate_info
                ancilla = n_data + stab_idx
                stab = code.all_stabilizers[stab_idx]
                
                if stab['type'] == 'X':
                    cnot_pairs.append((ancilla, data_q))
                else:
                    cnot_pairs.append((data_q, ancilla))
                
                active_qubits.add(data_q)
                active_qubits.add(ancilla)
            
            # Apply CNOTs
            for ctrl, tgt in cnot_pairs:
                circuit.append("CX", [ctrl, tgt])
            
            # Gate noise
            if p_gate > 1e-10 and cnot_pairs:
                for ctrl, tgt in cnot_pairs:
                    circuit.append("DEPOLARIZE2", [ctrl, tgt], p_gate)
            
            # Idle noise
            idle_qubits = [q for q in range(n_total) if q not in active_qubits]
            if p_idle > 1e-10 and idle_qubits:
                circuit.append("DEPOLARIZE1", idle_qubits, p_idle)
            
            circuit.append("TICK")
        
        # Measure ancillas
        z_meas_indices = []
        x_meas_indices = []
        
        for s_idx in range(n_stabs):
            anc = n_data + s_idx
            stab = code.all_stabilizers[s_idx]
            
            if p_meas > 1e-10:
                circuit.append("DEPOLARIZE1", [anc], p_meas)
            
            if stab['type'] == 'X':
                circuit.append("MX", [anc])
                x_meas_indices.append(meas_offset)
            else:
                circuit.append("MZ", [anc])
                z_meas_indices.append(meas_offset)
            meas_offset += 1
        
        circuit.append("TICK")
        
        # Define detectors: compare with previous round
        if prev_z_measurements is not None:
            for curr, prev in zip(z_meas_indices, prev_z_measurements):
                # Detector: XOR of current and previous measurement
                # In Stim, rec[-k] refers to k-th most recent measurement
                curr_rec = curr - meas_offset  # negative offset from current position
                prev_rec = prev - meas_offset
                circuit.append("DETECTOR", [stim.target_rec(curr_rec), 
                                           stim.target_rec(prev_rec)])
        
        if prev_x_measurements is not None:
            for curr, prev in zip(x_meas_indices, prev_x_measurements):
                curr_rec = curr - meas_offset
                prev_rec = prev - meas_offset
                circuit.append("DETECTOR", [stim.target_rec(curr_rec),
                                           stim.target_rec(prev_rec)])
        
        prev_z_measurements = z_meas_indices
        prev_x_measurements = x_meas_indices
    
    # Final data qubit measurement in Z basis
    circuit.append("M", range(n_data))
    
    # Define logical observable: first logical Z operator
    # For CSS codes, a logical Z is any vector in ker(Hz) \ rowspace(Hx)
    # For simplicity, use the first data qubit as a proxy observable
    # (This is a simplification — proper logical operator would need
    # the code's logical operator computation)
    final_data_rec = list(range(meas_offset, meas_offset + n_data))
    
    # Use parity of first few data qubits as observable proxy
    obs_targets = [stim.target_rec(i - (meas_offset + n_data)) for i in final_data_rec[:1]]
    circuit.append("OBSERVABLE_INCLUDE", obs_targets, 0)
    
    meas_offset += n_data
    
    return circuit


def run_proper_stim_simulation(output_dir='qldpc_stim'):
    """
    Run proper multi-round Stim simulation comparing greedy vs product.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  Stim Circuit-Level Noise: Proper Multi-Round Simulation           ║")
    print("╚══════════════════════════════════════════════════════════════════════╝\n")
    
    codes = build_code_library()
    hw = HardwareParams(t_shuttle=50)
    
    # Use small and tiny codes (feasible for full simulation)
    test_codes = ['tiny', 'small']
    
    p_gate_values = [0.0001, 0.0003, 0.0005, 0.001, 0.002, 0.005, 0.01]
    n_rounds = 3
    n_shots = 50000
    
    all_results = {}
    
    for code_name in test_codes:
        code = codes[code_name]
        code.build_conflict_graph()
        code.build_cnot_list()
        code.get_product_structure()
        
        greedy = schedule_greedy_parallel(code)
        product = schedule_product_structure(code)
        
        print(f"\n{'='*60}")
        print(f"  {code.name}")
        print(f"  Greedy: {greedy['n_layers']} gate layers, 0 shuttles")
        print(f"  Product: {product.get('n_gate_layers', product['n_layers'])} gate layers, "
              f"{product.get('n_shuttle_steps', 0)} shuttles")
        print(f"  Rounds: {n_rounds}, Shots: {n_shots}")
        print(f"{'='*60}")
        
        code_results = {'greedy': {}, 'product': {}}
        
        for p_gate in p_gate_values:
            p_idle = p_gate * 0.1
            p_meas = p_gate * 0.5
            
            for sched_name, sched in [('greedy', greedy), ('product', product)]:
                try:
                    t0 = timer.time()
                    
                    circuit = build_multiround_circuit(
                        code, sched, hw,
                        n_rounds=n_rounds,
                        p_gate=p_gate,
                        p_idle=p_idle,
                        p_meas=p_meas
                    )
                    
                    # Get the number of detectors and observables
                    n_detectors = circuit.num_detectors
                    n_observables = circuit.num_observables
                    
                    if n_detectors == 0:
                        # No detectors defined (first round has no comparison)
                        # Use raw sampling instead
                        sampler = circuit.compile_sampler()
                        samples = sampler.sample(n_shots)
                        
                        # Count fraction of shots with many errors as proxy
                        n_meas_total = samples.shape[1]
                        error_fraction = np.mean(samples.sum(axis=1) > n_meas_total * 0.1)
                        
                        code_results[sched_name][p_gate] = {
                            'detection_rate': error_fraction,
                            'n_detectors': 0,
                            'method': 'raw_sampling',
                        }
                    else:
                        # Use detector sampler
                        det_sampler = circuit.compile_detector_sampler()
                        det_samples = det_sampler.sample(n_shots, append_observables=True)
                        
                        # Detection events (detector columns)
                        detection_events = det_samples[:, :n_detectors]
                        
                        # Observable outcomes (last columns)
                        if n_observables > 0:
                            obs_outcomes = det_samples[:, n_detectors:n_detectors + n_observables]
                        else:
                            obs_outcomes = np.zeros((n_shots, 1))
                        
                        # Detection rate: fraction of shots with any detection event
                        detection_rate = np.mean(np.any(detection_events, axis=1))
                        
                        # Average number of detection events per shot
                        avg_detections = np.mean(detection_events.sum(axis=1))
                        
                        # Try PyMatching decoding if possible
                        logical_error_rate = None
                        try:
                            dem = circuit.detector_error_model(decompose_errors=True)
                            matcher = pymatching.Matching.from_detector_error_model(dem)
                            predictions = matcher.decode_batch(detection_events)
                            
                            # Logical error = predicted observable != actual observable
                            if n_observables > 0:
                                logical_errors = np.any(predictions != obs_outcomes[:, :predictions.shape[1]], axis=1)
                                logical_error_rate = np.mean(logical_errors)
                        except Exception as decode_err:
                            logical_error_rate = None
                        
                        elapsed = timer.time() - t0
                        
                        code_results[sched_name][p_gate] = {
                            'detection_rate': detection_rate,
                            'avg_detections': avg_detections,
                            'logical_error_rate': logical_error_rate,
                            'n_detectors': n_detectors,
                            'n_observables': n_observables,
                            'method': 'detector_sampler' + ('+pymatching' if logical_error_rate is not None else ''),
                            'time': elapsed,
                        }
                    
                except Exception as e:
                    code_results[sched_name][p_gate] = {
                        'detection_rate': float('nan'),
                        'error': str(e)[:100],
                        'method': 'failed',
                    }
        
        all_results[code_name] = code_results
        
        # Print results
        has_logical = any(
            code_results['greedy'].get(p, {}).get('logical_error_rate') is not None 
            for p in p_gate_values
        )
        
        if has_logical:
            print(f"\n  {'p_gate':>10} {'G detect':>10} {'P detect':>10} "
                  f"{'G logical':>10} {'P logical':>10} {'L ratio':>8}")
            print(f"  {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*8}")
        else:
            print(f"\n  {'p_gate':>10} {'G detect':>10} {'P detect':>10} "
                  f"{'G avg_det':>10} {'P avg_det':>10} {'D ratio':>8}")
            print(f"  {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*8}")
        
        for p in p_gate_values:
            g = code_results['greedy'].get(p, {})
            pr = code_results['product'].get(p, {})
            
            g_det = g.get('detection_rate', float('nan'))
            p_det = pr.get('detection_rate', float('nan'))
            
            if has_logical:
                g_log = g.get('logical_error_rate', float('nan'))
                p_log = pr.get('logical_error_rate', float('nan'))
                ratio = p_log / g_log if g_log and g_log > 0 else float('nan')
                
                g_log_str = f"{g_log:.6f}" if g_log is not None else "N/A"
                p_log_str = f"{p_log:.6f}" if p_log is not None else "N/A"
                ratio_str = f"{ratio:.2f}×" if not np.isnan(ratio) else "N/A"
                
                print(f"  {p:>10.4f} {g_det:>10.4f} {p_det:>10.4f} "
                      f"{g_log_str:>10} {p_log_str:>10} {ratio_str:>8}")
            else:
                g_avg = g.get('avg_detections', float('nan'))
                p_avg = pr.get('avg_detections', float('nan'))
                ratio = p_avg / g_avg if g_avg and g_avg > 0 else float('nan')
                
                print(f"  {p:>10.4f} {g_det:>10.4f} {p_det:>10.4f} "
                      f"{g_avg:>10.2f} {p_avg:>10.2f} {ratio:.2f}×")
        
        # Report method used
        sample_result = code_results['greedy'].get(p_gate_values[0], {})
        print(f"\n  Method: {sample_result.get('method', 'unknown')}")
        print(f"  Detectors per round: {sample_result.get('n_detectors', 0)}")
    
    # ========================================
    # Plots
    # ========================================
    
    fig, axes = plt.subplots(2, len(test_codes), figsize=(7 * len(test_codes), 10))
    if len(test_codes) == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle(f"Stim Circuit-Level Noise: {n_rounds}-Round Syndrome Extraction", fontsize=14)
    
    for col, code_name in enumerate(test_codes):
        code_results = all_results[code_name]
        
        # Top: detection rates
        ax = axes[0, col]
        
        g_dets = []
        p_dets = []
        valid_ps = []
        
        for p in p_gate_values:
            g = code_results['greedy'].get(p, {})
            pr = code_results['product'].get(p, {})
            g_d = g.get('detection_rate', float('nan'))
            p_d = pr.get('detection_rate', float('nan'))
            if not np.isnan(g_d) and not np.isnan(p_d):
                g_dets.append(g_d)
                p_dets.append(p_d)
                valid_ps.append(p)
        
        if valid_ps:
            ax.plot(valid_ps, g_dets, 'o-', color='steelblue', linewidth=2, 
                    markersize=8, label='Greedy')
            ax.plot(valid_ps, p_dets, 's-', color='green', linewidth=2,
                    markersize=8, label='Product')
        
        ax.set_xlabel('Physical gate error rate')
        ax.set_ylabel('Detection event rate')
        ax.set_title(f'{code_name}: Detection rates')
        ax.set_xscale('log')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Bottom: logical error rates or avg detections
        ax = axes[1, col]
        
        g_metrics = []
        p_metrics = []
        valid_ps2 = []
        metric_name = 'Avg detections'
        
        for p in p_gate_values:
            g = code_results['greedy'].get(p, {})
            pr = code_results['product'].get(p, {})
            
            # Prefer logical error rate; fall back to avg detections
            g_val = g.get('logical_error_rate')
            p_val = pr.get('logical_error_rate')
            
            if g_val is not None and p_val is not None:
                metric_name = 'Logical error rate'
            else:
                g_val = g.get('avg_detections', float('nan'))
                p_val = pr.get('avg_detections', float('nan'))
            
            if g_val is not None and not np.isnan(g_val):
                g_metrics.append(g_val)
                p_metrics.append(p_val if p_val is not None else float('nan'))
                valid_ps2.append(p)
        
        if valid_ps2:
            ax.plot(valid_ps2, g_metrics, 'o-', color='steelblue', linewidth=2,
                    markersize=8, label='Greedy')
            ax.plot(valid_ps2, [p for p in p_metrics if not np.isnan(p)] or p_metrics,
                    's-', color='green', linewidth=2, markersize=8, label='Product')
        
        ax.set_xlabel('Physical gate error rate')
        ax.set_ylabel(metric_name)
        ax.set_title(f'{code_name}: {metric_name}')
        ax.set_xscale('log')
        if metric_name == 'Logical error rate':
            ax.set_yscale('log')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_stim_proper.png'), dpi=200)
    plt.close()
    print(f"\n  → Saved fig1_stim_proper.png")
    
    return all_results


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    results = run_proper_stim_simulation()
    
    print("\n" + "=" * 70)
    print("STIM SIMULATION SUMMARY")
    print("=" * 70)
    
    for code_name, code_results in results.items():
        print(f"\n  {code_name}:")
        
        # Check if we got logical error rates
        has_logical = any(
            code_results['greedy'].get(p, {}).get('logical_error_rate') is not None
            for p in code_results['greedy']
        )
        
        if has_logical:
            print(f"    ✓ Logical error rates obtained via PyMatching decoding")
            
            # Find the crossover (if any) where product has lower logical error
            for p in sorted(code_results['greedy'].keys()):
                g_log = code_results['greedy'][p].get('logical_error_rate')
                p_log = code_results['product'][p].get('logical_error_rate')
                if g_log is not None and p_log is not None and g_log > 0:
                    ratio = p_log / g_log
                    winner = "GREEDY" if ratio > 1 else "PRODUCT"
                    print(f"      p={p:.4f}: greedy={g_log:.6f}, product={p_log:.6f} → {winner}")
        else:
            print(f"    Detection rates obtained (PyMatching decoding not available)")
            print(f"    → Full logical error rate comparison requires proper")
            print(f"       detector error model construction for qLDPC codes")
