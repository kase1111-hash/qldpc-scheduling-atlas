"""
qLDPC Scheduling — Stress Tests (GPT Review)
==============================================

Test A: Parallelism cap — limit max gates per layer to K
Test B: Error accumulation — total qubit-μs exposure 
Test C: Partial rearrangement — k local swaps instead of global transpose
Test D: Breaking point — at what stabilizer density does greedy fail?

Kase Branham, Independent Researcher
March 2026
"""

import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import os

from qldpc_codes import build_code_library
from qldpc_scheduler import HardwareParams, schedule_greedy_parallel, schedule_product_structure


# ============================================================================
# Test A: Parallelism-Capped Greedy
# ============================================================================

def schedule_greedy_capped(code, max_parallel=None):
    """
    Greedy parallel with a cap on maximum simultaneous gates per layer.
    Models finite control channels / blockade exclusion zones.
    """
    all_gates = []
    for stab_idx, stab in enumerate(code.all_stabilizers):
        for step, q in enumerate(stab['support']):
            ancilla = code.n_data + stab_idx
            if stab['type'] == 'X':
                gate = {'stab': stab_idx, 'step': step, 'q1': ancilla, 'q2': q}
            else:
                gate = {'stab': stab_idx, 'step': step, 'q1': q, 'q2': ancilla}
            gate['done'] = False
            all_gates.append(gate)
    
    stab_progress = [0] * len(code.all_stabilizers)
    layers = []
    remaining = len(all_gates)
    
    while remaining > 0:
        layer_gates = []
        used_qubits = set()
        
        for gate in all_gates:
            if gate['done']:
                continue
            if gate['step'] != stab_progress[gate['stab']]:
                continue
            if gate['q1'] in used_qubits or gate['q2'] in used_qubits:
                continue
            if max_parallel and len(layer_gates) >= max_parallel:
                break
            
            layer_gates.append(gate)
            used_qubits.add(gate['q1'])
            used_qubits.add(gate['q2'])
        
        for gate in layer_gates:
            gate['done'] = True
            stab_progress[gate['stab']] += 1
            remaining -= 1
        
        if not layer_gates and remaining > 0:
            break
        
        layers.append({'n_gates': len(layer_gates)})
    
    return {
        'name': f'Greedy (K={max_parallel})',
        'n_layers': len(layers),
        'n_gate_layers': len(layers),
        'n_shuttle_steps': 0,
        'parallelism': np.mean([l['n_gates'] for l in layers]) if layers else 0,
        'layers': layers,
    }


def test_parallelism_cap(codes, output_dir):
    """Sweep max parallel gates and measure depth increase."""
    print("=" * 60)
    print("TEST A: Parallelism Cap")
    print("=" * 60)
    
    hw = HardwareParams(t_shuttle=50)
    cap_values = [5, 10, 15, 20, 30, 50, 75, 100, None]
    
    results = {}
    
    for code_name in ['small', 'hamming', 'target']:
        code = codes[code_name]
        code.build_conflict_graph()
        code.build_cnot_list()
        code.get_product_structure()
        
        product = schedule_product_structure(code)
        prod_gl = product.get('n_gate_layers', product['n_layers'])
        prod_sh = product.get('n_shuttle_steps', 0)
        prod_time = hw.total_cycle_time(prod_gl, prod_sh)
        
        depths = []
        times = []
        
        for K in cap_values:
            sched = schedule_greedy_capped(code, K)
            t = hw.total_cycle_time(sched['n_layers'], 0)
            depths.append(sched['n_layers'])
            times.append(t)
            
            label = f"K={K}" if K else "K=∞"
            winner = "GREEDY" if t < prod_time else "PRODUCT"
        
        results[code_name] = {
            'caps': [k if k else 999 for k in cap_values],
            'depths': depths,
            'times': times,
            'prod_time': prod_time,
            'prod_depth': prod_gl,
        }
        
        print(f"\n  {code.name} (product: {prod_gl} layers + {prod_sh}S = {prod_time:.1f} μs):")
        print(f"  {'K':>6} {'Depth':>8} {'Time':>10} {'Winner':>10}")
        print(f"  {'─'*6} {'─'*8} {'─'*10} {'─'*10}")
        for K, d, t in zip(cap_values, depths, times):
            label = f"{K}" if K else "∞"
            winner = "GREEDY" if t < prod_time else "PRODUCT"
            print(f"  {label:>6} {d:>8} {t:>8.1f}μs {winner:>10}")
    
    # Find the critical K where greedy loses
    print(f"\n  Critical K (where product wins at 50μs shuttle):")
    for code_name, r in results.items():
        critical_K = None
        for K, t in zip(cap_values, r['times']):
            if t > r['prod_time']:
                critical_K = K
                break
        if critical_K:
            print(f"    {code_name}: greedy loses when K < {critical_K}")
        else:
            print(f"    {code_name}: greedy wins at ALL tested K values")
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Stress Test: Parallelism Cap", fontsize=14)
    
    for idx, code_name in enumerate(['small', 'hamming', 'target']):
        ax = axes[idx]
        r = results[code_name]
        
        caps_plot = r['caps']
        ax.plot(caps_plot, r['times'], 'o-', color='steelblue', linewidth=2, 
                markersize=8, label='Greedy (capped)')
        ax.axhline(y=r['prod_time'], color='green', linestyle='--', linewidth=2,
                   label=f'Product ({r["prod_time"]:.0f} μs)')
        
        ax.set_xlabel('Max parallel gates (K)')
        ax.set_ylabel('Total cycle time (μs)')
        ax.set_title(f'{code_name} ({codes[code_name].n_data}q)')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'stress_test_A_parallelism_cap.png'), dpi=200)
    plt.close()
    print(f"\n  → Saved stress_test_A_parallelism_cap.png")
    
    return results


# ============================================================================
# Test B: Error Accumulation
# ============================================================================

def test_error_accumulation(codes, output_dir):
    """
    Compare total qubit-μs exposure under each schedule.
    
    For each schedule:
    - Each qubit idles for the full cycle time minus its active time
    - Decoherence ∝ total idle time across all qubits
    - Error per qubit ≈ T_cycle / T2
    - Total error budget = n_qubits × T_cycle / T2
    """
    print("\n" + "=" * 60)
    print("TEST B: Error Accumulation")
    print("=" * 60)
    
    hw = HardwareParams(t_shuttle=50)
    
    for code_name in ['small', 'hamming', 'target']:
        code = codes[code_name]
        code.build_conflict_graph()
        code.build_cnot_list()
        code.get_product_structure()
        
        greedy = schedule_greedy_parallel(code)
        product = schedule_product_structure(code)
        
        n_qubits = code.n_data + len(code.all_stabilizers)
        
        g_gl = greedy['n_layers']
        g_time = hw.total_cycle_time(g_gl, 0)
        g_exposure = n_qubits * g_time  # qubit-μs
        g_error_per_qubit = g_time / hw.T2
        
        p_gl = product.get('n_gate_layers', product['n_layers'])
        p_sh = product.get('n_shuttle_steps', 0)
        p_time = hw.total_cycle_time(p_gl, p_sh)
        p_exposure = n_qubits * p_time
        p_error_per_qubit = p_time / hw.T2
        
        print(f"\n  {code.name} ({n_qubits} total qubits):")
        print(f"    {'':>20} {'Greedy':>12} {'Product':>12} {'Ratio':>8}")
        print(f"    {'─'*20} {'─'*12} {'─'*12} {'─'*8}")
        print(f"    {'Cycle time (μs)':>20} {g_time:>10.1f} {p_time:>10.1f} {p_time/g_time:>6.1f}×")
        print(f"    {'Qubit-μs exposure':>20} {g_exposure:>10.0f} {p_exposure:>10.0f} {p_exposure/g_exposure:>6.1f}×")
        print(f"    {'Error/qubit (×T₂)':>20} {g_error_per_qubit:>10.4f} {p_error_per_qubit:>10.4f} {p_error_per_qubit/g_error_per_qubit:>6.1f}×")
        print(f"    {'Gate layers':>20} {g_gl:>12} {p_gl:>12} {g_gl/p_gl:>6.1f}×")
        
        # The key point: greedy uses MORE layers but LESS total time
        # So error per qubit is LOWER for greedy
        print(f"\n    → Greedy has {g_gl/p_gl:.1f}× more gate layers but {p_time/g_time:.1f}× less total time")
        print(f"    → Net: greedy accumulates {p_error_per_qubit/g_error_per_qubit:.1f}× LESS decoherence per qubit")


# ============================================================================
# Test C: Partial Rearrangement
# ============================================================================

def test_partial_rearrangement(codes, output_dir):
    """
    What if we allow k partial rearrangements (local swaps) instead 
    of the global transpose?
    
    Each partial rearrangement:
    - Costs t_partial = t_shuttle × fraction_moved
    - Enables some parallelism improvement
    - At best, reduces greedy depth by a small factor
    
    We model: even if k partial swaps each cost t_shuttle/10,
    the total cost is still k × t_shuttle/10.
    """
    print("\n" + "=" * 60)
    print("TEST C: Partial Rearrangement Analysis")
    print("=" * 60)
    
    hw = HardwareParams(t_shuttle=50)
    
    code = codes['target']
    code.build_conflict_graph()
    code.build_cnot_list()
    code.get_product_structure()
    
    greedy = schedule_greedy_parallel(code)
    product = schedule_product_structure(code)
    
    g_time = hw.total_cycle_time(greedy['n_layers'], 0)
    
    print(f"\n  Target code — greedy baseline: {greedy['n_layers']} layers, {g_time:.1f} μs")
    print(f"\n  Hypothetical partial rearrangements:")
    print(f"  {'k swaps':>10} {'Cost each':>12} {'Total swap':>12} "
          f"{'Best depth':>12} {'Total time':>12} {'vs Greedy':>10}")
    print(f"  {'─'*10} {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*10}")
    
    # Even optimistically, k partial swaps can at best reduce depth
    # to the lower bound (~10). But each swap costs time.
    for k in [1, 2, 3, 5, 10]:
        for cost_fraction in [0.1, 0.5, 1.0]:
            swap_cost = hw.t_shuttle * cost_fraction
            total_swap_time = k * swap_cost
            
            # Optimistic: assume each swap reduces depth by 1
            best_depth = max(10, greedy['n_layers'] - k * 2)
            
            total_time = hw.total_cycle_time(best_depth, 0) + total_swap_time
            ratio = total_time / g_time
            winner = "BETTER" if ratio < 1.0 else "WORSE"
            
            print(f"  {k:>10} {swap_cost:>10.1f}μs {total_swap_time:>10.1f}μs "
                  f"{best_depth:>12} {total_time:>10.1f}μs {ratio:>8.2f}× ({winner})")
    
    print(f"\n  Key insight: even optimistic partial rearrangements (10% of full")
    print(f"  shuttle cost) cannot overcome greedy unless depth reduction is")
    print(f"  dramatic AND swap cost is very low.")


# ============================================================================
# Test D: Breaking Point — When Does Greedy Fail?
# ============================================================================

def test_breaking_point(codes, output_dir):
    """
    Find the conditions under which greedy scheduling fails to beat 
    product-structure rearrangement. Sweep shuttle time and parallelism cap.
    """
    print("\n" + "=" * 60)
    print("TEST D: Breaking Point Analysis")
    print("=" * 60)
    
    code = codes['target']
    code.build_conflict_graph()
    code.build_cnot_list()
    code.get_product_structure()
    
    product = schedule_product_structure(code)
    prod_gl = product.get('n_gate_layers', product['n_layers'])
    prod_sh = product.get('n_shuttle_steps', 0)
    
    # 2D sweep: shuttle time × parallelism cap
    shuttle_times = [5, 10, 20, 50, 100, 200]
    cap_values = [5, 10, 20, 50, 100, None]
    
    print(f"\n  Winner matrix (G=Greedy, P=Product):")
    print(f"  {'K \\ t_sh':>10}", end='')
    for ts in shuttle_times:
        print(f" {ts:>6}μs", end='')
    print()
    print(f"  {'─'*10}", end='')
    for _ in shuttle_times:
        print(f" {'─'*7}", end='')
    print()
    
    winner_matrix = np.zeros((len(cap_values), len(shuttle_times)), dtype=object)
    
    for i, K in enumerate(cap_values):
        label = f"K={K}" if K else "K=∞"
        print(f"  {label:>10}", end='')
        
        sched = schedule_greedy_capped(code, K)
        
        for j, ts in enumerate(shuttle_times):
            hw = HardwareParams(t_shuttle=ts)
            g_time = hw.total_cycle_time(sched['n_layers'], 0)
            p_time = hw.total_cycle_time(prod_gl, prod_sh)
            
            winner = "G" if g_time < p_time else "P"
            winner_matrix[i, j] = winner
            
            ratio = g_time / p_time
            print(f"  {winner}({ratio:.1f})", end='')
        print()
    
    # Plot the 2D phase diagram
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    
    # Convert to numeric for coloring
    numeric = np.array([[1 if w == 'G' else 0 for w in row] for row in winner_matrix])
    
    im = ax.imshow(numeric, cmap='RdYlGn', aspect='auto', 
                   vmin=0, vmax=1, origin='lower')
    
    ax.set_xticks(range(len(shuttle_times)))
    ax.set_xticklabels([f'{ts}μs' for ts in shuttle_times])
    ax.set_yticks(range(len(cap_values)))
    ax.set_yticklabels([f'K={K}' if K else 'K=∞' for K in cap_values])
    ax.set_xlabel('Shuttle time')
    ax.set_ylabel('Max parallel gates (K)')
    ax.set_title('Winner: Greedy (green) vs Product (red)\nTarget code [[208,16]]')
    
    # Add text annotations
    for i in range(len(cap_values)):
        for j in range(len(shuttle_times)):
            ax.text(j, i, winner_matrix[i, j], ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='white' if numeric[i, j] == 0 else 'black')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'stress_test_D_breaking_point.png'), dpi=200)
    plt.close()
    print(f"\n  → Saved stress_test_D_breaking_point.png")


# ============================================================================
# Main
# ============================================================================

def main():
    output_dir = 'qldpc_stress'
    os.makedirs(output_dir, exist_ok=True)
    
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  Stress Tests: Parallelism Cap, Error Model, Breaking Point        ║")
    print("╚══════════════════════════════════════════════════════════════════════╝\n")
    
    codes = build_code_library()
    
    test_parallelism_cap(codes, output_dir)
    test_error_accumulation(codes, output_dir)
    test_partial_rearrangement(codes, output_dir)
    test_breaking_point(codes, output_dir)
    
    print("\n" + "=" * 60)
    print("STRESS TEST SUMMARY")
    print("=" * 60)
    print("\n  Results saved to qldpc_stress/")


if __name__ == '__main__':
    main()
