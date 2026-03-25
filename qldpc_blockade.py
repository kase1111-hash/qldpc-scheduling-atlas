"""
qLDPC Scheduling — Blockade-Aware Conflict Model
===================================================

The critical test: add Rydberg blockade radius constraints to the 
scheduling model and see if greedy zero-shuttling still wins.

Physical model:
  - All qubits (data + ancilla) placed on a 2D grid
  - Two gates conflict if ANY qubit in gate A is within blockade 
    radius R_b of ANY qubit in gate B
  - This is strictly denser than the code conflict graph
  - Greedy scheduling must respect BOTH code conflicts AND blockade conflicts

Layout strategies:
  A. Interleaved grid: data and ancilla qubits on a unified 2D lattice
  B. Sector layout: left sector, right sector, ancilla zones
  C. Optimized: minimize total stabilizer span

Key questions:
  1. How much does greedy depth increase under blockade constraints?
  2. Does product structure degrade less (structured geometry)?
  3. Where is the new crossover?

Kase Branham, Independent Researcher
March 2026
"""

import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import os
import time as timer

from qldpc_codes import HGPCode, build_code_library
from qldpc_scheduler import (HardwareParams, schedule_product_structure,
                              _dsatur_coloring)


# ============================================================================
# Physical 2D Layout
# ============================================================================

class PhysicalLayout:
    """
    Assign physical 2D coordinates to all qubits in an HGP code.
    
    For an HGP code from H1 (r1 x n1) and H2 (r2 x n2):
      - Left sector data: n1 x n2 qubits
      - Right sector data: r1 x r2 qubits
      - X ancillas: r1 x n2
      - Z ancillas: n1 x r2
    
    Total qubits: n1*n2 + r1*r2 + r1*n2 + n1*r2
    
    Layout strategy: unified grid with sectors arranged as:
    
      [  X ancillas (r1 x n2)  ] [  gap  ]
      [  Left data (n1 x n2)   ] [ Right data (r1 x r2) ]
      [  Z ancillas (n1 x r2)  ] [  gap  ]
    
    This places each ancilla near its data qubits in at least 
    one direction (row or column).
    """
    
    def __init__(self, code, atom_spacing=4.0):
        """
        Parameters:
            code: HGPCode instance
            atom_spacing: distance between adjacent atoms (μm)
        """
        self.code = code
        self.spacing = atom_spacing
        self.positions = {}  # qubit_id -> (x, y) in μm
        
        self._build_layout()
    
    def _build_layout(self):
        """Build the interleaved grid layout."""
        n1, n2 = self.code.n1, self.code.n2
        r1, r2 = self.code.r1, self.code.r2
        s = self.spacing
        gap = 2  # grid units gap between sectors
        
        # Left sector data qubits: rows 0..n1-1, cols 0..n2-1
        for i in range(n1):
            for j in range(n2):
                q_idx = i * n2 + j
                self.positions[q_idx] = (j * s, i * s)
        
        # Right sector data qubits: rows 0..r1-1, cols n2+gap..n2+gap+r2-1
        for a in range(r1):
            for b in range(r2):
                q_idx = self.code.n_left + a * r2 + b
                self.positions[q_idx] = ((n2 + gap + b) * s, a * s)
        
        # X ancillas: positioned above the left sector
        # X ancilla (a, j) is at row -(gap+a), col j  (above left sector)
        n_data = self.code.n_data
        for a in range(r1):
            for j in range(n2):
                anc_idx = n_data + a * n2 + j  # X ancilla index
                self.positions[anc_idx] = (j * s, -(gap + r1 - a) * s)
        
        # Z ancillas: positioned below the left sector
        # Z ancilla (i, b) is at row n1+gap+i, col b
        n_x_anc = self.code.n_x_checks
        for i in range(n1):
            for b in range(r2):
                anc_idx = n_data + n_x_anc + i * r2 + b
                self.positions[anc_idx] = (b * s, (n1 + gap + i) * s)
    
    def distance(self, q1, q2):
        """Euclidean distance between two qubits."""
        if q1 not in self.positions or q2 not in self.positions:
            return float('inf')
        p1 = self.positions[q1]
        p2 = self.positions[q2]
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def max_stabilizer_span(self):
        """Maximum distance between any two qubits in any stabilizer's support."""
        max_span = 0
        for stab in self.code.all_stabilizers:
            ancilla = self.code.n_data + stab['check_idx']
            if stab['type'] == 'Z':
                ancilla = self.code.n_data + self.code.n_x_checks + stab['check_idx']
            
            all_q = stab['support'] + [ancilla]
            for i, q1 in enumerate(all_q):
                for q2 in all_q[i+1:]:
                    d = self.distance(q1, q2)
                    if d > max_span:
                        max_span = d
        return max_span
    
    def gate_reach_statistics(self):
        """Statistics on the distances between ancilla and data qubits for each gate."""
        distances = []
        for stab_idx, stab in enumerate(self.code.all_stabilizers):
            ancilla = self.code.n_data + stab_idx
            for q in stab['support']:
                d = self.distance(ancilla, q)
                distances.append(d)
        
        return {
            'min': np.min(distances),
            'max': np.max(distances),
            'mean': np.mean(distances),
            'median': np.median(distances),
            'p90': np.percentile(distances, 90),
            'p99': np.percentile(distances, 99),
            'distances': np.array(distances),
        }
    
    def get_array_extent(self):
        """Total extent of the atom array."""
        xs = [p[0] for p in self.positions.values()]
        ys = [p[1] for p in self.positions.values()]
        return {
            'width': max(xs) - min(xs),
            'height': max(ys) - min(ys),
            'n_qubits': len(self.positions),
        }


# ============================================================================
# Blockade-Aware Conflict Graph
# ============================================================================

def build_blockade_conflict_graph(code, layout, blockade_radius):
    """
    Build a conflict graph where two gates conflict if:
      (a) they share a qubit (code conflict), OR
      (b) any qubit in gate A is within blockade_radius of any qubit in gate B
          (blockade conflict)
    
    Each "gate" is a (stabilizer_idx, step) pair representing one CNOT.
    For scheduling purposes, we work at the stabilizer level:
    two stabilizers conflict if ANY of their constituent gates would conflict.
    
    Returns: dict mapping stab_idx -> set of conflicting stab_indices
    """
    n_stabs = len(code.all_stabilizers)
    
    # For each stabilizer, collect all qubits involved (data + ancilla)
    stab_qubits = {}
    for idx, stab in enumerate(code.all_stabilizers):
        ancilla = code.n_data + idx
        stab_qubits[idx] = set(stab['support']) | {ancilla}
    
    # Build blockade conflict graph
    conflicts = defaultdict(set)
    
    for i in range(n_stabs):
        for j in range(i + 1, n_stabs):
            # Check code conflict (shared qubit)
            if stab_qubits[i] & stab_qubits[j]:
                conflicts[i].add(j)
                conflicts[j].add(i)
                continue
            
            # Check blockade conflict (any qubit pair within R_b)
            blockade_hit = False
            for qi in stab_qubits[i]:
                if blockade_hit:
                    break
                for qj in stab_qubits[j]:
                    d = layout.distance(qi, qj)
                    if d < blockade_radius:
                        blockade_hit = True
                        break
            
            if blockade_hit:
                conflicts[i].add(j)
                conflicts[j].add(i)
    
    return dict(conflicts)


# ============================================================================
# Blockade-Aware Greedy Scheduler
# ============================================================================

def schedule_greedy_blockade(code, layout, blockade_radius):
    """
    Greedy parallel scheduling with blockade radius constraint.
    
    Two CNOTs can share a layer only if:
    1. They share no qubit (code constraint)
    2. No qubit in gate A is within blockade_radius of any qubit in gate B
    """
    n_stabs = len(code.all_stabilizers)
    
    # Pre-compute all qubit positions for fast distance checks
    all_gates = []
    for stab_idx, stab in enumerate(code.all_stabilizers):
        ancilla = code.n_data + stab_idx
        for step, q in enumerate(stab['support']):
            all_gates.append({
                'stab': stab_idx,
                'step': step,
                'data_q': q,
                'ancilla': ancilla,
                'qubits': {q, ancilla},
                'done': False,
            })
    
    stab_progress = [0] * n_stabs
    layers = []
    remaining = len(all_gates)
    
    while remaining > 0:
        layer_gates = []
        used_qubits = set()
        # Track all qubit positions used in this layer for blockade check
        layer_qubit_positions = []
        
        for gate in all_gates:
            if gate['done']:
                continue
            if gate['step'] != stab_progress[gate['stab']]:
                continue
            
            # Check qubit collision
            if gate['data_q'] in used_qubits or gate['ancilla'] in used_qubits:
                continue
            
            # Check blockade conflict with all gates already in this layer
            blockade_ok = True
            gate_positions = []
            for q in [gate['data_q'], gate['ancilla']]:
                if q in layout.positions:
                    gate_positions.append((q, layout.positions[q]))
            
            for gp_q, gp_pos in gate_positions:
                if not blockade_ok:
                    break
                for lp_q, lp_pos in layer_qubit_positions:
                    if gp_q == lp_q:
                        continue
                    dist = np.sqrt((gp_pos[0] - lp_pos[0])**2 + 
                                  (gp_pos[1] - lp_pos[1])**2)
                    if dist < blockade_radius:
                        blockade_ok = False
                        break
            
            if not blockade_ok:
                continue
            
            # Schedule this gate
            layer_gates.append(gate)
            used_qubits.add(gate['data_q'])
            used_qubits.add(gate['ancilla'])
            for q in [gate['data_q'], gate['ancilla']]:
                if q in layout.positions:
                    layer_qubit_positions.append((q, layout.positions[q]))
        
        for gate in layer_gates:
            gate['done'] = True
            stab_progress[gate['stab']] += 1
            remaining -= 1
        
        if not layer_gates and remaining > 0:
            # Deadlock — some gates can't be scheduled (connectivity issue)
            # Count remaining and break
            break
        
        layers.append({
            'n_gates': len(layer_gates),
            'gates': [(g['stab'], g['data_q']) for g in layer_gates],
        })
    
    unscheduled = remaining
    
    return {
        'name': f'Greedy+blockade (R_b={blockade_radius:.0f}μm)',
        'n_layers': len(layers),
        'n_gate_layers': len(layers),
        'n_shuttle_steps': 0,
        'parallelism': np.mean([l['n_gates'] for l in layers]) if layers else 0,
        'layers': layers,
        'unscheduled': unscheduled,
        'all_scheduled': unscheduled == 0,
    }


# ============================================================================
# Main Analysis
# ============================================================================

def main():
    output_dir = 'qldpc_blockade'
    os.makedirs(output_dir, exist_ok=True)
    
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  Blockade-Aware Scheduling: The Critical Test                       ║")
    print("║                                                                    ║")
    print("║  Does greedy zero-shuttling survive Rydberg blockade constraints?  ║")
    print("╚══════════════════════════════════════════════════════════════════════╝\n")
    
    codes = build_code_library()
    
    # ========================================
    # Step 1: Layout and Reach Analysis
    # ========================================
    print("=" * 60)
    print("STEP 1: Physical Layout and Gate Reach Analysis")
    print("=" * 60)
    
    for code_name in ['tiny', 'small', 'hamming', 'target']:
        code = codes[code_name]
        code.build_conflict_graph()
        code.build_cnot_list()
        
        layout = PhysicalLayout(code, atom_spacing=4.0)
        stats = layout.gate_reach_statistics()
        extent = layout.get_array_extent()
        
        print(f"\n  {code.name} ({extent['n_qubits']} qubits on grid):")
        print(f"    Array extent: {extent['width']:.0f} × {extent['height']:.0f} μm")
        print(f"    Gate distances (ancilla-data):")
        print(f"      Min: {stats['min']:.1f} μm")
        print(f"      Mean: {stats['mean']:.1f} μm")
        print(f"      Median: {stats['median']:.1f} μm")
        print(f"      90th percentile: {stats['p90']:.1f} μm")
        print(f"      Max: {stats['max']:.1f} μm")
        
        # What fraction of gates are within blockade radius?
        for R_b in [10, 20, 30, 50]:
            frac = np.mean(stats['distances'] <= R_b)
            print(f"    Gates within R_b={R_b}μm: {frac:.1%}")
    
    # ========================================
    # Step 2: Blockade-Aware Greedy Scheduling
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 2: Blockade-Aware Greedy Scheduling")
    print("=" * 60)
    
    hw = HardwareParams(t_shuttle=50)
    
    # Sweep blockade radius
    blockade_radii = [6, 8, 10, 12, 15, 20, 30, 50, 100, 1000]
    
    all_results = {}
    
    for code_name in ['tiny', 'small', 'hamming', 'target']:
        code = codes[code_name]
        code.build_conflict_graph()
        code.build_cnot_list()
        code.get_product_structure()
        
        layout = PhysicalLayout(code, atom_spacing=4.0)
        
        product = schedule_product_structure(code)
        prod_gl = product.get('n_gate_layers', product['n_layers'])
        prod_sh = product.get('n_shuttle_steps', 0)
        prod_time = hw.total_cycle_time(prod_gl, prod_sh)
        
        print(f"\n  {code.name} (product: {prod_gl}+{prod_sh}S = {prod_time:.1f} μs)")
        print(f"  {'R_b (μm)':>10} {'Depth':>8} {'Gates/lyr':>10} {'Time (μs)':>10} "
              f"{'vs Prod':>8} {'Winner':>8} {'Complete':>10}")
        print(f"  {'─'*10} {'─'*8} {'─'*10} {'─'*10} {'─'*8} {'─'*8} {'─'*10}")
        
        results = []
        
        for R_b in blockade_radii:
            t0 = timer.time()
            sched = schedule_greedy_blockade(code, layout, R_b)
            elapsed = timer.time() - t0
            
            g_time = hw.total_cycle_time(sched['n_layers'], 0)
            ratio = g_time / prod_time
            winner = "GREEDY" if g_time < prod_time else "PRODUCT"
            
            results.append({
                'R_b': R_b,
                'depth': sched['n_layers'],
                'parallelism': sched['parallelism'],
                'time': g_time,
                'ratio': ratio,
                'winner': winner,
                'complete': sched['all_scheduled'],
                'compile_time': elapsed,
            })
            
            print(f"  {R_b:>10} {sched['n_layers']:>8} {sched['parallelism']:>8.1f} "
                  f"{g_time:>8.1f} {ratio:>8.2f}× {winner:>8} "
                  f"{'✓' if sched['all_scheduled'] else '✗ FAIL':>10}")
        
        all_results[code_name] = {
            'results': results,
            'prod_time': prod_time,
            'prod_depth': prod_gl,
        }
    
    # ========================================
    # Step 3: Find the Blockade-Aware Crossover
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 3: Blockade-Aware Crossover Analysis")
    print("=" * 60)
    
    print(f"\n  Crossover blockade radius (where greedy loses to product at 50μs shuttle):")
    
    for code_name, data in all_results.items():
        crossover_Rb = None
        for r in data['results']:
            if r['winner'] == 'PRODUCT':
                crossover_Rb = r['R_b']
                break
        
        if crossover_Rb:
            print(f"    {code_name}: greedy loses at R_b < {crossover_Rb} μm")
        else:
            print(f"    {code_name}: greedy wins at ALL tested blockade radii")
    
    # ========================================
    # Step 4: 2D Sweep — Blockade Radius × Shuttle Time
    # ========================================
    print("\n" + "=" * 60)
    print("STEP 4: 2D Phase Diagram (R_b × t_shuttle)")
    print("=" * 60)
    
    code = codes['target']
    code.build_conflict_graph()
    code.build_cnot_list()
    code.get_product_structure()
    layout = PhysicalLayout(code, atom_spacing=4.0)
    
    product = schedule_product_structure(code)
    prod_gl = product.get('n_gate_layers', product['n_layers'])
    prod_sh = product.get('n_shuttle_steps', 0)
    
    rb_values = [6, 8, 10, 12, 15, 20, 30, 50]
    shuttle_values = [5, 10, 20, 50, 100, 200]
    
    # Pre-compute greedy depths for each R_b
    greedy_depths = {}
    for R_b in rb_values:
        sched = schedule_greedy_blockade(code, layout, R_b)
        greedy_depths[R_b] = sched['n_layers']
        print(f"  R_b={R_b}μm: greedy depth = {sched['n_layers']}")
    
    print(f"\n  Phase diagram (G=Greedy wins, P=Product wins):")
    print(f"  {'R_b \\ t_sh':>12}", end='')
    for ts in shuttle_values:
        print(f" {ts:>6}μs", end='')
    print()
    print(f"  {'─'*12}", end='')
    for _ in shuttle_values:
        print(f" {'─'*7}", end='')
    print()
    
    phase_matrix = np.zeros((len(rb_values), len(shuttle_values)), dtype=object)
    
    for i, R_b in enumerate(rb_values):
        print(f"  {R_b:>10}μm", end='')
        g_depth = greedy_depths[R_b]
        
        for j, ts in enumerate(shuttle_values):
            hw_test = HardwareParams(t_shuttle=ts)
            g_time = hw_test.total_cycle_time(g_depth, 0)
            p_time = hw_test.total_cycle_time(prod_gl, prod_sh)
            
            winner = "G" if g_time < p_time else "P"
            phase_matrix[i, j] = winner
            ratio = g_time / p_time
            print(f"  {winner}({ratio:.1f})", end='')
        print()
    
    # ========================================
    # Plots
    # ========================================
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Blockade-Aware Scheduling: The Critical Test", fontsize=14)
    
    # Panel 1: Greedy depth vs blockade radius for all codes
    ax = axes[0, 0]
    for code_name in ['tiny', 'small', 'hamming', 'target']:
        data = all_results[code_name]
        rbs = [r['R_b'] for r in data['results']]
        depths = [r['depth'] for r in data['results']]
        ax.plot(rbs, depths, 'o-', linewidth=2, markersize=6, 
                label=f"{code_name} ({codes[code_name].n_data}q)")
    
    ax.set_xlabel('Blockade radius (μm)')
    ax.set_ylabel('Greedy depth (layers)')
    ax.set_title('Greedy depth vs blockade radius')
    ax.set_xscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Panel 2: Cycle time vs blockade radius (target code)
    ax = axes[0, 1]
    data = all_results['target']
    rbs = [r['R_b'] for r in data['results']]
    times = [r['time'] for r in data['results']]
    
    ax.plot(rbs, times, 'o-', color='steelblue', linewidth=2, markersize=8,
            label='Greedy (zero-shuttling)')
    ax.axhline(y=data['prod_time'], color='green', linestyle='--', linewidth=2,
               label=f'Product ({data["prod_time"]:.0f} μs)')
    
    ax.set_xlabel('Blockade radius (μm)')
    ax.set_ylabel('Total cycle time (μs)')
    ax.set_title('Target code: cycle time vs R_b')
    ax.set_xscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Panel 3: Parallelism vs blockade radius
    ax = axes[0, 2]
    for code_name in ['tiny', 'small', 'hamming', 'target']:
        data = all_results[code_name]
        rbs = [r['R_b'] for r in data['results']]
        paras = [r['parallelism'] for r in data['results']]
        ax.plot(rbs, paras, 'o-', linewidth=2, markersize=6,
                label=f"{code_name}")
    ax.set_xlabel('Blockade radius (μm)')
    ax.set_ylabel('Average gates per layer')
    ax.set_title('Parallelism vs blockade radius')
    ax.set_xscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Panel 4: 2D phase diagram
    ax = axes[1, 0]
    numeric = np.array([[1 if w == 'G' else 0 for w in row] for row in phase_matrix])
    im = ax.imshow(numeric, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1,
                   origin='lower')
    ax.set_xticks(range(len(shuttle_values)))
    ax.set_xticklabels([f'{ts}' for ts in shuttle_values])
    ax.set_yticks(range(len(rb_values)))
    ax.set_yticklabels([f'{rb}' for rb in rb_values])
    ax.set_xlabel('Shuttle time (μs)')
    ax.set_ylabel('Blockade radius (μm)')
    ax.set_title('Phase diagram: Greedy (green) vs Product (red)')
    for i in range(len(rb_values)):
        for j in range(len(shuttle_values)):
            ax.text(j, i, phase_matrix[i, j], ha='center', va='center',
                    fontsize=12, fontweight='bold',
                    color='white' if numeric[i, j] == 0 else 'black')
    
    # Panel 5: Gate distance distribution (target code)
    ax = axes[1, 1]
    layout = PhysicalLayout(codes['target'], atom_spacing=4.0)
    stats = layout.gate_reach_statistics()
    ax.hist(stats['distances'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    for R_b in [10, 20, 30]:
        ax.axvline(x=R_b, color='red', linestyle='--', alpha=0.7,
                   label=f'R_b = {R_b} μm')
    ax.set_xlabel('Ancilla-data distance (μm)')
    ax.set_ylabel('Count')
    ax.set_title('Target code: gate distance distribution')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Panel 6: Ratio (greedy/product) vs R_b for multiple shuttle times
    ax = axes[1, 2]
    for ts in [10, 50, 200]:
        ratios_for_ts = []
        for R_b in rb_values:
            g_depth = greedy_depths.get(R_b, 23)
            hw_test = HardwareParams(t_shuttle=ts)
            g_time = hw_test.total_cycle_time(g_depth, 0)
            p_time = hw_test.total_cycle_time(prod_gl, prod_sh)
            ratios_for_ts.append(g_time / p_time)
        ax.plot(rb_values, ratios_for_ts, 'o-', linewidth=2, markersize=6,
                label=f't_shuttle = {ts} μs')
    
    ax.axhline(y=1.0, color='black', linestyle='-', linewidth=1)
    ax.set_xlabel('Blockade radius (μm)')
    ax.set_ylabel('Greedy / Product cycle time')
    ax.set_title('Crossover: ratio < 1 = greedy wins')
    ax.set_xscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.fill_between(rb_values, 0, 1, alpha=0.1, color='green')
    ax.fill_between(rb_values, 1, max(3, max(ratios_for_ts)), alpha=0.1, color='red')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_blockade_analysis.png'), dpi=200)
    plt.close()
    print(f"\n  → Saved fig1_blockade_analysis.png")
    
    # ========================================
    # Summary
    # ========================================
    print("\n" + "=" * 70)
    print("BLOCKADE-AWARE SCHEDULING: SUMMARY")
    print("=" * 70)
    
    target_data = all_results['target']
    
    print(f"\n  Target code [[208, 16]] at 50 μs shuttle:")
    print(f"  Product structure: {target_data['prod_time']:.1f} μs")
    print(f"\n  Greedy zero-shuttling under blockade constraints:")
    for r in target_data['results']:
        status = "✓ GREEDY WINS" if r['winner'] == 'GREEDY' else "✗ PRODUCT WINS"
        print(f"    R_b = {r['R_b']:>4} μm: {r['depth']:>5} layers, "
              f"{r['time']:>7.1f} μs  {status}")
    
    # The key question
    print(f"\n  THE ANSWER:")
    # Find where greedy first loses
    first_loss = None
    for r in reversed(target_data['results']):
        if r['winner'] == 'PRODUCT':
            first_loss = r['R_b']
    
    if first_loss:
        print(f"  Greedy loses to product when blockade radius < {first_loss} μm")
        print(f"  Current Rydberg blockade radius: ~6-10 μm")
        print(f"  This means: blockade constraints DO narrow the greedy advantage")
    else:
        print(f"  Greedy wins at ALL tested blockade radii (even R_b = 6 μm)")
        print(f"  The blockade constraint doesn't flip the result")


if __name__ == '__main__':
    main()
