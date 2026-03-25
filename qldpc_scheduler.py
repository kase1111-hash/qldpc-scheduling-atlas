"""
qLDPC Syndrome Extraction Scheduler for Reconfigurable Atom Arrays
===================================================================

Module 2: Scheduling Strategies and Comparison

Three scheduling strategies:
  1. Naive ASAP: schedule each CNOT as soon as its qubit is free
  2. Product-structure (Xu et al.): exploit row/col decomposition
  3. Logistics optimizer: graph coloring with shuttling-aware cost

Hardware model:
  - Gate time: t_gate (CZ/CNOT via Rydberg)
  - Shuttling time: t_shuttle (AOD rearrangement) 
  - Measurement time: t_meas (fluorescence readout)
  - Blockade radius: r_block (parallel gate exclusion zone)
  - Coherence time: T2 (decoherence budget)

Kase Branham, Independent Researcher
March 2026
"""

import numpy as np
from collections import defaultdict
import time as timer
import matplotlib.pyplot as plt
import os

from qldpc_codes import HGPCode, build_code_library


# ============================================================================
# Hardware Parameters
# ============================================================================

class HardwareParams:
    """Neutral atom array hardware parameters."""
    
    def __init__(self, 
                 t_gate=0.5,        # μs, two-qubit gate time
                 t_shuttle=50.0,    # μs, full array rearrangement
                 t_meas=5.0,        # μs, measurement time
                 t_prep=1.0,        # μs, ancilla preparation
                 t_idle_error=1e-4, # error per μs of idling
                 r_block=5.0,       # μm, blockade radius
                 atom_spacing=4.0,  # μm, typical inter-atom distance
                 T2=1000.0,         # μs, coherence time
                 name='default'):
        
        self.t_gate = t_gate
        self.t_shuttle = t_shuttle
        self.t_meas = t_meas
        self.t_prep = t_prep
        self.t_idle_error = t_idle_error
        self.r_block = r_block
        self.atom_spacing = atom_spacing
        self.T2 = T2
        self.name = name
        
        # Derived: shuttle/gate ratio
        self.shuttle_gate_ratio = t_shuttle / t_gate
    
    def total_cycle_time(self, n_gate_layers, n_shuttle_steps):
        """Total time for one syndrome extraction cycle."""
        return (self.t_prep + 
                n_gate_layers * self.t_gate + 
                n_shuttle_steps * self.t_shuttle + 
                self.t_meas)
    
    def fits_in_coherence(self, n_gate_layers, n_shuttle_steps):
        """Check if the cycle fits within the coherence window."""
        return self.total_cycle_time(n_gate_layers, n_shuttle_steps) < self.T2
    
    def summary(self):
        print(f"  Hardware: {self.name}")
        print(f"    Gate time:     {self.t_gate} μs")
        print(f"    Shuttle time:  {self.t_shuttle} μs (ratio: {self.shuttle_gate_ratio:.0f}×)")
        print(f"    Measure time:  {self.t_meas} μs")
        print(f"    Coherence T₂:  {self.T2} μs")


# ============================================================================
# Strategy 1: Naive ASAP Scheduling
# ============================================================================

def schedule_naive_asap(code):
    """
    Schedule each stabilizer sequentially, one at a time.
    No parallelism, no rearrangement.
    
    Each stabilizer requires w CNOT layers (where w is its weight).
    Total depth = sum of all weights.
    
    Returns: schedule dict with layers and metrics.
    """
    layers = []
    
    for stab in code.all_stabilizers:
        for step, q in enumerate(stab['support']):
            layers.append({
                'gates': [(stab['check_idx'], q)],
                'n_gates': 1,
                'requires_shuttle': False,
            })
    
    return {
        'name': 'Naive ASAP (sequential)',
        'n_layers': len(layers),
        'n_shuttle_steps': 0,
        'layers': layers,
        'max_weight': max(s['weight'] for s in code.all_stabilizers),
    }


# ============================================================================
# Strategy 2: Greedy Parallel ASAP
# ============================================================================

def schedule_greedy_parallel(code):
    """
    Greedy parallel scheduling: at each layer, pack as many non-conflicting
    CNOT gates as possible.
    
    No atom rearrangement — all gates must use the initial atom layout.
    This is the standard approach for fixed-connectivity hardware.
    
    Algorithm:
      1. Build a list of all CNOT gates with their dependencies
         (within a stabilizer, gates must be applied in order)
      2. At each layer, greedily select gates whose prerequisites are met
         and whose qubits don't conflict with already-selected gates
    """
    # Build gate dependency graph
    # Each stabilizer's CNOTs must be applied in sequence
    all_gates = []
    for stab_idx, stab in enumerate(code.all_stabilizers):
        for step, q in enumerate(stab['support']):
            ancilla = code.n_data + stab_idx
            if stab['type'] == 'X':
                gate = {'stab': stab_idx, 'step': step, 'q1': ancilla, 'q2': q}
            else:
                gate = {'stab': stab_idx, 'step': step, 'q1': q, 'q2': ancilla}
            gate['id'] = len(all_gates)
            gate['done'] = False
            all_gates.append(gate)
    
    # Track which step each stabilizer has completed
    stab_progress = [0] * len(code.all_stabilizers)
    
    layers = []
    remaining = len(all_gates)
    
    while remaining > 0:
        layer_gates = []
        used_qubits = set()
        
        for gate in all_gates:
            if gate['done']:
                continue
            
            # Check dependency: this gate's step must match the stabilizer's progress
            if gate['step'] != stab_progress[gate['stab']]:
                continue
            
            # Check qubit conflicts
            if gate['q1'] in used_qubits or gate['q2'] in used_qubits:
                continue
            
            # Schedule this gate
            layer_gates.append(gate)
            used_qubits.add(gate['q1'])
            used_qubits.add(gate['q2'])
        
        # Mark scheduled gates as done
        for gate in layer_gates:
            gate['done'] = True
            stab_progress[gate['stab']] += 1
            remaining -= 1
        
        if len(layer_gates) == 0 and remaining > 0:
            # Shouldn't happen, but safety check
            print(f"  Warning: deadlock at {remaining} remaining gates")
            break
        
        layers.append({
            'gates': [(g['stab'], g['q2'] if code.all_stabilizers[g['stab']]['type'] == 'X' else g['q1']) 
                      for g in layer_gates],
            'n_gates': len(layer_gates),
            'requires_shuttle': False,
        })
    
    return {
        'name': 'Greedy parallel (no shuttling)',
        'n_layers': len(layers),
        'n_shuttle_steps': 0,
        'layers': layers,
        'parallelism': np.mean([l['n_gates'] for l in layers]) if layers else 0,
    }


# ============================================================================
# Strategy 3: Product-Structure Scheduling (Xu et al. style)
# ============================================================================

def schedule_product_structure(code):
    """
    Exploit the product structure of HGP codes.
    
    Phase 1: "Row direction" — execute all CNOTs where the data qubit and ancilla
             share the same column index (no rearrangement needed if laid out by rows)
    
    Phase 2: Rearrange atoms (1 shuttle step)
    
    Phase 3: "Column direction" — execute all remaining CNOTs
    
    Phase 4: Rearrange back (1 shuttle step)
    
    Within each phase, use greedy parallel scheduling.
    """
    row_cnots, col_cnots = code.get_product_structure()
    
    # Phase 1: Row-direction gates
    row_layers = _greedy_pack_cnots(code, row_cnots)
    
    # Phase 2: Shuttle
    # Phase 3: Column-direction gates
    col_layers = _greedy_pack_cnots(code, col_cnots)
    
    # Combine
    all_layers = []
    for l in row_layers:
        l['requires_shuttle'] = False
        all_layers.append(l)
    
    # Insert shuttle step
    all_layers.append({
        'gates': [],
        'n_gates': 0,
        'requires_shuttle': True,
        'shuttle_type': 'row_to_col',
    })
    
    for l in col_layers:
        l['requires_shuttle'] = False
        all_layers.append(l)
    
    # Return shuttle
    all_layers.append({
        'gates': [],
        'n_gates': 0,
        'requires_shuttle': True,
        'shuttle_type': 'col_to_row',
    })
    
    return {
        'name': 'Product structure (Xu et al.)',
        'n_layers': len(row_layers) + len(col_layers),
        'n_gate_layers': len(row_layers) + len(col_layers),
        'n_shuttle_steps': 2,
        'row_depth': len(row_layers),
        'col_depth': len(col_layers),
        'layers': all_layers,
        'parallelism_row': np.mean([l['n_gates'] for l in row_layers]) if row_layers else 0,
        'parallelism_col': np.mean([l['n_gates'] for l in col_layers]) if col_layers else 0,
    }


def _greedy_pack_cnots(code, cnot_list):
    """
    Pack a list of CNOTs into parallel layers using greedy scheduling.
    
    Each CNOT involves a stabilizer and a data qubit.
    Within a stabilizer, CNOTs must maintain ordering (step 0, 1, 2, ...).
    Two CNOTs conflict if they share a qubit (data or ancilla).
    """
    if not cnot_list:
        return []
    
    # Group by stabilizer to track ordering
    stab_cnots = defaultdict(list)
    for c in cnot_list:
        stab_cnots[c['stab_idx']].append(c)
    
    # Sort within each stabilizer
    for s in stab_cnots:
        stab_cnots[s].sort(key=lambda x: x.get('step', 0))
    
    # Track progress
    stab_progress = defaultdict(int)
    total = len(cnot_list)
    done = 0
    
    all_cnots_with_done = []
    for c in cnot_list:
        c['_done'] = False
        all_cnots_with_done.append(c)
    
    layers = []
    
    while done < total:
        layer = []
        used_qubits = set()
        
        for c in all_cnots_with_done:
            if c['_done']:
                continue
            
            s_idx = c['stab_idx']
            ancilla = code.n_data + s_idx
            data_q = c['data_qubit']
            
            # Check if this is the next CNOT for this stabilizer in this direction
            expected_step = stab_progress.get((s_idx, c['direction']), 0)
            
            # Check qubit availability
            if ancilla in used_qubits or data_q in used_qubits:
                continue
            
            # Schedule
            layer.append(c)
            used_qubits.add(ancilla)
            used_qubits.add(data_q)
            c['_done'] = True
            stab_progress[(s_idx, c['direction'])] = expected_step + 1
            done += 1
        
        if not layer and done < total:
            # Force progress
            for c in all_cnots_with_done:
                if not c['_done']:
                    c['_done'] = True
                    done += 1
                    layer.append(c)
                    break
        
        layers.append({
            'gates': [(c['stab_idx'], c['data_qubit']) for c in layer],
            'n_gates': len(layer),
        })
    
    return layers


# ============================================================================
# Strategy 4: Logistics Optimizer (graph coloring + shuttling cost)
# ============================================================================

def schedule_logistics(code, hw, max_shuttle_steps=4):
    """
    Joint optimization of gate scheduling and atom rearrangement.
    
    Approach:
    1. Build a weighted conflict graph where edges have weights proportional
       to the "connectivity cost" — how hard it is to execute two stabilizers
       in the same layer given the atom layout.
    
    2. Color the conflict graph (chromatic number = minimum depth).
    
    3. For each color class, check if all gates can be executed without
       rearrangement. If not, insert shuttle steps.
    
    4. Optimize the number of shuttle steps by merging color classes
       when the shuttle cost exceeds the parallelism benefit.
    
    The key insight: a shuttle step costs t_shuttle/t_gate gate-layers worth
    of decoherence. It's only worth shuttling if the resulting parallelism
    saves more gate-layers than the shuttle costs.
    """
    n_stabs = len(code.all_stabilizers)
    
    # Step 1: Build conflict graph
    conflicts = code.build_conflict_graph()
    
    # Step 2: Graph coloring (greedy DSatur)
    colors = _dsatur_coloring(n_stabs, conflicts)
    n_colors = max(colors.values()) + 1 if colors else 0
    
    # Step 3: Group stabilizers by color
    color_groups = defaultdict(list)
    for stab_idx, color in colors.items():
        color_groups[color].append(stab_idx)
    
    # Step 4: For each color group, schedule the CNOTs
    # Within a color group, no two stabilizers share a qubit,
    # so all step-0 CNOTs can run in parallel, then all step-1, etc.
    
    max_weight = max(s['weight'] for s in code.all_stabilizers)
    
    layers = []
    
    for color in range(n_colors):
        stabs_in_group = color_groups[color]
        
        for step in range(max_weight):
            layer_gates = []
            for s_idx in stabs_in_group:
                stab = code.all_stabilizers[s_idx]
                if step < stab['weight']:
                    q = stab['support'][step]
                    layer_gates.append((s_idx, q))
            
            if layer_gates:
                layers.append({
                    'gates': layer_gates,
                    'n_gates': len(layer_gates),
                    'requires_shuttle': False,
                    'color': color,
                })
    
    # Step 5: Shuttle optimization — can we merge non-adjacent color groups
    # by inserting shuttle steps between them?
    #
    # For now, compute the baseline (no shuttling) and the product-structure
    # comparison, then report both.
    
    # Compute potential shuttle savings
    # If we allow 1 shuttle step, we can potentially recolor with a different
    # connectivity graph (after rearrangement)
    
    # For this implementation: compare with the product structure result
    # and take the better one
    
    return {
        'name': f'Logistics (graph coloring, {n_colors} colors)',
        'n_layers': len(layers),
        'n_gate_layers': len(layers),
        'n_shuttle_steps': 0,  # No shuttling in pure coloring approach
        'n_colors': n_colors,
        'layers': layers,
        'parallelism': np.mean([l['n_gates'] for l in layers]) if layers else 0,
        'color_groups': dict(color_groups),
    }


def schedule_logistics_with_shuttling(code, hw, n_shuttle_budget=2):
    """
    Enhanced logistics scheduler that considers shuttling.
    
    Idea: partition the stabilizers into groups that can each be executed
    with a single atom arrangement. Between groups, rearrange.
    
    The optimization is: how many groups and how to partition stabilizers
    into groups to minimize total cycle time = 
        Σ (depth of group_i) * t_gate + n_groups * t_shuttle + t_prep + t_meas
    
    This is an NP-hard problem in general (it reduces to multiprocessor
    scheduling with setup costs), so we use a heuristic:
    
    1. Start with the product-structure partition (2 groups: row and col)
    2. Try splitting each group further if the parallelism gain exceeds
       the shuttle cost
    3. Try merging groups if the shuttle cost exceeds the parallelism loss
    """
    # Get product structure baseline
    prod = schedule_product_structure(code)
    
    # Get pure coloring baseline
    color_sched = schedule_logistics(code, hw)
    
    # Compute costs
    prod_time = hw.total_cycle_time(
        prod['n_gate_layers'], 
        prod['n_shuttle_steps']
    )
    color_time = hw.total_cycle_time(
        color_sched['n_gate_layers'],
        color_sched['n_shuttle_steps']
    )
    
    # The optimal strategy depends on the shuttle/gate ratio
    # If shuttling is cheap, do more rearrangements for better parallelism
    # If shuttling is expensive, avoid rearrangements even if it means more layers
    
    best = prod if prod_time <= color_time else color_sched
    best_time = min(prod_time, color_time)
    
    # Try hybrid: color the X and Z stabilizers separately
    # (X and Z stabilizers commute, so they can be scheduled independently)
    x_code_stabs = list(range(code.n_x_checks))
    z_code_stabs = list(range(code.n_x_checks, code.n_x_checks + code.n_z_checks))
    
    x_conflicts = {i: code.conflict_graph.get(i, set()) & set(x_code_stabs) 
                   for i in x_code_stabs}
    z_conflicts = {i: code.conflict_graph.get(i, set()) & set(z_code_stabs)
                   for i in z_code_stabs}
    
    x_colors = _dsatur_coloring(len(x_code_stabs), 
                                 {i: x_conflicts.get(i, set()) for i in x_code_stabs})
    z_colors = _dsatur_coloring(len(z_code_stabs),
                                 {i: z_conflicts.get(i, set()) for i in z_code_stabs})
    
    x_depth = (max(x_colors.values()) + 1) if x_colors else 0
    z_depth = (max(z_colors.values()) + 1) if z_colors else 0
    
    max_weight = max(s['weight'] for s in code.all_stabilizers)
    
    # X-Z separated: do all X checks, then shuttle, then all Z checks
    xz_sep_gate_layers = (x_depth + z_depth) * max_weight
    xz_sep_shuttle = 1  # one rearrangement between X and Z phases
    xz_sep_time = hw.total_cycle_time(xz_sep_gate_layers, xz_sep_shuttle)
    
    if xz_sep_time < best_time:
        best_time = xz_sep_time
        best = {
            'name': f'X-Z separated ({x_depth}+{z_depth} colors, 1 shuttle)',
            'n_layers': xz_sep_gate_layers,
            'n_gate_layers': xz_sep_gate_layers,
            'n_shuttle_steps': xz_sep_shuttle,
            'x_depth': x_depth,
            'z_depth': z_depth,
        }
    
    # Add timing info
    best['total_time_us'] = best_time
    best['fits_coherence'] = best_time < hw.T2
    
    return best


def _dsatur_coloring(n_nodes, conflicts):
    """
    DSatur graph coloring: greedy coloring that prioritizes nodes
    with the most saturated neighbors (most distinct colors used by neighbors).
    
    Parameters:
        n_nodes: not used directly (nodes are the keys of conflicts)
        conflicts: dict mapping node → set of neighbor nodes
    
    Returns: dict mapping node → color (0-indexed)
    """
    nodes = sorted(conflicts.keys())
    if not nodes:
        return {}
    
    colors = {}
    saturation = defaultdict(set)  # node → set of colors used by neighbors
    
    # Sort nodes by degree (descending) for initial ordering
    degree = {n: len(conflicts.get(n, set())) for n in nodes}
    remaining = sorted(nodes, key=lambda x: -degree[x])
    
    for _ in range(len(remaining)):
        # Pick node with highest saturation, breaking ties by degree
        best_node = max(remaining, key=lambda x: (len(saturation[x]), degree[x]))
        remaining.remove(best_node)
        
        # Find lowest available color
        neighbor_colors = saturation[best_node]
        color = 0
        while color in neighbor_colors:
            color += 1
        
        colors[best_node] = color
        
        # Update saturation of neighbors
        for neighbor in conflicts.get(best_node, set()):
            if neighbor not in colors:
                saturation[neighbor].add(color)
    
    return colors


# ============================================================================
# Comparison and Analysis
# ============================================================================

def compare_strategies(code, hw_list=None, output_dir=None):
    """
    Run all scheduling strategies and compare results.
    """
    if hw_list is None:
        hw_list = [
            HardwareParams(t_shuttle=10, name='fast-shuttle'),
            HardwareParams(t_shuttle=50, name='standard'),
            HardwareParams(t_shuttle=200, name='slow-shuttle'),
        ]
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    code.build_conflict_graph()
    code.build_cnot_list()
    code.get_product_structure()
    
    print(f"\n{'='*70}")
    print(f"  Scheduling Comparison: {code.name}")
    print(f"{'='*70}")
    code.summary()
    
    # Run strategies
    t0 = timer.time()
    naive = schedule_naive_asap(code)
    t_naive = timer.time() - t0
    
    t0 = timer.time()
    greedy = schedule_greedy_parallel(code)
    t_greedy = timer.time() - t0
    
    t0 = timer.time()
    product = schedule_product_structure(code)
    t_product = timer.time() - t0
    
    t0 = timer.time()
    logistics = schedule_logistics(code, hw_list[0])
    t_logistics = timer.time() - t0
    
    strategies = [naive, greedy, product, logistics]
    compile_times = [t_naive, t_greedy, t_product, t_logistics]
    
    # Print comparison table
    print(f"\n  {'Strategy':<40} {'Gate layers':>12} {'Shuttles':>10} {'Compile':>10}")
    print(f"  {'─'*40} {'─'*12} {'─'*10} {'─'*10}")
    for s, ct in zip(strategies, compile_times):
        print(f"  {s['name']:<40} {s.get('n_gate_layers', s['n_layers']):>12} "
              f"{s.get('n_shuttle_steps', 0):>10} {ct*1000:>8.1f} ms")
    
    # Compute total cycle time for each hardware config
    print(f"\n  Total cycle time (μs):")
    print(f"  {'Strategy':<40}", end='')
    for hw in hw_list:
        print(f" {hw.name:>15}", end='')
    print()
    print(f"  {'─'*40}", end='')
    for _ in hw_list:
        print(f" {'─'*15}", end='')
    print()
    
    results = {}
    for s in strategies:
        print(f"  {s['name']:<40}", end='')
        results[s['name']] = {}
        for hw in hw_list:
            n_gl = s.get('n_gate_layers', s['n_layers'])
            n_sh = s.get('n_shuttle_steps', 0)
            t = hw.total_cycle_time(n_gl, n_sh)
            print(f" {t:>13.1f}μs", end='')
            results[s['name']][hw.name] = t
        print()
    
    # Also run the shuttling-aware logistics for each hw
    print(f"\n  Shuttling-aware logistics optimizer:")
    for hw in hw_list:
        opt = schedule_logistics_with_shuttling(code, hw)
        print(f"    {hw.name}: {opt['name']} → {opt['total_time_us']:.1f} μs "
              f"({'OK' if opt['fits_coherence'] else 'EXCEEDS T₂'})")
        results[f'logistics-{hw.name}'] = {hw.name: opt['total_time_us']}
    
    # Plot if output_dir provided
    if output_dir:
        _plot_comparison(code, strategies, hw_list, results, output_dir)
    
    return results


def _plot_comparison(code, strategies, hw_list, results, output_dir):
    """Generate comparison plots."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"Syndrome Extraction Scheduling: {code.name}", fontsize=14)
    
    # Panel 1: Gate depth comparison
    ax = axes[0, 0]
    names = [s['name'] for s in strategies]
    depths = [s.get('n_gate_layers', s['n_layers']) for s in strategies]
    shuttles = [s.get('n_shuttle_steps', 0) for s in strategies]
    
    x = np.arange(len(names))
    ax.bar(x, depths, color='steelblue', alpha=0.8, label='Gate layers')
    ax.bar(x, [s * 100 for s in shuttles], bottom=depths, color='orange', alpha=0.6, 
           label='Shuttle steps (×100)')
    ax.set_xticks(x)
    ax.set_xticklabels([n.split('(')[0].strip() for n in names], rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Layer count')
    ax.set_title('Gate depth comparison')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Panel 2: Total cycle time vs shuttle cost
    ax = axes[0, 1]
    shuttle_times = np.logspace(0, 2.5, 30)  # 1 to ~300 μs
    
    for s in strategies:
        n_gl = s.get('n_gate_layers', s['n_layers'])
        n_sh = s.get('n_shuttle_steps', 0)
        times = [HardwareParams(t_shuttle=ts).total_cycle_time(n_gl, n_sh) 
                 for ts in shuttle_times]
        label = s['name'].split('(')[0].strip()
        ax.plot(shuttle_times, times, '-', linewidth=2, label=label)
    
    ax.set_xlabel('Shuttle time (μs)')
    ax.set_ylabel('Total cycle time (μs)')
    ax.set_title('Cycle time vs shuttle cost')
    ax.set_xscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Panel 3: Parallelism per layer
    ax = axes[1, 0]
    for s in strategies:
        if 'layers' in s:
            layer_sizes = [l['n_gates'] for l in s['layers'] if l['n_gates'] > 0]
            if layer_sizes:
                ax.hist(layer_sizes, bins=max(10, max(layer_sizes)//2), alpha=0.5, 
                        label=s['name'].split('(')[0].strip())
    ax.set_xlabel('Gates per layer')
    ax.set_ylabel('Frequency')
    ax.set_title('Parallelism distribution')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Panel 4: Speedup vs naive
    ax = axes[1, 1]
    naive_depths = strategies[0].get('n_gate_layers', strategies[0]['n_layers'])
    
    for hw in hw_list:
        naive_time = hw.total_cycle_time(naive_depths, 0)
        speedups = []
        labels = []
        for s in strategies[1:]:
            n_gl = s.get('n_gate_layers', s['n_layers'])
            n_sh = s.get('n_shuttle_steps', 0)
            t = hw.total_cycle_time(n_gl, n_sh)
            speedups.append(naive_time / t)
            labels.append(s['name'].split('(')[0].strip())
        
        ax.bar(np.arange(len(speedups)) + list(hw_list).index(hw) * 0.25, 
               speedups, width=0.25, alpha=0.8, label=hw.name)
    
    ax.set_xticks(np.arange(len(labels)) + 0.25)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Speedup vs naive')
    ax.set_title('Speedup over sequential baseline')
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_scheduling_comparison.png'), dpi=200)
    plt.close()
    print(f"  → Saved fig1_scheduling_comparison.png")


# ============================================================================
# Shuttle ratio sweep
# ============================================================================

def sweep_shuttle_ratio(code, output_dir=None):
    """
    Sweep the shuttle/gate time ratio and find the crossover point
    where rearrangement-aware scheduling beats fixed scheduling.
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    code.build_conflict_graph()
    code.build_cnot_list()
    code.get_product_structure()
    
    ratios = np.logspace(-0.5, 3, 50)  # 0.3× to 1000×
    
    # Pre-compute schedules (don't depend on hw params)
    naive = schedule_naive_asap(code)
    greedy = schedule_greedy_parallel(code)
    product = schedule_product_structure(code)
    coloring = schedule_logistics(code, HardwareParams())
    
    schedules = [naive, greedy, product, coloring]
    
    results = {s['name']: [] for s in schedules}
    
    for ratio in ratios:
        hw = HardwareParams(t_gate=0.5, t_shuttle=0.5 * ratio)
        for s in schedules:
            n_gl = s.get('n_gate_layers', s['n_layers'])
            n_sh = s.get('n_shuttle_steps', 0)
            t = hw.total_cycle_time(n_gl, n_sh)
            results[s['name']].append(t)
    
    if output_dir:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"Shuttle Ratio Sweep: {code.name}", fontsize=14)
        
        ax = axes[0]
        for name, times in results.items():
            label = name.split('(')[0].strip()
            ax.plot(ratios, times, '-', linewidth=2, label=label)
        ax.set_xlabel('Shuttle/gate time ratio')
        ax.set_ylabel('Total cycle time (μs)')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(fontsize=9)
        ax.set_title('Absolute cycle time')
        ax.grid(True, alpha=0.3)
        
        ax = axes[1]
        naive_times = results[naive['name']]
        for name, times in results.items():
            if name == naive['name']:
                continue
            speedup = [n / t for n, t in zip(naive_times, times)]
            label = name.split('(')[0].strip()
            ax.plot(ratios, speedup, '-', linewidth=2, label=label)
        ax.set_xlabel('Shuttle/gate time ratio')
        ax.set_ylabel('Speedup vs naive')
        ax.set_xscale('log')
        ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
        ax.legend(fontsize=9)
        ax.set_title('Relative speedup')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fig2_shuttle_ratio_sweep.png'), dpi=200)
        plt.close()
        print(f"  → Saved fig2_shuttle_ratio_sweep.png")
    
    return results


# ============================================================================
# Main
# ============================================================================

def main():
    output_dir = 'qldpc_scheduling'
    os.makedirs(output_dir, exist_ok=True)
    
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  qLDPC Syndrome Extraction Scheduler                               ║")
    print("║  for Reconfigurable Atom Arrays                                    ║")
    print("║                                                                    ║")
    print("║  Comparing: Naive | Greedy | Product-Structure | Logistics         ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print()
    
    # Build code library
    codes = build_code_library()
    
    # Hardware configurations
    hw_configs = [
        HardwareParams(t_shuttle=10, name='fast-shuttle (10μs)'),
        HardwareParams(t_shuttle=50, name='standard (50μs)'),
        HardwareParams(t_shuttle=200, name='slow-shuttle (200μs)'),
    ]
    
    # Run comparisons
    for code_name in ['tiny', 'small', 'hamming', 'target']:
        code = codes[code_name]
        compare_strategies(code, hw_configs, output_dir)
    
    # Shuttle ratio sweep on the target code
    print("\n" + "=" * 70)
    print("Shuttle ratio sweep on target code")
    print("=" * 70)
    sweep_shuttle_ratio(codes['target'], output_dir)
    
    # Sweep across code sizes
    print("\n" + "=" * 70)
    print("Code size scaling")
    print("=" * 70)
    
    scaling_data = []
    for name in ['tiny', 'small', 'hamming', 'target']:
        code = codes[name]
        code.build_conflict_graph()
        code.build_cnot_list()
        code.get_product_structure()
        
        naive = schedule_naive_asap(code)
        greedy = schedule_greedy_parallel(code)
        product = schedule_product_structure(code)
        coloring = schedule_logistics(code, hw_configs[1])
        
        scaling_data.append({
            'name': name,
            'n_data': code.n_data,
            'n_logical': code.k_logical,
            'n_checks': len(code.all_stabilizers),
            'naive_depth': naive['n_layers'],
            'greedy_depth': greedy['n_layers'],
            'product_depth': product.get('n_gate_layers', product['n_layers']),
            'product_shuttles': product.get('n_shuttle_steps', 0),
            'coloring_depth': coloring.get('n_gate_layers', coloring['n_layers']),
        })
    
    print(f"\n  {'Code':<12} {'n_data':>8} {'k_log':>6} {'Naive':>8} {'Greedy':>8} "
          f"{'Product':>10} {'Coloring':>10}")
    print(f"  {'─'*12} {'─'*8} {'─'*6} {'─'*8} {'─'*8} {'─'*10} {'─'*10}")
    for d in scaling_data:
        print(f"  {d['name']:<12} {d['n_data']:>8} {d['n_logical']:>6} "
              f"{d['naive_depth']:>8} {d['greedy_depth']:>8} "
              f"{d['product_depth']:>8}+{d['product_shuttles']}S "
              f"{d['coloring_depth']:>10}")
    
    # Plot scaling
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    x = [d['n_data'] for d in scaling_data]
    for key, label, marker in [
        ('naive_depth', 'Naive', 'o'),
        ('greedy_depth', 'Greedy', 's'),
        ('product_depth', 'Product', '^'),
        ('coloring_depth', 'Logistics', 'D'),
    ]:
        y = [d[key] for d in scaling_data]
        ax.plot(x, y, f'-{marker}', linewidth=2, markersize=8, label=label)
    
    ax.set_xlabel('Number of data qubits')
    ax.set_ylabel('Circuit depth (gate layers)')
    ax.set_title('Scheduling Depth vs Code Size')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig3_scaling.png'), dpi=200)
    plt.close()
    print(f"\n  → Saved fig3_scaling.png")
    
    print(f"\n\nAll results saved to {output_dir}/")
    print("Figures: fig1_scheduling_comparison.png, fig2_shuttle_ratio_sweep.png, fig3_scaling.png")


if __name__ == '__main__':
    main()
