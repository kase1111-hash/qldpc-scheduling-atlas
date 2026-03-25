"""
qLDPC Syndrome Extraction Scheduler for Reconfigurable Atom Arrays
===================================================================

Module 1: HGP Code Construction and Stabilizer Extraction

Constructs Hypergraph Product (HGP) codes from two classical LDPC codes,
extracts all stabilizer generators, builds the conflict graph, and provides
the data structures needed by the scheduling optimizer.

Reference: Xu et al., "Constant-Overhead Fault-Tolerant Quantum Computation 
with Reconfigurable Atom Arrays," Nature Physics 20, 1084 (2024).

Kase Branham, Independent Researcher
March 2026
"""

import numpy as np
from scipy.sparse import csr_matrix, kron as sp_kron, eye as sp_eye, hstack, vstack
from collections import defaultdict
import json


# ============================================================================
# Classical LDPC Code Construction
# ============================================================================

def make_repetition_code(n):
    """
    Parity check matrix for the [n, 1, n] repetition code.
    H is (n-1) x n with H[i,i] = H[i,i+1] = 1.
    """
    H = np.zeros((n - 1, n), dtype=int)
    for i in range(n - 1):
        H[i, i] = 1
        H[i, i + 1] = 1
    return H


def make_cyclic_ldpc(n, row_indices):
    """
    Construct a cyclic LDPC code parity check matrix.
    
    Each row is a cyclic shift of a seed row defined by row_indices.
    The matrix is r x n where r = n (square, overdetermined — we'll
    take a subset of rows for the desired rate).
    
    Parameters:
        n: block length
        row_indices: positions of 1s in the seed row (0-indexed)
    
    Returns: H matrix (n x n, or trimmed for desired rank)
    """
    H = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in row_indices:
            H[i, (j + i) % n] = 1
    
    # Compute rank over GF(2) and trim
    rank = gf2_rank(H)
    return H, rank


def make_random_ldpc(n, r, col_weight, seed=42):
    """
    Construct a random regular LDPC code parity check matrix.
    
    Parameters:
        n: number of variable nodes (columns)
        r: number of check nodes (rows) = n - k
        col_weight: weight of each column (number of 1s)
        seed: random seed
    
    Returns: H matrix (r x n)
    """
    rng = np.random.RandomState(seed)
    row_weight = int(np.ceil(n * col_weight / r))
    
    H = np.zeros((r, n), dtype=int)
    
    # Progressive filling with weight constraints
    for col in range(n):
        available_rows = np.where(H[:, col] == 0)[0]
        # Prefer rows with fewer 1s
        row_weights = H.sum(axis=1)
        weights = 1.0 / (row_weights[available_rows] + 1)
        weights /= weights.sum()
        
        chosen = rng.choice(available_rows, size=min(col_weight, len(available_rows)),
                           replace=False, p=weights[:len(available_rows)] if len(weights) == len(available_rows) else None)
        H[chosen, col] = 1
    
    return H


def make_small_ldpc_code(code_id='A'):
    """
    Return known small classical LDPC codes suitable for HGP construction.
    
    Code A: [7, 4, 3] Hamming code (column weight 3, row weight ~4-5)
    Code B: [12, 4, 6] — used in the Xu et al. [[144,12,12]] benchmark
    Code C: [6, 3, 3] — smaller code for testing
    Code D: [15, 7, 5] — BCH code
    """
    if code_id == 'A':
        # [7, 4, 3] Hamming code
        H = np.array([
            [1, 0, 0, 1, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 1],
            [0, 0, 1, 0, 1, 1, 1],
        ], dtype=int)
        return H, 7, 4, 3
    
    elif code_id == 'B':
        # Approximate [12, 4, 6] code — column weight 3, row weight ~4-5
        # This is the type used in Xu et al. for the [[144, 12, 12]] HGP code
        # We construct it as a quasi-cyclic code
        H = np.zeros((8, 12), dtype=int)
        # Design: each column has weight 3, each row has weight ~4-5
        connections = [
            [0, 1, 4],    # col 0
            [0, 2, 5],    # col 1
            [0, 3, 6],    # col 2
            [1, 2, 7],    # col 3
            [1, 3, 4],    # col 4
            [2, 3, 5],    # col 5
            [4, 5, 6],    # col 6
            [4, 6, 7],    # col 7
            [5, 6, 7],    # col 8
            [0, 5, 7],    # col 9
            [1, 6, 3],    # col 10 -> row indices: 1,6,3 but we only have 8 rows
            [2, 4, 7],    # col 11
        ]
        for col, rows in enumerate(connections):
            for row in rows:
                H[row, col] = 1
        
        # Verify properties
        n, r = 12, 8
        k = n - gf2_rank(H)
        d = estimate_min_distance(H)
        return H, n, k, d
    
    elif code_id == 'C':
        # [6, 3, 3] — small code for testing
        H = np.array([
            [1, 1, 0, 1, 0, 0],
            [0, 1, 1, 0, 1, 0],
            [1, 0, 1, 0, 0, 1],
        ], dtype=int)
        return H, 6, 3, 3
    
    elif code_id == 'D':
        # [5, 2, 3] — very small for rapid testing
        H = np.array([
            [1, 1, 0, 1, 0],
            [0, 1, 1, 0, 1],
            [1, 0, 1, 1, 1],
        ], dtype=int)
        return H, 5, 2, 3
    
    else:
        raise ValueError(f"Unknown code_id: {code_id}")


def gf2_rank(H):
    """Compute rank of binary matrix over GF(2)."""
    M = H.copy().astype(int) % 2
    rows, cols = M.shape
    rank = 0
    for col in range(cols):
        # Find pivot
        pivot = None
        for row in range(rank, rows):
            if M[row, col] == 1:
                pivot = row
                break
        if pivot is None:
            continue
        # Swap
        M[[rank, pivot]] = M[[pivot, rank]]
        # Eliminate
        for row in range(rows):
            if row != rank and M[row, col] == 1:
                M[row] = (M[row] + M[rank]) % 2
        rank += 1
    return rank


def estimate_min_distance(H):
    """
    Estimate minimum distance of the classical code defined by H.
    For small codes, enumerate low-weight codewords.
    """
    n = H.shape[1]
    r = gf2_rank(H)
    k = n - r
    
    if k <= 0:
        return n  # trivial code
    
    # For small n, try all weight-1, weight-2, ... vectors
    min_d = n
    for w in range(1, min(n + 1, 8)):
        from itertools import combinations
        found = False
        for cols in combinations(range(n), w):
            x = np.zeros(n, dtype=int)
            x[list(cols)] = 1
            syndrome = (H @ x) % 2
            if np.all(syndrome == 0):
                min_d = w
                found = True
                break
        if found:
            break
    
    return min_d


# ============================================================================
# Hypergraph Product Code Construction
# ============================================================================

class HGPCode:
    """
    Hypergraph Product (HGP) code constructed from two classical codes.
    
    Given classical codes with parity check matrices H₁ (r₁ x n₁) and H₂ (r₂ x n₂):
    
    The quantum code has:
      - n = n₁n₂ + r₁r₂ data qubits
      - k = k₁k₂ + k₁'k₂' logical qubits (where k' = n - r - k for each classical code)
      - X stabilizers defined by Hx = [H₁ ⊗ I_{n₂},  I_{r₁} ⊗ H₂ᵀ]
      - Z stabilizers defined by Hz = [I_{n₁} ⊗ H₂,  H₁ᵀ ⊗ I_{r₂}]
    
    Qubit layout:
      - "Left" sector: n₁ × n₂ qubits (data bits ⊗ data bits)
      - "Right" sector: r₁ × r₂ qubits (check bits ⊗ check bits)
    
    Stabilizer layout:
      - X checks: r₁ × n₂ (check₁ × data₂)
      - Z checks: n₁ × r₂ (data₁ × check₂)
    """
    
    def __init__(self, H1, H2, name=None):
        """
        Parameters:
            H1: parity check matrix of classical code 1 (r₁ x n₁)
            H2: parity check matrix of classical code 2 (r₂ x n₂)
        """
        self.H1 = np.array(H1, dtype=int) % 2
        self.H2 = np.array(H2, dtype=int) % 2
        
        self.r1, self.n1 = self.H1.shape
        self.r2, self.n2 = self.H2.shape
        self.k1 = self.n1 - gf2_rank(self.H1)
        self.k2 = self.n2 - gf2_rank(self.H2)
        
        # Code parameters
        self.n_data = self.n1 * self.n2 + self.r1 * self.r2
        self.n_left = self.n1 * self.n2      # left sector qubits
        self.n_right = self.r1 * self.r2     # right sector qubits
        self.n_x_checks = self.r1 * self.n2   # X stabilizer count
        self.n_z_checks = self.n1 * self.r2   # Z stabilizer count
        
        # Logical qubit count (for symmetric HGP where H1 = H2)
        # k = k₁² + (n₁ - r₁ - k₁)² for the symmetric case
        # General: k₁k₂ + (n₁-r₁-k₁)(n₂-r₂-k₂)
        k1_prime = self.n1 - self.r1 - self.k1
        k2_prime = self.n2 - self.r2 - self.k2
        self.k_logical = self.k1 * self.k2 + max(0, k1_prime) * max(0, k2_prime)
        
        self.name = name or f"HGP[[{self.n_data},{self.k_logical}]]"
        
        # Build stabilizer support lists
        self._build_stabilizers()
        
        # Build 2D grid positions for atoms
        self._build_layout()
    
    def _build_stabilizers(self):
        """
        Build the support (list of data qubits) for each X and Z stabilizer.
        
        Qubit indexing:
          Left sector: qubit (i,j) for i ∈ [n₁], j ∈ [n₂] → index = i*n₂ + j
          Right sector: qubit (a,b) for a ∈ [r₁], b ∈ [r₂] → index = n₁n₂ + a*r₂ + b
        
        X stabilizer (a, j) for a ∈ [r₁], j ∈ [n₂]:
          Left sector: all i where H₁[a,i] = 1 → qubits (i, j) for those i
          Right sector: all b where H₂ᵀ[j,b] = H₂[b,j] = 1 → qubits (a, b) for those b
        
        Z stabilizer (i, b) for i ∈ [n₁], b ∈ [r₂]:
          Left sector: all j where H₂[b,j] = 1 → qubits (i, j) for those j
          Right sector: all a where H₁ᵀ[i,a] = H₁[a,i] = 1 → qubits (a, b) for those a
        """
        self.x_stabilizers = []  # list of (check_id, support_qubits, grid_pos)
        self.z_stabilizers = []
        
        # X stabilizers
        for a in range(self.r1):
            for j in range(self.n2):
                check_id = a * self.n2 + j
                support = []
                
                # Left sector contribution: H₁[a, :] ⊗ δ_j
                for i in range(self.n1):
                    if self.H1[a, i] == 1:
                        support.append(i * self.n2 + j)  # left qubit (i, j)
                
                # Right sector contribution: δ_a ⊗ H₂ᵀ[j, :]
                for b in range(self.r2):
                    if self.H2[b, j] == 1:
                        support.append(self.n_left + a * self.r2 + b)  # right qubit (a, b)
                
                self.x_stabilizers.append({
                    'id': f'X_{a}_{j}',
                    'check_idx': check_id,
                    'type': 'X',
                    'support': sorted(support),
                    'weight': len(support),
                    'grid_pos': (a, j),  # position in the check grid
                    'sector1_idx': a,     # row in H₁
                    'sector2_idx': j,     # column index in H₂
                })
        
        # Z stabilizers
        for i in range(self.n1):
            for b in range(self.r2):
                check_id = i * self.r2 + b
                support = []
                
                # Left sector: δ_i ⊗ H₂[b, :]
                for j in range(self.n2):
                    if self.H2[b, j] == 1:
                        support.append(i * self.n2 + j)  # left qubit (i, j)
                
                # Right sector: H₁ᵀ[i, :] ⊗ δ_b
                for a in range(self.r1):
                    if self.H1[a, i] == 1:
                        support.append(self.n_left + a * self.r2 + b)  # right qubit (a, b)
                
                self.z_stabilizers.append({
                    'id': f'Z_{i}_{b}',
                    'check_idx': check_id,
                    'type': 'Z',
                    'support': sorted(support),
                    'weight': len(support),
                    'grid_pos': (i, b),
                    'sector1_idx': i,
                    'sector2_idx': b,
                })
        
        self.all_stabilizers = self.x_stabilizers + self.z_stabilizers
    
    def _build_layout(self):
        """
        Assign 2D grid positions to all data qubits and ancilla qubits.
        
        Layout follows Xu et al.: 
        - Left sector qubits on an n₁ × n₂ grid
        - Right sector qubits on an r₁ × r₂ grid (offset)
        - X ancilla qubits on an r₁ × n₂ grid
        - Z ancilla qubits on an n₁ × r₂ grid
        """
        self.qubit_positions = {}
        
        # Left sector: (i, j) → position (i, j) in grid units
        for i in range(self.n1):
            for j in range(self.n2):
                q_idx = i * self.n2 + j
                self.qubit_positions[q_idx] = {
                    'sector': 'left',
                    'grid': (i, j),
                    'label': f'L({i},{j})',
                }
        
        # Right sector: (a, b) → position offset by (n₁ + gap, 0)
        gap = 2  # grid units gap between sectors
        for a in range(self.r1):
            for b in range(self.r2):
                q_idx = self.n_left + a * self.r2 + b
                self.qubit_positions[q_idx] = {
                    'sector': 'right',
                    'grid': (self.n1 + gap + a, b),
                    'label': f'R({a},{b})',
                }
    
    def build_conflict_graph(self):
        """
        Build the conflict graph: two stabilizers conflict if they share a data qubit.
        
        Returns: dict mapping stabilizer index → set of conflicting stabilizer indices
        """
        # Map each qubit to the stabilizers that use it
        qubit_to_stabs = defaultdict(set)
        for idx, stab in enumerate(self.all_stabilizers):
            for q in stab['support']:
                qubit_to_stabs[q].add(idx)
        
        # Two stabilizers conflict if they share any qubit
        conflicts = defaultdict(set)
        for q, stabs in qubit_to_stabs.items():
            for s1 in stabs:
                for s2 in stabs:
                    if s1 != s2:
                        conflicts[s1].add(s2)
        
        self.conflict_graph = dict(conflicts)
        self.qubit_to_stabs = dict(qubit_to_stabs)
        
        return conflicts
    
    def build_cnot_list(self):
        """
        Build the list of all CNOT gates needed for syndrome extraction.
        
        For each stabilizer, the CNOT sequence is:
          X stabilizer: CNOT from ancilla to each data qubit in support
          Z stabilizer: CNOT from each data qubit in support to ancilla
        
        Each CNOT is represented as (stabilizer_idx, step_in_sequence, qubit1, qubit2)
        """
        cnots = []
        for idx, stab in enumerate(self.all_stabilizers):
            for step, q in enumerate(stab['support']):
                ancilla_id = self.n_data + idx  # ancilla qubit index
                if stab['type'] == 'X':
                    cnots.append({
                        'stab_idx': idx,
                        'step': step,
                        'control': ancilla_id,
                        'target': q,
                        'type': 'X',
                    })
                else:
                    cnots.append({
                        'stab_idx': idx,
                        'step': step,
                        'control': q,
                        'target': ancilla_id,
                        'type': 'Z',
                    })
        
        self.cnot_list = cnots
        return cnots
    
    def get_product_structure(self):
        """
        Extract the product structure for Xu-style scheduling.
        
        The product structure means X stabilizer (a,j) has:
          - "Row direction" CNOTs: to left-sector qubits (i, j) for i where H₁[a,i]=1
          - "Column direction" CNOTs: to right-sector qubits (a, b) for b where H₂[b,j]=1
        
        Similarly for Z stabilizers.
        
        Returns: dict with row and column CNOT groups.
        """
        row_cnots = []    # CNOTs along "row direction" (same column j or b)
        col_cnots = []    # CNOTs along "column direction" (same row i or a)
        
        for idx, stab in enumerate(self.x_stabilizers):
            a, j = stab['sector1_idx'], stab['sector2_idx']
            
            for i in range(self.n1):
                if self.H1[a, i] == 1:
                    row_cnots.append({
                        'stab_idx': idx,
                        'data_qubit': i * self.n2 + j,
                        'direction': 'row',
                        'sector': 'left',
                    })
            
            for b in range(self.r2):
                if self.H2[b, j] == 1:
                    col_cnots.append({
                        'stab_idx': idx,
                        'data_qubit': self.n_left + a * self.r2 + b,
                        'direction': 'col',
                        'sector': 'right',
                    })
        
        for idx, stab in enumerate(self.z_stabilizers):
            i, b = stab['sector1_idx'], stab['sector2_idx']
            z_idx = idx + self.n_x_checks
            
            for j in range(self.n2):
                if self.H2[b, j] == 1:
                    col_cnots.append({
                        'stab_idx': z_idx,
                        'data_qubit': i * self.n2 + j,
                        'direction': 'col',
                        'sector': 'left',
                    })
            
            for a in range(self.r1):
                if self.H1[a, i] == 1:
                    row_cnots.append({
                        'stab_idx': z_idx,
                        'data_qubit': self.n_left + a * self.r2 + b,
                        'direction': 'row',
                        'sector': 'right',
                    })
        
        self.row_cnots = row_cnots
        self.col_cnots = col_cnots
        
        return row_cnots, col_cnots
    
    def summary(self):
        """Print a summary of the code."""
        print(f"\n{'='*60}")
        print(f"  {self.name}")
        print(f"{'='*60}")
        print(f"  Classical code 1: [{self.n1}, {self.k1}] with {self.r1} checks")
        print(f"  Classical code 2: [{self.n2}, {self.k2}] with {self.r2} checks")
        print(f"  ─────────────────────────────────────")
        print(f"  Data qubits:     {self.n_data} ({self.n_left} left + {self.n_right} right)")
        print(f"  Logical qubits:  {self.k_logical}")
        print(f"  X stabilizers:   {self.n_x_checks}")
        print(f"  Z stabilizers:   {self.n_z_checks}")
        print(f"  Total checks:    {self.n_x_checks + self.n_z_checks}")
        
        if self.x_stabilizers:
            weights_x = [s['weight'] for s in self.x_stabilizers]
            weights_z = [s['weight'] for s in self.z_stabilizers]
            print(f"  X check weight:  {min(weights_x)}-{max(weights_x)} (avg {np.mean(weights_x):.1f})")
            print(f"  Z check weight:  {min(weights_z)}-{max(weights_z)} (avg {np.mean(weights_z):.1f})")
        
        print(f"  Encoding rate:   {self.k_logical / self.n_data:.3f}")
        print(f"{'='*60}\n")


# ============================================================================
# Standard code library
# ============================================================================

def build_code_library():
    """Build a library of HGP codes for benchmarking."""
    codes = {}
    
    # Tiny: for rapid testing and debugging
    H_D, n, k, d = make_small_ldpc_code('D')
    codes['tiny'] = HGPCode(H_D, H_D, name=f"HGP-tiny (from [{n},{k},{d}])")
    
    # Small: [6,3,3] × [6,3,3] → manageable size
    H_C, n, k, d = make_small_ldpc_code('C')
    codes['small'] = HGPCode(H_C, H_C, name=f"HGP-small (from [{n},{k},{d}])")
    
    # Medium: [7,4,3] Hamming × [7,4,3] Hamming → [[58, 18]]
    H_A, n, k, d = make_small_ldpc_code('A')
    codes['hamming'] = HGPCode(H_A, H_A, name=f"HGP-Hamming (from [{n},{k},{d}])")
    
    # Target: approximate [[144, 12, 12]] from [12, 4] × [12, 4]
    H_B, n, k, d = make_small_ldpc_code('B')
    codes['target'] = HGPCode(H_B, H_B, name=f"HGP-target (from [{n},{k},{d}])")
    
    # Asymmetric: H1 ≠ H2
    codes['asymmetric'] = HGPCode(H_A, H_C, name="HGP-asymmetric (Hamming × [6,3,3])")
    
    return codes


# ============================================================================
# Self-test
# ============================================================================

if __name__ == '__main__':
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  qLDPC Code Construction and Stabilizer Extraction        ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")
    
    codes = build_code_library()
    
    for name, code in codes.items():
        code.summary()
        
        # Build conflict graph
        conflicts = code.build_conflict_graph()
        n_conflicts = sum(len(v) for v in conflicts.values()) // 2
        max_degree = max(len(v) for v in conflicts.values()) if conflicts else 0
        
        # Build CNOT list
        cnots = code.build_cnot_list()
        
        # Product structure
        row_cnots, col_cnots = code.get_product_structure()
        
        print(f"  Conflict graph: {n_conflicts} edges, max degree {max_degree}")
        print(f"  Total CNOTs: {len(cnots)}")
        print(f"  Product structure: {len(row_cnots)} row + {len(col_cnots)} col CNOTs")
        print()
    
    # Detailed analysis of target code
    print("\n" + "=" * 60)
    print("Detailed analysis: target code")
    print("=" * 60)
    target = codes['target']
    
    print(f"\nClassical H₁ ({target.r1}×{target.n1}):")
    print(target.H1)
    print(f"\nH₁ column weights: {target.H1.sum(axis=0)}")
    print(f"H₁ row weights: {target.H1.sum(axis=1)}")
    
    print(f"\nFirst 5 X stabilizers:")
    for s in target.x_stabilizers[:5]:
        print(f"  {s['id']}: weight {s['weight']}, support {s['support']}")
    
    print(f"\nFirst 5 Z stabilizers:")
    for s in target.z_stabilizers[:5]:
        print(f"  {s['id']}: weight {s['weight']}, support {s['support']}")
    
    # Verify CSS condition: HxHz^T = 0 (mod 2)
    print("\nVerifying CSS condition (Hx · Hz^T = 0 mod 2):")
    Hx = np.zeros((target.n_x_checks, target.n_data), dtype=int)
    Hz = np.zeros((target.n_z_checks, target.n_data), dtype=int)
    for i, s in enumerate(target.x_stabilizers):
        for q in s['support']:
            Hx[i, q] = 1
    for i, s in enumerate(target.z_stabilizers):
        for q in s['support']:
            Hz[i, q] = 1
    
    product = (Hx @ Hz.T) % 2
    css_valid = np.all(product == 0)
    print(f"  Hx · Hz^T = 0 mod 2: {'PASS ✓' if css_valid else 'FAIL ✗'}")
    print(f"  Hx shape: {Hx.shape}, Hz shape: {Hz.shape}")
    print(f"  Hx density: {Hx.sum() / Hx.size:.4f}")
    print(f"  Hz density: {Hz.sum() / Hz.size:.4f}")
