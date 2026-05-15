#!/usr/bin/env python
"""
Repair strategies for CIFs that fail MOFSimplify thermal prediction due to
atomic overlap or connectivity issues.

Three strategies, applied in order of preference:
  1. graph_provided  – bypass overlap check via explicit bond graph + normalized labels
  2. relaxed_uff     – gentle OpenBabel UFF relaxation (preserves all atoms)
  3. cleaned         – molSimplify overlap_removal + solvent_removal (removes bad atoms)
"""

import os
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core.structure import Structure

warnings.filterwarnings("ignore")

# Covalent radii (matching molSimplify's PBC_functions.py)
COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.61, "Fe": 1.52, "Co": 1.50, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
    "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01,
    "Pm": 1.99, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92,
    "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75,
    "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36,
    "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Po": 1.40,
    "At": 1.50, "Rn": 1.50,
}


def _get_covalent_radius(element):
    return COVALENT_RADII.get(element, 0.76)


def _count_overlaps(cif_path):
    """Count atomic overlaps. Returns (count, total_pairs)."""
    structure = Structure.from_file(str(cif_path))
    species = structure.species
    coords = structure.cart_coords
    n = len(coords)
    overlaps = 0
    for i in range(n):
        sym_i = str(species[i].symbol) if hasattr(species[i], 'symbol') else str(species[i].specie.symbol)
        r_i = _get_covalent_radius(sym_i)
        for j in range(i + 1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            sym_j = str(species[j].symbol) if hasattr(species[j], 'symbol') else str(species[j].specie.symbol)
            r_j = _get_covalent_radius(sym_j)
            if d < min(r_i, r_j):
                overlaps += 1
    return overlaps, n * (n - 1) // 2


def has_atomic_overlaps(cif_path, threshold_overlap_count=1):
    try:
        n_overlaps, _ = _count_overlaps(cif_path)
        return n_overlaps >= threshold_overlap_count
    except Exception:
        return True


# ── Scheme 1: graph_provided ───────────────────────────────────────────

_metals_set = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
}
_alkali_set = {"Li", "Na", "K", "Rb", "Cs"}


def _detect_bonds(distance_mat, species, wiggle_room=1.5):
    """Detect bonds using molSimplify-compatible logic, with targeted fixes:
    - Allows metal-metal bonds with strict distance cutoff (needed for clusters)
    - Connects any orphan components to the main metal-containing graph

    Returns an adjacency matrix where every atom is connected to the main framework."""
    all_atom_types = [
        str(s.symbol) if hasattr(s, 'symbol') else str(s.specie.symbol)
        for s in species
    ]
    n = len(all_atom_types)
    adj_matrix = np.zeros((n, n), dtype=int)
    metal_indices = {i for i, at in enumerate(all_atom_types) if at in _metals_set}

    for i, e1 in enumerate(all_atom_types[:-1]):
        for j_off, e2 in enumerate(all_atom_types[i + 1:]):
            j = i + j_off + 1
            elements = {e1, e2}
            rad = _get_covalent_radius(e1) + _get_covalent_radius(e2)
            dist = distance_mat[i, j]

            is_metal_metal = elements < _metals_set

            if is_metal_metal:
                # Strict: only bond if truly close (cluster metals)
                if dist < rad * 0.9:
                    adj_matrix[i, j] = 1
                    adj_matrix[j, i] = 1
                continue

            tempsf = 0.9
            if {"F"} < elements and (elements & _metals_set):
                tempsf = 0.8
            if {"C"} < elements and (elements & _metals_set):
                tempsf = 0.95
            if {"H"} < elements and (elements & _metals_set) and not (elements & _alkali_set):
                tempsf = 0.75
            if {"O"} < elements and (elements & _metals_set):
                tempsf = 0.85
            if {"N"} < elements and (elements & _metals_set):
                tempsf = 0.82
            if {"O", "H"} <= elements:
                tempsf = 0.8
            if {"N", "H"} <= elements:
                tempsf = 0.67
            if {"Mg", "N"} <= elements:
                tempsf = 0.80
            if {"C", "H"} <= elements:
                tempsf = 0.80
            if {"K"} <= elements:
                tempsf = 0.95
            if elements == {"C"}:
                tempsf = 0.85

            if dist * tempsf < rad * wiggle_room:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1

    # Connect orphan components to nearest metal-containing atom
    from scipy import sparse
    adj_sparse = sparse.csr_matrix(adj_matrix)
    n_components, labels = sparse.csgraph.connected_components(
        csgraph=adj_sparse, directed=False, return_labels=True,
    )

    if n_components > 1:
        comp_atoms = {}
        for atom_idx in range(n):
            comp = labels[atom_idx]
            comp_atoms.setdefault(comp, []).append(atom_idx)

        metal_components = {
            comp for comp, atoms in comp_atoms.items()
            if set(atoms) & metal_indices
        }

        for comp, atoms in comp_atoms.items():
            if comp in metal_components:
                continue
            for orphan in atoms:
                best_dist = float("inf")
                best_target = None
                for mc in metal_components:
                    for target in comp_atoms[mc]:
                        d = distance_mat[orphan, target]
                        if d < best_dist:
                            best_dist = d
                            best_target = target
                if best_target is not None:
                    adj_matrix[orphan, best_target] = 1
                    adj_matrix[best_target, orphan] = 1

    return adj_matrix


def _compute_distance_matrix(structure):
    coords = structure.cart_coords
    n = len(coords)
    dist_mat = np.zeros((n, n))
    for i in range(n):
        diff = coords[i] - coords
        dist_mat[i] = np.sqrt(np.sum(diff * diff, axis=1))
    return dist_mat


def _write_cif_with_bonds(structure, adj_matrix, output_path):
    """Write a CIF with normalized atom labels and explicit bond graph."""
    species = structure.species
    coords = structure.frac_coords
    lattice = structure.lattice

    lines = [
        "data_repaired\n",
        f"_chemical_formula_sum              \"{structure.composition.formula}\"\n",
        f"_cell_length_a       {lattice.a:.8f}\n",
        f"_cell_length_b       {lattice.b:.8f}\n",
        f"_cell_length_c       {lattice.c:.8f}\n",
        f"_cell_angle_alpha    {lattice.alpha:.8f}\n",
        f"_cell_angle_beta     {lattice.beta:.8f}\n",
        f"_cell_angle_gamma    {lattice.gamma:.8f}\n",
        "\n",
        "_space_group_name_H-M_alt    \"P 1\"\n",
        "_space_group_IT_number       1\n",
        "\n",
        "loop_\n",
        "  _space_group_symop_operation_xyz\n",
        "  'x, y, z'\n",
        "\n",
        "loop_\n",
        "  _atom_site_type_symbol\n",
        "  _atom_site_label\n",
        "  _atom_site_symmetry_multiplicity\n",
        "  _atom_site_fract_x\n",
        "  _atom_site_fract_y\n",
        "  _atom_site_fract_z\n",
        "  _atom_site_occupancy\n",
    ]

    for i, (sp, coord) in enumerate(zip(species, coords)):
        elem = str(sp.symbol) if hasattr(sp, 'symbol') else str(sp.specie.symbol)
        lines.append(
            f"  {elem:4s}  A{str(i):<8s}  1.0  {coord[0]:.12f}  {coord[1]:.12f}  {coord[2]:.12f}  1.0000\n"
        )

    lines.extend([
        "\n",
        "loop_\n",
        "  _ccdc_geom_bond_atom_site_label_1\n",
        "  _ccdc_geom_bond_atom_site_label_2\n",
        "  _ccdc_geom_bond_type\n",
    ])

    n = adj_matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if adj_matrix[i, j]:
                lines.append(f"  A{i}  A{j}  SINGLE\n")

    with open(output_path, "w") as f:
        f.writelines(lines)


def repair_scheme1_graph_provided(cif_path, output_path=None):
    """Generate a CIF with explicit bond graph to bypass overlap detection."""
    cif_path = Path(cif_path)
    if output_path is None:
        output_path = cif_path.parent / f"{cif_path.stem}_graph.cif"
    output_path = Path(output_path)

    try:
        structure = Structure.from_file(str(cif_path))
        dist_mat = _compute_distance_matrix(structure)
        adj_matrix = _detect_bonds(dist_mat, structure.species, wiggle_room=3.0)
        n_bonds = int(np.sum(adj_matrix) / 2)
        if n_bonds == 0:
            return None
        _write_cif_with_bonds(structure, adj_matrix, output_path)
        return output_path
    except Exception:
        return None


# ── Scheme 2: UFF relaxation ───────────────────────────────────────────

def repair_scheme2_uff_relax(cif_path, output_path=None, max_steps=200):
    """Gentle OpenBabel UFF relaxation to push apart overlapping atoms."""
    cif_path = Path(cif_path)
    if output_path is None:
        output_path = cif_path.parent / f"{cif_path.stem}_relaxed.cif"
    output_path = Path(output_path)

    try:
        from openbabel import openbabel

        n_overlaps, _ = _count_overlaps(cif_path)
        if n_overlaps == 0:
            shutil.copy(cif_path, output_path)
            return output_path

        obconv = openbabel.OBConversion()
        obconv.SetInFormat("cif")
        mol = openbabel.OBMol()
        if not obconv.ReadFile(mol, str(cif_path)):
            structure = Structure.from_file(str(cif_path))
            with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
                structure.to(filename=tmp.name, fmt="cif")
                obconv.ReadFile(mol, tmp.name)
                os.unlink(tmp.name)

        if mol.NumAtoms() == 0:
            return None

        ff = openbabel.OBForceField.FindForceField("UFF")
        if ff is None or not ff.Setup(mol):
            return None

        ff.ConjugateGradients(max_steps)
        ff.UpdateCoordinates(mol)

        n_atoms = mol.NumAtoms()
        ob_atoms = []
        for i in range(n_atoms):
            ob_atom = mol.GetAtom(i + 1)
            ob_atoms.append({
                "symbol": openbabel.GetSymbol(ob_atom.GetAtomicNum()),
                "coords": [ob_atom.x(), ob_atom.y(), ob_atom.z()],
            })

        structure = Structure.from_file(str(cif_path))
        lattice = structure.lattice
        species_list = [a["symbol"] for a in ob_atoms]
        cart_coords = np.array([a["coords"] for a in ob_atoms])
        frac_coords = lattice.get_fractional_coords(cart_coords)

        new_structure = Structure(
            lattice, species_list, frac_coords, coords_are_cartesian=False,
        )
        new_structure.to(filename=str(output_path), fmt="cif")
        return output_path
    except Exception:
        return None


# ── Scheme 3: molSimplify overlap_removal + solvent_removal ────────────

def repair_scheme3_clean(cif_path, output_path=None):
    """Use molSimplify's own overlap_removal + solvent_removal to clean the CIF.
    This removes overlapping atoms and solvent-like fragments."""
    cif_path = Path(cif_path)
    if output_path is None:
        output_path = cif_path.parent / f"{cif_path.stem}_cleaned.cif"
    output_path = Path(output_path)

    try:
        from molSimplify.Informatics.MOF.PBC_functions import (
            overlap_removal,
            solvent_removal,
        )

        with tempfile.TemporaryDirectory() as tmp:
            step1 = os.path.join(tmp, "step1.cif")
            step2 = os.path.join(tmp, "step2.cif")
            overlap_removal(str(cif_path), step1)
            solvent_removal(step1, step2)
            shutil.copy(step2, output_path)

        if os.path.exists(output_path) and os.path.getsize(output_path) > 100:
            return output_path
        return None
    except Exception:
        return None


# ── Unified entry point ─────────────────────────────────────────────────

def get_repair_strategies(cif_copy, temp_dir, name):
    """Return list of (strategy_name, repaired_cif_path_or_None) to try in order.
    Only 'cleaned' is used — graph_provided produces garbage predictions
    and UFF relaxation doesn't fix MOF overlap issues."""
    strategies = []
    s3_path = temp_dir / f"{name}_cleaned.cif"
    s3 = repair_scheme3_clean(str(cif_copy), str(s3_path))
    strategies.append(("cleaned", s3))
    return strategies
