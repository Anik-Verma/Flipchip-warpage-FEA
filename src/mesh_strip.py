"""Structured 20-node hexahedral (C3D20R) mesh generator for the bi-material strip."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import gmsh
import numpy as np

# Permutation mapping Gmsh Hexahedron 20 (type 17) local node indices to
# CalculiX C3D20 / C3D20R local node indices (0-based).
# Gmsh mid-side order:  8(0-1), 9(0-3), 10(0-4), 11(1-2), 12(1-5), 13(2-3),
#                       14(2-6), 15(3-7), 16(4-5), 17(4-7), 18(5-6), 19(6-7)
# CCX mid-side order:   8(0-1), 9(1-2), 10(2-3), 11(3-0),
#                       12(4-5), 13(5-6), 14(6-7), 15(7-4),
#                       16(0-4), 17(1-5), 18(2-6), 19(3-7)
GMSH_TO_CCX_HEX20: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7,
    8, 11, 13, 9,
    16, 18, 19, 17,
    10, 12, 14, 15,
)

# Mid-side node index (0-based in CalculiX order) -> (corner_a, corner_b)
CCX_HEX20_EDGE_PAIRS: dict[int, tuple[int, int]] = {
    8: (0, 1),
    9: (1, 2),
    10: (2, 3),
    11: (3, 0),
    12: (4, 5),
    13: (5, 6),
    14: (6, 7),
    15: (7, 4),
    16: (0, 4),
    17: (1, 5),
    18: (2, 6),
    19: (3, 7),
}

# Mesh refinement levels: (nx, ny, nz_per_layer)
STRIP_LEVELS: dict[str, tuple[int, int, int]] = {
    "coarse": (20, 1, 1),
    "medium": (40, 2, 2),
    "fine": (80, 4, 4),
}

# Material defaults (mm, MPa, 1/K)
SUBSTRATE_PROPS = {"E": 25000.0, "nu": 0.30, "alpha": 16.0e-6}
SILICON_PROPS = {"E": 130000.0, "nu": 0.28, "alpha": 2.6e-6}


@dataclass
class MeshData:
    """In-memory representation of a 3D C3D20R mesh."""

    nodes: dict[int, np.ndarray]
    elsets: dict[str, list[tuple[int, list[int]]]]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_elements(self) -> int:
        return sum(len(elems) for elems in self.elsets.values())


def hex_signed_volume_corners(coords: np.ndarray) -> float:
    """Compute signed volume of a hexahedron from its 8 corner coordinates.

    Uses the standard decomposition into 6 tetrahedra sharing diagonal (0, 6).
    For axis-aligned boxes this equals dx * dy * dz exactly.
    """
    p0, p1, p2, p3, p4, p5, p6, p7 = coords[:8]
    # 5-tet or 6-tet decomposition; 6 tets around diagonal (p0, p6)
    tets = (
        (p0, p1, p2, p6),
        (p0, p2, p3, p6),
        (p0, p3, p7, p6),
        (p0, p7, p4, p6),
        (p0, p4, p5, p6),
        (p0, p5, p1, p6),
    )
    vol = 0.0
    for a, b, c, d in tets:
        vol += float(np.dot(b - a, np.cross(c - a, d - a))) / 6.0
    return vol


def flip_ccx_hex20_orientation(conn: list[int]) -> list[int]:
    """Flip bottom and top faces of a C3D20 element to reverse Jacobian sign."""
    # Swap face (0,1,2,3) <-> (4,5,6,7), mid-sides (8..11) <-> (12..15),
    # and vertical mid-sides (16,17,18,19) stay on same pairs (0-4, 1-5, 2-6, 3-7).
    return [
        conn[4], conn[5], conn[6], conn[7],
        conn[0], conn[1], conn[2], conn[3],
        conn[12], conn[13], conn[14], conn[15],
        conn[8], conn[9], conn[10], conn[11],
        conn[16], conn[17], conn[18], conn[19],
    ]


def reorder_gmsh_to_ccx_hex20(gmsh_nodes: Iterable[int]) -> list[int]:
    """Reorder a 20-node Gmsh Hexahedron (type 17) connectivity to CalculiX order."""
    arr = list(gmsh_nodes)
    if len(arr) != 20:
        raise ValueError(f"Expected 20 nodes for Hex20 element, got {len(arr)}")
    return [arr[i] for i in GMSH_TO_CCX_HEX20]


def format_nset(name: str, node_ids: Iterable[int], per_line: int = 16) -> list[str]:
    """Format a CalculiX *NSET block."""
    ids = sorted(node_ids)
    if not ids:
        raise ValueError(f"Node set {name!r} is empty")
    lines = [f"*NSET, NSET={name}"]
    for i in range(0, len(ids), per_line):
        lines.append(", ".join(str(nid) for nid in ids[i : i + per_line]))
    return lines


def format_elset_c3d20r(name: str, elements: list[tuple[int, list[int]]]) -> list[str]:
    """Format a CalculiX *ELEMENT, TYPE=C3D20R block (max 16 values per line)."""
    lines = [f"*ELEMENT, TYPE=C3D20R, ELSET={name}"]
    for eid, conn in elements:
        # Line 1: element ID + first 15 nodes (16 integers total)
        line1 = ", ".join([str(eid)] + [str(n) for n in conn[:15]]) + ","
        # Line 2: remaining 5 nodes
        line2 = ", ".join(str(n) for n in conn[15:])
        lines.append(line1)
        lines.append(line2)
    return lines


def _assign_transfinite_box_counts(
    vol_tags: list[int],
    x_counts: dict[tuple[float, float], int],
    y_counts: dict[tuple[float, float], int],
    z_counts: dict[tuple[float, float], int],
    tol: float = 1e-6,
) -> None:
    """Assign transfinite curve counts based on curve bounding boxes."""
    curve_tags_seen: set[int] = set()
    for vtag in vol_tags:
        surfs = gmsh.model.getBoundary([(3, vtag)], oriented=False)
        for dim_s, stag in surfs:
            curves = gmsh.model.getBoundary([(dim_s, stag)], oriented=False)
            for _, ctag in curves:
                if ctag in curve_tags_seen:
                    continue
                curve_tags_seen.add(ctag)
                xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(1, ctag)
                dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
                if dx > dy and dx > dz:
                    matched = _lookup_span(x_counts, xmin, xmax, tol)
                elif dy > dx and dy > dz:
                    matched = _lookup_span(y_counts, ymin, ymax, tol)
                else:
                    matched = _lookup_span(z_counts, zmin, zmax, tol)
                # Gmsh transfinite curve takes number of nodes = n_elems + 1
                gmsh.model.mesh.setTransfiniteCurve(ctag, matched + 1)

        for dim_s, stag in surfs:
            gmsh.model.mesh.setTransfiniteSurface(stag)
            gmsh.model.mesh.setRecombine(dim_s, stag)
        gmsh.model.mesh.setTransfiniteVolume(vtag)


def _lookup_span(
    span_counts: dict[tuple[float, float], int],
    cmin: float,
    cmax: float,
    tol: float,
) -> int:
    for (smin, smax), count in span_counts.items():
        if abs(cmin - smin) < tol and abs(cmax - smax) < tol:
            return count
    raise ValueError(f"No transfinite division count found for span [{cmin}, {cmax}]")


def extract_mesh_from_gmsh(vol_to_part: dict[int, str]) -> MeshData:
    """Extract only nodes belonging to Hex20 elements in the given volumes."""
    elsets: dict[str, list[tuple[int, list[int]]]] = {}
    used_nodes: set[int] = set()

    next_eid = 1
    # First get all node coordinates
    raw_node_tags, raw_coords, _ = gmsh.model.mesh.getNodes()
    coord_map = {
        int(tag): raw_coords[3 * i : 3 * i + 3].copy()
        for i, tag in enumerate(raw_node_tags)
    }

    for vtag, part_name in vol_to_part.items():
        elem_types, elem_tags_list, elem_nodes_list = gmsh.model.mesh.getElements(3, vtag)
        if 17 not in elem_types:
            raise RuntimeError(
                f"Volume {vtag} ({part_name}) has no type-17 (Hex20) elements; got types {list(elem_types)}"
            )
        idx = list(elem_types).index(17)
        etags = elem_tags_list[idx]
        enodes = elem_nodes_list[idx].reshape(len(etags), 20)

        part_elems = elsets.setdefault(part_name, [])
        for row in enodes:
            conn = reorder_gmsh_to_ccx_hex20(int(n) for n in row)
            # Check Jacobian sign via corner signed volume
            c_coords = np.array([coord_map[n] for n in conn[:8]])
            vol = hex_signed_volume_corners(c_coords)
            if vol < 0.0:
                conn = flip_ccx_hex20_orientation(conn)
                c_coords = np.array([coord_map[n] for n in conn[:8]])
                vol = hex_signed_volume_corners(c_coords)
            if vol <= 0.0:
                raise RuntimeError(f"Element {next_eid} in {part_name} has non-positive volume {vol}")
            part_elems.append((next_eid, conn))
            used_nodes.update(conn)
            next_eid += 1

    # Compact node numbering (1..N) deterministically sorted by Gmsh tag
    sorted_old = sorted(used_nodes)
    old_to_new = {old: new for new, old in enumerate(sorted_old, start=1)}
    nodes = {old_to_new[old]: coord_map[old] for old in sorted_old}

    remapped_elsets: dict[str, list[tuple[int, list[int]]]] = {}
    for part_name, elems in elsets.items():
        remapped_elsets[part_name] = [
            (eid, [old_to_new[n] for n in conn]) for eid, conn in elems
        ]

    return MeshData(nodes=nodes, elsets=remapped_elsets)


def build_strip_mesh(
    nx: int,
    ny: int,
    nz_per_layer: int,
    length: float = 10.0,
    width: float = 0.25,
    t_sub: float = 0.8,
    t_si: float = 0.5,
) -> MeshData:
    """Build a conformal 3D C3D20R mesh of the quarter-strip (half length, half width).

    z = 0 to t_sub is substrate; z = t_sub to t_sub + t_si is silicon.
    """
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("bimaterial_strip")

        v_sub = gmsh.model.occ.addBox(0.0, 0.0, 0.0, length, width, t_sub)
        v_si = gmsh.model.occ.addBox(0.0, 0.0, t_sub, length, width, t_si)
        gmsh.model.occ.fragment([(3, v_sub), (3, v_si)], [])
        gmsh.model.occ.synchronize()

        vols = [tag for dim, tag in gmsh.model.getEntities(3)]
        if len(vols) != 2:
            raise RuntimeError(f"Expected 2 fragmented volumes, got {len(vols)}")

        vol_to_part: dict[int, str] = {}
        for vtag in vols:
            _, _, zmin, _, _, zmax = gmsh.model.getBoundingBox(3, vtag)
            zmid = 0.5 * (zmin + zmax)
            if zmid < t_sub:
                vol_to_part[vtag] = "SUBSTRATE"
            else:
                vol_to_part[vtag] = "SILICON"

        _assign_transfinite_box_counts(
            vols,
            x_counts={(0.0, length): nx},
            y_counts={(0.0, width): ny},
            z_counts={(0.0, t_sub): nz_per_layer, (t_sub, t_sub + t_si): nz_per_layer},
        )

        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        gmsh.model.mesh.generate(3)

        return extract_mesh_from_gmsh(vol_to_part)
    finally:
        gmsh.finalize()


def write_strip_inp(
    mesh: MeshData,
    inp_path: Path,
    t_initial: float = 165.0,
    t_final: float = 25.0,
    sub_props: dict[str, float] | None = None,
    si_props: dict[str, float] | None = None,
    tol: float = 1e-6,
) -> Path:
    """Write a CalculiX .inp file for the bi-material strip linear static solve."""
    sub = sub_props or SUBSTRATE_PROPS
    si = si_props or SILICON_PROPS

    x0_nodes = [nid for nid, c in mesh.nodes.items() if abs(c[0]) < tol]
    y0_nodes = [nid for nid, c in mesh.nodes.items() if abs(c[1]) < tol]
    origin_nodes = [
        nid
        for nid, c in mesh.nodes.items()
        if abs(c[0]) < tol and abs(c[1]) < tol and abs(c[2]) < tol
    ]
    if len(origin_nodes) != 1:
        raise RuntimeError(f"Expected 1 origin node at (0,0,0), found {len(origin_nodes)}")

    lines: list[str] = [
        "*HEADING",
        "Bi-material silicon/substrate strip benchmark (C3D20R)",
        "*NODE",
    ]
    for nid in sorted(mesh.nodes):
        x, y, z = mesh.nodes[nid]
        lines.append(f"{nid}, {x:.12g}, {y:.12g}, {z:.12g}")

    for part_name in ("SUBSTRATE", "SILICON"):
        lines.extend(format_elset_c3d20r(part_name, mesh.elsets[part_name]))

    lines.extend(format_nset("NALL", mesh.nodes.keys()))
    lines.extend(format_nset("NX0", x0_nodes))
    lines.extend(format_nset("NY0", y0_nodes))
    lines.extend(format_nset("NORIGIN", origin_nodes))

    lines.extend([
        "*SOLID SECTION, ELSET=SUBSTRATE, MATERIAL=SUBSTRATE",
        "*SOLID SECTION, ELSET=SILICON, MATERIAL=SILICON",
        "*MATERIAL, NAME=SUBSTRATE",
        "*ELASTIC",
        f"{sub['E']:.12g}, {sub['nu']:.12g}",
        f"*EXPANSION, ZERO={t_initial:.12g}",
        f"{sub['alpha']:.12g}",
        "*MATERIAL, NAME=SILICON",
        "*ELASTIC",
        f"{si['E']:.12g}, {si['nu']:.12g}",
        f"*EXPANSION, ZERO={t_initial:.12g}",
        f"{si['alpha']:.12g}",
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
        f"NALL, {t_initial:.12g}",
        "*STEP",
        "*STATIC",
        "*BOUNDARY",
        "NX0, 1, 1, 0.0",
        "NY0, 2, 2, 0.0",
        "NORIGIN, 3, 3, 0.0",
        "*TEMPERATURE",
        f"NALL, {t_final:.12g}",
        "*NODE FILE",
        "U",
        "*END STEP",
    ])

    inp_path = Path(inp_path)
    inp_path.parent.mkdir(parents=True, exist_ok=True)
    inp_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return inp_path
