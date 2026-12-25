"""Structured C3D20R mesh generator for the 3D quarter-symmetry flip-chip package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np

from src.mesh_strip import (
    SILICON_PROPS,
    MeshData,
    extract_mesh_from_gmsh,
    format_elset_c3d20r,
    format_nset,
)

# Default package geometry (mm, quarter symmetry)
DEFAULT_GEOM = {
    "l_sub": 10.0,
    "l_die": 5.0,
    "t_sub": 0.80,
    "t_uf": 0.07,
    "t_die": 0.50,
}

# Default constant material properties (MPa, 1/K)
PACKAGE_MATERIALS = {
    "SUBSTRATE": {"E": 25000.0, "nu": 0.30, "alpha": 16.0e-6},
    "UNDERFILL": {"E": 9000.0, "nu": 0.33, "alpha": 30.0e-6},
    "SILICON": dict(SILICON_PROPS),
}


@dataclass(frozen=True)
class PackageGeometry:
    """Parametric dimensions (mm) of the quarter-symmetry flip-chip package."""

    l_sub: float = 10.0
    l_die: float = 5.0
    t_sub: float = 0.80
    t_uf: float = 0.07
    t_die: float = 0.50

    @property
    def z_uf_bot(self) -> float:
        return self.t_sub

    @property
    def z_uf_mid(self) -> float:
        return self.t_sub + 0.5 * self.t_uf

    @property
    def z_uf_top(self) -> float:
        return self.t_sub + self.t_uf

    @property
    def z_die_top(self) -> float:
        return self.t_sub + self.t_uf + self.t_die


@dataclass(frozen=True)
class PackageMeshSpec:
    """Lateral and through-thickness division counts for structured meshing."""

    x_splits: tuple[float, ...]
    x_divs: tuple[int, ...]
    nz_sub: int
    nz_uf: int
    nz_die: int
    # Optional lateral progression factor (>1 clusters elements toward l_die)
    edge_progression: float = 1.0


# Step 3A standard levels (split at x, y = 5.0, refine toward die edge/corner)
PACKAGE_LEVELS: dict[str, PackageMeshSpec] = {
    "coarse": PackageMeshSpec(
        x_splits=(0.0, 5.0, 10.0),
        x_divs=(8, 4),
        nz_sub=3,
        nz_uf=1,
        nz_die=2,
        edge_progression=1.18,
    ),
    "medium": PackageMeshSpec(
        x_splits=(0.0, 5.0, 10.0),
        x_divs=(16, 8),
        nz_sub=4,
        nz_uf=2,
        nz_die=3,
        edge_progression=1.10,
    ),
    "fine": PackageMeshSpec(
        x_splits=(0.0, 5.0, 10.0),
        x_divs=(24, 12),
        nz_sub=6,
        nz_uf=3,
        nz_die=4,
        edge_progression=1.07,
    ),
}

# Step 3C stress mesh levels (block boundaries at x, y = 4.8 and 5.2)
STRESS_LEVELS: dict[str, PackageMeshSpec] = {
    "S1": PackageMeshSpec(
        x_splits=(0.0, 4.8, 5.0, 5.2, 10.0),
        x_divs=(12, 2, 2, 8),
        nz_sub=4,
        nz_uf=2,
        nz_die=3,
        edge_progression=1.08,
    ),
    "S2": PackageMeshSpec(
        x_splits=(0.0, 4.8, 5.0, 5.2, 10.0),
        x_divs=(16, 4, 4, 10),
        nz_sub=4,
        nz_uf=4,
        nz_die=3,
        edge_progression=1.06,
    ),
    "S3": PackageMeshSpec(
        x_splits=(0.0, 4.8, 5.0, 5.2, 10.0),
        x_divs=(20, 8, 8, 12),
        nz_sub=6,
        nz_uf=6,
        nz_die=4,
        edge_progression=1.05,
    ),
    # Lighter stress-check mesh referenced in Step 4 if S3 is too heavy
    "S3L": PackageMeshSpec(
        x_splits=(0.0, 4.8, 5.0, 5.2, 10.0),
        x_divs=(18, 6, 6, 11),
        nz_sub=5,
        nz_uf=6,
        nz_die=4,
        edge_progression=1.05,
    ),
}


def _curve_endpoints_x_or_y(ctag: int, axis: int) -> tuple[float, float]:
    """Return coordinate along axis (0=x, 1=y) of curve start and end vertices."""
    pts = gmsh.model.getBoundary([(1, ctag)], oriented=True)
    if len(pts) != 2:
        raise RuntimeError(f"Expected 2 endpoints for curve {ctag}, got {len(pts)}")
    # For dim-0 boundary points of a curve, the signed tag encodes orientation:
    # positive = start vertex, negative = end vertex.
    start_tag = abs(pts[0][1]) if pts[0][1] > 0 else abs(pts[1][1])
    end_tag = abs(pts[1][1]) if pts[0][1] > 0 else abs(pts[0][1])
    c_start = gmsh.model.getValue(0, start_tag, [])
    c_end = gmsh.model.getValue(0, end_tag, [])
    return float(c_start[axis]), float(c_end[axis])


def _match_span_index(spans: list[tuple[float, float]], a: float, b: float, tol: float = 1e-6) -> int:
    lo, hi = min(a, b), max(a, b)
    for idx, (smin, smax) in enumerate(spans):
        if abs(lo - smin) < tol and abs(hi - smax) < tol:
            return idx
    raise ValueError(f"Curve span [{lo}, {hi}] not found in {spans}")


def build_package_mesh(
    spec: PackageMeshSpec,
    geom: PackageGeometry | None = None,
    tol: float = 1e-6,
) -> MeshData:
    """Build a conformal 3D C3D20R quarter-symmetry flip-chip package mesh."""
    g = geom or PackageGeometry()
    xs = spec.x_splits
    divs = spec.x_divs
    if len(xs) != len(divs) + 1:
        raise ValueError("len(x_splits) must equal len(x_divs) + 1")

    spans = [(xs[i], xs[i + 1]) for i in range(len(divs))]
    z_spans = [
        (0.0, g.t_sub),
        (g.t_sub, g.z_uf_top),
        (g.z_uf_top, g.z_die_top),
    ]
    z_divs = [spec.nz_sub, spec.nz_uf, spec.nz_die]

    # Build grid of boxes directly in Gmsh OCC, then fragment once for shared interfaces
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("flip_chip_package")

        created: list[tuple[int, int]] = []
        for ix, (x0, x1) in enumerate(spans):
            for iy, (y0, y1) in enumerate(spans):
                # Substrate covers full footprint
                tag = gmsh.model.occ.addBox(x0, y0, 0.0, x1 - x0, y1 - y0, g.t_sub)
                created.append((3, tag))
                # Underfill and silicon die cover [0, l_die] x [0, l_die]
                if x1 <= g.l_die + tol and y1 <= g.l_die + tol:
                    tag_uf = gmsh.model.occ.addBox(
                        x0, y0, g.t_sub, x1 - x0, y1 - y0, g.t_uf
                    )
                    tag_si = gmsh.model.occ.addBox(
                        x0, y0, g.z_uf_top, x1 - x0, y1 - y0, g.t_die
                    )
                    created.extend([(3, tag_uf), (3, tag_si)])

        gmsh.model.occ.fragment(created, [])
        gmsh.model.occ.synchronize()

        vols = [tag for dim, tag in gmsh.model.getEntities(3)]
        expected_vols = len(spans) ** 2 + 2 * sum(
            1 for x0, x1 in spans if x1 <= g.l_die + tol
        ) ** 2
        if len(vols) != expected_vols:
            raise RuntimeError(f"Expected {expected_vols} volumes, got {len(vols)}")

        vol_to_part: dict[int, str] = {}
        for vtag in vols:
            _, _, zmin, _, _, zmax = gmsh.model.getBoundingBox(3, vtag)
            zmid = 0.5 * (zmin + zmax)
            if zmid < g.t_sub:
                vol_to_part[vtag] = "SUBSTRATE"
            elif zmid < g.z_uf_top:
                vol_to_part[vtag] = "UNDERFILL"
            else:
                vol_to_part[vtag] = "SILICON"

        curve_seen: set[int] = set()
        for vtag in vols:
            surfs = gmsh.model.getBoundary([(3, vtag)], oriented=False)
            for dim_s, stag in surfs:
                curves = gmsh.model.getBoundary([(dim_s, stag)], oriented=False)
                for _, ctag in curves:
                    if ctag in curve_seen:
                        continue
                    curve_seen.add(ctag)
                    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(1, ctag)
                    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
                    if dx > dy and dx > dz:
                        idx = _match_span_index(spans, xmin, xmax, tol)
                        n_el = divs[idx]
                        s_lo, s_hi = spans[idx]
                        # Apply progression only to outer spans touching the die edge (l_die)
                        coef = 1.0
                        if spec.edge_progression > 1.0 and n_el > 1:
                            if abs(s_hi - g.l_die) < tol and s_lo < tol:
                                # Cluster toward s_hi (die edge at l_die)
                                c_start, c_end = _curve_endpoints_x_or_y(ctag, 0)
                                # coef > 1 clusters toward start vertex; 1/coef toward end
                                coef = (
                                    spec.edge_progression
                                    if abs(c_start - s_hi) < tol
                                    else 1.0 / spec.edge_progression
                                )
                            elif abs(s_lo - g.l_die) < tol and abs(s_hi - g.l_sub) < tol:
                                # Cluster toward s_lo (die edge at l_die)
                                c_start, c_end = _curve_endpoints_x_or_y(ctag, 0)
                                coef = (
                                    spec.edge_progression
                                    if abs(c_start - s_lo) < tol
                                    else 1.0 / spec.edge_progression
                                )
                        gmsh.model.mesh.setTransfiniteCurve(
                            ctag, n_el + 1, meshType="Progression", coef=coef
                        )
                    elif dy > dx and dy > dz:
                        idx = _match_span_index(spans, ymin, ymax, tol)
                        n_el = divs[idx]
                        s_lo, s_hi = spans[idx]
                        coef = 1.0
                        if spec.edge_progression > 1.0 and n_el > 1:
                            if abs(s_hi - g.l_die) < tol and s_lo < tol:
                                c_start, c_end = _curve_endpoints_x_or_y(ctag, 1)
                                coef = (
                                    spec.edge_progression
                                    if abs(c_start - s_hi) < tol
                                    else 1.0 / spec.edge_progression
                                )
                            elif abs(s_lo - g.l_die) < tol and abs(s_hi - g.l_sub) < tol:
                                c_start, c_end = _curve_endpoints_x_or_y(ctag, 1)
                                coef = (
                                    spec.edge_progression
                                    if abs(c_start - s_lo) < tol
                                    else 1.0 / spec.edge_progression
                                )
                        gmsh.model.mesh.setTransfiniteCurve(
                            ctag, n_el + 1, meshType="Progression", coef=coef
                        )
                    else:
                        idx = _match_span_index(z_spans, zmin, zmax, tol)
                        gmsh.model.mesh.setTransfiniteCurve(ctag, z_divs[idx] + 1)

            for dim_s, stag in surfs:
                gmsh.model.mesh.setTransfiniteSurface(stag)
                gmsh.model.mesh.setRecombine(dim_s, stag)
            gmsh.model.mesh.setTransfiniteVolume(vtag)

        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        gmsh.model.mesh.generate(3)

        return extract_mesh_from_gmsh(vol_to_part)
    finally:
        gmsh.finalize()


def write_package_inp(
    mesh: MeshData,
    inp_path: Path,
    t_initial: float = 165.0,
    t_final: float = 25.0,
    materials: dict[str, dict[str, float]] | None = None,
    output_el_stress: bool = False,
    output_el_strain: bool = False,
    stress_elset: str = "UNDERFILL",
    write_frd: bool = True,
    write_dat_disp: bool = False,
    tol: float = 1e-6,
) -> Path:
    """Write a CalculiX .inp file for a linear static package thermal solve."""
    mats = materials or PACKAGE_MATERIALS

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
        "Quarter-symmetry 3D flip-chip package (C3D20R)",
        "*NODE",
    ]
    for nid in sorted(mesh.nodes):
        x, y, z = mesh.nodes[nid]
        lines.append(f"{nid}, {x:.12g}, {y:.12g}, {z:.12g}")

    for part_name in ("SUBSTRATE", "UNDERFILL", "SILICON"):
        if part_name in mesh.elsets:
            lines.extend(format_elset_c3d20r(part_name, mesh.elsets[part_name]))

    lines.extend(format_nset("NALL", mesh.nodes.keys()))
    lines.extend(format_nset("NX0", x0_nodes))
    lines.extend(format_nset("NY0", y0_nodes))
    lines.extend(format_nset("NORIGIN", origin_nodes))

    for part_name in ("SUBSTRATE", "UNDERFILL", "SILICON"):
        if part_name in mesh.elsets:
            lines.append(f"*SOLID SECTION, ELSET={part_name}, MATERIAL={part_name}")

    for part_name in ("SUBSTRATE", "UNDERFILL", "SILICON"):
        if part_name not in mesh.elsets:
            continue
        p = mats[part_name]
        lines.extend([
            f"*MATERIAL, NAME={part_name}",
            "*ELASTIC",
            f"{p['E']:.12g}, {p['nu']:.12g}",
            f"*EXPANSION, ZERO={t_initial:.12g}",
            f"{p['alpha']:.12g}",
        ])

    lines.extend([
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
    ])

    if write_frd:
        lines.extend(["*NODE FILE", "U"])
    if write_dat_disp:
        lines.extend(["*NODE PRINT, NSET=NALL", "U"])
    if output_el_stress:
        lines.extend([f"*EL PRINT, ELSET={stress_elset}", "S"])
    if output_el_strain:
        lines.extend([f"*EL PRINT, ELSET={stress_elset}", "E"])

    lines.append("*END STEP")

    inp_path = Path(inp_path)
    inp_path.parent.mkdir(parents=True, exist_ok=True)
    inp_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return inp_path
