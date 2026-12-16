"""The objects of a slice graph, and the tables boundary_tracing and slice_graph compute them from.
Coordinates are cells: x along columns, y along rows. Corner (i, j) of an (H, W) slice has the flat index i * W + j."""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np


class SegmentGraph(NamedTuple):
    """The unit boundary segments of a slice as half-edges on corners: every segment once from each end."""
    offsets: np.ndarray          # (H * W + 1,) corner c leaves the half-edges offsets[c]:offsets[c + 1]
    source: np.ndarray           # (2N,) corner a half-edge leaves
    target: np.ndarray           # (2N,) corner it reaches
    reverse: np.ndarray          # (2N,) the half-edge of the same segment from the other end
    pair: np.ndarray             # (2N, 2) the two grains the segment separates (sorted)


class JunctionTable(NamedTuple):
    """The junctions of a slice, one per junction corner; a junction id is a row."""
    corners: np.ndarray          # (J,) flat index of the corner of each junction, in raster order
    ids: np.ndarray              # (J, 4) the distinct grain ids meeting there (sorted), filled up with -1
    pos_raw: np.ndarray          # (J, 2) (x, y) of the corner


class EdgeTable(NamedTuple):
    """The traced boundaries of a slice; an edge id is a row."""
    j1: np.ndarray               # (E,) junction the walk left
    j2: np.ndarray               # (E,) junction it reached
    pair: np.ndarray             # (E, 2) the two grains the boundary separates (sorted)
    offsets: np.ndarray          # (E + 1,) edge k has the path points[offsets[k]:offsets[k + 1]]
    points: np.ndarray           # (P, 2) corner points (x, y) of all paths, each unwrapped relative to its start
    chord: np.ndarray            # (E, 2) from the raw position of j1 to the image of that of j2 the path reaches


@dataclass
class Junction:
    """A grid corner where three grains meet."""
    jid: int
    triple: tuple                # the grain ids meeting here (sorted): three; four at a corner of four ids without cleanup
    pos: np.ndarray              # (x, y), refined by the line fit
    pos_raw: np.ndarray          # (x, y) of the corner
    corner: tuple                # the grid corner (i, j)
    edges: list                  # ids of its edges, ascending; an edge from the junction to itself twice


@dataclass
class Edge:
    """One grain boundary between two junctions. Two junctions may share several edges (a lens grain).
    vector and length go to the periodic image of j2 that the path reaches, the nearest one or not."""
    eid: int
    j1: int
    j2: int
    pair: tuple                  # the two grains this boundary separates (sorted)
    path: np.ndarray             # corner points (x, y) along the boundary, j1 -> j2, unwrapped relative to j1
    vector: tuple                # (x, y) from the position of j1 to that of j2
    length_path: float           # along the pixel boundary (cells)
    length: float                # of the chord between the raw positions of j1 and j2 (cells); not |vector|


@dataclass
class Grain:
    """One grain of the slice as a polygon: junctions and edges in cyclic order, pixel area and centroid."""
    gid: int
    area: int                    # cells
    centroid: np.ndarray         # (x, y), mean of its junction positions, unwrapped along the edges of the polygon;
                                 # of its cells for a grain without junctions
    neighbours: set              # grain ids sharing an edge (the wall id included when walled)
    junctions: list              # cyclic order around the polygon
    edges: list                  # cyclic order around the polygon
    two_sided: bool              # exactly two neighbours: a lens grain


@dataclass
class SliceGraph:
    """The slice graph: the network of one slice, as returned by build_slice_graph."""
    shape: tuple                 # (H, W) of `cleaned`, padded by one cell on each walled axis
    periodic: tuple              # (x, y)
    junctions: dict              # jid -> Junction
    edges: dict                  # eid -> Edge
    grains: dict                 # gid -> Grain (the wall is not a grain)
    valid: bool                  # every junction of degree 3, every polygon closed, Euler count (slice_graph.validate)
    report: dict                 # counts of the cleanup and of slice_graph.validate; trajectory.REPORT_KEYS are those
                                 # kept per layer
    cleaned: np.ndarray          # the image after cleanup, in the coordinates of all positions
