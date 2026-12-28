"""The voxel grid of grain ids that every stage of the extractor reads."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class VoxelGrid:
    """Integer grain ids as ids[k, y, x]; k is a layer of voxels along z."""
    ids: np.ndarray                             # int32 [nk, ny, nx]
    voxel_size: float                           # in-plane voxel size (um)
    dz: float                                   # spacing between consecutive k (um)
    periodic: tuple = (True, True)              # (x, y)
    source: str = ''
    theta: dict = field(default_factory=dict)   # grain id -> (theta_x, theta_z) radians, graph_datastruct convention
    z0: float = 0.0                             # height of layer 0 (um)

    @property
    def nk(self):
        """Number of layers."""
        return self.ids.shape[0]
