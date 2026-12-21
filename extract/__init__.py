"""ExaCA-centred graph extraction for GrainGNN. The modules in the order a run goes through them:

input
  voxel_grid         VoxelGrid: the grain id of every voxel, ids[k, y, x], with voxel size, layer spacing, periodicity, orientations
  exaca_reader       read_vtk, exaca_theta, exaca_run (VTK file and parameters of a run), read_directory, directory_runs
  periodic_grid      roll, wrap, offset and distance helpers, connected components, on a grid periodic in x, y, both or neither
one layer: the 2D graph
  voxel_cleanup      remove_islands, split_bad_corners: the minimal voxel edits made before the graph is built
  boundary_tracing   boundary segments on corners, junction corners (one junction each), traced edges, as tables
  graph2d            Junction, Edge, Grain, Graph2D; build_graph2d: the voxels of one layer -> its 2D graph
all layers: the 3D graph
  junction_matching  match_junctions: link the junctions of two consecutive layers (triple, then shared grains + distance)
  graph3d            Graph3D: the 3D graph with the run parameters, save/load;
                     build_graph3d: the 2D graphs of all layers -> the 3D graph, with its events
  grain_removal      remove_unsupported_grains: the grid and its 3D graph as GrainGNN can represent them
for training
  features           Feature, PAPER, fit_features: run parameters as junction features, scaled when the dataset is built
  samples            build_samples, calibrate_span: training samples in the GrainHeterograph layout
on the side
  fidelity           draw_layer, graph_fidelity: the voxels and grains lost when the graph is drawn back onto the voxels
  checks             check_graph2d, check_graph3d, check_run, check_samples: violations of each of the above
commands
  graph              python -m extract.graph: ExaCA runs -> one 3D graph each
  dataset            python -m extract.dataset: 3D graphs -> the training dataset; save_samples, load_samples

Words
  voxel        one cell of ExaCA's grid; a layer is one z-plane k of voxels
  junction     a point where three grains meet; one row of the 3D graph over all layers
  edge         the boundary between two grains, from junction to junction
  corner       a vertex of the voxel grid
  unsupported  a grain that GrainGNN cannot represent (grain_removal)
The samples keep the names of GrainHeterograph, where a junction is a joint.
"""
