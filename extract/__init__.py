"""ExaCA-centred graph extraction for GrainGNN. The modules in the order a run goes through them:

input
  grain_field        Field: the grain-id stack ids[k, y, x] with cell size, layer spacing, periodicity, orientations
  exaca_reader       read_vtk, exaca_theta, exaca_run (VTK file and parameters of a run), read_directory, directory_runs
  periodic_grid      roll, wrap, offset and distance helpers, connected components, on a grid periodic in x, y, both or neither
one layer: the slice graph
  slice_cleanup      remove_islands, split_bad_corners: the minimal cell edits made before the graph is built
  boundary_tracing   boundary segments on corners, junction corners (one junction each), traced edges
  network_types      Junction, Edge, Grain, SliceGraph, and the tables they are built from
  slice_graph        build_slice_graph: cleanup -> junctions -> refined positions -> grains -> validation
all layers: the run graph
  junction_matching  match_junctions: link the junctions of two consecutive layers (triple, then shared grains + distance)
  stack_tracking     track_stack: the slice graphs linked into slots, tracks and events
  trajectory         Trajectory: the run graph in slot form with the run parameters, save/load, smooth_tracks
  graingnn_view      track_view: the stack and its run graph as GrainGNN can represent them
for training
  features           Feature, PAPER, fit_features: run parameters as junction features, scaled when the dataset is built
  samples            build_samples, calibrate_span: training samples in the GrainHeterograph layout
on the side
  fidelity           draw_layer, stack_fidelity: the cells and grains lost when the graph is drawn back onto the cells
  checks             check_slice, check_trajectory, check_run, check_samples: violations of each of the above
commands
  graph              python -m extract.graph: ExaCA runs -> one run graph each
  dataset            python -m extract.dataset: run graphs -> the training dataset; save_samples, load_samples

Words: a layer is one z-plane k of the stack; its graph is a slice graph (SliceGraph). The run graph of the README is
a Trajectory. A slot is a junction row of the run graph, kept while its junction is tracked; a track is one occupant
of a slot. The view is the stack with the grains GrainGNN cannot represent painted out (View).
"""
