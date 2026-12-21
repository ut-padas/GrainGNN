"""Tests for extract.exaca_reader: the directory table, run parameters and VTK reading.
Run with pytest or `python tests/test_exaca_reader.py`."""
import sys, os, json, shutil, pathlib, tempfile, importlib.util, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_graph3d import moving_seeds_grid
from extract.exaca_reader import read_directory, directory_runs, exaca_run, read_vtk, run_row

TABLE = ['sim_num    epsilon    V    G    surface_site_frac    material    random_seed',
         'Data1    0.015    0.005    50000    0.005    SS316L.json    0',
         'Data2    0.002    0.558    1900000    0.005    IN718.json    1']
EXACA_TYPES = {'int': '>i4', 'short': '>i2', 'float': '>f4'}                 # ExaCA's value types, as in BINARY files
POINTS = '1 1 1 2\n1 1 2 2\n1 1 2 2\n1 1 1 2\n1 1 2 2\n1 1 2 2'              # GrainID on 4 x 3 x 2 points
CELLS = '1 1 2\n1 2 2'                                                       # and in their 3 x 2 x 1 cells


def skip_without_vtk(name):
    if importlib.util.find_spec('vtk') is not None:
        return False
    reason = 'the comparison needs the vtk package'
    if 'pytest' in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f'skip {name}:', reason)
    return True


def expect(error, fn, *args, text=''):
    try:
        fn(*args)
    except error as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f'no {error.__name__} from {fn.__name__}{args}')


def write_exaca_run(d, ids, seed, G=1.9, V=0.558):
    """A synthetic ExaCA run directory: input.json, test.vtk (ASCII, spacing in metres) and an orientation csv."""
    os.makedirs(d, exist_ok=True)
    K, H, W = ids.shape
    with open(os.path.join(d, 'test.vtk'), 'w') as f:
        f.write('# vtk DataFile Version 3.0\nsynthetic\nASCII\nDATASET STRUCTURED_POINTS\n'
                f'DIMENSIONS {W} {H} {K}\nORIGIN 0 0 0\nSPACING 2.5e-07 2.5e-07 2.5e-07\nPOINT_DATA {ids.size}\n'
                'SCALARS GrainID int 1\nLOOKUP_TABLE default\n')
        np.savetxt(f, ids.reshape(-1), fmt='%d')
    from scipy.spatial.transform import Rotation
    np.savetxt(os.path.join(d, 'orient.csv'), Rotation.random(10, random_state=0).as_matrix().reshape(10, 9), delimiter=',', header='10', comments='')
    with open(os.path.join(d, 'input.json'), 'w') as f:
        json.dump({'RandomSeed': seed, 'GrainOrientationFile': 'orient.csv', 'TemperatureData': {'G': G * 1e6, 'R': G * 1e6 * V},
                   'Printing': {'PathToOutput': './', 'OutputFile': 'test'}}, f)
    return d


def vtk_header(dims, binary=False, spacing='2.5e-07 2.5e-07 2.5e-07'):
    """The header of a legacy VTK structured-points file as ExaCA writes it."""
    return (f'# vtk DataFile Version 3.0\nvtk output\n{"BINARY" if binary else "ASCII"}\nDATASET STRUCTURED_POINTS\n'
            f'DIMENSIONS {dims[0]} {dims[1]} {dims[2]}\nORIGIN 0 0 0\nSPACING {spacing}\n').encode()


def vtk_arrays(arrays, binary=False, data='POINT_DATA', per_line=None):
    """Point (or cell) arrays [(name, type, values)] in ExaCA's layout: BINARY values big-endian with no newline after
    them, ASCII values each followed by a space, per_line to a line (default: all on one)."""
    out = [f'{data} {len(arrays[0][2])}\n'.encode()]
    for name, vtype, values in arrays:
        out.append(f'SCALARS {name} {vtype} 1\nLOOKUP_TABLE default\n'.encode())
        words = [f'{v} ' for v in np.asarray(values).tolist()]
        step = per_line or len(words)
        text = ''.join(''.join(words[i:i + step]) + '\n' for i in range(0, len(words), step))
        out.append(np.asarray(values, EXACA_TYPES[vtype]).tobytes() if binary else text.encode())
    return b''.join(out)


def exaca_fields(shape=(5, 4, 6), seed=0):
    """GrainID (int, some negative), LayerID (short) and Undercooling (float) of a small grid [z, y, x]."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    return rng.integers(-40, 3000, n), rng.integers(0, 3, n), rng.integers(-80, 80, n) / 4


def vtk_package_ids(path, array, cells=False):
    """ids[z, y, x] of a point (or cell) array and the spacing, read with the vtk package."""
    from vtk import vtkDataSetReader
    from vtk.util.numpy_support import vtk_to_numpy
    reader = vtkDataSetReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    data = reader.GetOutput()
    shape = [max(n - 1, 1) if cells else n for n in data.GetDimensions()[::-1]]
    values = (data.GetCellData() if cells else data.GetPointData()).GetArray(array)
    return vtk_to_numpy(values).reshape(shape).astype(np.int32), data.GetSpacing()


def table_layout(d, sep=None):
    """Run directories Data1, Data2 (input.json with epsilon 0.002, test.vtk), directory.csv next to them (columns
    joined by sep, default spaces) and the orientation csv."""
    for seed, name in enumerate(('Data1', 'Data2')):
        run = write_exaca_run(os.path.join(d, name), moving_seeds_grid(speed=0.5, seed=seed), seed=seed)
        cfg = json.load(open(os.path.join(run, 'input.json')))
        cfg['Substrate'] = {'Epsilon': 0.002}
        json.dump(cfg, open(os.path.join(run, 'input.json'), 'w'))
    with open(os.path.join(d, 'directory.csv'), 'w') as f:
        f.write('\n'.join(TABLE if sep is None else [sep.join(l.split()) for l in TABLE]) + '\n')
    return os.path.join(d, 'directory.csv'), os.path.join(d, 'Data1', 'orient.csv')


def flat_layout(d):
    """VTK files Data1.vtk, Data2.vtk next to directory.csv (spaces), no run directories; and the orientation csv."""
    for seed, name in enumerate(('Data1', 'Data2')):
        run = write_exaca_run(os.path.join(d, 'src', name), moving_seeds_grid(speed=0.5, seed=seed), seed=seed)
        shutil.copy(os.path.join(run, 'test.vtk'), os.path.join(d, name + '.vtk'))
    with open(os.path.join(d, 'directory.csv'), 'w') as f:
        f.write('\n'.join(TABLE) + '\n')
    with open(os.path.join(d, 'numbered.csv'), 'w') as f:                   # rows 1, 2 -> Data1.vtk, Data2.vtk; 3 has no file
        f.write('\n'.join([TABLE[0]] + [TABLE[i].replace(f'Data{j}', str(k)) for i, j, k in ((1, 1, 1), (2, 2, 2), (2, 2, 3))]) + '\n')
    return os.path.join(d, 'directory.csv'), os.path.join(d, 'src', 'Data1', 'orient.csv')


def test_directory_runs(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, _ = table_layout(d)
    assert directory_runs(table) == [os.path.join(d, 'Data1'), os.path.join(d, 'Data2')]


def test_vtk_files_with_table_rows(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, _ = flat_layout(d)
    vtks = [os.path.join(d, 'Data1.vtk'), os.path.join(d, 'Data2.vtk')]
    assert directory_runs(table) == []                                                           # no run directories
    rows = read_directory(table)
    run = exaca_run(vtks[0], rows)
    assert run['name'] == 'Data1' and run['vtk'] == vtks[0]
    assert run['params'] == {'epsilon': 0.015, 'V': 0.005, 'G': 0.05, 'surface_site_frac': 0.005,
                             'material': 'SS316L.json', 'seed': 0}
    expect(ValueError, exaca_run, vtks[0], text='directory table')                               # no table
    expect(ValueError, exaca_run, os.path.join(d, 'Data3.vtk'), rows, text='directory table')    # not listed
    expect(ValueError, exaca_run, vtks[0], {'Data1': {'G': 1.9, 'V': 0.5}}, text='K/m')          # G in K/um
    numbered = read_directory(os.path.join(d, 'numbered.csv'))
    assert list(numbered) == ['1', '2', '3']
    assert run_row('Data2', numbered) == '2' and run_row('Data2', rows) == 'Data2' and run_row('Data4', numbered) is None
    run = exaca_run(vtks[1], numbered)
    assert run['name'] == 'Data2' and run['params']['seed'] == 1 and run['params']['material'] == 'IN718.json'
    os.makedirs(os.path.join(d, 'Data2'))
    assert directory_runs(table) == [os.path.join(d, 'Data2')]


def test_directory_table_any_separator(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for sep in (None, '\t', ','):
        path = os.path.join(d, f'table{len(sep or "")}{sep == ","}.csv')
        with open(path, 'w') as f:
            f.write('\n'.join(TABLE if sep is None else [sep.join(l.split()) for l in TABLE]) + '\n')
        rows = read_directory(path)
        assert list(rows) == ['Data1', 'Data2'], repr(sep)
        assert rows['Data1'] == {'epsilon': 0.015, 'V': 0.005, 'G': 50000, 'surface_site_frac': 0.005,
                                 'material': 'SS316L.json', 'random_seed': 0}, repr(sep)


def test_directory_table_rejects_bad_rows(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for lines, text in ((TABLE + [TABLE[1]], 'twice'), (TABLE + ['Data3 0.01'], 'columns')):
        path = os.path.join(d, 'bad.csv')
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        expect(ValueError, read_directory, path, text=text)


def test_json_way(tmp_path=None):
    d = write_exaca_run(os.path.join(str(tmp_path or tempfile.mkdtemp()), 'run7'), moving_seeds_grid(speed=0.5), seed=7)
    cfg = json.load(open(os.path.join(d, 'input.json')))
    cfg.update(MaterialFileName='/x/Inconel625.json', Substrate={'SurfaceSiteDensity': 0.074, 'Epsilon': 0.002})
    json.dump(cfg, open(os.path.join(d, 'input.json'), 'w'))
    run = exaca_run(d)
    p = run['params']
    assert abs(p['G'] - 1.9) < 1e-9 and abs(p['V'] - 0.558) < 1e-9 and p['seed'] == 7 and p['epsilon'] == 0.002
    assert p['surface_site_density'] == 0.074 and p['material'] == 'Inconel625.json' and run['name'] == 'run7'
    assert run['vtk'] == os.path.join(d, 'test.vtk') and os.path.isfile(run['vtk'])
    assert exaca_run(os.path.join(d, 'input.json')) == run
    expect(ValueError, exaca_run, os.path.join(d, 'test.vtk'), text='run directory')


def test_read_vtk(tmp_path=None):
    ids = moving_seeds_grid(speed=0.5)
    d = write_exaca_run(os.path.join(str(tmp_path or tempfile.mkdtemp()), 'run1'), ids, seed=1)
    grid = read_vtk(os.path.join(d, 'test.vtk'))
    assert np.array_equal(grid.ids, ids) and grid.voxel_size == 0.25 and grid.dz == 0.25


def test_read_vtk_point_and_cell_arrays(tmp_path=None):
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    for data, text, shape in (('POINT_DATA', POINTS, (2, 3, 4)), ('CELL_DATA', CELLS, (1, 2, 3))):
        ids = np.array(text.split(), int)
        head = vtk_header((4, 3, 2), spacing='0.000001 0.000001 0.0000004').decode()
        files = {'text': f'{head}{data} {ids.size}\nSCALARS GrainID int 1\nLOOKUP_TABLE default\n{text}'.encode()}
        for binary in (False, True):
            files[f'binary{binary}'] = (vtk_header((4, 3, 2), binary, '0.000001 0.000001 0.0000004')
                                        + vtk_arrays([('GrainID', 'int', ids)], binary, data))
        for name, content in files.items():
            path = d / f'{data}_{name}.vtk'
            path.write_bytes(content)
            grid = read_vtk(path)                                                   # a Path
            assert grid.ids.shape == shape and grid.ids.dtype == np.int32, (data, name)
            assert np.array_equal(grid.ids.ravel(), ids) and grid.source == str(path), (data, name)
            assert abs(grid.voxel_size - 1.0) < 1e-12 and abs(grid.dz - 0.4) < 1e-12, (data, name)
    path = d / 'flat.vtk'                                                            # one layer of points: its cells
    path.write_bytes(vtk_header((4, 3, 1)) + vtk_arrays([('GrainID', 'int', np.arange(6))], data='CELL_DATA'))
    assert np.array_equal(read_vtk(path).ids, np.arange(6).reshape(1, 2, 3))


def test_read_vtk_binary_and_several_arrays(tmp_path=None):
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    shape = (5, 4, 6)
    grain, layer, under = exaca_fields(shape)
    arrays = [('LayerID', 'short', layer), ('GrainID', 'int', grain), ('Undercooling', 'float', under)]
    cells = np.arange(60) + 7
    for binary in (False, True):
        path = d / f'several{binary}.vtk'
        path.write_bytes(vtk_header(shape[::-1], binary) + vtk_arrays(arrays, binary))
        for name, values in (('GrainID', grain), ('LayerID', layer), ('Undercooling', np.trunc(under))):
            grid = read_vtk(path, name)
            assert grid.ids.dtype == np.int32 and np.array_equal(grid.ids, values.reshape(shape)), (binary, name)
            assert grid.ids.flags.writeable and grid.voxel_size == 0.25 and grid.dz == 0.25
        expect(IOError, read_vtk, path, 'PhaseID', text="['LayerID', 'GrainID', 'Undercooling']")
        both = d / f'both{binary}.vtk'                                               # cell arrays, then point arrays
        both.write_bytes(vtk_header(shape[::-1], binary)
                         + vtk_arrays([('GrainID', 'int', cells), ('PhaseID', 'short', cells % 5)], binary, 'CELL_DATA')
                         + vtk_arrays(arrays, binary))
        assert np.array_equal(read_vtk(both).ids, grain.reshape(shape))             # the point array first
        assert np.array_equal(read_vtk(both, 'PhaseID').ids, (cells % 5).reshape(4, 3, 5))
        noted = d / f'noted{binary}.vtk'                                             # a METADATA block after an array
        noted.write_bytes(vtk_header(shape[::-1], binary) + vtk_arrays(arrays[:1], binary)
                          + b'\nMETADATA\nINFORMATION 0\n\n' + vtk_arrays(arrays[1:], binary))
        assert np.array_equal(read_vtk(noted).ids, grain.reshape(shape))


def test_read_vtk_wrapped_lines(tmp_path=None):
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    shape = (5, 4, 6)
    grain, layer, _ = exaca_fields(shape, seed=1)
    for per_line in (1, 7, 24, None):
        body = vtk_arrays([('GrainID', 'int', grain), ('LayerID', 'short', layer)], per_line=per_line)
        for name, text in (('unix', body), ('dos', body.replace(b'\n', b'\r\n')), ('tabs', body.replace(b' ', b'\t')),
                           ('open', body.rstrip())):                                 # no newline at the end of the file
            path = d / f'{name}{per_line}.vtk'
            path.write_bytes(vtk_header(shape[::-1]) + text)
            for array, values in (('GrainID', grain), ('LayerID', layer)):
                assert np.array_equal(read_vtk(path, array).ids, values.reshape(shape)), (name, per_line, array)


def test_read_vtk_spacing_units(tmp_path=None):
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    for spacing, cell, dz in (('2.5e-07 2.5e-07 5e-07', 0.25, 0.5), ('5e-07 5e-07 5e-07', 0.5, 0.5),   # metres
                              ('0.4 0.4 0.8', 0.4, 0.8)):                                              # um
        path = d / 'spacing.vtk'
        path.write_bytes(vtk_header((2, 2, 2), spacing=spacing) + vtk_arrays([('GrainID', 'int', np.arange(8))]))
        grid = read_vtk(path)
        assert grid.voxel_size == cell and grid.dz == dz, spacing


def test_read_vtk_rejects_bad_files(tmp_path=None):
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    shape = (5, 4, 6)
    grain, layer, _ = exaca_fields(shape)
    arrays = [('GrainID', 'int', grain), ('LayerID', 'short', layer)]
    text, binary = (vtk_header(shape[::-1], b) + vtk_arrays(arrays, b) for b in (False, True))
    bad = {'empty': (b'', 'not a legacy VTK'),
           'xml': (b'<?xml version="1.0"?>\n<VTKFile type="ImageData">\n</VTKFile>\n', 'not a legacy VTK'),
           'polydata': (text.replace(b'STRUCTURED_POINTS', b'POLYDATA'), 'not a structured-points'),
           'header': (text[:text.index(b'DIMENSIONS') + 15], 'numbers'),                       # ends inside the grid
           'no layers': (text.replace(b'DIMENSIONS 6 4 5', b'DIMENSIONS 6 4 0'), 'empty'),
           'other grid': (text.replace(b'DIMENSIONS 6 4 5', b'DIMENSIONS 6 4 6'), 'the grid'),
           'short text': (text[:text.index(b'SCALARS LayerID') - 200], 'truncated'),           # ends inside GrainID
           'short binary': (binary[:-1], 'truncated'),                                         # ends inside LayerID
           'word': (text.replace(b'LOOKUP_TABLE default\n', b'LOOKUP_TABLE default\nx ', 1), 'unreadable'),
           'type': (text.replace(b'GrainID int', b'GrainID bit'), 'type'),
           'no table': (text.replace(b'LOOKUP_TABLE default\n', b'', 1), 'LOOKUP_TABLE'),
           'section': (text.replace(b'SCALARS GrainID int 1\nLOOKUP_TABLE default', b'VECTORS GrainID int'), 'section')}
    for name, (content, message) in bad.items():
        path = d / f'{name}.vtk'
        path.write_bytes(content)
        whole = name == 'short binary'                                               # GrainID comes before the end
        expect(IOError, read_vtk, path, 'LayerID', text=message if whole else '')
        if whole:
            assert np.array_equal(read_vtk(path).ids, grain.reshape(shape))
        else:
            expect(IOError, read_vtk, path, text=message)
    expect(IOError, read_vtk, d / 'missing.vtk')
    (d / 'good.vtk').write_bytes(text)
    expect(IOError, read_vtk, d / 'good.vtk', 'PhaseID', text="['GrainID', 'LayerID']")


def test_read_vtk_like_the_vtk_package(tmp_path=None):
    if skip_without_vtk('test_read_vtk_like_the_vtk_package'):
        return
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    d = pathlib.Path(tmp_path or tempfile.mkdtemp())
    shape = (5, 4, 6)
    grain, layer, under = exaca_fields(shape)
    arrays = [('GrainID', 'int', grain), ('LayerID', 'short', layer), ('Undercooling', 'float', under)]
    for binary in (False, True):                                                     # ExaCA's layout
        path = d / f'exaca{binary}.vtk'
        path.write_bytes(vtk_header(shape[::-1], binary) + vtk_arrays(arrays, binary))
        for name, _, _ in arrays:
            ids, (sx, _, sz) = vtk_package_ids(path, name)
            grid = read_vtk(path, name)
            assert np.array_equal(grid.ids, ids) and grid.voxel_size == sx * 1e6 and grid.dz == sz * 1e6, (binary, name)
    kinds = {'char': vtk.VTK_CHAR, 'signed char': vtk.VTK_SIGNED_CHAR, 'unsigned char': vtk.VTK_UNSIGNED_CHAR,
             'short': vtk.VTK_SHORT, 'unsigned short': vtk.VTK_UNSIGNED_SHORT, 'int': vtk.VTK_INT,
             'unsigned int': vtk.VTK_UNSIGNED_INT, 'long': vtk.VTK_LONG, 'unsigned long': vtk.VTK_UNSIGNED_LONG,
             'long long': vtk.VTK_LONG_LONG, 'unsigned long long': vtk.VTK_UNSIGNED_LONG_LONG, 'id': vtk.VTK_ID_TYPE,
             'float': vtk.VTK_FLOAT, 'double': vtk.VTK_DOUBLE}                       # names with spaces are escaped
    image = vtk.vtkImageData()
    image.SetDimensions(*shape[::-1])
    image.SetSpacing(5e-7, 5e-7, 2.5e-7)
    rng = np.random.default_rng(2)
    for attributes, n in ((image.GetPointData(), 120), (image.GetCellData(), 60)):
        for name, kind in kinds.items():
            values = rng.integers(0, 100, n) + 0.5 * (kind in (vtk.VTK_FLOAT, vtk.VTK_DOUBLE))
            a = numpy_to_vtk(values, deep=True, array_type=kind)
            a.SetName(name)
            if name in ('char', 'int'):
                a.SetComponentName(0, 'named')                                       # written as a METADATA block
            attributes.AddArray(a)
        vectors = numpy_to_vtk(rng.random((n, 3)), deep=True)
        vectors.SetName('vectors')
        attributes.AddArray(vectors)
        attributes.SetScalars(attributes.GetArray('int'))
    image.GetCellData().GetArray('id').SetName('cells only')
    for binary in (False, True):                                                     # the vtk writer's layout
        path = d / f'vtk{binary}.vtk'
        writer = vtk.vtkStructuredPointsWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(image)
        writer.SetFileTypeToBinary() if binary else writer.SetFileTypeToASCII()
        writer.Write()
        assert path.read_bytes().count(b'METADATA') == 4
        for name in list(kinds) + ['cells only']:
            ids, (sx, _, sz) = vtk_package_ids(path, name, cells=name == 'cells only')
            grid = read_vtk(path, name)
            assert np.array_equal(grid.ids, ids) and grid.voxel_size == sx * 1e6 and grid.dz == sz * 1e6, (binary, name)
        expect(IOError, read_vtk, path, 'vectors')                                   # not one value per point


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
