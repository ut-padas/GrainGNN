"""Readers for ExaCA output: the GrainID field (legacy VTK), the orientation table, a run and the directory table.

exaca_run gives the VTK file and the parameters of a run directory (or its input json), or of a VTK file listed in a
directory table; directory_runs gives the run directories named in a directory table.

Run parameters, from the input json or, for a VTK file, from its row of the directory table (other columns keep their
name):
  name                  unit          input json                               directory column
  G                     K/um          TemperatureData.G / 1e6                  G / 1e6 (the table is in K/m)
  V                     m/s           TemperatureData.R / TemperatureData.G    V
  epsilon               cells/degree  Substrate.Epsilon                        epsilon
  seed                                RandomSeed                               random_seed
  material              file name     MaterialFileName                         material
  surface_site_frac     per cell      Substrate.SurfaceSiteFraction            surface_site_frac
  surface_site_density  per um^2      Substrate.SurfaceSiteDensity             surface_site_density
"""
import json, os, re, warnings
from urllib.parse import unquote
import numpy as np
from .voxel_grid import VoxelGrid

# legacy VTK value type -> numpy type; BINARY files hold the values big-endian
_VTK_TYPES = {'char': 'i1', 'signed_char': 'i1', 'unsigned_char': 'u1', 'short': 'i2', 'unsigned_short': 'u2',
              'int': 'i4', 'unsigned_int': 'u4', 'vtkidtype': 'i4', 'long': 'i8', 'unsigned_long': 'u8',
              'vtktypeint64': 'i8', 'vtktypeuint64': 'u8', 'float': 'f4', 'double': 'f8'}
_WORD = re.compile(rb'\s*(\S{1,256})')          # the bound keeps a word read from binary data short
_METADATA = re.compile(rb'\s*METADATA(?=\s).*?(\n[ \t\r]*\n|\Z)', re.DOTALL | re.IGNORECASE)   # up to a blank line
_CHUNK = 1 << 20                                # bytes searched at a time for the end of ASCII values


class _LegacyVTK:
    """A legacy VTK structured-points file read front to back: the grid, then one array after the other."""

    def __init__(self, path):
        with open(path, 'rb') as f:
            self.data = f.read()
        self.path, self.pos = path, 0
        self.dims, self.spacing = None, (1.0, 1.0, 1.0)
        magic = self.line()
        self.line()                                                      # the title
        encoding = self.word().upper()
        if not magic.startswith(b'# vtk DataFile') or encoding not in ('ASCII', 'BINARY'):
            raise IOError(f'{path}: not a legacy VTK file')
        self.binary = encoding == 'BINARY'

    def line(self):
        """The rest of the line (bytes)."""
        newline = self.data.find(b'\n', self.pos)
        end = len(self.data) if newline < 0 else newline + 1
        text, self.pos = self.data[self.pos:end], end
        return text

    def word(self):
        """The next word (str); '' at the end of the file."""
        m = _WORD.match(self.data, self.pos)
        if m is None:
            return ''
        self.pos = m.end()
        return m.group(1).decode('latin-1')

    def numbers(self, n, kind=int):
        """The next n words as numbers."""
        words = [self.word() for _ in range(n)]
        try:
            return [kind(w) for w in words]
        except ValueError:
            raise IOError(f'{self.path}: expected {n} numbers, found {words}') from None

    def arrays(self):
        """Each array in turn: (where, name, value type, number of values), where = point_data, cell_data or None
        (not on the grid). Its values follow at the read position; the caller takes or skips them (values) before the
        next array. The grid (dims, spacing) is known from the first array on."""
        where, length = None, 0                  # the section the next arrays belong to, its number of points or cells
        while key := self.word().lower():
            if key == 'dataset':
                if self.word().upper() != 'STRUCTURED_POINTS':
                    raise IOError(f'{self.path}: not a structured-points VTK file')
            elif key == 'dimensions':
                self.dims = tuple(self.numbers(3))
            elif key in ('spacing', 'aspect_ratio'):
                self.spacing = tuple(self.numbers(3, float))
            elif key == 'origin':
                self.numbers(3, float)
            elif key in ('point_data', 'cell_data'):
                where, length = key, self.numbers(1)[0]
            elif key == 'scalars':
                yield (where, *self._scalars(length))
            elif key == 'field':
                self.word()                                              # the field's name
                for _ in range(self.numbers(1)[0]):
                    name = self.word()
                    width, tuples = self.numbers(2)
                    vtype = self.word()
                    yield where, unquote(name), vtype, width * tuples
            else:
                raise IOError(f'{self.path}: cannot read VTK section {key!r}')

    def _scalars(self, length):
        """SCALARS name type [components] LOOKUP_TABLE table -> name, value type, number of values."""
        name = self.word()
        vtype = self.word()
        word = self.word()                                               # the number of components, or LOOKUP_TABLE
        width = 1
        if word.isdigit():
            width, word = int(word), self.word()
        if word.lower() != 'lookup_table':
            raise IOError(f'{self.path}: SCALARS {name} without LOOKUP_TABLE')
        self.word()                                                      # the table name
        return unquote(name), vtype, length * width

    def values(self, vtype, n, keep=True):
        """The next n values of a VTK type, from text or big-endian binary; None (only passed over) unless keep."""
        code = _VTK_TYPES.get(vtype.lower())
        if code is None:
            raise IOError(f'{self.path}: cannot read VTK type {vtype!r}')
        dtype = np.dtype(code)
        if self.binary:
            self.line()                                                  # the values start on the next line
        start = self.pos
        end = start + n * dtype.itemsize if self.binary else self._after_words(n)
        if n < 0 or end > len(self.data):
            raise IOError(f'{self.path}: truncated or damaged, {n} {vtype} values expected')
        metadata = _METADATA.match(self.data, end)                       # may follow an array
        self.pos = metadata.end() if metadata else end
        if not keep:
            return None
        if self.binary:
            return np.frombuffer(self.data, dtype.newbyteorder('>'), n, start)
        with warnings.catch_warnings():                                  # a word that is not a number: numpy raises,
            warnings.simplefilter('ignore', DeprecationWarning)          # older versions warn and stop there
            try:
                values = np.fromstring(self.data[start:end], dtype, sep=' ')
            except ValueError:
                values = ()
        if len(values) != n:
            raise IOError(f'{self.path}: unreadable {vtype} values')
        return values

    def _after_words(self, n):
        """The position after the next n words; beyond the file when it has fewer."""
        text, pos = np.frombuffer(self.data, np.uint8), self.pos
        while n > 0 and pos < len(text):
            chunk = text[pos:pos + _CHUNK + 1] > 32                      # in a word, not white space; one byte of lookahead
            in_word = chunk[:_CHUNK]
            next_in_word = np.append(chunk[1:], False)[:_CHUNK]          # past the end of the file: not in a word
            ends = in_word & ~next_in_word                               # the last byte of each word
            count = np.count_nonzero(ends)
            if count >= n:
                return pos + int(np.flatnonzero(ends)[n - 1]) + 1
            n, pos = n - count, pos + len(ends)
        return pos + 1 if n > 0 else pos                                 # fewer than n words: beyond the file


def read_vtk(path, array='GrainID'):
    """Legacy VTK STRUCTURED_POINTS written by ExaCA (ASCII or BINARY). Returns a VoxelGrid with ids[z, y, x] in voxels
    of `voxel_size` um, from the point array `array` or, without one, the cell array of that name (one cell less along
    each axis). Spacing is converted from metres when the file uses them."""
    vtk = _LegacyVTK(path)
    found, names = None, []
    for where, name, vtype, n in vtk.arrays():             # the point array of that name; a cell array until one is found
        take = name == array and (where == 'point_data' or (where == 'cell_data' and found is None))
        values = vtk.values(vtype, n, keep=take)
        if take:
            found = where, values
            if where == 'point_data':
                break
        names.append(name)
    if vtk.dims is None or min(vtk.dims) < 1:
        raise IOError(f'{path}: not a structured-points VTK file or empty')
    if found is None:
        raise IOError(f'{path}: no array {array!r}; found {names}')
    where, values = found
    shape = tuple(n if where == 'point_data' else max(n - 1, 1) for n in vtk.dims[::-1])
    if values.size != np.prod(shape):
        raise IOError(f'{path}: array {array!r} has {values.size} values, the grid {shape}')
    sx, _, sz = vtk.spacing
    to_um = 1e6 if sx < 1e-3 else 1.0                                      # ExaCA writes metres; a larger spacing is in um
    return VoxelGrid(ids=values.reshape(shape).astype(np.int32, copy=False), voxel_size=float(sx * to_um), dz=float(sz * to_um),
                 source=str(path))


def exaca_theta(ids, orientation_csv, theta_x='tilted'):
    """{grain id: (theta_x, theta_z)} in radians, as in graph_datastruct, from ExaCA's orientation table (rows: the three
    <100> unit vectors). theta_z: angle between z and the <100> axis nearest to it. theta_x: azimuth modulo pi/2 of
    that axis ('tilted'), or of the <100> axis nearest to the plane ('lateral')."""
    table = np.loadtxt(orientation_csv, delimiter=',', skiprows=1).reshape(-1, 3, 3)    # first line: the number of rows
    theta = {}
    for g in np.unique(ids):
        if g == 0:                                              # a voxel without a grain
            continue
        axes = table[(abs(int(g)) - 1) % len(table)]            # ExaCA: grain g has orientation (|g| - 1) mod the rows
        tilted = axes[np.argmax(np.abs(axes[:, 2]))]            # the <100> axis nearest to z, pointing up
        if tilted[2] < 0:
            tilted = -tilted
        azimuth_axis = tilted if theta_x == 'tilted' else axes[np.argmin(np.abs(axes[:, 2]))]
        angle_x = float(np.arctan2(azimuth_axis[1], azimuth_axis[0]) % (np.pi / 2))
        angle_z = float(np.arccos(min(1.0, tilted[2])))
        theta[int(g)] = (angle_x, angle_z)
    return theta


def _number(text):
    """int, else float, else the text."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_directory(path):
    """Directory table -> {run name: {column: value}}. Comma, tab or space separated; header in the first line; the
    first column names the run (its directory next to the table, or its VTK file); values are numbers where they parse.
    Blank lines and lines starting with # are skipped."""
    with open(path) as f:
        numbered = [(n, line.strip()) for n, line in enumerate(f, 1)]
    lines = [(n, line) for n, line in numbered if line and not line.startswith('#')]
    if not lines:
        raise ValueError(f'{path}: empty directory table')
    comma = ',' in lines[0][1]

    def split(line):
        return [cell.strip() for cell in line.split(',')] if comma else line.split()

    header = split(lines[0][1])
    rows = {}
    for n, line in lines[1:]:
        cells = split(line)
        if len(cells) != len(header):
            raise ValueError(f'{path}:{n}: {len(cells)} columns, the header has {len(header)}')
        if cells[0] in rows:
            raise ValueError(f'{path}:{n}: run {cells[0]!r} listed twice')
        rows[cells[0]] = {h: _number(c) for h, c in zip(header[1:], cells[1:])}
    return rows


def run_row(name, rows):
    """The key in `rows` (read_directory) of a run's row: its name, or n for Data<n>. None without a table or a row."""
    if not rows:
        return None
    if name in rows:
        return name
    number = name[4:] if name.startswith('Data') and name[4:].isdigit() else None
    return number if number in rows else None


def table_row(vtk, rows):
    """run_row of a VTK file, named as the file without .vtk."""
    return run_row(os.path.splitext(os.path.basename(vtk))[0], rows)


def directory_runs(path, rows=None):
    """The run directories named in the first column of a directory table, next to the table. Rows without one are
    left out."""
    if rows is None:
        rows = read_directory(path)
    base = os.path.dirname(os.path.abspath(path))
    with os.scandir(base) as entries:
        dirs = {e.name for e in entries if e.is_dir()}
    return [os.path.join(base, name) for name in rows if name in dirs]


def directory_params(row):
    """One directory row -> parameters: G from K/m to K/um, random_seed -> seed, other columns as given."""
    params = {'seed' if col == 'random_seed' else col: v for col, v in row.items()}
    if 'G' in params:
        if float(params['G']) < 100:                                     # a value this small was given in K/um
            raise ValueError(f'G = {params["G"]}: the directory table gives G in K/m, this looks like K/um')
        params['G'] = float(params['G']) / 1e6
    if 'seed' in params:
        params['seed'] = int(params['seed'])
    return params


def input_params(cfg):
    """An ExaCA input json (dict) -> parameters in the units above, only those it sets."""
    params, temp, substrate = {}, cfg.get('TemperatureData', {}), cfg.get('Substrate', {})
    if 'G' in temp:
        params['G'] = float(temp['G']) / 1e6
        if 'R' in temp:
            params['V'] = float(temp['R']) / float(temp['G'])            # ExaCA's R is the cooling rate G*V in K/s
    if 'RandomSeed' in cfg:
        params['seed'] = int(cfg['RandomSeed'])
    for key, name in (('Epsilon', 'epsilon'), ('SurfaceSiteFraction', 'surface_site_frac'),
                      ('SurfaceSiteDensity', 'surface_site_density')):
        if key in substrate:
            params[name] = float(substrate[key])
    if 'MaterialFileName' in cfg:
        params['material'] = os.path.basename(cfg['MaterialFileName'])
    return params


def exaca_run(source, rows=None):
    """One run -> dict(name, vtk, params), params in the units above. source: a run directory (its input.json), an
    input json, or a VTK file with its row in the directory table `rows` (read_directory)."""
    if source.endswith('.vtk'):
        name = os.path.splitext(os.path.basename(source))[0]
        row = run_row(name, rows)
        if row is None:
            raise ValueError(f'{source}: give a run directory or its input json, or list the VTK file in a directory table')
        return dict(name=name, vtk=os.path.abspath(source), params=directory_params(rows[row]))
    cfg_path = os.path.join(source, 'input.json') if os.path.isdir(source) else source
    if not cfg_path.endswith('.json'):
        raise ValueError(f'{source}: give a run directory or its input json')
    with open(cfg_path) as f:
        cfg = json.load(f)
    run_dir = os.path.dirname(os.path.abspath(cfg_path))
    printing = cfg.get('Printing', {})
    out_dir = os.path.join(run_dir, printing.get('PathToOutput', './'))  # relative to the run directory; the defaults
    vtk = os.path.normpath(os.path.join(out_dir, printing.get('OutputFile', 'test') + '.vtk'))    # of exaca/input.json
    return dict(name=os.path.basename(run_dir), vtk=vtk, params=input_params(cfg))
