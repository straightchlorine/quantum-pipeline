"""Tests for the 3D molecule plot."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.colors import to_rgba

from quantum_pipeline.structures.molecule import MoleculeInfo
from quantum_pipeline.visual.molecule import MoleculePlotter

WATER = MoleculeInfo(
    symbols=['O', 'H', 'H'],
    coords=[(0.0, 0.0, 0.0), (0.0, 0.76, 0.59), (0.0, -0.76, 0.59)],
    masses=[15.999, 1.008, 1.008],
)


@pytest.mark.parametrize(
    ('hex_color', 'rgb'),
    [('#FF8001', (255, 128, 1)), ('00FF10', (0, 255, 16)), ('#000000', (0, 0, 0))],
)
def test_hex_to_rgb(hex_color, rgb):
    assert MoleculePlotter.hex_to_rgb(hex_color) == rgb


@pytest.mark.parametrize('bad', ['#GG0000', '#FFF', '#FF000000'])
def test_hex_to_rgb_rejects_other_formats(bad):
    with pytest.raises(ValueError, match='Error converting hex color'):
        MoleculePlotter.hex_to_rgb(bad)


@pytest.mark.parametrize(
    ('background', 'text'),
    # just above and just below half brightness; a colour that cannot be read counts as light
    [('#808080', 'black'), ('#7F7F7F', 'white'), ('#ZZZ', 'black')],
)
def test_text_colour_contrasts_with_the_atom(background, text):
    assert MoleculePlotter.get_text_color(background) == text


def test_atom_sizes_grow_with_the_logarithm_of_the_mass():
    sizes = MoleculePlotter()._calculate_atom_sizes([2.0, 2.0 * np.e], base_size=100)

    np.testing.assert_allclose(sizes, [100, 200])


@pytest.mark.parametrize(
    ('symbols', 'masses'),
    [(['H'], [1.0, 1.0]), (['H', 'H'], [1.0])],
)
def test_lengths_that_do_not_match_are_rejected(symbols, masses):
    molecule = MoleculeInfo(symbols=symbols, coords=[(0, 0, 0), (1, 0, 0)], masses=masses)

    with pytest.raises(ValueError, match='Mismatch'):
        MoleculePlotter().plot_molecule(molecule)


def test_masses_are_optional(plot_dir):
    """A molecule file may leave them out; the atoms get their standard masses."""
    plotter = MoleculePlotter()

    plotter.plot_molecule(replace(WATER, masses=None))

    oxygen, hydrogen = plotter.ax.collections
    # hydrogen is the lightest atom, and oxygen is 15.87 times heavier
    assert hydrogen.get_sizes()[0] == pytest.approx(500)
    assert oxygen.get_sizes()[0] == pytest.approx(500 * (1 + np.log(15.8731)), rel=1e-4)


def test_plot_shows_every_atom_and_is_saved(plot_dir):
    plotter = MoleculePlotter(figsize=(6, 5), legend_marker_size=7)

    path = plotter.plot_molecule(WATER)

    assert path == plot_dir / 'molecule_O_H_H.png'
    assert path.stat().st_size > 0
    assert plotter.fig.get_size_inches().tolist() == [6, 5]

    ax = plotter.ax
    # one point cloud per element, in the element's colour, at the atoms' positions
    oxygen, hydrogen = ax.collections
    np.testing.assert_allclose(np.column_stack(oxygen._offsets3d), [WATER.coords[0]])
    np.testing.assert_allclose(np.column_stack(hydrogen._offsets3d), WATER.coords[1:])
    assert to_rgba(oxygen.get_facecolor()[0], 1) == to_rgba('#FF0000')
    assert to_rgba(hydrogen.get_facecolor()[0], 1) == to_rgba('#FFFFFF')
    assert oxygen.get_sizes()[0] > hydrogen.get_sizes()[0]

    assert [(t.get_text(), t.get_color()) for t in ax.texts] == [
        ('O', 'white'),
        ('H', 'black'),
        ('H', 'black'),
    ]
    legend = ax.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ['O', 'H']
    assert {line.get_markersize() for line in legend.get_lines()} == {7}


def test_unknown_element_gets_the_default_colour():
    plotter = MoleculePlotter()

    xenon = MoleculeInfo(symbols=['Xe'] * 2, coords=[(0, 0, 0), (0, 0, 4)], masses=[131.3] * 2)
    plotter.plot_molecule(xenon)

    (cloud,) = plotter.ax.collections
    assert to_rgba(cloud.get_facecolor()[0], 1) == to_rgba(MoleculePlotter.DEFAULT_COLOR)


def test_axes_share_one_scale_around_the_molecule():
    plotter = MoleculePlotter()

    plotter.plot_molecule(WATER)

    # the widest extent is 1.52 along y: half of it, plus 30 % padding, on every axis
    half = 0.76 * 1.3
    mean_z = 2 * 0.59 / 3
    np.testing.assert_allclose(plotter.ax.get_xlim(), [-half, half])
    np.testing.assert_allclose(plotter.ax.get_ylim(), [-half, half])
    np.testing.assert_allclose(plotter.ax.get_zlim(), [mean_z - half, mean_z + half])
    np.testing.assert_allclose(np.ptp(plotter.ax.get_box_aspect()), 0)  # equal lengths look equal

    ax = plotter.ax
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ('X (Å)', 'Y (Å)', 'Z (Å)')
    assert ax.get_title() == '3D Molecular Structure'
