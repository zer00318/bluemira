# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

from types import SimpleNamespace

import numpy as np
import pytest

from bluemira.base.constants import EPS
from bluemira.display import plot_2d
from bluemira.geometry.face import BluemiraFace
from bluemira.geometry.tools import make_polygon
from bluemira.structural.crosssection import (
    AnalyticalCompositeCrossSection,
    AnalyticalCrossSection,
    CircularBeam,
    CircularHollowBeam,
    IBeam,
    RectangularBeam,
)
from bluemira.structural.error import StructuralError


class TestIbeam:
    def test_ibeam(self):
        # https://structx.com/Shape_Formulas_013.html
        i_beam = IBeam(1, 1, 0.25, 0.5)
        assert i_beam.area == pytest.approx(0.75, rel=0, abs=EPS)
        assert i_beam.i_yy == pytest.approx(0.078125, rel=0, abs=EPS)
        assert i_beam.i_zz == pytest.approx(0.046875, rel=0, abs=EPS)
        assert np.isclose(i_beam.j, (2 * 1 * 0.25**3 + (1 - 0.25) * 0.5**3) / 3)

    @pytest.mark.parametrize(
        ("base", "depth", "flange", "web"),
        [(0.15, 0.3, 0.01, 0.0075), (0.3, 0.3, 0.02, 0.01), (0.2, 0.4, 0.008, 0.012)],
    )
    def test_thin_walled_torsion(self, base, depth, flange, web):
        """
        The torsional constant of a thin-walled open section is close to the sum of
        those of its rectangular parts.
        """
        i_beam = IBeam(base, depth, flange, web)
        j_parts = (
            2 * RectangularBeam(base, flange).j
            + RectangularBeam(web, depth - 2 * flange).j
        )
        assert np.isclose(i_beam.j, j_parts, rtol=0.1, atol=0)

    def test_plot(self):
        i_beam = IBeam(1, 1, 0.25, 0.5)
        plot_2d(i_beam.geometry, show_points=True, show=False)

    def test_errors(self):
        props = [
            [1, 1, 0.1, 0],
            [1, 1, 0, 0.1],
            [0, 1, 0.1, 0.1],
            [1, 0, 0.1, 0.1],
            [1, 1, 0.5, 0.1],
            [1, 1, 0.1, 1],
        ]
        for prop in props:
            with pytest.raises(StructuralError):
                IBeam(*prop)

    def test_rectangle(self):
        rect_beam = RectangularBeam(50, 50)
        assert rect_beam.area == 2500
        assert rect_beam.i_zz == pytest.approx(520833.3333333333, rel=0, abs=EPS)
        assert rect_beam.i_yy == pytest.approx(520833.3333333333, rel=0, abs=EPS)
        assert rect_beam.j == pytest.approx(880208.3333333334, rel=0, abs=EPS)

        rect_beam = RectangularBeam(10, 250)
        assert rect_beam.area == 2500
        assert np.isclose(rect_beam.i_zz, 20833.3333)
        assert np.isclose(rect_beam.i_yy, 13020833.33333)
        assert np.isclose(rect_beam.j, 81234.94973767549, rtol=1e-4)


class TestAnalytical:
    def test_rectangle(self):
        sq_beam = RectangularBeam(50, 40)
        custom_beam = AnalyticalCrossSection(sq_beam.geometry, j_opt_var=42.77)
        for k in ["area", "centroid", "i_yy", "i_zz", "i_zy", "qyy", "qzz", "ry", "rz"]:
            assert np.allclose(getattr(sq_beam, k), getattr(custom_beam, k))
        # J will not be so close...
        assert np.isclose(sq_beam.j, custom_beam.j, rtol=1e-4)

    def test_ibeam(self):
        i_beam = IBeam(1, 1, 0.25, 0.5)
        custom_beam = AnalyticalCrossSection(i_beam.geometry)
        for k in ["area", "centroid", "i_yy", "i_zz", "i_zy", "qyy", "qzz", "ry", "rz"]:
            assert np.allclose(getattr(i_beam, k), getattr(custom_beam, k))

    def test_circle(self):
        c_beam = CircularBeam(1)
        custom_beam = AnalyticalCrossSection(c_beam.geometry, n_discr=500)
        for k in ["area", "centroid", "i_yy", "i_zz", "i_zy", "qyy", "qzz", "ry", "rz"]:
            assert np.allclose(getattr(c_beam, k), getattr(custom_beam, k), rtol=1e-4)

    def test_hollow_circle(self):
        ch_beam = CircularHollowBeam(1, 1.2)
        custom_beam = AnalyticalCrossSection(ch_beam.geometry, n_discr=500)
        for k in ["area", "centroid", "i_yy", "i_zz", "i_zy", "qyy", "qzz", "ry", "rz"]:
            assert np.allclose(getattr(ch_beam, k), getattr(custom_beam, k), rtol=1e-4)

    @pytest.mark.parametrize(
        ("beam_type", "dimensions"),
        [(RectangularBeam, (0.5, 0.4)), (CircularHollowBeam, (0.4, 0.5))],
    )
    def test_properties_do_not_depend_on_position(self, beam_type, dimensions):
        beam = beam_type(*dimensions)
        centred = AnalyticalCrossSection(beam.geometry)
        geometry = beam.geometry.copy()
        geometry.translate((0, 5, -3))
        moved = AnalyticalCrossSection(geometry)
        for k in ["area", "i_yy", "i_zz", "ry", "rz", "j"]:
            assert np.isclose(getattr(centred, k), getattr(moved, k))

    @pytest.mark.parametrize("flip_outer", [False, True])
    @pytest.mark.parametrize("flip_inner", [False, True])
    def test_properties_do_not_depend_on_outline_direction(self, flip_outer, flip_inner):
        square = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]])
        outer, inner = square, 0.5 * square + [0, 0.25, 0.25]
        beam = AnalyticalCrossSection(
            BluemiraFace([
                make_polygon(outer[::-1] if flip_outer else outer, closed=True),
                make_polygon(inner[::-1] if flip_inner else inner, closed=True),
            ])
        )
        i_exact = (1 - 0.5**4) / 12
        assert np.isclose(beam.area, 0.75)
        assert np.allclose(beam.centroid_geom, 0.5)
        assert np.allclose([beam.i_yy, beam.i_zz], i_exact)
        assert np.allclose([beam.qyy, beam.qzz], 0.375)
        assert np.isclose(beam.j, 0.75**4 / (14.123 * 2 * i_exact))

    def test_composite_does_not_count_inner_region_twice(self):
        outer, inner = RectangularBeam(1, 1), RectangularBeam(0.5, 0.5)
        materials = [
            SimpleNamespace(
                youngs_modulus=lambda _, e=e: e,
                shear_modulus=lambda _, g=g: g,
                density=lambda _, rho=rho: rho,
            )
            for e, g, rho in [(200, 80, 8), (100, 40, 9)]
        ]
        beam = AnalyticalCompositeCrossSection(
            BluemiraFace([outer.geometry.boundary[0], inner.geometry.boundary[0]]),
            materials,
            None,
        )
        ei = 200 * (outer.i_yy - inner.i_yy) + 100 * inner.i_yy
        assert np.isclose(beam.area, 1)
        assert np.isclose(beam.ea, 200 * 0.75 + 100 * 0.25)
        assert np.isclose(beam.rho, 8 * 0.75 + 9 * 0.25)
        assert np.allclose([beam.ei_yy, beam.ei_zz], ei)


class TestRotation:
    def test_geometry_rotation(self):
        circle = CircularBeam(0.5)
        geometry = circle.geometry.copy()
        circle.rotate(2345.24)
        geometry.rotate(
            base=geometry.center_of_mass, direction=(1, 0, 0), degree=2345.24
        )
        assert np.allclose(circle.geometry.center_of_mass, geometry.center_of_mass)

    def test_circulars(self):
        circle = CircularBeam(0.5)
        i_zz_c = circle.i_zz
        i_yy_c = circle.i_yy
        i_zy_c = circle.i_zy

        h_circle = CircularHollowBeam(0.45, 0.5)
        i_zz_ch = h_circle.i_zz
        i_yy_ch = h_circle.i_yy
        i_zy_ch = h_circle.i_zy

        assert i_zy_c == pytest.approx(0.0, rel=0, abs=EPS)
        assert i_zy_ch == pytest.approx(0.0, rel=0, abs=EPS)

        alphas = [0.35, 14.54, 40.56, 90.6, 176, 270.5, 304.23423662, 361.0]
        for alpha in alphas:
            circle.rotate(alpha)
            h_circle.rotate(alpha)
            assert np.isclose(i_zz_c, circle.i_zz)
            assert np.isclose(i_yy_c, circle.i_yy)
            assert np.isclose(i_zy_c, circle.i_zy)
            assert np.isclose(i_zz_ch, h_circle.i_zz)
            assert np.isclose(i_yy_ch, h_circle.i_yy)
            assert np.isclose(i_zy_ch, h_circle.i_zy)

    def test_square(self):
        sq_beam = RectangularBeam(50, 50)
        i_zz_c = sq_beam.i_zz
        i_yy_c = sq_beam.i_yy
        i_zy_c = sq_beam.i_zy
        alphas = [0.35, 14.54, 40.56, 90.6, 176, 270.5, 304.23423662, 361.0]
        for alpha in alphas:
            sq_beam = RectangularBeam(50, 50)
            sq_beam.rotate(alpha)
            assert np.isclose(i_zz_c, sq_beam.i_zz)
            assert np.isclose(i_yy_c, sq_beam.i_yy)
            assert np.isclose(i_zy_c, sq_beam.i_zy)

    def test_rectangle(self):
        r_beam = RectangularBeam(4, 7)
        i_zz_c = r_beam.i_zz
        i_yy_c = r_beam.i_yy
        i_zy_c = r_beam.i_zy
        alphas = [0.35, 14.54, 40.56, 90.6, 176, 270.5, 304.23423662, 361.0]
        for alpha in alphas:
            r_beam = RectangularBeam(4, 7)
            r_beam.rotate(alpha)
            assert not np.isclose(i_zz_c, r_beam.i_zz)
            assert not np.isclose(i_yy_c, r_beam.i_yy)
            assert not np.isclose(i_zy_c, r_beam.i_zy)

        betas = [180, 360]
        for beta in betas:
            r_beam = RectangularBeam(4, 7)
            r_beam.rotate(beta)
            assert np.isclose(i_zz_c, r_beam.i_zz)
            assert np.isclose(i_yy_c, r_beam.i_yy)
            assert np.isclose(i_zy_c, r_beam.i_zy)

    def test_rectangle_values(self):
        """
        Cross-checked with: https://structx.com/Shape_Formulas_033.html
        """
        r_beam = RectangularBeam(0.508, 0.254)
        r_beam.rotate(np.rad2deg(4))
        assert np.isclose(10**12 * r_beam.i_zz, 1582893390.424)
