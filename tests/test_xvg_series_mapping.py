"""XVG indices, rather than legend line order, determine observables."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from hygel_martini.property_extract.gmx_utils import parse_xvg
from hygel_martini.property_extract.mechanics_analysis import read_labeled_xvg
from hygel_martini.property_extract.swelling import SwellingAnalyzer


class XvgSeriesMappingTests(unittest.TestCase):
    def make_xvg(self, header):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "energy.xvg"
        path.write_text(header + "0 20.0 100.0\n1 40.0 140.0\n")
        return path

    def test_swelling_uses_indexed_volume_after_legend_reordering(self):
        path = self.make_xvg('@ s1 legend "Volume"\n@ s0 legend "Pressure"\n')
        analyzer = SwellingAnalyzer(120, 200, polymer_bead_vol_nm3=0.1)
        result = analyzer.analyze_trajectory(path)
        # The indexed volume column averages to (100+140)/2 = 120 nm^3.
        self.assertAlmostEqual(result.value, (120 * 0.1) / 120)

    def test_partial_legend_is_not_shifted_into_an_unlabeled_column(self):
        path = self.make_xvg('   @  s1   legend  "Volume"\n')
        columns = parse_xvg(path)
        np.testing.assert_allclose(columns["col1"], [20.0, 40.0])
        np.testing.assert_allclose(columns["Volume"], [100.0, 140.0])
        with self.assertRaisesRegex(ValueError, "expected .* non-empty legends"):
            read_labeled_xvg(path)

    def test_strict_mechanics_reader_keeps_reordered_pressure_components(self):
        path = self.make_xvg('@ s1 legend "Pres-XY"\n@ s0 legend "Pres-XX"\n')
        columns = read_labeled_xvg(path)
        np.testing.assert_allclose(columns["Pres-XX"], [20.0, 40.0])
        np.testing.assert_allclose(columns["Pres-XY"], [100.0, 140.0])

    def test_out_of_range_series_label_is_not_silently_reassigned(self):
        path = self.make_xvg('@ s2 legend "Volume"\n')
        with self.assertRaisesRegex(ValueError, "series s2"):
            parse_xvg(path)

    def test_native_order_and_unlabeled_output_remain_compatible(self):
        path = self.make_xvg('@ s0 legend "Pressure"\n@ s1 legend "Volume"\n')
        np.testing.assert_allclose(parse_xvg(path)["Volume"], [100.0, 140.0])
        path = self.make_xvg("# xvg formatting disabled\n")
        np.testing.assert_allclose(parse_xvg(path)["col2"], [100.0, 140.0])
