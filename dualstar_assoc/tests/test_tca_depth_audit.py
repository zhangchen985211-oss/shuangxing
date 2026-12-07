from fractions import Fraction
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_tca_depth", ROOT / "scripts/audit_tca_depth.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_candidate_cells_reach_registered_widths_and_contain_exact_pose():
    # Negative dominant quaternion and translation components, with dyadic
    # coordinates on shared split endpoints and a non-dyadic exact ratio.
    pose = {"q_bar": [.25, -.75, 0., .375], "t_bar": [0., -.5, .25]}
    coordinates = (Fraction(-1, 3), 0, Fraction(-1, 2), 0, Fraction(1, 2))
    cells = audit.candidate_path_cells(pose)
    for exponent, cell in cells.items():
        assert (cell.rotation_chart, cell.translation_axis, cell.translation_sign) == (1, 1, -1)
        assert cell.depth == 5 * exponent
        assert all(width == 2.**-exponent for width in cell.halfwidth)
        assert all(Fraction(lo) <= x <= Fraction(hi) for lo, hi, x in zip(cell.lower, cell.upper, coordinates))
    assert cells[8].cell_id == cells[10].cell_id[:len(cells[8].cell_id)]
    assert cells[10].cell_id == cells[12].cell_id[:len(cells[10].cell_id)]
