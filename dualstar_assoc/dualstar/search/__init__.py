"""Numerical prototype components for TCA search; no certificate claim."""

from .assignment import AssignmentResult, integer_assignment, quantize_lower_costs
from .b0 import B0Result, b0_cost_lower, cell_eta
from .b1 import B1Result, CombinedBounds, b1_cost_lower, combined_cost_lower, residual_bernstein
from .coverage import explore_numeric, verify_coverage
from .candidates import CenterProposal, center_cost_matrix, competition_lower_bound, fit_center_mapping, propose_center_mapping, propose_center_mappings
from .pose_charts import PoseCell, decode_pose, encode_pose, root_cells, split_cell

__all__ = [
    "AssignmentResult", "B0Result", "B1Result", "CombinedBounds", "PoseCell", "b0_cost_lower", "b1_cost_lower", "cell_eta",
    "combined_cost_lower", "explore_numeric", "residual_bernstein", "verify_coverage",
    "CenterProposal", "center_cost_matrix", "competition_lower_bound", "fit_center_mapping",
    "propose_center_mapping", "propose_center_mappings",
    "decode_pose", "encode_pose", "integer_assignment", "quantize_lower_costs",
    "root_cells", "split_cell",
]
