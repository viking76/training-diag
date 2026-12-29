"""Paquet training_diag.dashboard : vues pures + app Streamlit."""

from training_diag.dashboard.views import (
    alerts_panel_data,
    build_graph_spec,
    causes_path,
    decimate,
    declare_remedy,
    filter_metric,
    find_remedy_id,
    load_run,
    overlay_cam,
    path_dot,
    remaining_rules,
    verify_remedy,
)

__all__ = [
    "alerts_panel_data",
    "build_graph_spec",
    "causes_path",
    "declare_remedy",
    "decimate",
    "filter_metric",
    "find_remedy_id",
    "load_run",
    "overlay_cam",
    "path_dot",
    "remaining_rules",
    "verify_remedy",
]
