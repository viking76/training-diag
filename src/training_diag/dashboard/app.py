"""Dashboard Streamlit (J6) : habillage mince des vues de `views.py`.

Lancement : `streamlit run src/training_diag/dashboard/app.py`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import streamlit as st

from training_diag.dashboard.views import (
    alerts_panel_data,
    build_graph_spec,
    filter_metric,
    load_run,
)
from training_diag.kb.importer import load_rules


def main() -> None:
    parser = argparse.ArgumentParser(
        description="training-diag dashboard"
    )
    parser.add_argument("run_dir", nargs="?", default="runs", help="dossier des runs")
    parser.add_argument("--rules", default="rules", help="dossier des règles YAML")
    sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if not a.startswith("--server")]
    args, _ = parser.parse_known_args()

    st.set_page_config(page_title="training-diag", layout="wide")
    runs_root = Path(args.run_dir)
    run_ids = (
        sorted(p.name for p in runs_root.iterdir() if p.is_dir()) if runs_root.exists() else []
    )
    if not run_ids:
        st.warning(f"Aucun run dans {runs_root}. Lancez d'abord le runner.")
        return

    run_id = st.sidebar.selectbox("Run", run_ids)
    df, meta = load_run(runs_root / run_id)
    rules = {r["id"]: r for r in load_rules(args.rules)}
    st.sidebar.caption(
        f"dataset: {meta.get('dataset', '?')} · seed: {meta.get('seed', '?')} · "
        f"thèmes: {', '.join(meta.get('themes', []))}"
    )

    tabs = st.tabs(["Trajectoires", "Graphe", "Heatmap", "Alertes"])

    with tabs[0]:
        metric = st.sidebar.selectbox(
            "Métrique", sorted(df["metric"].unique().tolist())
        )
        layers = sorted(df[df["metric"] == metric]["layer"].astype(str).unique().tolist())
        layer = st.sidebar.selectbox("Couche", layers)
        sub = filter_metric(df, metric, layer)
        if sub.empty:
            st.info("Pas de données pour ce couple métrique/couche.")
        else:
            st.line_chart(sub.set_index("step")["value"])

    with tabs[1]:
        signals = _signals_from_events(df)
        st.graphviz_chart(build_graph_spec(df, signals))

    with tabs[2]:
        st.info(
            "Heatmap (Grad-CAM / erreur par patch) : nécessite les images du run "
            "(dataset cifar10 avec .data/ présent). Vue A3 — maquette v1."
        )

    with tabs[3]:
        rows = alerts_panel_data(signals, rules)
        if not rows:
            st.success("Aucune alerte sur ce run.")
        for row in rows:
            with st.expander(
                f"{row['rule_id']} — {row['nom']} (confiance {row['confiance']:.2f}, "
                f"retard {row['cost_of_delay_steps']} steps)"
            ):
                st.markdown(f"**Cause probable** : {row['cause_probable']}")
                st.markdown(f"**Couche** : {row['couche']}")
                for remedy in row["remedes"]:
                    st.markdown(f"- remède proposé : {remedy}")


def _signals_from_events(df) -> list[dict]:
    """Signaux dérivés à la volée (hors-ligne) — le flux complet passe par la KB."""
    from training_diag.engine.rules_engine import evaluate_run

    rules_dir = Path(__file__).parents[3] / "rules"
    if not rules_dir.exists():
        return []
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        from training_diag.storage.parquet_store import RunStore

        store = RunStore(Path(tmp) / "tmp-run")
        store.append(df.to_dict("records"))
        store.flush()
        return evaluate_run(rules_dir, Path(tmp) / "tmp-run")


if __name__ == "__main__":
    main()
