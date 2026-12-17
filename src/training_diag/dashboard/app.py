"""Dashboard Streamlit (J6) : habillage mince des vues de `views.py`.

Lancement : `python -m training_diag dashboard runs/ --rules rules`
(par streamlit directement : `streamlit run src/training_diag/dashboard/app.py runs/`)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import streamlit as st

from training_diag.dashboard.views import (
    alerts_panel_data,
    build_graph_spec,
    causes_path,
    declare_remedy,
    filter_metric,
    load_run,
    path_dot,
    remaining_rules,
    verify_remedy,
)
from training_diag.folding import build_tree
from training_diag.kb.importer import load_rules


def main() -> None:
    parser = argparse.ArgumentParser(
        description="training-diag dashboard",
        usage="streamlit run app.py [run_dir] [-- --rules DIR]",
    )
    parser.add_argument("run_dir", nargs="?", default="runs", help="dossier des runs")
    parser.add_argument("--rules", default="rules", help="dossier des règles YAML")
    parser.add_argument("--db", default="kb/knowledge.sqlite", help="base SQLite (boucle D4/D5)")
    sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if not a.startswith("--server")]
    args, _ = parser.parse_known_args()

    st.set_page_config(page_title="training-diag", layout="wide")
    runs_root = Path(args.run_dir)
    run_ids = (
        sorted(p.name for p in runs_root.iterdir() if p.is_dir()) if runs_root.exists() else []
    )
    if not run_ids:
        st.warning(f"Aucun run dans {runs_root}. Lancez d'abord : python -m training_diag run …")
        return

    run_id = st.sidebar.selectbox("Run", run_ids)
    df, meta = load_run(runs_root / run_id)
    rules = {r["id"]: r for r in load_rules(args.rules)}
    db_path = args.db
    st.sidebar.caption(
        f"dataset: {meta.get('dataset', '?')} · seed: {meta.get('seed', '?')} · "
        f"thèmes: {', '.join(meta.get('themes', []))}"
    )
    db_path = st.sidebar.text_input("Base de connaissances (D4/D5)", value=db_path)

    signals = _signals_from_events(df, args.rules)
    tabs = st.tabs(["Trajectoires", "Graphe", "Causes", "Heatmap", "Alertes"])

    with tabs[0]:
        metric = st.sidebar.selectbox("Métrique", sorted(df["metric"].unique().tolist()))
        layers = sorted(df[df["metric"] == metric]["layer"].astype(str).unique().tolist())
        layer = st.sidebar.selectbox("Couche", layers)
        sub = filter_metric(df, metric, layer)
        if sub.empty:
            st.info("Pas de données pour ce couple métrique/couche.")
        else:
            st.line_chart(sub.set_index("step")["value"])

    with tabs[1]:
        st.graphviz_chart(build_graph_spec(df, signals))

    with tabs[2]:
        _render_causes(df, args.rules, signals)

    with tabs[3]:
        st.info(
            "Heatmap (Grad-CAM / erreur par patch) : nécessite les images du run "
            "(dataset cifar10 avec .data/ présent). Vue A3 — maquette v1."
        )

    with tabs[4]:
        _render_alerts(signals, rules, run_id, runs_root / run_id, df, db_path)


def _render_causes(df, rules_dir: str, signals: list[dict]) -> None:
    """Vue « quelles causes restent possibles ? » : navigation dans l'arbre généré."""
    st.caption("Arbre généré à la volée depuis rules/*.yaml (régénéré à chaque changement).")
    tree = build_tree(load_rules(rules_dir))
    steps = causes_path(tree, df)
    if steps:
        for i, step in enumerate(steps):
            icon = "🔴" if step["anomaly"] else "🟢"
            st.markdown(
                f"{i + 1}. {icon} **{step['metric']}** en anomalie ? "
                f"→ **{'oui' if step['anomaly'] else 'non'}**"
            )
    st.graphviz_chart(path_dot(tree, df))
    rules = load_rules(rules_dir)
    rows = remaining_rules(tree, df, rules)
    fired = [r for r in rows if r["declenchee"]]
    if fired:
        st.success("Cause(s) confirmée(s) : " + ", ".join(r["rule_id"] for r in fired))
    st.dataframe(
        [{"règle": r["rule_id"], "nom": r["nom"], "cause": r["cause_probable"]} for r in rows],
        use_container_width=True,
        hide_index=True,
    )


def _render_alerts(signals, rules, run_id: str, run_dir: Path, df, db_path: str) -> None:
    """Panneau d'alertes + boucle D4/D5 : déclarer le remède, puis vérifier."""
    rows = alerts_panel_data(signals, rules)
    if not rows:
        st.success("Aucune alerte sur ce run.")
        return
    db_exists = Path(db_path).exists()
    if not db_exists:
        st.info(
            f"Base {db_path} absente : la boucle remèdes (D4/D5) nécessite "
            "`python -m training_diag kb import-rules` d'abord. Affichage lecture seule."
        )
    for row in rows:
        with st.expander(
            f"{row['rule_id']} — {row['nom']} (confiance {row['confidence']:.2f}, "
            f"retard {row['cost_of_delay_steps']} steps)"
        ):
            st.markdown(f"**Cause probable** : {row['cause_probable']}")
            st.markdown(f"**Couche** : {row['couche']}")
            remedies = row["remedes"]
            if not remedies:
                continue
            action = st.selectbox("Remède", remedies, key=f"remedy-{row['rule_id']}")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Déclarer l'application (D4)", key=f"declare-{row['rule_id']}"):
                    if not db_exists:
                        st.error("Base de connaissances absente.")
                    else:
                        try:
                            remedy_id = declare_remedy(db_path, run_dir, row["rule_id"], action)
                            st.success(f"Application déclarée : {remedy_id}")
                        except ValueError as err:
                            st.error(str(err))
            with col2:
                epochs = sorted(df["epoch"].unique().tolist())
                epoch_applied = st.number_input(
                    "Époque de l'application", min_value=0, max_value=max(epochs, default=0),
                    key=f"epoch-{row['rule_id']}",
                )
                if st.button("Vérifier avant/après (D5)", key=f"verify-{row['rule_id']}"):
                    if not db_exists:
                        st.error("Base de connaissances absente.")
                        continue
                    try:
                        remedy_id = declare_remedy(db_path, run_dir, row["rule_id"], action)
                        result = verify_remedy(
                            db_path, run_dir, remedy_id, int(epoch_applied)
                        )
                        icon = {"amelioration": "✅", "stagnation": "➖", "aggravation": "❌"}[
                            result["outcome"]
                        ]
                        st.write(
                            f"{icon} **{result['outcome']}** — prédiction "
                            f"{'confirmée' if result['matched_prediction'] else 'non confirmée'} · "
                            f"nouvelle confiance : {result['confidence']:.2f}"
                        )
                    except ValueError as err:
                        st.error(str(err))


def _signals_from_events(df, rules_dir: str) -> list[dict]:
    """Signaux dérivés à la volée (hors-ligne) — le flux complet passe par la KB."""
    import tempfile

    from training_diag.engine.rules_engine import evaluate_run
    from training_diag.storage.parquet_store import RunStore

    rules_path = Path(rules_dir)
    if not rules_path.exists():
        return []
    with tempfile.TemporaryDirectory() as tmp:
        store = RunStore(Path(tmp) / "tmp-run")
        store.append(df.to_dict("records"))
        store.flush()
        return evaluate_run(rules_path, Path(tmp) / "tmp-run")


if __name__ == "__main__":
    main()
