"""Moteur de signatures B1 : évaluation des règles YAML sur les trajectoires d'un run.

Les conditions (`detect.conditions`) sont évaluées sur des séries par époque.
Chaque op reçoit `series` : la série epoch → valeur pour (couche, métrique, thème).
`layer_df` donne accès aux autres métriques de la même couche (conditions `layer: same`).
"""

from __future__ import annotations

import pandas as pd


def epoch_series(df: pd.DataFrame, layer: str, metric: str, theme=None) -> pd.Series:
    """Moyenne par époque d'une métrique pour une couche (et un thème donné)."""
    mask = (df["layer"] == layer) & (df["metric"] == metric)
    if "theme" in df.columns and theme is not None:
        mask &= df["theme"] == theme
    sub = df[mask]
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.groupby("epoch")["value"].mean()


def _baseline(series: pd.Series) -> float:
    return float(series.iloc[0]) if len(series) else float("nan")


def _last(series: pd.Series) -> float:
    return float(series.iloc[-1]) if len(series) else float("nan")


def slope_per_epoch(series: pd.Series) -> float:
    """Pente moyenne par époque (régression simple)."""
    if len(series) < 2:
        return 0.0
    x = series.index.to_numpy(dtype=float)
    y = series.to_numpy(dtype=float)
    xm, ym = x.mean(), y.mean()
    denom = ((x - xm) ** 2).sum()
    return float(((x - xm) * (y - ym)).sum() / denom) if denom else 0.0


def last_change(series: pd.Series) -> float:
    """Variation absolue entre les deux dernières époques."""
    return abs(_last(series) - float(series.iloc[-2])) if len(series) >= 2 else float("inf")


# --- registre des opérations ; chaque op : (series, cond, layer_df) -> bool ---
OPS: dict[str, object] = {}


def op(name):
    def register(fn):
        OPS[name] = fn
        return fn

    return register


@op("slope_per_epoch_gt")
def _slope_gt(series, cond, _layer_df):
    return len(series) >= 2 and slope_per_epoch(series) > cond["value"]


@op("slope_per_epoch_lt")
def _slope_lt(series, cond, _layer_df):
    return len(series) >= 2 and slope_per_epoch(series) < cond["value"]


@op("ratio_baseline_lt")
def _ratio_bl_lt(series, cond, _layer_df):
    baseline = _baseline(series)
    return len(series) >= 2 and baseline > 1e-12 and _last(series) / baseline < cond["value"]


@op("ratio_last_gt")
def _ratio_last_gt(series, cond, _layer_df):
    baseline = _baseline(series)
    return len(series) >= 2 and baseline > 1e-12 and _last(series) / baseline > cond["value"]


@op("drop_pct_gt")
def _drop_pct_gt(series, cond, _layer_df):
    baseline = _baseline(series)
    drop = (baseline - _last(series)) / baseline
    return len(series) >= 2 and baseline > 1e-12 and drop > cond["value"]


@op("last_gt")
def _last_gt(series, cond, _layer_df):
    return len(series) >= 1 and _last(series) > cond["value"]


@op("last_change_lt")
def _last_change_lt(series, cond, _layer_df):
    return len(series) >= 2 and last_change(series) < cond["value"]


@op("themes_above_count")
def _themes_above(_series, cond, layer_df):
    last_epoch = int(layer_df["epoch"].max())
    sub = layer_df[(layer_df["metric"] == "contribution") & (layer_df["epoch"] == last_epoch)]
    above = sub[sub["value"] > cond["value"]]["theme"].nunique()
    return above >= cond.get("count", 2)


@op("theme_gap_gt")
def _theme_gap(_series, cond, layer_df):
    last_epoch = int(layer_df["epoch"].max())
    sub = layer_df[(layer_df["metric"] == cond["metric"]) & (layer_df["epoch"] == last_epoch)]
    if sub.empty:
        return False
    return float(sub["value"].max() - sub["value"].min()) > cond["value"]


@op("freq_ratio_gt")
def _freq_ratio(_series, cond, layer_df):
    last_epoch = int(layer_df["epoch"].max())
    sub = layer_df[(layer_df["metric"] == "freq_theme") & (layer_df["epoch"] == last_epoch)]
    if sub.empty or sub["value"].min() <= 1e-9:
        return False
    return float(sub["value"].max() / sub["value"].min()) > cond["value"]


@op("stagnation_after_progress")
def _stagnation(_series, cond, layer_df):
    """Pour au moins un thème : pente positive au début, ≈ nulle sur la fin."""
    sub = layer_df[layer_df["metric"] == cond["metric"]]
    for _key, theme_df in sub.groupby("theme"):
        series = theme_df.groupby("epoch")["value"].mean()
        if len(series) < 4:
            continue
        mid = len(series) // 2
        early = slope_per_epoch(series.iloc[:mid])
        late = slope_per_epoch(series.iloc[mid:])
        if early > cond["value"] and abs(late) < cond["value"] / 3:
            return True
    return False


def evaluate_layer_conditions(layer_df: pd.DataFrame, conditions: list[dict]) -> tuple[bool, dict]:
    """Évalue toutes les conditions d'une règle pour UNE couche ; renvoie (ok, séries)."""
    used: dict[str, pd.Series] = {}
    for cond in conditions:
        metric = cond["metric"]
        if metric not in used:
            theme = None
            if "theme" in layer_df.columns and layer_df["theme"].notna().any():
                theme = None  # les ops thématiques lisent layer_df elles-mêmes
            used[metric] = epoch_series(layer_df, layer_df["layer"].iloc[0], metric, theme)
    for cond in conditions:
        series = used[cond["metric"]]
        fn = OPS[cond["op"]]
        if series.empty or not fn(series, cond, layer_df):
            return False, used
    return True, used


def onset_epoch(layer_df: pd.DataFrame, conditions: list[dict]) -> int | None:
    """Première époque où toutes les conditions deviennent vraies (B2 : coût du retard)."""
    epochs = sorted(layer_df["epoch"].unique())
    for epoch in epochs:
        sub = layer_df[layer_df["epoch"] <= epoch]
        ok, _ = evaluate_layer_conditions(sub, conditions)
        if ok:
            return int(epoch)
    return None
