"""Schéma SQLite de la base de connaissances (persistance-spec §3)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at TEXT, model_family TEXT, n_layers INTEGER,
    n_params INTEGER, dataset TEXT, themes TEXT, hyperparams TEXT, status TEXT);

CREATE TABLE IF NOT EXISTS themes (
    theme_id INTEGER PRIMARY KEY, name TEXT UNIQUE, modality TEXT, source TEXT);

CREATE TABLE IF NOT EXISTS rules (
    rule_id TEXT PRIMARY KEY, name TEXT, yaml_path TEXT, yaml_hash TEXT,
    contexts TEXT, confidence REAL, n_verified INTEGER DEFAULT 0,
    created_at TEXT, updated_at TEXT, portée TEXT);

CREATE TABLE IF NOT EXISTS signals (
    signal_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, rule_id TEXT,
    step_detected INTEGER, step_onset_est INTEGER, severity TEXT, paths TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id),
    FOREIGN KEY (rule_id) REFERENCES rules(rule_id));

CREATE TABLE IF NOT EXISTS remedies (
    remedy_id TEXT PRIMARY KEY, rule_id TEXT, action TEXT, note TEXT,
    FOREIGN KEY (rule_id) REFERENCES rules(rule_id));

CREATE TABLE IF NOT EXISTS possible_outcomes (
    outcome_id TEXT PRIMARY KEY, remedy_id TEXT, outcome TEXT,
    predicted_p REAL, observed_count INTEGER DEFAULT 0, observed_confirmed INTEGER DEFAULT 0,
    FOREIGN KEY (remedy_id) REFERENCES remedies(remedy_id));

CREATE TABLE IF NOT EXISTS applications (
    app_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, signal_id INTEGER,
    remedy_id TEXT, applied_at TEXT, applied_by TEXT, params TEXT,
    FOREIGN KEY (remedy_id) REFERENCES remedies(remedy_id));

CREATE TABLE IF NOT EXISTS verifications (
    verif_id INTEGER PRIMARY KEY AUTOINCREMENT, app_id INTEGER,
    before_path TEXT, after_path TEXT, outcome TEXT, matched_prediction INTEGER,
    decided_at TEXT, FOREIGN KEY (app_id) REFERENCES applications(app_id));

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_id TEXT, remedy_id TEXT,
    verif_id INTEGER, context TEXT, effect_size REAL, ci_low REAL, ci_high REAL,
    n_seeds INTEGER DEFAULT 1, scope TEXT,
    FOREIGN KEY (rule_id) REFERENCES rules(rule_id));

CREATE TABLE IF NOT EXISTS folding_versions (
    folding_id TEXT PRIMARY KEY, generated_at TEXT, generator_version TEXT,
    rules_hash TEXT, artifact_path TEXT);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Ouvre (ou crée) la base et applique le schéma idempotent."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn
