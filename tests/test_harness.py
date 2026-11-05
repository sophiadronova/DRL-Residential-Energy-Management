"""Sanity checks for the experiment harness."""

import numpy as np
import pandas as pd
import pytest
import json

from agents.rule_based_disc import RuleBasedDiscrete
from agents.rule_based_cont import RuleBasedContinuous
from energy_env import EnergyData, make_env
from energy_env.constants import (
    COLUMN_MAP,
    CONTINUOUS,
    DEFAULT_DATA_PATH,
    DISCRETE,
    PRICE_CURRENT,
)
from energy_env.data import split_data
from harness.baselines import as_policy
from harness.evaluate import EvalResult, evaluate
from harness.results import aggregate, latest_runs, save_result, load_summaries


TOL = 1e-6
EPISODE_LEN = 24


@pytest.fixture(scope="module")
def data_and_thresholds():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    train_df, val_df, _ = split_data(df)

    price_col = COLUMN_MAP[PRICE_CURRENT]

    thresholds = {
        DISCRETE: (
            train_df[price_col].quantile(0.15),
            train_df[price_col].quantile(0.85),
        ),
        CONTINUOUS: (
            train_df[price_col].quantile(0.30),
            train_df[price_col].quantile(0.70),
        ),
    }

    return EnergyData.from_gb_household(val_df), thresholds


@pytest.mark.parametrize(
    "mode,agent_class",
    [
        (DISCRETE, RuleBasedDiscrete),
        (CONTINUOUS, RuleBasedContinuous),
    ],
)
def test_harness_evaluation(data_and_thresholds, mode, agent_class):
    data, thresholds = data_and_thresholds
    low, high = thresholds[mode]

    agent = agent_class(
        low_price=low,
        high_price=high,
    )

    env = make_env(
        data=data,
        action_mode=mode,
        episode_len=EPISODE_LEN,
        random_start=False,
    )

    try:
        policy = as_policy(agent)
        result = evaluate(env, policy, seed=42)

        summary = result.summary
        trajectory = result.trajectory

        assert not trajectory.empty
        assert len(trajectory) == EPISODE_LEN

        # Battery SoC limits
        battery = env.cfg.battery
        assert trajectory["soc"].between(
            battery.soc_min - TOL,
            battery.soc_max + TOL,
        ).all()

        # Grid imports must be nonnegative
        assert (
            trajectory["grid_import_kwh"] >= -TOL
        ).all()

        # No exports when disabled
        if not env.cfg.allow_export:
            assert np.allclose(
                trajectory["grid_export_kwh"],
                0.0,
                atol=TOL,
            )

        # Continuous action bounds
        if mode == CONTINUOUS:
            assert trajectory["action"].between(
                -1.0 - TOL,
                1.0 + TOL,
            ).all()

        # Total cost must match evaluation summary
        assert np.isclose(
            trajectory["cost"].sum(),
            summary["cost"],
            atol=1e-5,
        )

    finally:
        env.close()


def test_harness_reproducibility(data_and_thresholds):
    data, thresholds = data_and_thresholds
    low, high = thresholds[DISCRETE]

    agent = RuleBasedDiscrete(
        low_price=low,
        high_price=high,
    )

    results = []

    for _ in range(2):
        env = make_env(
            data=data,
            action_mode=DISCRETE,
            episode_len=EPISODE_LEN,
            random_start=False,
        )

        try:
            result = evaluate(
                env,
                as_policy(agent),
                seed=42,
            )
            results.append(result)
        finally:
            env.close()

    pd.testing.assert_frame_equal(
        results[0].trajectory,
        results[1].trajectory,
    )

    assert results[0].summary == results[1].summary

def test_harness_save_and_load(tmp_path, data_and_thresholds):
    data, thresholds = data_and_thresholds
    low, high = thresholds[DISCRETE]

    agent = RuleBasedDiscrete(
        low_price=low,
        high_price=high,
    )

    env = make_env(
        data=data,
        action_mode=DISCRETE,
        episode_len=24,
        random_start=False,
    )

    try:
        result = evaluate(env, as_policy(agent), seed=42)
    finally:
        env.close()

    algo = "rule_based_discrete"
    split = "val"
    seed = 42
    params = {"action_mode": DISCRETE}

    # Simulate two separate experiment runs
    run1 = tmp_path / algo / "run_001"
    run2 = tmp_path / algo / "run_002"

    for run_dir in (run1, run2):
        save_result(
            result, algo, split, seed, params, run_dir
        )

    # Verify files exist for both runs
    for run_dir in (run1, run2):
        summary_path = run_dir / f"{split}_seed{seed}_summary.json"
        trajectory_path = run_dir / f"{split}_seed{seed}_trajectory.csv"

        assert summary_path.exists()
        assert trajectory_path.exists()

        # Verify saved trajectory matches original
        saved_trajectory = pd.read_csv(
            trajectory_path,
            parse_dates=["timestamp"],
        )

        pd.testing.assert_frame_equal(
            saved_trajectory,
            result.trajectory,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )

        # Verify saved JSON contains correct metadata
        with open(summary_path) as f:
            saved_summary = json.load(f)

        assert saved_summary["algo"] == algo
        assert saved_summary["split"] == split
        assert saved_summary["seed"] == seed

    # Verify recursive loading finds both runs
    summaries = load_summaries(tmp_path)

    assert len(summaries) == 2
    assert (summaries["algo"] == algo).all()
    assert (summaries["seed"] == seed).all()


def _fake_result(cost: float) -> EvalResult:
    """A tiny EvalResult with every metric aggregate() reports."""
    summary = {"cost": cost, "savings_pct": 0.0, "grid_import_kwh": 1.0, "curtailed_kwh": 0.0,
               "renewable_self_consumption": 0.5, "battery_cycles": 0.0}
    return EvalResult(summary, pd.DataFrame({"t": [0]}))


def test_aggregate_keeps_separate_runs_apart(tmp_path):
    # Two runs of the same algorithm, 2 seeds each. Without run_id in the table they would be
    # pooled into one group with n_seeds == 4 and a blended average.
    for run_id, cost in (("20260101_000000_000001", 10.0), ("20260102_000000_000001", 20.0)):
        for seed in (0, 1):
            save_result(_fake_result(cost), "dqn", "val", seed, {"run_id": run_id}, tmp_path / "dqn" / run_id)

    table = load_summaries(tmp_path)
    assert set(table["run_id"]) == {"20260101_000000_000001", "20260102_000000_000001"}

    agg = aggregate(table)
    assert len(agg) == 2 and set(agg["n_seeds"]) == {2}
    assert sorted(agg["cost_mean"]) == [10.0, 20.0]

    # latest_runs keeps only the newest run of each algorithm
    latest = latest_runs(table)
    assert set(latest["run_id"]) == {"20260102_000000_000001"} and len(latest) == 2
    assert aggregate(latest)["cost_mean"].iloc[0] == 20.0


def test_run_id_falls_back_to_folder_name_for_older_results(tmp_path):
    # results saved before run ids existed have no run_id in params; the folder name is used instead
    save_result(_fake_result(5.0), "dqn", "val", 0, {}, tmp_path / "dqn" / "run_001")
    assert load_summaries(tmp_path)["run_id"].tolist() == ["run_001"]
