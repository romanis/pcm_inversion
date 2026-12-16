"""Tests for the GMY PCM spec on the pipeline (GMY spec WP-G7): problems, identification, run keys, the table."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pytest

from nfp_harness.comparison import near_twins, trimmed_mean
from nfp_harness.tests.test_gmy_instruments import gmy_module
from nfp_harness.weighting import efficient_on_excluded


@pytest.fixture(scope="module")
def gmy() -> Any:
    try:
        gmy_module().package_root()
    except FileNotFoundError:
        pytest.skip("GMY replication package not unpacked")
    pytest.importorskip("nfp_harness._native")
    return gmy_module()


@pytest.fixture(scope="module")
def spec(gmy: Any) -> Any:
    return gmy.GMYSpec((1991, 1999))


def test_problems_and_identification(gmy: Any, spec: Any) -> None:
    prob = spec.build_problem(1, 0, 4, "all")
    names = [m.name for m in prob.moments]
    assert names == ["aggregate", "micro_gmy", "second_choice"]
    assert prob.blocks["micro_gmy"].stop - prob.blocks["micro_gmy"].start == 33
    assert prob.blocks["second_choice"].stop - prob.blocks["second_choice"].start == 20   # electric NaN in both
    info = prob.identification
    # round 2: GMY's 22 (pi_const_inc free again, D8 undone) plus the 3 extra spreads (D7); round 4: 2 age tastes
    assert info["p_free"] == 27 and info["overidentifying"] > 0 and not info.get("refused")
    assert prob.model.group_sums_backend == "kernel"
    W1 = prob.initial_weighting(prob.layout.starts())
    sc = prob.blocks["second_choice"]
    np.testing.assert_allclose(np.diag(W1)[sc] * prob.n, 900.0 / prob.n * prob.n)
    prob.model.close()
    pre = spec.build_problem(1, 0, 4, "prefit")
    assert [m.name for m in pre.moments] == ["micro_gmy"] and pre.k == 20
    pre.model.close()
    spec.set_moments("gmy_nolinear")
    nol = spec.build_problem(1, 0, 4, "all")
    assert [m.name for m in nol.moments] == ["micro_gmy", "second_choice"] and nol.agg is None
    nol.model.close()
    spec.set_moments("demand_supply")
    ds = spec.build_problem(1, 0, 4, "all")
    assert [m.name for m in ds.moments][-1] == "supply"
    # step 1's W1 exists with the supply block: its excluded instruments are standardised (steel_weight is ~6e5)
    assert np.allclose(spec.Z_supply[:, spec.cost_basis.shape[1]:].std(axis=0), 1.0)
    W1 = ds.initial_weighting(ds.layout.starts())
    assert np.all(np.isfinite(W1)) and np.linalg.eigvalsh(W1[ds.supply_rows, ds.supply_rows])[0] > 0
    ds.model.close()
    spec.set_moments("gmy")


def test_markup_shifter_and_first_difference_moments(gmy: Any, spec: Any) -> None:
    base = spec.run_key()
    assert "fd_max_gap" not in base and "moments" not in base
    k_old = spec.Z_supply.shape[1]
    Zms = spec.Z_supply_ms
    # the markup-shifter block extends the supply block: the same first columns, up to 8 shifters added (with two
    # years the rival count is collinear with the cost basis's constant, trend and the own count)
    np.testing.assert_array_equal(Zms[:, :k_old], spec.Z_supply)
    assert Zms.shape[1] == k_old + 7 and len(spec.markup_shifter_names) == 8
    assert np.allclose(Zms[:, spec.cost_basis.shape[1]:].std(axis=0), 1.0)
    spec.set_moments("demand_supply_ms")
    assert spec.run_key()["moments"] == "demand_supply_ms"
    ms = spec.build_problem(1, 0, 4, "all")
    assert [m.name for m in ms.moments] == ["aggregate", "micro_gmy", "second_choice", "supply_ms"]
    assert ms.supply.k == Zms.shape[1]
    ms.model.close()
    spec.set_moments("demand_supply_fd")
    with pytest.raises(ValueError, match="fd-max-gap"):   # 1991 and 1999 are 8 years apart
        spec.fd_pairs
    spec.fd_max_gap = 8
    assert spec.run_key()["fd_max_gap"] == 8
    cur, prev = spec.fd_pairs
    p = spec.products
    assert cur.size > 0 and np.all(p.product_ids.to_numpy()[cur] == p.product_ids.to_numpy()[prev])
    assert np.all(p.market_ids.to_numpy()[cur] == 1999) and np.all(p.market_ids.to_numpy()[prev] == 1991)
    fd = spec.build_problem(1, 0, 4, "all")
    assert [m.name for m in fd.moments] == ["aggregate", "micro_gmy", "second_choice", "demand_fd", "supply_fd"]
    assert fd.agg.name == "aggregate" and fd.supply.name == "supply_fd"
    W1 = fd.initial_weighting(fd.layout.starts())
    d = fd.blocks["demand_fd"]
    Zd = fd.moments[3].Z
    np.testing.assert_allclose(W1[d, d], np.linalg.inv(Zd.T @ Zd / fd.n), rtol=1e-8)
    assert np.linalg.eigvalsh(W1[fd.supply_rows, fd.supply_rows])[0] > 0
    fd.model.close()
    spec.fd_max_gap = gmy.FD_MAX_GAP
    spec.set_moments("gmy")
    assert spec.run_key() == base


def test_two_supply_blocks_with_one_gamma(gmy: Any, spec: Any) -> None:
    base = spec.run_key()
    spec.set_moments("demand_supply_msfd")
    spec.fd_max_gap = 8
    assert spec.run_key()["moments"] == "demand_supply_msfd" and spec.run_key()["fd_max_gap"] == 8
    prob = spec.build_problem(1, 0, 4, "all")
    try:
        assert [m.name for m in prob.moments] == ["aggregate", "micro_gmy", "second_choice", "supply_ms", "demand_fd",
                                                  "supply_fd"]
        assert [s.name for s in prob.supplies] == ["supply_ms", "supply_fd"] and prob.supply.name == "supply_ms"
        assert prob.gamma_names == prob.supplies[0].names   # the within-model columns are a subset of the levels'
        assert set(prob.supplies[1].names) < set(prob.gamma_names)
        assert prob._multi is not None and not prob._multi["include_agg"]
        assert prob.identification["k_linear"] == prob.linear.n_linear + len(prob.gamma_names)
        W1 = prob.initial_weighting(prob.layout.starts())
        for s in prob.supplies:
            r = prob.blocks[s.name]
            np.testing.assert_allclose(W1[r, r], np.linalg.inv(s.Z.T @ s.Z / prob.n), rtol=1e-6)
        assert np.all(W1[prob.blocks["supply_ms"], prob.blocks["supply_fd"]] == 0.0)
    finally:
        prob.model.close()
    spec.fd_max_gap = gmy.FD_MAX_GAP
    spec.set_moments("gmy")
    assert spec.run_key() == base


def test_ownership_events_from_the_parent_coding(gmy: Any) -> None:
    sp = gmy.GMYSpec((1997, 1999))
    events, records = sp.ownership_events()
    used = {r["event"]: r for r in records if r["used"]}
    assert list(used) == ["daimler_chrysler"]
    assert all("not both loaded" in r["why"] for r in records if not r["used"])
    r = used["daimler_chrysler"]
    assert r["involved_parents"] == ["chrysler", "daimler"] and r["parents"]["dodge"] == [["chrysler"], ["daimler"]]
    assert "dodge caravan" in r["treated_models"]
    (ev,) = events
    p = sp.products
    ids, yr, par = p.product_ids.to_numpy(), p.market_ids.to_numpy(int), p.firm_ids.astype(str).to_numpy()
    for cur, prev in (ev.treated, ev.control):
        assert np.all(ids[cur] == ids[prev]) and np.all(yr[cur] == 1999) and np.all(yr[prev] == 1997)
        ysd = p.yearsSinceDesign.to_numpy()
        assert np.all(ysd[cur] - ysd[prev] == 2) and np.all(p.releaseYear.to_numpy()[cur] == 0)
    assert set(par[ev.treated[0]]) == {"daimler"} and not set(par[ev.control[0]]) & {"chrysler", "daimler"}
    assert ev.match is not None and np.allclose(ev.match.sum(axis=1), 1.0)
    blk = sp.event_cost_moment()
    assert blk.k == 1 and blk.n == len(p)


def test_joint_cue_drop_block_and_free_bound_options(gmy: Any) -> None:
    sp = gmy.GMYSpec((1997, 1999))
    base = sp.run_key()
    sp.set_moments("demand_supply_msfd_own")
    sp.fd_max_gap = 2
    sp.set_weighting_mode("joint_cue", [gmy.DROP_ALIASES["own"]])
    sp.a_lo_free = True
    key = sp.run_key()
    assert key["weighting"] == "joint_cue" and key["drop_blocks"] == ["event_cost"] and key["a_lo_free"] is True
    assert sp.chain == ("cue", "post", "cue_profile", "counterfactuals") and callable(sp.step2_weighting)
    lay = sp.layout()
    a = lay.specs[lay.names.index("a_lo")]
    assert a.free and (a.lower, a.upper) == gmy.A_LO_FREE
    prob = sp.build_problem(1, 0, 4, "all")
    try:
        assert [m.name for m in prob.moments] == ["aggregate", "micro_gmy", "second_choice", "supply_ms", "demand_fd",
                                                  "supply_fd"]
        assert prob._jointcfg is not None
        assert prob.model.fd_columns == (lay.names.index("a_lo"),)
    finally:
        prob.model.close()
    with pytest.raises(ValueError, match="joint weighting"):
        sp.set_weighting_mode("default", ["event_cost"])
    sp.set_weighting_mode("default")
    sp.a_lo_free = False
    sp.fd_max_gap = gmy.FD_MAX_GAP
    sp.set_moments("gmy")
    assert sp.run_key() == base
    assert sp.step2_weighting == "efficient_on_excluded"


def test_normalisations_and_run_key(gmy: Any, spec: Any) -> None:
    text = " ".join(spec.normalisations)
    for tag in ("D1", "D2", "D3", "D4", "D5", "D6"):
        assert tag in text
    base = spec.run_key()
    assert base["years"] == [1991, 1999] and base["a_lo"] == 0.2
    spec.set_moments("gmy_nolinear")
    assert spec.run_key() != base
    spec.set_moments("gmy")
    ap = argparse.ArgumentParser()
    spec.add_arguments(ap)
    other = gmy.GMYSpec((1991, 1999))
    other.configure(ap.parse_args(["--years", "1991", "1999", "--instruments", "gh"]))
    assert other.run_key()["instruments"] == "gh" and other.Z.shape[1] > spec.X1.shape[1]
    assert other.run_key() != base
    back = gmy.GMYSpec((1991, 1999))
    back.configure(ap.parse_args(["--years", "1991", "1999"]))
    assert back.run_key() == base
    # D9: products below --min-share are dropped and the threshold is part of the run key
    assert "D9" in text and base["min_share"] == 1e-5 and spec.dropped_small["products"] > 0
    full = gmy.GMYSpec((1991, 1999))
    full.configure(ap.parse_args(["--years", "1991", "1999", "--min-share", "0"]))
    assert full.run_key() != base and full.dropped_small["products"] == 0
    assert len(full.products) == len(spec.products) + spec.dropped_small["products"]
    assert full.products.shares.min() < 1e-5 <= spec.products.shares.min()


def test_warm_from_delta(gmy: Any, spec: Any) -> None:
    prob = spec.build_problem(1, 0, 4, "prefit")
    m = prob.model
    delta = np.zeros(m.n_products)
    assert m.warm_from_delta(delta, prob.layout.starts()) == 2
    np.testing.assert_array_equal(m.accepted_delta(), delta)
    delta[m.markets[0].rows[0]] = np.nan
    assert m.warm_from_delta(delta, prob.layout.starts()) == 1
    m.close()


def test_comparison_table_renders_missing_entries() -> None:
    pcm = {"PCM a_lo 0.2": {
        "table5": {1980: {"mean_over_products": [-20.0, -19.0, -18.0, -17.0, -16.0]}},
        "lerner_median_by_year": {1980: 0.05, 1991: 0.06},
        "own_elasticity_mean_by_year": {1980: -22.0, 1991: -21.0},
        "own_elasticity_median_by_year": {1980: -20.0, 1991: -19.5},
        "second_choice": {1991: {"data": [0.7] * 11, "pcm": [0.9] * 11}}, "second_choice_rmse": 0.2,
        "micro": [{"name": "m1", "data": 0.1, "pcm": 0.2}], "diversion_to_own_type": {"car": 0.6},
        "cs_per_household_usd_by_year": {1980: 1234.0}, "convergence": "CONVERGED",
        "window_anatomy": {"frontier_size_mass": {"1": 0.501, "2": 0.376, "3": 0.1, "4+": 0.023}},
        "margin_median": 0.369, "margin_median_sales_weighted": 0.512, "products_own_elasticity_above_-1": 114,
        "q": 12.0, "q_blocks": {"micro_gmy": 5.0}, "at_bound": []}}
    blp = {"BLP fit": {"table5": {"1980": {"mean_over_products": [-6.0, -5.8, -5.5, -5.1, -4.3]}},
                       "lerner_median_by_year": {"1980": 0.3}, "micro": [{"name": "m1", "model": 0.15}],
                       "second_choice": {"1991": {"model": [0.71] * 11}}}}
    paper = {"table5": {1980: (-5.96, -5.78, -5.49, -5.13, -4.30)}, "lerner_median": {"intro": {1980: 0.311}},
             "table6_data": {f"c{k}": 0.5 for k in range(11)}, "table6_model": {f"c{k}": 0.5 for k in range(11)}}
    text = gmy_module().comparison_table(pcm, blp, paper)
    assert "1980 Q1" in text and "-20.00" in text and "-6.00" in text and "-5.96" in text
    assert "2018 Q1" in text and " -" in text   # 2018 missing everywhere: rendered as '-'
    assert "c0 model (data)" in text and "0.710" in text
    assert "m1" in text and "0.150" in text
    assert "all years: sales-weighted median" in text and "0.512" in text and "0.369" in text
    assert "|own elasticity| < 1" in text and " 114" in text
    assert "buyer mass on frontiers of 1 product " in text and "0.501" in text and "frontiers of 4+ products" in text


def test_step2_weighting_keeps_ols_and_handles_singular_x1_rows(gmy: Any, spec: Any) -> None:
    from types import SimpleNamespace

    from nfp_harness.linear import LinearIV
    from nfp_harness.weighting import clustered_covariance

    rng = np.random.default_rng(0)
    n, K = spec.X1.shape
    Z = spec.Z
    k = Z.shape[1]
    xi = rng.normal(size=n)
    xi -= spec.X1 @ np.linalg.lstsq(spec.X1, xi, rcond=None)[0]       # OLS residual: X1 rows of Z'xi are zero
    S_a = clustered_covariance(Z, xi, spec.clusters)
    assert np.linalg.eigvalsh(S_a)[0] / np.linalg.eigvalsh(S_a)[-1] < 1e-12   # singular by construction
    S = np.zeros((k + 3, k + 3))
    S[:k, :k] = S_a
    S[k:, k:] = np.diag([1.0, 2.0, 3.0])
    blocks = {"aggregate": slice(0, k), "micro_gmy": slice(k, k + 3)}
    prob = SimpleNamespace(covariance=lambda ev: S, agg=SimpleNamespace(name="aggregate", Z=Z), agg_rows=blocks["aggregate"],
                           linear=SimpleNamespace(X1=spec.X1))
    W = efficient_on_excluded(prob, SimpleNamespace(blocks=blocks))
    assert np.linalg.eigvalsh(W)[0] > 0
    np.testing.assert_allclose(W[k:, k:], np.diag([1.0, 1 / 2, 1 / 3]), rtol=1e-12)
    delta = rng.normal(size=n)
    beta_w2 = LinearIV(spec.X1, Z, W_aa=W[:k, :k]).fit(delta).beta
    beta_ols = np.linalg.lstsq(spec.X1, delta, rcond=None)[0]
    np.testing.assert_allclose(beta_w2, beta_ols, rtol=1e-8, atol=1e-8)


def test_round2_layout_and_the_round1_layout_by_robustness(gmy: Any) -> None:
    new = gmy.GMYSpec((1991, 1999))
    lay = new.layout()
    names = lay.names
    # D8 undone: pi_const_inc free at the BLP value / median |alpha| (about 0.17), and free in the prefit
    pic = lay.specs[names.index("pi_const_inc")]
    assert pic.free and pic.start == new.blp["theta"]["const x inc"] / new.alpha_median
    assert 0.1 < pic.start < 0.3
    assert new.prefit_free == ("phi_inc", "phi_age", "pi_const_inc", "pi_z_log_footprint_age", "pi_lux_age")
    assert [n for n in names if n[len("sigma_"):] in gmy.EXTRA_SPREADS] == [f"sigma_{c}" for c in gmy.EXTRA_SPREADS]
    assert all(lay.specs[names.index(f"sigma_{c}")].start == 0.5 for c in gmy.EXTRA_SPREADS)
    assert new.pcm_spec().characteristics == gmy.TASTE + gmy.EXTRA_SPREADS
    assert new.income_basis == "level" and new.prefit_variants() == ()
    assert new.optimizer_options["probe_restart_gain_rel"] == 1e-3
    assert any(t.startswith("D8 undone") for t in new.normalisations)
    r1 = gmy.GMYSpec((1991, 1999), robustness=("no_pi_const_inc",))
    assert "pi_const_inc" not in r1.layout().names and len(r1.layout().names) == len(names) - 1
    assert r1.prefit_free == ("phi_inc", "phi_age", "pi_z_log_footprint_age", "pi_lux_age")
    assert r1.run_key() != new.run_key()
    with pytest.raises(ValueError, match="no_pi_const_inc"):
        gmy.GMYSpec((1991, 1999), robustness=("pi_const_inc",))
    old = gmy.GMYSpec((1991, 1999), robustness=("gmy_spreads_only", "no_age_taste"))
    assert len(old.layout().names) == 24 and "pi_const_inc" in old.layout().names   # GMY's 22 free + phi_gmy, a_lo
    assert old.pcm_spec().characteristics == gmy.TASTE
    assert old.n_merged >= new.n_merged   # twins must agree on the extra columns too
    assert old.run_key() != new.run_key()


def test_round4_age_taste_and_the_round2_layout_by_robustness(gmy: Any) -> None:
    """Round 4: pi_age on z log footprint and lux (agent column age), start 0, free in the prefit, in the layout by
    default; robustness no_age_taste is the round-2 layout in the same order, with the round-2 run key."""
    new = gmy.GMYSpec((1991, 1999))
    lay = new.layout()
    for c in ("z_log_footprint", "lux"):
        sp = lay.specs[lay.names.index(f"pi_{c}_age")]
        assert sp.free and sp.start == 0.0 and sp.role == "taste" and sp.column == c and sp.basis == "age"
    r2 = gmy.GMYSpec((1991, 1999), robustness=("no_age_taste",))
    assert [n for n in lay.names if not n.endswith("_age") or n == "phi_age"] == r2.layout().names
    assert r2.run_key()["layout_round"] == 2 and new.run_key()["layout_round"] == 4
    assert not any("pi_" in n and n.endswith("_age") for n in r2.prefit_free)
    assert any(t.startswith("round 4") for t in new.normalisations)
    # the 8 age-price rows alone, phi_age and the age tastes free
    ap = argparse.ArgumentParser()
    new.add_arguments(ap)
    age = gmy.GMYSpec((1991, 1999))
    age.configure(ap.parse_args(["--years", "1991", "1999", "--prefit-rows", "age"]))
    assert age.prefit_free == ("phi_age", "pi_z_log_footprint_age", "pi_lux_age")
    assert age.run_key()["prefit_rows"] == "age" and "prefit_rows" not in new.run_key()
    labels = age.micro_moment("prefit")[0].labels
    assert len(labels) == 8 and all(lb.startswith("Age") and " Price " in lb for lb in labels)
    pre = age.build_problem(1, 0, 4, "prefit")
    assert pre.k == 8 and {n for n, s in zip(pre.layout.names, pre.layout.specs) if s.free} == set(age.prefit_free)
    pre.model.close()
    # the taste basis of a draw is its household's age
    prob = new.build_problem(1, 0, 4, "prefit")
    m = prob.model
    md = m.market_draws(0)
    col = [n for n, s in zip(lay.names, lay.specs) if s.role == "taste"].index("pi_lux_age")
    np.testing.assert_array_equal(np.asarray(m.kernel_market(0).taste_basis)[:, col],
                                  new.agents.age.to_numpy()[md["agent_rows"]][md["agent_of_draw"]])
    m.close()


def _fake_stage(tmp: Any, names: list[str], theta: np.ndarray, state: dict[str, Any] | None = None) -> Any:
    """A run directory with stages/step1 holding ``theta`` (and ``state``) and a history.csv naming the layout."""
    from nfp_harness.checkpoint import HISTORY_FIELDS, RunDirectory

    rd = RunDirectory(tmp, "gmy_pcm", "hash", "key0123456789")
    rd.save_stage("step1", {"theta": theta, **(state or {})})
    (rd.path / "history.csv").write_text(",".join(list(HISTORY_FIELDS) + [f"theta_{n}" for n in names]) + "\n")
    return rd.path / "stages" / "step1.npz"


def test_start_theta_and_warm_theta_by_name(gmy: Any, tmp_path: Any) -> None:
    """A round-1 stage (no pi_const_inc) starts the round-2 layout by name: pi_const_inc keeps its start, the
    --start-theta-except parameters keep theirs; the warm theta has pi_const_inc at 0, its value in that run."""
    r1 = gmy.GMYSpec((1991, 1999), robustness=("no_pi_const_inc",))
    src_names = r1.layout().names
    th = r1.layout().starts() + 0.01 * np.arange(len(src_names))
    rows = r1.market_rows(1991)
    path = _fake_stage(tmp_path, src_names, th, {"problem_state": {"model": {
        "market_ids": ["1991"], "delta": [np.zeros(rows.size)]}}})
    ap = argparse.ArgumentParser()
    r1.add_arguments(ap)
    sp = gmy.GMYSpec((1991, 1999))
    d7 = [f"sigma_{c}" for c in gmy.EXTRA_SPREADS]
    sp.configure(ap.parse_args(["--years", "1991", "1999", "--start-theta", str(path), "--warm-delta", str(path),
                                "--start-theta-except", *d7]))
    lay, ref = sp.layout(), gmy.GMYSpec((1991, 1999)).layout()
    src = dict(zip(src_names, th))
    for n, s in zip(lay.names, lay.specs):
        if n == "pi_const_inc" or n in d7 or not s.free:
            assert s.start == ref.specs[ref.names.index(n)].start, n
        else:
            assert s.start == pytest.approx(float(np.clip(src[n], s.lower, s.upper)), abs=1e-15), n
    assert sp.run_key()["start_theta_except"] == sorted(d7)
    delta, theta_w = sp.read_warm_delta()
    assert np.all(delta[rows] == 0.0) and np.isnan(delta[sp.market_rows(1999)]).all()
    assert theta_w.size == lay.P and theta_w[lay.names.index("pi_const_inc")] == 0.0
    for n in src_names:
        assert theta_w[lay.names.index(n)] == src[n]
    bad = gmy.GMYSpec((1991, 1999))
    bad.configure(ap.parse_args(["--years", "1991", "1999", "--start-theta", str(path), "--start-theta-except", "x"]))
    with pytest.raises(ValueError, match="not parameters"):
        bad.layout()


def test_income_basis_variants(gmy: Any) -> None:
    sp = gmy.GMYSpec((1991, 1999), income_basis="auto")
    assert sp.income_basis == "auto" and sp.prefit_variants() == ("level", "log")
    lay = sp.layout()
    assert lay.specs[lay.names.index("phi_inc")].basis == "inc"
    sp.set_prefit_variant("log")
    assert sp.layout().specs[lay.names.index("phi_inc")].basis == "log_inc_ratio"
    assert sp.hash_layout().specs[lay.names.index("phi_inc")].basis == "inc"   # the hash ignores the choice
    a = sp.agents
    np.testing.assert_allclose(np.exp(a.log_inc_ratio) * (a.income - a.inc * 1e4), a.income, rtol=1e-12)
    fixed = gmy.GMYSpec((1991, 1999), income_basis="log")
    assert fixed.prefit_variants() == () and fixed.layout().specs[lay.names.index("phi_inc")].basis == "log_inc_ratio"


def test_income_law_petrin_bounded(gmy: Any) -> None:
    """--income-law petrin_bounded: log alpha on Petrin's log(ybar / clip(y, 1, 150)) (y in $1000, ybar the pooled
    weighted median) through phi_y fixed at 1, phi_gmy fixed at 0; phi_inc, phi_age and pi_const_inc stay free. The
    default layout and run key are unchanged."""
    base = gmy.GMYSpec((1991, 1999))
    ap = argparse.ArgumentParser()
    base.add_arguments(ap)
    sp = gmy.GMYSpec((1991, 1999))
    sp.configure(ap.parse_args(["--years", "1991", "1999", "--income-law", "petrin_bounded"]))
    lay, ref = sp.layout(), base.layout()
    assert "phi_y" not in ref.names and "income_law" not in base.run_key() and "income_law" not in base.hash_payload()
    assert sp.run_key()["income_law"] == "petrin_bounded" and sp.run_key() != base.run_key()
    y = lay.specs[lay.names.index("phi_y")]
    g = lay.specs[lay.names.index("phi_gmy")]
    assert (y.role, y.basis, y.start, y.free) == ("scale", "log_ybar_inc_w", 1.0, False)
    assert (g.start, g.free) == (0.0, False) and ref.specs[ref.names.index("phi_gmy")].start == 1.0
    assert all(lay.specs[lay.names.index(n)].free for n in ("phi_inc", "phi_age", "pi_const_inc"))
    assert [n for n in lay.names if n != "phi_y"] == ref.names
    a = sp.agents
    inc = a.income.to_numpy(float) / 1e3
    np.testing.assert_array_equal(a.log_ybar_inc_w, np.log(sp.income_law_ybar / np.clip(inc, 1.0, 150.0)))
    w = a.weights.to_numpy(float)
    assert abs(w[inc < sp.income_law_ybar].sum() / w.sum() - 0.5) < 0.01   # ybar is the weighted median
    assert any("petrin_bounded" in t for t in sp.normalisations)
    prob = sp.build_problem(1, 0, 4, "prefit")
    m = prob.model
    md = m.market_draws(0)
    col = [n for n, s in zip(lay.names, lay.specs) if s.role == "scale"].index("phi_y")
    np.testing.assert_array_equal(np.asarray(m.kernel_market(0).scale_basis)[:, col],
                                  a.log_ybar_inc_w.to_numpy()[md["agent_rows"]][md["agent_of_draw"]])
    m.close()


def test_antithetic_taste(gmy: Any) -> None:
    """--antithetic-taste: every taste draw dimension in antithetic pairs (zero sum per market), in the run key and
    the hash payload only when on."""
    import math

    base = gmy.GMYSpec((1991, 1999))
    ap = argparse.ArgumentParser()
    base.add_arguments(ap)
    sp = gmy.GMYSpec((1991, 1999))
    sp.configure(ap.parse_args(["--years", "1991", "1999", "--antithetic-taste"]))
    assert sp.run_key()["antithetic_taste"] is True and "antithetic_taste" not in base.run_key()
    assert "draws" in sp.hash_payload() and "draws" not in base.hash_payload()
    prob = sp.build_problem(1, 0, 4, "prefit")
    m = prob.model
    lay = prob.layout
    taste = [s for s in lay.specs if s.role == "taste"]
    nu_cols = [k for k, s in enumerate(taste) if s.basis is not None and s.basis.startswith("nu")]
    assert len(m.antithetic) == len(nu_cols) == 14
    for t in range(m.T):
        b = np.asarray(m.kernel_market(t).taste_basis)
        assert all(math.fsum(b[:, k]) == 0.0 for k in nu_cols)
    m.close()


def test_fix_sigma_p(gmy: Any) -> None:
    """--fix sigma_p=3.0: sigma_p fixed at 3 in every problem (also above its bound 4: the bound widens), in the run key;
    a fixed parameter stays fixed in the prefit; an unknown name is refused."""
    base = gmy.GMYSpec((1991, 1999))
    ap = argparse.ArgumentParser()
    base.add_arguments(ap)
    sp = gmy.GMYSpec((1991, 1999))
    sp.configure(ap.parse_args(["--years", "1991", "1999", "--fix", "sigma_p=3.0"]))
    lay = sp.layout()
    s = lay.specs[lay.names.index("sigma_p")]
    assert (s.start, s.free, s.lower, s.upper) == (3.0, False, gmy.SIGMA_P["lower"], gmy.SIGMA_P["upper"])
    assert sp.run_key()["fix"] == {"sigma_p": 3.0} and "fix" not in base.run_key() and "fix" not in base.hash_payload()
    assert sum(sp_.free for sp_ in lay.specs) == sum(sp_.free for sp_ in base.layout().specs) - 1
    assert any(t.startswith("fixed by --fix") for t in sp.normalisations)
    hi = gmy.GMYSpec((1991, 1999))
    hi.configure(ap.parse_args(["--years", "1991", "1999", "--fix", "sigma_p=4.5", "--fix", "phi_age=-1"]))
    lh = hi.layout()
    assert lh.specs[lh.names.index("sigma_p")].upper == 4.5
    pre = hi.build_problem(1, 0, 4, "prefit")
    free = {n for n, s_ in zip(pre.layout.names, pre.layout.specs) if s_.free}
    assert "phi_age" not in free and "phi_inc" in free and pre.layout.specs[pre.layout.names.index("phi_age")].start == -1
    pre.model.close()
    bad = gmy.GMYSpec((1991, 1999))
    bad.configure(ap.parse_args(["--years", "1991", "1999", "--fix", "nope=1"]))
    with pytest.raises(ValueError, match="not parameters"):
        bad.layout()


def test_trimmed_mean_and_near_twins(gmy: Any) -> None:
    v = np.r_[np.arange(1.0, 101.0), -1e4, np.nan]
    assert trimmed_mean(v) == pytest.approx(np.mean(np.arange(5.0, 97.0)), rel=0.02)
    assert abs(trimmed_mean(v)) < 60
    import pandas as pd
    p = pd.DataFrame({"market_ids": [1, 1, 1, 1, 2], "veh_type": ["car", "car", "van", "car", "car"],
                      "prices_data": [1.0, 1.005, 1.002, 2.0, 1.0]})
    assert near_twins(p, gmy.NEAR_TWIN_GAP, "veh_type", "prices_data") == {1: 2, 2: 0}


def test_cost_shifters_in_the_cost_equation(gmy: Any) -> None:
    """--cost-shifters in_cost: the cost shifters join the cost equation, only markup shifters stay excluded, the
    default design is unchanged and the mode is part of the run key."""
    sp = gmy.GMYSpec((1998, 1999))
    sp.set_moments("demand_supply_msfd")
    base = (sp.cost_basis.copy(), sp.Z_supply.copy(), sp.Z_supply_ms.copy(), sp.supply_fd_design[0].copy())
    key0 = sp.paper_run_key()
    sp.set_cost_shifters("in_cost")
    k0 = base[0].shape[1]
    assert sp.cost_basis.shape[1] > k0
    assert set(gmy.SUPPLY_EXCLUDED) & set(sp.cost_names)
    np.testing.assert_array_equal(sp.cost_basis[:, :k0], base[0])
    k = sp.cost_basis.shape[1]
    np.testing.assert_array_equal(sp.Z_supply, sp.cost_basis)            # levels block just identified
    ms = sp.Z_supply_ms
    np.testing.assert_array_equal(ms[:, :k], sp.cost_basis)
    assert ms.shape[1] - k <= 2 * len(gmy.MARKUP_SHIFTER_CHARS) + 2       # markup shifters only
    assert sp.paper_run_key()["cost_shifters"] == "in_cost" and "cost_shifters" not in key0
    sp.set_cost_shifters("excluded")
    for a, b in zip(base, (sp.cost_basis, sp.Z_supply, sp.Z_supply_ms, sp.supply_fd_design[0])):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        sp.set_cost_shifters("both")


def test_alo_moments_c4c6c(gmy: Any) -> None:
    """--alo-moments c4c6c (LEARNINGS 35): off leaves every block, the run key and the payload as before; on adds the
    three rival-distance columns to the markup shifters of supply_ms and supply_fd (C4) and the 10 premium-make rows
    to the micro block (C6c), and needs --cost-shifters in_cost."""
    sp = gmy.GMYSpec((1998, 1999, 2000), households=200)
    sp.set_moments("demand_supply_msfd_own")
    sp.set_weighting_mode("joint_cue", ["event_cost"])
    sp.set_cost_shifters("in_cost")
    off = (sp.Z_supply_ms.copy(), sp.fd_markup_shifters().copy(), sp.supply_fd_design[0].copy())
    mic0 = sp.micro_moment()[0]
    key0, pay0, norm0 = sp.paper_run_key(), sp.payload(), sp.normalisations
    assert "alo_moments" not in key0 and "alo_moments" not in pay0 and mic0.k == 33
    sp.set_alo_moments("c4c6c")
    ms, fd = sp.Z_supply_ms, sp.fd_markup_shifters()
    np.testing.assert_array_equal(ms[:, :off[0].shape[1]], off[0])
    np.testing.assert_array_equal(fd[:, :off[1].shape[1]], off[1])
    assert ms.shape[1] == off[0].shape[1] + 3 and fd.shape[1] == off[1].shape[1] + 3
    assert sp.markup_shifter_names[-3:] == ["rival_distance_1", "rival_distance_2", "rival_products_within_median"]
    assert np.all(np.isfinite(ms)) and np.all(np.isfinite(fd))
    mic = sp.micro_moment()[0]
    assert mic.k == 43 and mic.name == "micro_gmy"
    np.testing.assert_array_equal(mic.values[:33], mic0.values)
    np.testing.assert_array_equal(mic.variances[:33], mic0.variances)
    assert list(mic.labels[33:]) == [f"Income{q} {gmy.PREMIUM_CHAR} {s}" for s in ("cex", "mri") for q in range(1, 6)]
    assert all(r.kind == "mean" and r.char == "premium_make" and r.set_a == r.set_b for r in mic.rows[33:])
    assert np.all(np.isfinite(mic.values)) and np.all((mic.values[33:] > 0) & (mic.values[33:] < 1))
    assert np.all(np.isfinite(mic.variances)) and np.all(mic.variances > 0)
    assert len(sp.micro_moment("prefit")[0].rows) == 20                 # the prefit rows are unchanged
    key, pay = sp.paper_run_key(), sp.payload()
    assert key["alo_moments"] == "c4c6c" and key0.items() <= key.items()
    assert pay["alo_moments"]["premium_makes"] == list(gmy.PREMIUM_MAKES)
    assert len(sp.normalisations) == len(norm0) + 1
    prob = sp.build_problem(1, 0, 8, "all")
    try:
        assert prob.blocks["micro_gmy"].stop - prob.blocks["micro_gmy"].start == 43
        ev = prob.evaluate(prob.layout.starts(), need_jacobian=False)
        assert ev.ok and np.all(np.isfinite(ev.g))
    finally:
        prob.model.close()
    sp.set_alo_moments("off")
    for a, b in zip(off, (sp.Z_supply_ms, sp.fd_markup_shifters(), sp.supply_fd_design[0])):
        np.testing.assert_array_equal(a, b)
    assert sp.paper_run_key() == key0 and sp.payload() == pay0 and sp.micro_moment()[0].k == 33
    sp.set_alo_moments("c4c6c")
    sp.set_cost_shifters("excluded")
    with pytest.raises(ValueError, match="in_cost"):
        sp.moment_list("all")
    with pytest.raises(ValueError):
        sp.set_alo_moments("c4")


def test_supply_fd_step(gmy: Any) -> None:
    """--supply-fd-step (LEARNINGS 36): the default 1e-3 leaves the run key as before; another step reaches both supply
    blocks' secant and enters the run key; a non-positive step is refused."""
    import argparse

    sp = gmy.GMYSpec((1998, 1999, 2000), households=200)
    sp.set_moments("demand_supply_msfd_own")
    sp.set_cost_shifters("in_cost")
    key0 = sp.paper_run_key()
    assert "supply_fd_step" not in key0 and sp.supply_fd_step == gmy.SUPPLY_FD_STEP == 1e-3
    assert all(sp.supply_moment(k).fd_step == 1e-3 for k in ("ms", "fd"))
    parser = argparse.ArgumentParser()
    sp.add_paper_arguments(parser)
    base = ["--cost-shifters", "in_cost", "--moments", "demand_supply_msfd_own"]
    sp.configure_paper(parser.parse_args(base))
    key1 = sp.paper_run_key()
    assert "supply_fd_step" not in key1 and sp.supply_fd_step == 1e-3
    sp.configure_paper(parser.parse_args(["--supply-fd-step", "0.05", *base]))
    assert all(sp.supply_moment(k).fd_step == 0.05 and sp.supply_moment(k).fd_scale == "unit" for k in ("ms", "fd"))
    key = sp.paper_run_key()
    assert key["supply_fd_step"] == 0.05 and {k: v for k, v in key.items() if k != "supply_fd_step"} == key1
    with pytest.raises(ValueError, match="positive"):
        sp.configure_paper(parser.parse_args(["--supply-fd-step", "0"]))



def test_drop_second_choice(gmy: Any) -> None:
    """--drop-second-choice: off (the default) leaves the run key, payload, normalisations and blocks as before; on
    removes the second-choice block from the joint CUE objective, so at one theta q falls by exactly that block's term
    and df by its rows, enters the run key, and the held-out score at the estimate equals the block's term and rows
    in the full objective."""
    sp = gmy.GMYSpec((1998, 1999, 2000), households=200)
    parser = argparse.ArgumentParser()
    sp.add_paper_arguments(parser)
    base = ["--years", "1998", "1999", "2000", "--households", "200", "--moments", "demand_supply_msfd_own",
            "--weighting", "joint_cue", "--drop-block", "own",
            "--cost-shifters", "in_cost", "--alo-moments", "c4c6c", "--supply-fd-step", "0.05"]
    sp.configure_paper(parser.parse_args(base))
    key0, pay0, norm0 = sp.paper_run_key(), sp.payload(), sp.normalisations
    assert sp.drop_second_choice is False and "drop_second_choice" not in key0 and "drop_second_choice" not in pay0
    assert [m.name for m in sp.moment_list("all")] == ["aggregate", "micro_gmy", "second_choice", "supply_ms",
                                                       "demand_fd", "supply_fd"]
    full = sp.build_problem(1, 0, 8, "all")
    try:
        theta = full.layout.starts()
        ev = full.evaluate(theta, need_jacobian=False)
        assert ev.ok
        q_full, q_sc = float(ev.aux["q"]), float(ev.aux["q_blocks"]["second_choice"])
        pred_full = np.asarray(ev.aux["micro_predicted"]["second_choice"])
        df_full = int(full.identification["overidentifying"])
    finally:
        full.model.close()
    sp.configure_paper(parser.parse_args([*base, "--drop-second-choice"]))
    key, pay = sp.paper_run_key(), sp.payload()
    assert key["drop_second_choice"] is True and {k: v for k, v in key.items() if k != "drop_second_choice"} == key0
    assert pay["drop_second_choice"] is True and len(sp.normalisations) == len(norm0) + 1
    assert [m.name for m in sp.moment_list("all")] == ["aggregate", "micro_gmy", "supply_ms", "demand_fd", "supply_fd"]
    sc = sp.second_choice_moment()[0]
    drop = sp.build_problem(1, 0, 8, "all")
    try:
        assert "second_choice" not in drop.blocks and drop._jointcfg is not None
        ev = drop.evaluate(theta, need_jacobian=False)
        assert ev.ok and q_sc > 0
        assert float(ev.aux["q"]) == pytest.approx(q_full - q_sc, rel=1e-9)
        assert int(drop.identification["overidentifying"]) == df_full - sc.k
        held = drop.evaluate_held_out(sc, theta)
        assert held["status"] == "ok" and held["rows"] == sc.k == pred_full.size
        assert held["q"] == pytest.approx(q_sc, rel=1e-9)
        np.testing.assert_allclose(held["model"], pred_full, rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(held["data"], sc.values)
    finally:
        drop.model.close()
    sp.configure_paper(parser.parse_args(base))
    assert sp.paper_run_key() == key0 and sp.payload() == pay0 and sp.normalisations == norm0

def test_premium_makes_follow_their_rule(gmy: Any) -> None:
    """PREMIUM_MAKES is every make whose models all have lux = 1 and whose sales-weighted mean msrp is at least
    PREMIUM_PRICE_FLOOR ($1000 of 2015), over all 39 years; load_products marks them in ``premium_make``."""
    p = gmy.load_products()
    by = p.groupby("make")
    lux = by.lux.min() == 1
    price = by.apply(lambda g: float(np.average(g.msrp, weights=g.sales)), include_groups=False)
    rule = sorted(m for m in lux.index if lux[m] and price[m] >= gmy.PREMIUM_PRICE_FLOOR)
    assert rule == sorted(gmy.PREMIUM_MAKES)
    np.testing.assert_array_equal(p.premium_make.to_numpy(), p.make.isin(gmy.PREMIUM_MAKES).to_numpy(float))


# ---------------------------------------------------------------------------- --horizontal (H1 groups, H2 factor)


def _horizontal_spec(gmy: Any) -> Any:
    """The fixture of the --horizontal tests: three years (1999 a second-choice year), 200 households, antithetic taste
    draws, the production moment set and weighting of the a_lo 0.03 runs."""
    sp = gmy.GMYSpec((1998, 1999, 2000), households=200)
    sp.antithetic_taste = True
    sp.set_moments("demand_supply_msfd_own")
    sp.set_weighting_mode("joint_cue", ["event_cost"])
    sp.set_cost_shifters("in_cost")
    sp.set_alo_moments("c4c6c")
    return sp


def _snapshot(sp: Any) -> dict[str, Any]:
    lay = sp.base_layout()
    return {"kernel_chars": sp.kernel_chars, "twin_keys": sp.twin_keys, "names": lay.names, "starts": lay.starts(),
            "bounds": lay.bounds(), "units": [s.unit for s in lay.specs], "run_key": sp.paper_run_key(),
            "payload": sp.payload(), "normalisations": sp.normalisations, "n_merged": sp.n_merged,
            "products": sp.products.shape, "draw_blocks": sp.draw_blocks(lay)}


def _assert_same(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], tuple) and a[k] and isinstance(a[k][0], np.ndarray):
            for x, y in zip(a[k], b[k]):
                np.testing.assert_array_equal(x, y)
        elif isinstance(a[k], np.ndarray):
            np.testing.assert_array_equal(a[k], b[k])
        else:
            assert a[k] == b[k], k


def test_horizontal_off_is_the_baseline(gmy: Any) -> None:
    """--horizontal off (the default) is the layout, kernel columns, twins, run key, payload and normalisations of the
    code before the option, and one draw set; switching a mode on and off again restores every one of them."""
    sp = _horizontal_spec(gmy)
    assert sp.horizontal == "off" and sp.horizontal_columns == () and sp.horizontal_specs() == []
    base = _snapshot(sp)
    assert base["kernel_chars"] == gmy.TASTE + gmy.EXTRA_SPREADS
    assert base["twin_keys"] == ("market_ids", "firm_ids", "prices") + gmy.TASTE[1:] + gmy.EXTRA_SPREADS
    assert base["names"][:14] == [f"sigma_{c}" for c in gmy.UNOBS + gmy.EXTRA_SPREADS]
    assert base["names"][14].startswith("pi_") and len(base["names"]) == 29
    assert "horizontal" not in base["run_key"] and "horizontal" not in base["payload"]
    assert not any(n.startswith(("H1", "H2")) for n in base["normalisations"])
    assert base["draw_blocks"] is None
    for mode, k in (("groups", None), ("factor", 2), ("factor", 3)):
        sp.set_horizontal(mode, k)
        assert sp.n_merged == base["n_merged"] and sp.products.shape == base["products"]
        sp.set_horizontal("off")
        _assert_same(base, _snapshot(sp))
    prob = sp.build_problem(1, 0, 4, "all")
    try:
        assert prob.model.draw_blocks is None and prob.model.nu_names == [f"nu{k}" for k in range(14)]
    finally:
        prob.model.close()


def test_horizontal_layouts_and_options(gmy: Any) -> None:
    """H1 adds sigma_regionJP and sigma_premium_make on nu14 and nu15; H2 with K factors adds 6K - K(K - 1) / 2
    loadings lambda_<group>_f<k> on hg_<group> and eta<k>, without the triangular zeros, the anchors bounded below at 0;
    --factor-k only with --horizontal factor; the run key and the payload gain a horizontal entry."""
    import argparse

    sp = _horizontal_spec(gmy)
    key0, norm0 = sp.paper_run_key(), sp.normalisations
    sp.set_horizontal("groups")
    assert sp.kernel_chars == gmy.TASTE + gmy.EXTRA_SPREADS + ("regionJP", "premium_make")
    lay = sp.base_layout()
    assert lay.P == 31 and lay.names[14:16] == ["sigma_regionJP", "sigma_premium_make"]
    for s, c, b in zip(lay.specs[14:16], ("regionJP", "premium_make"), ("nu14", "nu15")):
        assert (s.role, s.column, s.basis, s.start, s.lower, s.upper, s.cap, s.unit, s.free) == (
            "taste", c, b, 0.5, 0.0, gmy.TASTE_CAP, True, 0.1, True)
    assert sp.draw_blocks(lay) == [[f"nu{k}" for k in range(14)], ["nu14", "nu15"]]
    assert sp.paper_run_key() == {**key0, "horizontal": {"mode": "groups"}}
    assert sp.payload()["horizontal"]["columns"] == ["regionJP", "premium_make"]
    assert len(sp.normalisations) == len(norm0) + 1 and [n[:2] for n in sp.normalisations if n not in norm0] == ["H1"]
    for K in (1, 2, 3):
        sp.set_horizontal("factor", K)
        assert sp.kernel_chars[15:] == tuple(f"hg_{g}" for g in gmy.FACTOR_GROUPS)
        new = sp.horizontal_specs()
        assert len(new) == 6 * K - K * (K - 1) // 2 and sp.base_layout().P == 29 + len(new)
        assert {s.basis for s in new} == {f"eta{k + 1}" for k in range(K)}
        names = [s.name for s in new]
        for k, a in enumerate(gmy.FACTOR_ANCHORS[K]):
            assert all(f"lambda_{z}_f{k + 1}" not in names for z in gmy.FACTOR_ANCHORS[K][:k])   # triangular zeros
            assert new[names.index(f"lambda_{a}_f{k + 1}")].lower == 0.0
        assert sum(s.lower == 0.0 for s in new) == K and all(s.lower == -gmy.TASTE_CAP for s in new if s.lower != 0)
        assert all(s.column == "hg_" + s.name[len("lambda_"):-3] and s.unit == 0.1 and s.free for s in new)
        assert sp.paper_run_key() == {**key0, "horizontal": {"mode": "factor", "k": K}}
    sp.set_horizontal("factor")
    new = {s.name: s for s in sp.horizontal_specs()}
    assert sorted(new) == sorted(
        [f"lambda_{g}_f1" for g in gmy.FACTOR_ORDER] + [f"lambda_{g}_f2" for g in gmy.FACTOR_ORDER[1:]])
    assert {n for n, s in new.items() if s.start == 0.5} == {
        "lambda_jp_mass_f1", "lambda_jp_prem_f1", "lambda_us_prem_f2", "lambda_jp_prem_f2", "lambda_eu_prem_f2"}
    assert {n for n, s in new.items() if s.lower == 0.0} == {"lambda_jp_mass_f1", "lambda_eu_prem_f2"}
    assert all(s.start == 0.0 for n, s in new.items() if s.start != 0.5)
    pay = sp.payload()["horizontal"]
    assert pay["normalisation"] == {"order": list(gmy.FACTOR_ORDER), "anchors": ["jp_mass", "eu_prem"],
                                    "zeros": [["jp_mass", 2]]}
    assert [n for n in sp.normalisations if n not in norm0][0].startswith("H2 (--horizontal factor, K = 2)")
    parser = argparse.ArgumentParser()
    sp.add_paper_arguments(parser)
    base = ["--years", "1998", "1999", "2000", "--households", "200"]
    for argv in (["--factor-k", "2"], ["--horizontal", "groups", "--factor-k", "2"]):
        with pytest.raises(ValueError, match="factor-k"):
            sp.configure_paper(parser.parse_args(base + argv))
    sp.configure_paper(parser.parse_args(base + ["--horizontal", "factor", "--factor-k", "3"]))
    assert (sp.horizontal, sp.factor_k) == ("factor", 3)
    sp.configure_paper(parser.parse_args(base))
    assert sp.horizontal == "off" and "horizontal" not in sp.paper_run_key()
    with pytest.raises(ValueError):
        sp.set_horizontal("make")
    with pytest.raises(ValueError):
        sp.set_horizontal("factor", 4)


def test_make_groups_partition_the_products(gmy: Any) -> None:
    """The six hg_<group> columns and the US mass reference partition every product (the sizes of the design's group
    table), regionJP + regionKR = regionASIA, and neither mode's columns split a twin group (63 rows merged)."""
    p = gmy.load_products()
    H = p[[f"hg_{g}" for g in gmy.FACTOR_GROUPS]].to_numpy()
    ref = (p.make_group == gmy.FACTOR_REFERENCE).to_numpy(float)
    np.testing.assert_array_equal(H.sum(axis=1) + ref, np.ones(len(p)))
    assert p.make_group.value_counts().to_dict() == {"us_mass": 3865, "us_prem": 455, "jp_mass": 2590, "jp_prem": 444,
                                                     "kr": 424, "eu_mass": 797, "eu_prem": 1119}
    np.testing.assert_array_equal(p.regionJP + p.regionKR, p.regionASIA)
    np.testing.assert_array_equal(p.hg_jp_mass + p.hg_jp_prem, p.regionJP)
    np.testing.assert_array_equal(p.hg_kr, p.regionKR)
    assert set(p.make[p.premium_make == 1]) - set(p.make[p.hg_us_prem + p.hg_jp_prem + p.hg_eu_prem == 1]) == {"genesis"}
    keys = gmy.TWIN_KEYS + gmy.EXTRA_SPREADS
    n = gmy.merge_twins(p, keys)[1]
    assert n == 63
    assert gmy.merge_twins(p, keys + gmy.HORIZONTAL_SPREADS)[1] == n
    assert gmy.merge_twins(p, keys + tuple(f"hg_{g}" for g in gmy.FACTOR_GROUPS))[1] == n


def _start_g(sp: Any, changes: dict[str, Any] | None = None, warm: tuple[np.ndarray, dict[str, float]] | None = None
             ) -> tuple[np.ndarray, Any]:
    """(g, (per-market taste bases, q, draw names, row-order delta)) at the layout's starts; ``warm`` = (delta, {name:
    theta}) warm-starts every market there, a term the dict lacks at 0 (as ``read_warm_delta``)."""
    prob = sp.build_problem(1, 0, 8, "all", layout_changes=changes)
    try:
        if warm is not None:
            prob.model.warm_from_delta(warm[0], np.array([warm[1].get(n, 0.0) for n in prob.layout.names]))
        ev = prob.evaluate(prob.layout.starts(), need_jacobian=False)
        assert ev.ok, ev.status
        basis = [np.asarray(prob.model.kernel_market(t).taste_basis).copy() for t in range(prob.model.T)]
        return np.asarray(ev.g).copy(), (basis, float(ev.aux["q"]), prob.model.nu_names,
                                         np.asarray(ev.aux["delta"]).copy())
    finally:
        prob.model.close()


def test_horizontal_draws_and_first_evaluations(gmy: Any) -> None:
    """The 14 existing draw columns are bit-identical to the default spec's under both modes and the new columns are
    antithetic pairs; with the new terms at 0 either mode gives the default spec's moments and q (to 1e-8 relative);
    and A and B, warm-started from the default solution as --warm-delta does and moved to their starts by the theta
    path, give the same q (the fixture years have no Korean premium make, genesis, which A's premium spread reaches and
    B's prestige factor does not)."""
    sp = _horizontal_spec(gmy)
    assert "genesis" not in set(sp.products.make)
    g0, (b0, q0, _, d0) = _start_g(sp)
    warm = (d0, dict(zip(sp.layout().names, sp.layout().starts())))
    sp.set_horizontal("groups")
    zero = {n: {"start": 0.0} for n in ("sigma_regionJP", "sigma_premium_make")}
    gA0, (bA, qA0, namesA, _) = _start_g(sp, zero)
    gA, (_, qA, _, _) = _start_g(sp, warm=warm)
    sp.set_horizontal("factor", 2)
    gB0, (bB, qB0, namesB, _) = _start_g(sp, {s.name: {"start": 0.0} for s in sp.horizontal_specs()})
    gB, (_, qB, _, _) = _start_g(sp, warm=warm)
    sp.set_horizontal("off")
    assert namesA[14:] == ["nu14", "nu15"] and namesB[14:] == ["eta1", "eta2"]
    for t in range(len(b0)):
        np.testing.assert_array_equal(bA[t][:, :14], b0[t][:, :14])
        np.testing.assert_array_equal(bB[t][:, :14], b0[t][:, :14])
        newA = bA[t][:, 14:16]
        np.testing.assert_array_equal(newA[1::2], -newA[::2])
        # B's loadings on factor k read A's draw k: the same second Sobol set
        np.testing.assert_array_equal(bB[t][:, 14], newA[:, 0])        # lambda_jp_mass_f1 on eta1
        np.testing.assert_array_equal(bB[t][:, 20], newA[:, 1])        # lambda_eu_prem_f2 on eta2
    # cold inversions from the same theta: the moments agree to the inversion tolerance (1e-9 in delta)
    for g, q in ((gA0, qA0), (gB0, qB0)):
        assert abs(q / q0 - 1) < 1e-8 and np.max(np.abs(g - g0)) < 1e-7 * np.max(np.abs(g0))
    # A and B solve different kernel columns, so their inversions stop at different points within that tolerance
    assert abs(qB / qA - 1) < 1e-8 and np.max(np.abs(gB - gA)) < 1e-7 * np.max(np.abs(gA))
    assert abs(qA / q0 - 1) > 1e-6   # the new terms do move the fit


def test_horizontal_warm_start_from_a_stage_without_the_new_terms(gmy: Any, tmp_path: Any) -> None:
    """--warm-delta from a default-layout stage: the new terms read as 0 at the stage's theta (every other parameter
    as stored), and the kernel's theta path takes every market from that point to the new layout's starts."""
    from nfp_harness.checkpoint import RunDirectory

    sp = _horizontal_spec(gmy)
    prob = sp.build_problem(1, 0, 8, "all")
    theta = prob.layout.starts()
    try:
        ev = prob.evaluate(theta, need_jacobian=False)
        assert ev.ok
        prob.commit(theta)
        rd = RunDirectory(tmp_path, "gmy_pcm", "0" * 64, "1" * 64, options={})
        rd.save_stage("cue", {"theta": theta, "q": float(ev.aux["q"]), "W": np.eye(2),
                              "problem_state": prob.state_dict()})
        (rd.path / "history.csv").write_text("iteration," + ",".join(f"theta_{n}" for n in prob.layout.names) + "\n")
        names0 = list(prob.layout.names)
    finally:
        prob.model.close()
    for mode, k in (("groups", None), ("factor", 2)):
        sp.set_horizontal(mode, k)
        sp.warm_delta = str(rd.path / "stages" / "cue.npz")
        delta_w, theta_w = sp.read_warm_delta()
        assert theta_w is not None
        lay = sp.layout()
        new = [s.name for s in sp.horizontal_specs()]
        for n, v in zip(lay.names, theta_w):
            assert v == (0.0 if n in new else theta[names0.index(n)]), n
        np.testing.assert_allclose(delta_w, ev.aux["delta"])
        pr = sp.build_problem(1, 0, 8, "all")
        try:
            e2 = pr.evaluate(pr.layout.starts(), need_jacobian=False)
            assert e2.ok and all(pm["stages"].startswith("warm") for pm in e2.aux["per_market"]), \
                [pm["stages"] for pm in e2.aux["per_market"]]
        finally:
            pr.model.close()
    sp.warm_delta = None
    sp.set_horizontal("off")


#: corr(first, second) of the make-group dummies in GMY's second-choice data (HORIZONTAL_DESIGN section 1, raw products)
GROUP_SC_DATA = {"regionJP": (0.415, 0.372, 0.411, 0.349), "regionKR": (0.022, 0.156, 0.256, 0.210),
                 "german_make": (0.124, 0.254, 0.339, 0.370), "premium_make": (0.439, 0.493, 0.497, 0.540)}


def test_group_second_choice_diagnostic(gmy: Any) -> None:
    """The post diagnostic's data side reproduces the make-group correlations of GMY's second-choice data (on the merged
    products, within 0.01 of the raw-product table) with flows that are probabilities; given a model it returns finite
    model values at that point."""
    sp = gmy.GMYSpec(gmy.SECOND_CHOICE_YEARS, households=200)
    tab = sp.group_second_choices()
    assert sorted(tab) == list(gmy.SECOND_CHOICE_YEARS)
    for c, want in GROUP_SC_DATA.items():
        np.testing.assert_allclose([tab[y]["data"]["corr"][c] for y in gmy.SECOND_CHOICE_YEARS], want, atol=0.01)
    for y, r in tab.items():
        F = np.asarray(r["data"]["flows"])
        assert F.shape == (7, 7) and r["groups"] == list(gmy.MAKE_GROUPS)
        np.testing.assert_allclose(np.nansum(F, axis=1)[~np.isnan(F).all(axis=1)], 1.0)
        assert r["data"]["same_group"] > r["data"]["same_group_independent"] > 0
        assert "pcm" not in r
    fx = _horizontal_spec(gmy)
    fx.set_horizontal("groups")
    prob = fx.build_problem(1, 0, 8, "all")
    try:
        theta = prob.layout.starts()
        ev = prob.evaluate(theta, need_jacobian=False)
        assert ev.ok
        tab = fx.group_second_choices(prob.model, theta, np.asarray(ev.aux["delta"]))
        assert list(tab) == [1999]
        m = tab[1999]["pcm"]
        assert all(np.isfinite(v) for v in m["corr"].values()) and 0 < m["same_group"] <= 1
        assert np.isfinite(np.asarray(m["flows"])[:, :]).any()
    finally:
        prob.model.close()
    fx.set_horizontal("off")
