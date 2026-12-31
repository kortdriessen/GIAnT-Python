"""Tests of the local-background seeding (peak_method="local_background")."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from giant_python.extraction.raster import background_seeds as bs
from giant_python.extraction.raster import precision_map as pm
from giant_python.models.params import SiloParams

from .test_precision_map import _table

SHAPE = (60, 80)
MINUTES = 10
CUT = 6.0
DISCARD = [np.zeros(4800, bool) for _ in range(MINUTES)]  # one minute per trial at 80 Hz


def _strengths(rng: np.random.Generator, n: int, source_like: float) -> np.ndarray:
    """Draw strengths: this share like a source's own, the others like the background's.

    Returns
    -------
    ndarray of shape (n,)
        The strengths.
    """
    edges = np.r_[bs.STRENGTH_EDGES[:-1], 8.0] * CUT
    sd = bs.SCALES["sd"]
    out = np.zeros(n)
    own = rng.random(n) < source_like
    for m, p in ((own, sd.sources), (~own, sd.background)):
        k = rng.choice(len(p), m.sum(), p=np.array(p) / sum(p))
        out[m] = rng.uniform(edges[k], edges[k + 1])
    return out


def _events(
    rng: np.random.Generator, sources: list, rate: np.ndarray | float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Draw sources (row, col, events) over a background rate (events / px² / min).

    Returns
    -------
    pos, u : ndarray
        The events' places and strengths.
    """
    rate = np.broadcast_to(np.asarray(rate, float), SHAPE)
    n = rng.poisson(rate * MINUTES)
    row, col = np.repeat(np.indices(SHAPE).reshape(2, -1), n.ravel(), axis=1)
    pos = [np.stack([row, col], 1) + rng.uniform(-0.5, 0.5, (row.size, 2))]
    u = [_strengths(rng, row.size, 0.0)]
    for y, x, count in sources:
        k = rng.poisson(count)
        s = _strengths(rng, k, bs.SOURCE_LIKE)
        sd = np.sqrt(bs.CORE_SD_PX**2 + pm.event_variance(s))[:, None]
        pos.append(np.array([y, x]) + sd * rng.standard_normal((k, 2)))
        u.append(s)
    return np.vstack(pos), np.concatenate(u)


def _seed(pos: np.ndarray, u: np.ndarray, soma: np.ndarray | None = None, **kw: object) -> tuple:
    """Seed events that every trial imaged everywhere.

    Returns
    -------
    seeds : ndarray of shape (n, 2)
        The seeds' places.
    info : dict
        The seeding's numbers.
    """
    info: dict = {}
    table = _table(pos, u, np.arange(len(u)) % MINUTES)
    seeds = bs.background_seeds(
        table,
        CUT,
        np.zeros((MINUTES, *SHAPE)),
        np.arange(MINUTES),
        DISCARD,
        80.0,
        np.zeros(SHAPE),
        soma,
        info=info,
        **kw,
    )
    return seeds[:, 1:3], info


def _band(rate: float, row: float = 30.0, sd: float = 1.0) -> np.ndarray:
    """Return a horizontal glowing dendrite on a dark field.

    Returns
    -------
    ndarray of SHAPE
        Events / px² / min.
    """
    y = np.arange(SHAPE[0])[:, None]
    return 0.02 + rate * np.exp(-0.5 * ((y - row) / sd) ** 2) * np.ones((1, SHAPE[1]))


@pytest.mark.parametrize("scale", bs.SCALES)
def test_strength_shares_are_distributions(scale: str) -> None:
    """The two strength tables have one share per bin and sum to one."""
    for p in (bs.SCALES[scale].background, bs.SCALES[scale].sources):
        assert len(p) == len(bs.STRENGTH_EDGES) - 1
        assert sum(p) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("scale", bs.SCALES)
def test_the_capped_strengths_of_a_source_sum_to_one(scale: str) -> None:
    """The cap takes no events from a source's expected count."""
    background = np.array(bs.SCALES[scale].background)
    shares = background / background.sum()
    ratio = bs.strength_ratios(scale)
    assert shares @ ratio == pytest.approx(1.0)
    assert shares @ (1 + bs.SOURCE_LIKE * (ratio - 1)) == pytest.approx(1.0)
    free = np.array(bs.SCALES[scale].sources) / background
    # rescaled by what the cap takes from the strongest events
    assert ratio.max() < min(1.5 * bs.MAX_RATIO, free.max())
    assert (np.diff(ratio) >= 0).all()


def test_render_is_close_to_the_events_own_gaussians() -> None:
    """The map by classes of variance agrees with one Gaussian per event."""
    rng = np.random.default_rng(0)
    pos, u = _events(rng, [(20, 20, 80), (40.3, 50.7, 40)])
    n = len(u)
    coverage = np.ones((1, *SHAPE), bool)
    exact = pm.precision_map(SHAPE, pos, u, np.zeros(n, int), coverage, np.ones(1), np.array([0]))
    quick = bs.render(SHAPE, pos, pm.event_variance(u))
    assert quick.sum() * pm.GRID_STEP**2 == pytest.approx(n, rel=0.02)
    peak = exact > 0.3 * exact.max()
    assert quick[peak] == pytest.approx(exact[peak], rel=0.04)


def test_events_outside_the_image_do_not_count() -> None:
    """Many events beyond the edge neither make a seed there nor hide the one beside them."""
    rng = np.random.default_rng(2)
    pos, u = _events(rng, [(2.0, 40.0, 40)])
    beyond = np.column_stack([rng.uniform(-3, -0.6, 2000), rng.uniform(20, 60, 2000)])
    alone = _seed(pos, u)
    both = _seed(np.vstack([pos, beyond]), np.r_[u, _strengths(rng, 2000, 0.0)])
    assert len(alone[0]) == 1 and np.array_equal(alone[0], both[0])
    assert alone[1]["events"] == both[1]["events"] == len(u)
    empty = _seed(beyond, np.full(2000, 9.0))
    assert len(empty[0]) == 0 and empty[1]["events"] == 0


def test_no_seed_on_background_alone() -> None:
    """Neither an even background nor a glowing dendrite is a source, but for 1 field in 20."""
    n = weak = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        for rate in (0.02, 0.5, _band(1.5)):
            events = _events(rng, [], rate)
            n += len(_seed(*events, weak_rate=math.inf)[0])
            weak += _seed(*events)[1]["weak_added"]
    assert n <= 1
    # the separate weak sources: 8 in 100 fields with the glowing dendrite, 1 in 400 of the others
    assert weak <= 1


def test_sources_are_found_where_they_are() -> None:
    """Sources in dark tissue are found, a pair 1.75 px apart as two."""
    rng = np.random.default_rng(1)
    truth = [(15, 15, 25), (20, 60, 200), (45, 40, 100), (45, 41.75, 100)]
    seeds, info = _seed(*_events(rng, truth))
    assert len(seeds) == len(truth)
    assert cKDTree(seeds).query([t[:2] for t in truth])[0].max() < 0.4
    assert info["kept"] == info["seeds"] == 4 and sum(info["found"]) >= 4


def test_a_source_must_exceed_its_own_dendrite() -> None:
    """The same dim source counts in dark tissue and not on a dendrite that glows as much."""
    dim, bright = 30, 200
    found = np.zeros(3)
    for seed in range(4):
        rng = np.random.default_rng(seed)
        sources = [(30, 20, dim), (10, 20, dim), (30, 60, bright)]
        seeds = _seed(*_events(rng, sources, _band(8.0)))[0]
        d = cKDTree(seeds).query([s[:2] for s in sources])[0]
        found += d < 1
    on_dendrite, in_the_dark, bright_on_dendrite = found
    assert on_dendrite <= 1
    assert in_the_dark == 4
    assert bright_on_dendrite == 4


def _model(
    rng: np.random.Generator, minutes: float, rate: float, source_like: float
) -> bs.EventModel:
    """Return the model of a place with ``rate`` more events / min than its even background.

    Returns
    -------
    EventModel
        The events of ``minutes``, before any search. At the place, this share of them has a
        source's strengths.
    """
    pos, u = _events(rng, [(30, 40, rate * minutes)], 0.2 * minutes / MINUTES)
    near = np.hypot(*(pos - [30, 40]).T) < 1
    u[near] = _strengths(rng, near.sum(), source_like)
    return bs.EventModel(pos, u, CUT, np.full(SHAPE, float(minutes)), np.ones(SHAPE, bool))


def test_long_recordings_do_not_make_weak_places_into_sources() -> None:
    """One more event per minute is significant in a long recording, and still not a source."""
    place = np.array([[30.0, 40.0]])
    for seed in range(3):
        model = _model(np.random.default_rng(seed), 200, 1.0, 0.0)
        assert model.gains(place)[0][0] > 6
        assert model.gains(place, min_rate=2.0)[0][0] < 1
        model.search()
        assert cKDTree(model.centres).query(place[0])[0] < 0.5
        model.keep(2.0)
        assert len(model.centres) == 0


def test_rare_strong_events_are_a_source() -> None:
    """The same rate is a source when its events are stronger than the background's."""
    for seed in range(4):
        model = _model(np.random.default_rng(seed), 40, 1.0, 1.0)
        model.search()
        model.keep(2.0)
        assert len(model.centres) == 1
        assert model.centres[0] == pytest.approx([30, 40], abs=0.4)


def test_a_denser_background_takes_from_the_gain() -> None:
    """The gain falls with the rate that the background may add, until that has its best rate."""
    model = _model(np.random.default_rng(5), 10, 6.0, bs.SOURCE_LIKE)
    place = np.array([[30.0, 40.0]])
    gain = [model.gains(place, min_rate=r)[0][0] for r in (0.0, 1.0, 2.0, 50.0, 100.0)]
    assert gain[0] > gain[1] + 1 > gain[2] + 2
    assert gain[2] > gain[3] == gain[4]


def test_strong_events_are_better_evidence() -> None:
    """The same places are a source with a source's strengths and none with the background's."""
    rng = np.random.default_rng(4)
    pos, u = _events(rng, [(30, 40, 12)], 0.05)
    near = np.hypot(*(pos - [30, 40]).T) < 2
    weak = np.where(near, CUT * 1.02, u)
    gain = []
    for s in (u, weak):
        model = bs.EventModel(pos, s, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
        gain.append(model.gains(np.array([[30.0, 40.0]]))[0][0])
    assert gain[0] > gain[1] + 5


def test_the_gain_is_the_likelihood_ratio() -> None:
    """Over the background as it is, a place gains its best source's log-likelihood ratio."""
    rng = np.random.default_rng(5)
    pos, u = _events(rng, [(30, 40, 30)], 0.1)
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    place = np.array([[30.0, 40.0]])
    gain, count = model.gains(place)
    d2 = ((pos - place) ** 2).sum(1)
    near = d2 < bs.GAIN_RADIUS_PX**2
    f = bs.profile_density(d2, model.var, bs.PROFILE) * model._ratio / model._total
    v = model._variances
    # the share of a source's events inside the radius, by integration
    r = np.arange(0.005, bs.GAIN_RADIUS_PX, 0.01)
    inside = np.mean([
        (bs.profile_density(r**2, np.full(len(r), q), bs.PROFILE) * 2 * np.pi * r).sum() * 0.01
        for q in v
    ])
    n = np.arange(0.5, 80, 0.05)
    best = np.array([np.log1p(k * f[near]).sum() - k * inside for k in n])
    assert gain[0] == pytest.approx(best.max(), abs=0.01)
    assert count[0] == pytest.approx(n[best.argmax()], abs=0.1)


def test_a_lower_rate_finds_more() -> None:
    """The one setting trades weak sources against false ones."""
    rng = np.random.default_rng(6)
    pos, u = _events(rng, [(y, x, 25) for y in range(8, 56, 8) for x in range(8, 76, 8)], 0.05)
    n = [_seed(pos, u, min_rate=r)[1]["kept"] for r in (0.5, 2.0, 4.0)]
    assert n[0] > n[1] > n[2]


def _narrow(rng: np.random.Generator, spot: tuple, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Record 40 kept and ``spot[2]`` narrow maxima at a spot, in tissue of ``noise`` narrow ones.

    Returns
    -------
    pos : ndarray of shape (n, 2)
        The maxima.
    narrow : ndarray of bool
        Which of them the censor removed as narrow.
    """
    y, x, k = spot
    n = rng.poisson(noise * SHAPE[0] * SHAPE[1])
    pos = np.vstack([
        [y, x] + rng.normal(0, 0.4, (40 + k, 2)),
        rng.uniform(-0.5, np.array(SHAPE) - 0.5, (n, 2)),
    ])
    return pos, np.arange(len(pos)) >= 40


def test_a_source_in_noisy_tissue_is_not_noise() -> None:
    """The narrow maxima that the surroundings have too do not count against a seed."""
    rng = np.random.default_rng(3)
    exposure = np.full(SHAPE, 10.0)
    seed = np.array([[30.0, 40.0]])
    shares = []
    for extra, noise in ((0, 8.0), (90, 0.5), (0, 0.0)):
        pos, narrow = _narrow(rng, (30, 40, extra), noise)
        table = _table(pos, np.full(len(pos), 9.0), np.arange(len(pos)) % MINUTES)
        table["censored"] = np.where(narrow, 1, 0)
        stats = pm.seed_event_stats(seed, table, np.arange(MINUTES), CUT)
        share = bs.narrow_excess(seed, table, np.arange(MINUTES), CUT, exposure)
        shares.append((stats["narrow_share"][0], share[0]))
    (all_noisy, noisy), (_, sharp), (_, clean) = shares
    assert all_noisy > 0.6 and noisy < 0.4
    assert sharp == pytest.approx(90 / 130, abs=0.1)
    assert clean == 0
    assert bs.narrow_excess(np.zeros((0, 2)), table, np.arange(MINUTES), CUT, exposure).size == 0


def test_narrow_maxima_outside_the_image_do_not_count() -> None:
    """A source at the edge is judged by the maxima in the image only."""
    rng = np.random.default_rng(4)
    exposure, seed = np.full(SHAPE, 10.0), np.array([[0.2, 40.0]])
    pos, narrow = _narrow(rng, (0.6, 40, 0), 0.0)
    beyond = np.column_stack([rng.uniform(-1.3, -0.51, 200), rng.uniform(39, 41, 200)])
    shares = []
    for more in (np.zeros((0, 2)), beyond):
        p, noise = np.vstack([pos, more]), np.r_[narrow, np.ones(len(more), bool)]
        table = _table(p, np.full(len(p), 9.0), np.arange(len(p)) % MINUTES)
        table["censored"] = np.where(noise, 1, 0)
        shares.append(bs.narrow_excess(seed, table, np.arange(MINUTES), CUT, exposure)[0])
    assert shares == [0, 0]


def test_no_seed_in_the_soma_or_outside_the_image() -> None:
    """Seeds need an imaged pixel outside the soma; too narrow ones are removed."""
    rng = np.random.default_rng(7)
    pos, u = _events(rng, [(20, 20, 80), (40, 60, 80)])
    soma = np.zeros(SHAPE, bool)
    soma[10:30, 10:30] = True
    seeds, _ = _seed(pos, u, soma=soma)
    assert len(seeds) == 1 and seeds[0] == pytest.approx([40, 60], abs=0.4)
    empty, info = _seed(np.zeros((0, 2)), np.zeros(0))
    assert empty.shape == (0, 2) and info["seeds"] == 0


def test_a_place_in_the_soma_gives_way_to_one_beside_it() -> None:
    """Of two close places the better stays, but one where a source may lie before any other."""
    placeable = np.ones(SHAPE, bool)
    placeable[:, :40] = False
    pos, u = _events(np.random.default_rng(3), [])
    places, gains = np.array([[30.0, 39.2], [30.0, 40.2], [30.0, 50.0]]), np.array([50.0, 9, 4])
    kept = []
    for where in (placeable, np.ones(SHAPE, bool)):
        model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), where)
        kept.append(model._merge(places, gains).tolist())
    assert kept == [[1, 2], [0, 2]]


def test_a_source_at_the_edge_of_the_image_is_found() -> None:
    """The map peaks outside the common image when fewer trials imaged there."""
    rng = np.random.default_rng(8)
    pos, u = _events(rng, [(19.7, 40.0, 150)], 0.0)
    trial = np.arange(len(u)) % MINUTES
    act = np.zeros((MINUTES, *SHAPE))
    act[1:, :20] = np.nan  # the rows above 20 were imaged by one trial only
    keep = (pos[:, 0] > 19.5) | (trial == 0)
    act_im = np.zeros(SHAPE)
    act_im[:20] = np.nan
    table = _table(pos[keep], u[keep], trial[keep])
    args = (CUT, act, np.arange(MINUTES), DISCARD, 80.0, act_im, None)
    seeds = bs.background_seeds(table, *args)
    assert len(seeds) == 1 and seeds[0, 1:3] == pytest.approx([19.8, 40.0], abs=0.4)


def test_seeds_need_the_trials_discarded_frames() -> None:
    """A combined trial without its discarded frames is refused, as for the precision map."""
    table = _table(np.zeros((1, 2)), 10.0, 0)
    with pytest.raises(ValueError, match="discarded frames"):
        bs.background_seeds(
            table, CUT, np.zeros((1, 5, 5)), np.array([0]), [None], 80.0, np.zeros((5, 5)), None
        )


def test_plan_seeds_from_the_local_background() -> None:
    """Through plan_path, events recorded at one place give one seed, and the plan says how."""
    from giant_python.extraction.raster.censor_recording import pooled_thresholds
    from giant_python.extraction.raster.localization import RasterLocalizationParams
    from giant_python.extraction.raster.plan import PlanParams, plan_path

    from .test_censor_recording import _events as record
    from .test_raster_plan import SHIFTS, SOURCES, _synthetic_trials

    trials = _synthetic_trials()
    p = RasterLocalizationParams(censor="both", censor_scope="recording")
    rng = np.random.default_rng(4)
    records = []
    for shift in SHIFTS:
        at = SOURCES[2] + shift + rng.normal(0, 0.2, (40, 2))
        m = rng.normal(1.40, 0.04, 40)
        rec = record(at[:, 0], at[:, 1], 12.0, m, m - 0.02)
        rec["weight"] = np.full(trials[0].act_im.shape, 0.01, np.float32)
        records.append(rec)
    censor = dict(records=records, pooled=pooled_thresholds(records, p), params=p)
    params = PlanParams(peak_method="local_background")
    details: dict = {}
    plan = plan_path(trials, params=params, censor=censor, details=details)
    assert (
        details["seed_info"]["seeds"] == 1 and details["seed_info"]["min_rate"] == bs.SEED_MIN_RATE
    )
    table = details["censor"]
    at = [np.mean(table["cons_row"]), np.mean(table["cons_col"])]
    assert plan.seeds[0, 1:3] == pytest.approx(at, abs=0.3)
    with pytest.raises(ValueError, match="recording-scope censor"):
        plan_path(trials, params=params)


def test_plan_files_keep_only_the_settings_their_seeding_used() -> None:
    """A plan records seed_min_rate with this method only, and reads back with it."""
    import json
    from dataclasses import asdict

    from giant_python.extraction.raster import plan as pl

    for method, has, lacks in (
        ("local_background", "seed_min_rate", "seed_threshold"),
        ("precision_map", "seed_threshold", "seed_min_rate"),
    ):
        params = pl._used_params(pl.PlanParams(peak_method=method, seed_max_narrow_share=0.4))
        assert has in params and lacks not in params
        assert params["seed_max_narrow_share"] == 0.4
        back = pl.PlanParams(**pl._saved_params(json.dumps(params)))
        assert asdict(back) == asdict(pl.PlanParams(peak_method=method, seed_max_narrow_share=0.4))


def test_the_rate_reaches_the_plan_and_its_hash() -> None:
    """seed_min_rate is a setting of the plan stage, of this seeding only."""
    from types import SimpleNamespace

    from giant_python.pipeline.silo import check_plan_seeding

    p = SiloParams(baseline_source="network")
    assert p.peak_method == "local_background"
    pmap = SiloParams(baseline_source="network", peak_method="precision_map")
    assert p.seed_min_rate == bs.SEED_MIN_RATE == p.plan_params().seed_min_rate
    plan = p.stage_settings("plan")
    assert plan["seed_min_rate"] == 2.0 and plan["seed_max_narrow_share"] == 0.5
    assert "seed_threshold" not in plan
    assert "seed_min_rate" not in pmap.stage_settings("plan")
    other = replace(p, seed_min_rate=7)
    assert other.stage_settings("plan") != plan
    assert other.stage_settings("localize") == p.stage_settings("localize")
    assert p.to_matlab(2, 80.0)["seedMinRate"] == 2.0
    assert "seedMinRate" not in pmap.to_matlab(2, 80.0)
    assert p.evidence_judge_below is None
    saved = SimpleNamespace(params=p.plan_params())
    check_plan_seeding("plan", saved, p)
    check_plan_seeding("plan", saved, replace(p, seed_threshold=2.0))  # not used
    with pytest.raises(ValueError, match="seed_min_rate=2"):
        check_plan_seeding("plan", saved, other)
    for bad in (-1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="seed_min_rate"):
            replace(p, seed_min_rate=bad)
    with pytest.raises(ValueError, match="recording-scope"):
        SiloParams(peak_method="local_background")


def test_a_weak_source_apart_is_added_to_the_seeds_of_the_higher_rate() -> None:
    """A source of 2 events per minute that seed_min_rate misses is added; its seeds all stay."""
    strong, alone = (20.0, 20.0), (40.0, 55.0)
    pos, u = _events(np.random.default_rng(0), [(*strong, 150), (*alone, 20)], 0.1)
    off, _ = _seed(pos, u, weak_rate=math.inf)
    same, info = _seed(pos, u, weak_rate=bs.SEED_MIN_RATE)
    assert np.array_equal(off, same) and info["weak_added"] == 0
    on, info = _seed(pos, u)
    assert info["weak_rate"] == bs.SEED_WEAK_RATE == 1.0
    assert info["weak_added"] == len(on) - len(off) == 1 and info["seeds"] == len(on)
    assert cKDTree(on).query(off)[0].max() == 0
    near = cKDTree(on).query([strong, alone])[0]
    assert (near < 0.8).all() and cKDTree(off).query(alone)[0] > 5


def test_separate_weak_needs_distance_and_its_own_spot() -> None:
    """A weak source is refused when it is close, or when the map does not fall before the seed."""
    rng = np.random.default_rng(5)

    def spot(y: float, x: float, n: int, sd: float = 0.4) -> np.ndarray:
        return np.array([y, x]) + sd * rng.standard_normal((n, 2))

    seed = np.array([[20.0, 20.0]])
    pos = np.vstack([spot(20, 20, 300), spot(20, 25, 40), spot(40, 40, 40), spot(40, 42.2, 30)])
    weak = np.array([[20.0, 20.0], [20.0, 25.0], [20.0, 22.0], [40.0, 42.2], [40.0, 40.0]])
    got = bs.separate_weak(seed, weak, pos, SHAPE)
    # the seed itself, the place 2 px from it, and the lower of two weak ones 2.2 px apart are not
    assert sorted(map(tuple, got)) == [(20.0, 25.0), (40.0, 40.0)]
    # events all the way between the two: a shoulder, no spot of its own
    bridge = np.column_stack([20 + 0.4 * rng.standard_normal(600), rng.uniform(20, 25, 600)])
    got = bs.separate_weak(seed, weak[1:2], np.vstack([pos, bridge]), SHAPE)
    assert len(got) == 0
    assert bs.separate_weak(seed, np.zeros((0, 2)), pos, SHAPE).shape == (0, 2)
    assert len(bs.separate_weak(np.zeros((0, 2)), weak[-1:], pos, SHAPE)) == 1


def test_the_weak_rate_reaches_the_plan_and_older_plans_have_none() -> None:
    """seed_weak_rate counts in the plan's hash only where it adds seeds."""
    import json
    from types import SimpleNamespace

    from giant_python.extraction.raster import plan as pl
    from giant_python.pipeline.silo import check_plan_seeding

    p = SiloParams(baseline_source="network")
    assert p.seed_weak_rate == bs.SEED_WEAK_RATE == p.plan_params().seed_weak_rate
    assert p.stage_settings("plan")["seed_weak_rate"] == 1.0
    assert p.to_matlab(2, 80.0)["seedWeakRate"] == 1.0
    pmap = SiloParams(baseline_source="network", peak_method="precision_map")
    assert "seed_weak_rate" not in pmap.stage_settings("plan")
    offs = [replace(p, seed_weak_rate=r) for r in (2.0, 5.0, math.inf)]
    for off in offs:  # Allen's seeding, and the hash of the plans made with it
        assert "seed_weak_rate" not in off.stage_settings("plan")
        assert off.stage_settings("localize") == p.stage_settings("localize")
    saved = pl._used_params(p.plan_params())
    assert saved["seed_weak_rate"] == 1.0
    del saved["seed_weak_rate"]  # as in a plan file of before
    before = pl.PlanParams(**pl._saved_params(json.dumps(saved)))
    assert before.seed_weak_rate == math.inf
    for off in offs:
        check_plan_seeding("plan", SimpleNamespace(params=before), off)
    with pytest.raises(ValueError, match="seed_weak_rate=Infinity"):
        check_plan_seeding("plan", SimpleNamespace(params=before), p)
    with pytest.raises(ValueError, match="seed_weak_rate=1.0"):
        check_plan_seeding("plan", SimpleNamespace(params=p.plan_params()), offs[0])
    for bad in (-1.0, math.nan, True):
        with pytest.raises(ValueError, match="seed_weak_rate"):
            replace(p, seed_weak_rate=bad)
        with pytest.raises(ValueError, match="seed_weak_rate"):
            pl.PlanParams(seed_weak_rate=bad)


def test_one_long_source_is_not_two(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source 3.5 px long is one, although it looks like two; two sources 2 px apart are two."""
    long, two = [], []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        long.append(_events(rng, [(30.0, x, 60) for x in np.linspace(38.25, 41.75, 13)]))
        two.append(_events(rng, [(30.0, 39.0, 110), (30.0, 41.0, 110)]))
    assert [len(_seed(*x)[0]) for x in long] == [1, 1, 1, 1]
    assert [len(_seed(*x)[0]) for x in two] == [2, 2, 2, 2]
    monkeypatch.setattr(bs, "PAIR_PX", 0.0)
    assert sum(len(_seed(*x)[0]) for x in long) > 5


def test_joining_moves_the_source_to_the_middle() -> None:
    """The one source that replaces a pair lies between them and has their events."""
    rng = np.random.default_rng(2)
    pos = np.array([30.0, 40.0]) + rng.normal(0, [0.2, 0.7], (150, 2))
    field, weak = _events(rng, [])
    u = np.r_[_strengths(rng, 150, bs.SOURCE_LIKE), weak]
    model = bs.EventModel(
        np.vstack([pos, field]), u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool)
    )
    model.centres = model._found = np.array([[30.0, 39.2], [30.0, 40.8]])
    model.counts = np.array([75.0, 75.0])
    model.fit()
    assert model.join() and model.joined == 1
    assert model.centres == pytest.approx(np.array([[30.0, 40.0]]), abs=0.15)
    assert model.counts[0] == pytest.approx(150, rel=0.15)
    assert not model.join()


def test_joining_looks_at_every_close_pair() -> None:
    """A split beside a third source is joined although its halves are not nearest neighbours."""
    rng = np.random.default_rng(1)
    long = [(30.0, x, 60) for x in np.linspace(41.85, 45.35, 13)]
    pos, u = _events(rng, [(30.0, 41.0, 600), *long])
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    model.centres = np.array([[30.0, 41.0], [30.0, 42.5], [30.0, 44.7]])
    model._found = model.centres.copy()
    model.counts = np.array([600.0, 390.0, 390.0])
    model.fit()
    beside, halves = np.diff(model.centres[:, 1])
    assert beside < halves < bs.PAIR_PX
    assert model.join() and len(model.centres) == 2
    assert model.centres[:, 1] == pytest.approx([41.2, 44.1], abs=0.3)


def test_the_fit_ends_with_the_intensity_of_its_centres() -> None:
    """After a short fit that moved the sources, each event has the terms of those near it now."""
    rng = np.random.default_rng(4)
    pos, u = _events(rng, [(30.0, 40.0, 200)], 0.5)
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    model.centres = model._found = np.array([[30.4, 40.2]])
    model.counts = np.array([200.0])
    model.fit(bs.REFIT_ITERATIONS)
    near = np.hypot(*(pos - model.centres[0]).T) < bs.FIT_RADIUS_PX
    alone = model._background_at_events()[0]
    assert (model._total[near] > alone[near]).all()
    assert (model._total[~near] == alone[~near]).all()


def test_a_pair_is_taken_out_only_where_the_fit_counted_it() -> None:
    """Without two sources, what is left at the events is the background, not less."""
    rng = np.random.default_rng(4)
    pos, u = _events(rng, [(30.0, 40.0, 400), (30.0, 42.0, 400)], 0.5)
    model = bs.EventModel(pos, u, CUT, np.full(SHAPE, 10.0), np.ones(SHAPE, bool))
    model.centres = np.array([[30.0, 40.0], [30.0, 42.0]])
    model._found = model.centres.copy()
    model.counts = np.array([400.0, 400.0])
    model.fit()
    e, rest = model._without(np.array([0, 1]))
    apart = np.hypot(*(pos[e, None] - model.centres[None]).transpose(2, 0, 1))
    assert (apart.max(1) > bs.FIT_RADIUS_PX).sum() > 20  # near one of the two only
    alone = np.maximum(model._background_at_events()[0][e], 0.02 * model._total[e])
    assert rest == pytest.approx(alone, rel=1e-9)


def test_the_background_follows_the_imaging_time() -> None:
    """Where fewer trials imaged a part, its events are fewer and its rates the same."""
    rng = np.random.default_rng(9)
    minutes = np.full(SHAPE, 10.0)
    minutes[:, :40] = 1.0
    n = rng.poisson(3.0 * minutes)
    row, col = np.repeat(np.indices(SHAPE).reshape(2, -1), n.ravel(), axis=1)
    pos = np.stack([row, col], 1) + rng.uniform(-0.5, 0.5, (row.size, 2))
    model = bs.EventModel(pos, _strengths(rng, len(pos), 0.0), CUT, minutes, np.ones(SHAPE, bool))
    inner = np.zeros(SHAPE, bool)
    inner[6:-6, 6:-6] = True
    border = inner & (np.abs(np.arange(SHAPE[1]) - 39.5) < 4)
    # the densest of eight lines, so above the rate everywhere, and not more at the border
    assert model.background[border].mean() < 1.25 * model.background[inner].mean()
    assert model.background[border].max() < 8
    fine = np.repeat(np.repeat(border, pm.GRID, 0), pm.GRID, 1)
    assert model.map[fine].mean() == pytest.approx(3.0, rel=0.1)
    model.search()
    model.keep(bs.SEED_MIN_RATE)
    assert len(model.centres) == 0
