import numpy as np
import pandas as pd
import pytest

from analysis import cluster_error, metrics
from field import reconcile
from labels import answers
from sampling import BLOCKS, draw, standardize, targets


def roads():
    return pd.DataFrame(
        dict(
            road=["primary"] * 3 + ["secondary"],
            segment_id=range(4),
            osm_id=range(4),
            lat=[1.0] * 4,
            lon=[2.0] * 4,
        )
    )


def test_missing():
    grid = targets(roads(), ["am"])
    obs = pd.DataFrame(
        dict(road=["primary"] * 3, slot=["am"] * 3, site=[0, 0, 1], y=[1.0, 1.0, 0.0])
    )
    _, s = standardize(obs, grid)
    assert s["supported_mass"] == 0.75
    assert s["supported_rate"] == 0.5
    assert np.isnan(s["standardized"])
    assert s["missing_zero"] == 0.375 and s["missing_one"] == 0.625
    obs.loc[0, "y"] = 3
    with pytest.raises(ValueError):
        standardize(obs, grid)


def test_draw():
    p = draw(roads(), "Mumbai", 1, 11)
    assert p.equals(draw(roads(), "Mumbai", 1, 11))
    assert p.id.nunique() == 6
    assert p.groupby("slot").size().to_dict() == dict.fromkeys(BLOCKS, 2)
    assert p.loc[p.road == "primary", "pi"].eq(1 / 3).all()
    with pytest.raises(ValueError):
        draw(roads(), "Mumbai", 2, 11)


def test_capture():
    p = draw(roads(), "Mumbai", 1, 11)
    obs = p[["id", "heading"]].assign(
        hour=p.slot.str[:2].astype(int), image=None, y=p.road.eq("primary").astype(int)
    )
    d, g = reconcile(p, obs, roads())
    assert standardize(d, g)[1]["standardized"] == pytest.approx(0.75)
    d, g = reconcile(p, obs.iloc[:-1], roads())
    assert np.isnan(standardize(d, g)[1]["standardized"])
    with pytest.raises(ValueError):
        reconcile(p, obs.assign(hour=23), roads())
    with pytest.raises(ValueError):
        reconcile(p, obs.assign(heading=45), roads())
    with pytest.raises(ValueError):
        reconcile(p.assign(pi=0.99), obs, roads())


def test_annotation():
    q = {"from_name": "footpath", "value": {"taxonomy": [["No sidewalk"]]}}
    tasks = [
        {"id": 1, "annotations": [{"id": 2, "result": []}, {"id": 3, "result": [q]}]}
    ]
    assert list(answers(tasks)) == [(1, 2, None), (1, 3, "No sidewalk")]


def test_se():
    d = pd.DataFrame(
        dict(
            y=[1.0, 1.0, 0.0, 0.0],
            site=[1, 2, 3, 4],
            cluster=["a", "a", "b", "b"],
            road="primary",
            slot="am",
        )
    )
    cells, _ = standardize(d, targets(roads().iloc[:3], ["am"]))
    assert cluster_error(d, cells) == (2, 0.5)
    assert np.isnan(cluster_error(d.assign(cluster="one"), cells)[1])


def test_abstain():
    s = metrics(pd.Series([0, 1, 1]), pd.Series([0.0, 1.0, np.nan]))
    assert s["scored"] == 2 and s["abstain"] == 1 and s["brier"] == 0


def test_street_signals():
    from analysis import street

    v, s, c = street()
    assert len(v) == 1942 and len(s) == 4500 and c.has_coverage.sum() == 3551
    assert v.y.sum() == 621 and v.y.count() == 1589
    assert v.site.nunique() == 1435


def test_explicit():
    from analysis import bike

    m = bike("Mumbai")
    assert len(m) == 2809 and m.y.count() == 1902
    assert m.answer.isna().sum() == 900
    assert m.y[m.answer.isna()].isna().all()
    assert m.y.sum() == 1453


def test_join_blank():
    from vision import matched

    sample = [(digest, row.y) for digest, _, row in matched()]
    assert len(sample) == len(dict(sample)) == 75
    assert sum(dict(sample).values()) == 55


@pytest.mark.parametrize("damage", ["missing_id", "swapped_ids", "missing_heading"])
def test_invalid_assignment(damage):
    p = draw(roads(), "Mumbai", 1, 11)
    # The two morning assignments have different weights but the same protocol.
    p["heading"] = 90
    obs = p[["id", "heading"]].assign(
        hour=p.slot.str[:2].astype(int), image=None, y=p.road.eq("primary").astype(int)
    )
    if damage == "missing_id":
        p.loc[0, "id"] = obs.loc[0, "id"] = np.nan
    elif damage == "swapped_ids":
        morning = p.slot == BLOCKS[0]
        p.loc[morning, "id"] = p.loc[morning, "id"].to_numpy()[::-1]
    else:
        obs["heading"] = obs.heading.astype("Int64")
        obs.loc[0, "heading"] = pd.NA
    with pytest.raises(ValueError):
        reconcile(p, obs, roads())
