import numpy as np

from cnn import WINDOWS, evaluate, pieces
from people import CHANNELS, RATE


def made_up(strength, people=40, each=12):
    """Everyone has a 6 Hz rhythm; the depressed group also has a 20 Hz one of the given strength."""
    rng = np.random.default_rng(0)
    y = rng.permutation(np.arange(people) % 2)
    owner = np.repeat(np.arange(people), each)
    t = np.arange(512) / 128
    raw = rng.normal(size=(len(owner), CHANNELS, 512)) + np.sin(2 * np.pi * 6 * t)
    raw += strength * y[owner][:, None, None] * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6, (len(owner), 1, 1)))
    names = np.array([f"p{i:02}" for i in range(people)])
    table = rng.normal(size=(people, 30))
    table[:, :8] += 2 * strength * y[:, None]
    return {"raw": raw.astype("f4"), "raw_people": names[owner], "names": names, "table": table}, y


def test_it_finds_a_real_rhythm():
    data, y = made_up(1.0)
    result = evaluate(data, y, 0, epochs=8)
    assert result["CNN"][0] > 85 and result["Both together"][0] > 85


def test_it_finds_nothing_when_nothing_is_there():
    data, y = made_up(0.0)
    assert 25 < evaluate(data, y, 0, epochs=4)["Both together"][0] < 75


def test_pieces_have_a_fixed_shape_and_loudness():
    windows = np.random.default_rng(0).normal(size=(9, CHANNELS, 4 * RATE)) * 50
    out = pieces(windows)
    assert out.shape == (WINDOWS, CHANNELS, 512)
    assert np.isnan(out[9:]).all() and not np.isnan(out[:9]).any()
    assert np.allclose(out[:9].std(axis=(1, 2)), 1, atol=0.05)
