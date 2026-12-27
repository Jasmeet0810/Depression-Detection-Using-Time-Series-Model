import numpy as np
import pytest

from brain_map import SPOTS, beta_gap
from models import MODELS, measures, unseen
from people import CHANNELS, PLACES, RATE


@pytest.mark.parametrize("name", MODELS)
def test_models_find_a_real_difference_and_nothing_in_noise(name):
    rng = np.random.default_rng(0)
    y = rng.permutation(np.arange(80) % 2)
    noise = rng.normal(size=(80, 40))
    assert 33 < unseen(MODELS[name], noise, y, 2)[0] < 67
    noise[:, :12] += 1.2 * y[:, None]
    assert unseen(MODELS[name], noise, y, 2)[0] > 85


def test_measures_ignore_loudness():
    windows = np.random.default_rng(0).normal(size=(6, CHANNELS, 4 * RATE))
    assert measures(windows).shape == (12, CHANNELS)
    assert measures(windows) == pytest.approx(measures(windows * 5), abs=1e-6)


def test_map_shows_the_right_place_and_direction():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    power = rng.normal(size=(400, 4 * CHANNELS + 8))
    power[y == 1, 3 * CHANNELS + PLACES.index("CZ")] += 2  # beta is the fourth band
    gap = beta_gap({"eyes": np.full(400, "EC"), "power": power, "y": y})
    assert PLACES[gap.argmax()] == "CZ" and gap.max() == pytest.approx(2, abs=0.3)
    assert set(SPOTS) == set(PLACES)
