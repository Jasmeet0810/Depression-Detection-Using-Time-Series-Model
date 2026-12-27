import numpy as np

from check_area import group_effect, one_number


def test_a_difference_that_comes_from_sex_disappears_after_adjusting():
    rng = np.random.default_rng(0)
    sex = rng.integers(0, 2, 200).astype(float)
    group = (rng.random(200) < 0.2 + 0.6 * sex).astype(float)
    value = 2 * sex + rng.normal(size=200)
    assert group_effect(value, group, [], rng, 500)[1] < 0.01
    assert abs(group_effect(value, group, [sex], rng, 500)[0]) < 0.4


def test_one_number_as_detector():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 100)
    assert one_number(3 * y + rng.normal(size=200), y)[0] > 85
    assert 40 < one_number(rng.normal(size=200), y)[0] < 60


def test_a_real_difference_has_the_right_size():
    rng = np.random.default_rng(0)
    group = np.repeat([0.0, 1.0], 300)
    d, p = group_effect(group + rng.normal(size=600), group, [], rng, 500)
    assert 0.8 < d < 1.2 and p < 0.01
