import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose

import xplt
from xplt.properties import DataProperty


@pytest.mark.parametrize("q", ["pC", DataProperty("q", "pC")], ids=["unit", "property"])
def test_time_bin_charge_and_current_units(q):
    pytest.importorskip("pint")
    plot = xplt.TimeBinPlot(
        particles={"t": [0.1, 0.4, 0.6, 0.8], "q": [1.0, 2.0, 5.0, 9.0]},
        data_units={"t": "s", "q": q},
        display_units={"charge": "pC", "current": "pA"},
        kind="charge,current,count",
        mask=np.array([True, True, True, False]),
        time_range=(0, 1),
        bin_count=2,
    )
    plt.close(plot.fig)

    # Two half-second bins contain 3 pC and 5 pC after masking.
    assert_allclose(plot.artist("count").get_ydata(), [0, 2, 1, 0])
    charge = plot.artist("charge").get_ydata()
    current = plot.artist("current").get_ydata()
    assert_allclose([charge, current], [[0, 3, 5, 0], [0, 6, 10, 0]])


@pytest.mark.parametrize(
    "particles, data_units, expected_unit",
    [
        ({"q0": 2, "charge_ratio": [1, 0.5, 2]}, None, "e"),
        ({"q": [2, 1, 4]}, {"q": "pC"}, "pC"),
    ],
)
def test_particle_histogram_charge_unit(particles, data_units, expected_unit):
    plot = xplt.ParticleHistogramPlot(
        "zeta",
        particles={"zeta": [0.1, 0.4, 0.6], **particles},
        data_units=data_units,
        kind="charge",
        range=(0, 1),
        bin_count=2,
    )
    plt.close(plot.fig)

    assert plot.display_unit_for("charge") == expected_unit
    assert_allclose(plot.artist().get_ydata(), [0, 3, 4, 0])
