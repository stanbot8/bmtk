from types import SimpleNamespace
import warnings

import numpy as np
import pytest

nest = pytest.importorskip('nest')
from bmtk.simulator.pointnet.nest_utils import nest_version
from bmtk.simulator.pointnet.pointnetwork import set_spikes_nest3


@pytest.mark.skipif(nest_version[0] < 3, reason='Requires NEST 3')
def test_virtual_spike_times_are_sorted_and_shifted():
    nest.ResetKernel()
    generators = nest.Create('spike_generator', 2)
    trains = SimpleNamespace(get_times=lambda node_id: [3.0, 1.0] if node_id == 0 else [])
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'\s*SetStatus\(\) is deprecated')
        for node_id, generator in enumerate(generators):
            set_spikes_nest3(node_id, generator, trains, t_offset=2.0)
    np.testing.assert_array_equal(generators[0].spike_times, [3.0, 5.0])
    assert len(generators[1].spike_times) == 0
