import numpy as np
import pytest

pytest.importorskip('nest')
from bmtk.simulator.pointnet.gids import GidPool


@pytest.mark.parametrize('labels, keys', [
    (np.arange(4), np.array([3, 1, 1, 0])),
    (np.arange(7, 12), np.array([11, 7, 9])),
    (np.arange(-128, 128, dtype=np.int8), np.array([127, -128], dtype=np.int8)),
    (np.arange(3), np.array([], dtype=np.int64)),
    (np.array([], dtype=np.int64), np.array([], dtype=np.int64)),
    (np.arange(3), np.array([0, -1])),
    (np.arange(3), np.array([3])),
    (np.array([0, 4, 9]), np.array([4, 0, 4])),
    (np.array([0, 4, 9]), np.array([9, 8])),
    (np.array([5, 9, 1]), np.array([1, 5])),
    (np.array([3, 1, 3]), np.array([3, 1, 3])),
    (np.arange(3, dtype=np.uint64), np.array([-1, 1], dtype=np.int64)),
    (np.array([0, 1], dtype=np.int64), np.array([1, 0], dtype=np.uint64)),
    (np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64), np.array([2**64 - 1], dtype=np.uint64)),
    (np.array([2**63 - 1, 2**63 - 2]), np.array([2**63 - 2])),
    (np.array([-2**63, -2**63 + 1]), np.array([-2**63 + 1, -2**63])),
    (np.array([2**63 + 4, 2**63 + 5], dtype=np.uint64), np.array([-1], dtype=np.int64)),
    (np.arange(3), np.array(1)),
    (np.arange(3), 1),
    (np.arange(3), 9),
    (np.arange(3), slice(1, 2)),
    (np.arange(3), [2, 0, 2]),
    (np.arange(3), np.array([True, False, True])),
])
def test_get_nestids_matches_label_selection(labels, keys):
    pool = GidPool()
    gids = np.arange(10, 10 + len(labels))
    pool.add_nestids('pop', labels, gids)
    table = pool._nestid_lu['pop']
    try:
        expected = table.loc[keys]['nest_ids'].values
    except (KeyError, AttributeError) as error:
        # In particular, scalar get_nestids is distinct from get_gid.
        with pytest.raises(type(error)) as caught:
            pool.get_nestids('pop', keys)
        assert str(caught.value) == str(error)
    else:
        actual = pool.get_nestids('pop', keys)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype


def test_appending_population_keeps_lookup_order():
    pool = GidPool()
    pool.add_nestids('pop', [10, 11], [3, 1])
    assert pool.get_gid('pop', 10) == 3
    np.testing.assert_array_equal(pool.get_nestids('pop', np.array([11, 10])), [1, 3])
    pool.add_nestids('pop', [9, 11], [4, 2])
    np.testing.assert_array_equal(pool.get_gids('pop', np.array([11, 9, 10])), [1, 2, 4, 3])
