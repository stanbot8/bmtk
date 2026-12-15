from collections import namedtuple

import numpy as np
import pandas as pd
import nest

from .nest_utils import nest_version

PopulationID = namedtuple('PopulationID', 'node_id population')


def ids2list_nest2(nest_ids):
    return nest_ids


def ids2list_nest3(nest_ids):
    if isinstance(nest_ids, nest.NodeCollection):
        return nest_ids.tolist()
    else:
        return nest_ids


ids2list = ids2list_nest3 if nest_version[0] >= 3 else ids2list_nest2


class GidPool(object):
    def __init__(self):
        # self._popid2gid = {}  # (pop_name, node_id) --> nest_id
        self._gid2pop_id = {}  # nest_id --> (pop_name, node_id)
        self._nestid_lu = {}

        self._nest_ids = []
        self._node_ids = []
        self._populations = []
        self._nestid2nodeid_df = None

    @property
    def gids(self):
        return list(self._gid2pop_id.keys())

    @property
    def populations(self):
        return list(self._nestid_lu.keys())
    
    @property
    def nestid2nodeid_df(self):
        if self._nestid2nodeid_df is None:
            self._nestid2nodeid_df = pd.DataFrame({
                'nest_ids': self._nest_ids,
                'node_ids': self._node_ids,
                'populations': self._populations
            }).set_index('nest_ids')
        return self._nestid2nodeid_df

    def add(self, name, node_id, gid):
        raise NotImplementedError()

    def get_gid(self, name, node_id):
        return self.get_nestids(name=name, node_ids=[node_id])[0]

    def get_pool_id(self, gid):
        return self._gid2pop_id[gid]

    def create_pool(self, name):
        pass

    def add_nestids(self, name, node_ids, nest_ids):
        # in NEST 3.0+ nest.Create() returns a NodeCollection instead of a list of ids, need to convert
        nest_ids = ids2list(nest_ids)

        if name not in self._nestid_lu:
            lu_table = pd.DataFrame({'nest_ids': nest_ids, 'node_ids': node_ids})
            lu_table = lu_table.set_index('node_ids')
        else:
            new_df = pd.DataFrame({'nest_ids': nest_ids, 'node_ids': node_ids})
            new_df = new_df.set_index('node_ids')
            lu_table = self._nestid_lu[name]
            lu_table = pd.concat((lu_table, new_df))
            # lu_table = lu_table.reindex(lu_table.index.values)

        self._nestid_lu[name] = lu_table

        for node_id, nest_id in zip(node_ids, nest_ids):
            self._gid2pop_id[nest_id] = PopulationID(population=name, node_id=node_id)

        self._nestid2nodeid_df = None
        self._nest_ids.extend(nest_ids)
        self._node_ids.extend(node_ids)
        self._populations.extend([name]*len(nest_ids))

    def add_gids(self, name, node_ids, gids):
        self.add_nestids(name=name, node_ids=node_ids, nest_ids=gids)

    def get_nestids(self, name, node_ids):
        nestids_table = self._nestid_lu[name]
        # Only accelerate integer batches. Pandas owns label slices, boolean
        # masks, duplicate labels, dtype coercion and missing-key diagnostics.
        index = nestids_table.index
        if (type(node_ids) is np.ndarray and node_ids.ndim == 1 and
                node_ids.dtype.kind in 'iu' and node_ids.dtype == index.dtype and
                len(index)):
            if (index.is_monotonic_increasing and index.is_unique and
                    int(index[-1]) - int(index[0]) == len(index) - 1):
                # Consecutive SONATA IDs may start above zero. Check bounds
                # before subtraction and widen narrow signed types first.
                if not node_ids.size or index[0] <= node_ids.min() <= node_ids.max() <= index[-1]:
                    ids = node_ids.astype(np.int64) if node_ids.dtype.itemsize < 8 else node_ids
                    offsets = ids - index[0]
                    return nestids_table['nest_ids'].values[offsets]
            elif index.is_unique:
                positions = index.get_indexer(node_ids)
                if (positions >= 0).all():
                    return nestids_table['nest_ids'].values[positions]

        return nestids_table.loc[node_ids]['nest_ids'].values

    def get_gids(self, name, node_ids):
        return self.get_nestids(name=name, node_ids=node_ids)

    def get_node_ids(self, nest_ids, with_populations=True):
        sonata_ids_df = self.nestid2nodeid_df.loc[nest_ids]
        if with_populations:
            return sonata_ids_df['node_ids'].values, sonata_ids_df['populations'].values
        else:
            return sonata_ids_df['node_ids'].values

    def __len__(self):
        return len(self.gids)
