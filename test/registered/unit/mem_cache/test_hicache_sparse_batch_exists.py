"""CPU regressions for intersecting sparse L3 restore points."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store import (
    NpuMemcacheStore,
)
from sglang.srt.mem_cache.storage.sim_storage import SimHiCacheStorage
from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def trailing(name, window):
    return PoolTransfer(
        name, keys=["checkpoint"] * window, hit_policy=PoolHitPolicy.TRAILING_PAGES
    )


class TestSparseBatchExists(CustomTestCase):
    def test_simulated_restore_boundaries(self):
        mamba = trailing(PoolName.MAMBA, 1)
        swa = trailing(PoolName.SWA, 2)
        indexer = PoolTransfer(PoolName.INDEXER)
        blocks = PoolTransfer(
            PoolName.DEEPSEEK_V4_C128,
            hit_policy=PoolHitPolicy.BLOCK_GROUPS,
            block_pages=2,
            group_pages=1,
        )
        # Each layout gives the stored page numbers, followed by that pool's
        # expected independent verdict. A zero verdict is omitted from the map.
        cases = [
            ("empty", 0, [(mamba, [], 0)], []),
            ("kv_only", 3, [], [1, 2, 3]),
            ("single_sparse", 5, [(mamba, [1, 5], 5)], [1, 5]),
            ("dense", 3, [(mamba, [1, 2, 3], 3), (swa, [1, 2, 3], 3)], [1, 2, 3]),
            ("clipped_window", 2, [(trailing(PoolName.SWA, 5), [1, 2], 2)], [1, 2]),
            ("sparse_windows", 5, [(mamba, [1, 5], 5), (swa, [1, 3, 4], 4)], [1]),
            ("all_pages_gap", 5, [(indexer, [1, 2, 4, 5], 2), (mamba, [1, 5], 5)], [1]),
            (
                "disjoint",
                5,
                [(mamba, [1, 5], 5), (swa, [2, 3], 3), (indexer, [1, 2], 2)],
                [],
            ),
            ("blocks_partial_tail", 5, [(blocks, [2, 4], 4)], [2, 4]),
            ("blocks_gap", 6, [(blocks, [2, 6], 2)], [2]),
            ("blocks_missing_first", 6, [(blocks, [4, 6], 0)], []),
            ("blocks_and_window", 5, [(blocks, [2, 4], 4), (mamba, [2, 5], 5)], [2]),
        ]
        for label, pages, layout, joint in cases:
            with self.subTest(layout=label):
                store = SimHiCacheStorage(
                    SimpleNamespace(extra_config={"sim_op_latency_us": 0})
                )
                keys = [f"p{i}" for i in range(1, pages + 1)]
                writes = [PoolTransfer(PoolName.KV, keys=keys)]
                writes.extend(
                    PoolTransfer(t.name, keys=[keys[i - 1] for i in present])
                    for t, present, _ in layout
                )
                store.batch_set_v2(writes)
                hits = {"kv": pages} if pages else {}
                hits.update({t.name: boundary for t, _, boundary in layout if boundary})
                transfers = [t for t, _, _ in layout]
                expected = PoolTransferResult(joint[-1] if joint else 0, hits, joint)
                for order in (transfers, transfers[::-1]):
                    self.assertEqual(store.batch_exists_v2(keys, order), expected)

    def test_unknown_policy(self):
        store = SimHiCacheStorage(SimpleNamespace(extra_config={}))
        store.set("p1")
        with self.assertRaisesRegex(ValueError, "Unsupported pool hit policy: future"):
            store.batch_exists_v2(["p1"], [PoolTransfer("side", hit_policy="future")])

    def _check_component_store(self, store):
        keys = [f"p{i}" for i in range(1, 6)]
        mamba = trailing(PoolName.MAMBA, 1)
        draft = trailing(PoolName.DRAFT, 2)
        self.assertEqual(
            store.batch_exists_v2(keys, [mamba]),
            PoolTransferResult(5, {"kv": 5, "mamba": 5}, [1, 5]),
        )
        self.assertEqual(
            store.batch_exists_v2(keys, [draft, mamba]),
            PoolTransferResult(1, {"kv": 5, "draft": 4, "mamba": 5}, [1]),
        )

    @staticmethod
    def _component_keys(kv, temporal, conv, draft_k, draft_v):
        # A partial Mamba page at 4 and partial draft page at 5 must both miss.
        return {
            f"p{i}{suffix}"
            for suffix, pages in (
                (kv, range(1, 6)),
                (temporal, (1, 4, 5)),
                (conv, (1, 5)),
                (draft_k, (1, 3, 4, 5)),
                (draft_v, (1, 3, 4)),
            )
            for i in pages
        }

    def test_npu_memcache_component_keys(self):
        store = NpuMemcacheStore.__new__(NpuMemcacheStore)
        store.extra_backend_tag = None
        store.is_mla_backend = True
        store.mem_pool_host = None
        store.mha_suffix = "tp1"
        store.mla_suffix = "shared"
        store.registered_pools = {
            PoolName.MAMBA: SimpleNamespace(conv_buffer=[object()])
        }
        present = self._component_keys(
            "_shared_k", "_tp1_temporal", "_tp1_conv_0", "_tp1_k", "_tp1_v"
        )
        store.store = SimpleNamespace(
            batch_is_exist=lambda keys: [int(k in present) for k in keys]
        )
        self._check_component_store(store)

    def test_nixl_component_keys(self):
        # Only the native NIXL agent is optional on the CPU runner.
        with patch.dict(sys.modules, {"nixl._api": Mock()}):
            from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

        store = HiCacheNixl.__new__(HiCacheNixl)
        store.is_zero_copy = False
        store.config_suffix = "_shared"
        store.tp_config_suffix = "_tp1"
        store.registered_pools = {
            PoolName.MAMBA: SimpleNamespace(conv_buffer=[object()]),
            PoolName.DRAFT: SimpleNamespace(v_buffer=object()),
        }
        store._hybrid_pool_ctx = {
            name: SimpleNamespace(is_zero_copy=True, host_pool=pool)
            for name, pool in store.registered_pools.items()
        }
        present = self._component_keys(
            "_shared",
            "_tp1_mamba_temporal",
            "_tp1_mamba_conv_0",
            "_shared_draft_k",
            "_shared_draft_v",
        )
        store.backend_selector = SimpleNamespace(mem_type="OBJ", backend_name="OBJ")
        store.agent = SimpleNamespace(
            query_memory=lambda tuples, backend, mem_type: [
                True if key in present else None for _, _, _, key in tuples
            ]
        )
        self._check_component_store(store)

    def test_umbp_logical_anchor(self):
        store = UMBPStore.__new__(UMBPStore)
        store._kv_anchor_is_logical = True
        store.config_prefix = None
        store.kv_rank_suffix = "shared"
        store.mha_suffix = "tp1"
        store.registered_pools = {
            PoolName.MAMBA: SimpleNamespace(conv_buffer=[object()]),
            PoolName.DRAFT: SimpleNamespace(components=["k", "v"], packed=False),
        }
        present = self._component_keys(
            "", "_tp1_temporal", "_tp1_conv_0", "_tp1_draft_k", "_tp1_draft_v"
        )
        store.client = SimpleNamespace(
            batch_exists=lambda keys: [k in present for k in keys]
        )
        self._check_component_store(store)


if __name__ == "__main__":
    unittest.main()
