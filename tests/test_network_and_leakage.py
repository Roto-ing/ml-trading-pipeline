# Este archivo: pruebas del plan de red y de que no hay fuga de datos.
import ipaddress

import numpy as np
import pandas as pd

from ml_trading_pipeline import network
from ml_trading_pipeline.config import DataConfig, FeatureConfig, PipelineConfig
from ml_trading_pipeline.data import OHLCVDataLoader
from ml_trading_pipeline.features import FeatureEngineer
from ml_trading_pipeline.simulation import contiguous_frame
from ml_trading_pipeline.walkforward import WalkForwardConfig, make_folds


# --------------------------------------------------------------------- red
def test_vlsm_plan_is_valid_and_ordered():
    plan = network.plan()
    nets = [s.network for s in plan.values()]
    for i, a in enumerate(nets):
        for b in nets[i + 1:]:
            assert not a.overlaps(b)
    for s in plan.values():
        assert s.network.subnet_of(network.BASE_NETWORK)
        assert s.network.num_addresses - 2 >= s.hosts
        # Prefijo mínimo: el inmediato inferior no alcanzaría.
        assert 2 ** (32 - (s.network.prefixlen + 1)) - 2 < s.hosts
    assert plan["LAN-ANALISTAS"].network == ipaddress.ip_network("172.16.0.0/25")


def test_router_configs_advertise_every_connected_network():
    plan = network.plan()
    for r in ("R1", "R2", "R3", "R4"):
        cfg = network.ascii_only(network.router_config(r, plan, "ospf"))
        cfg.encode("ascii")
        for itf in network.router_interfaces(plan):
            if itf.router == r:
                assert f"network {itf.network.network_address} {itf.network.hostmask} area 0" in cfg
                assert f"ip address {itf.ip} {itf.network.netmask}" in cfg
    assert "default-information originate" in network.router_config("R4", plan)
    assert "ip nat inside source list 1" in network.router_config("R4", plan)


def test_every_host_has_unique_ip_inside_its_subnet():
    plan = network.plan()
    seen = set()
    for h in network.HOSTS:
        ip = network.first_host(plan[h.segment].network, h.offset)
        assert ip in plan[h.segment].network and ip not in seen
        assert ip != plan[h.segment].network.broadcast_address
        seen.add(ip)


# ------------------------------------------------------------- data leakage
def test_walkforward_folds_are_ordered_and_embargoed():
    gap = 5
    folds = make_folds(6000, WalkForwardConfig(n_folds=6), gap)
    assert len(folds) == 6
    prev_test_end = None
    for f in folds:
        assert f.train[1] + gap <= f.val[0] < f.val[1]
        assert f.val[1] + gap <= f.test[0] < f.test[1]
        if prev_test_end is not None:
            assert f.test[0] >= prev_test_end  # bloques de test disjuntos
        prev_test_end = f.test[1]


def test_features_do_not_change_when_future_is_altered():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=2500, synthetic_seed=5)).simulate()
    cut = 2000
    altered = data.copy()
    altered.iloc[cut:, :4] *= 1.25  # shock solo en el futuro
    fe = FeatureEngineer(FeatureConfig())
    a = fe.prepare(data).iloc[:cut - 1]
    b = fe.prepare(altered).iloc[:cut - 1]
    pd.testing.assert_frame_equal(a, b)


def test_contiguous_backtest_frame_covers_all_bars():
    data = OHLCVDataLoader(DataConfig(synthetic_rows=600, synthetic_seed=2)).simulate()
    feats = FeatureEngineer(FeatureConfig()).prepare(data)
    events = data.index[[300, 350, 420]]
    pad = PipelineConfig().trade.max_holding_bars
    frame = contiguous_frame(data, feats, events, pad_bars=pad)
    assert frame.index[0] == events[0]
    assert len(frame) == 420 - 300 + 1 + pad + 1
    assert np.all(np.diff(frame.index.asi8) > 0)
