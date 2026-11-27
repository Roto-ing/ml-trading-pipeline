# Este archivo: pruebas de la DMZ y las ACL de la red.
"""DMZ de borde: segmentación, ACL y trazabilidad segmento → componente del pipeline."""

from __future__ import annotations

import ipaddress

from ml_trading_pipeline import network


def test_dmz_segment_is_allocated_without_overlap_and_on_the_border_router():
    plan = network.plan()
    dmz = plan["LAN-DMZ"]
    assert dmz.router == "R4" and dmz.network.subnet_of(network.BASE_NETWORK)
    others = [s.network for n, s in plan.items() if n != "LAN-DMZ"]
    assert not any(dmz.network.overlaps(o) for o in others)
    # El plan original no cambia de lugar para el segmento más grande.
    assert plan["LAN-ANALISTAS"].network == ipaddress.ip_network("172.16.0.0/25")


def test_border_router_isolates_dmz_and_publishes_only_https():
    plan = network.plan()
    cfg = network.ascii_only(network.router_config("R4", plan, "ospf"))
    assert "ip access-group ACL_DMZ_IN in" in cfg and "ip access-group ACL_BORDE_IN in" in cfg
    assert f"permit tcp any host {network.DMZ_PUBLIC_IP} eq 443" in cfg
    assert "ip nat inside source static tcp" in cfg
    dmz = plan["LAN-DMZ"].network
    inner = network.BASE_NETWORK
    deny = f"deny ip {dmz.network_address} {dmz.hostmask} {inner.network_address} {inner.hostmask}"
    assert deny in cfg
    # El único permit hacia dentro precede al deny (orden de evaluación de la ACL).
    assert cfg.index("eq 8000") < cfg.index(deny)
    assert cfg.index("permit tcp any any established") < cfg.index("deny ip any any log")


def test_every_segment_is_tied_to_a_pipeline_component_and_a_control():
    plan = network.plan()
    mapped = {row[0] for row in network.COMPONENT_MAP}
    lan = {n for n in plan if n.startswith("LAN")}
    assert lan <= mapped
    assert all(row[1] and row[2] and row[3] for row in network.COMPONENT_MAP)
    tests = network.connectivity_tests(plan)
    assert len(tests) >= 8
    assert any("BLOQUEADO" in t[3] for t in tests) and any(t[3].startswith("OK") for t in tests)
