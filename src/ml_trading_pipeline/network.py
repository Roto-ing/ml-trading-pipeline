# Este archivo: plan de red (VLSM) y configuraciones de los routers Cisco.
"""Plan de red Enterprise: VLSM, direccionamiento y configuraciones Cisco IOS.

Fuente única de verdad para la infraestructura documentada (R2 de los
lineamientos). A partir de los requerimientos de hosts por segmento:

1. Calcula el subneteo VLSM (mayor → menor) dentro de ``172.16.0.0/23``.
2. Valida que no haya solapamientos y que cada subred cubra sus hosts.
3. Asigna IPs a routers, servidores y SVIs.
4. Genera la tabla Markdown, el diagrama Mermaid y las configuraciones IOS
   (OSPF área 0 con autenticación MD5, alternativa EIGRP, DHCP, NAT, ACL, SSH).

Ejecutar: ``python -m ml_trading_pipeline.network docs/network/generated``
"""

from __future__ import annotations

import ipaddress
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

BASE_NETWORK = ipaddress.ip_network("172.16.0.0/23")
OSPF_PROCESS = 10
EIGRP_AS = 100
OSPF_KEY = "UST-OSPF-2026"


@dataclass
class Segment:
    name: str
    hosts: int
    router: str
    interface: str
    vlan: int | None
    zone: str
    description: str
    network: ipaddress.IPv4Network | None = None

    @property
    def prefix_needed(self) -> int:
        return 32 - math.ceil(math.log2(self.hosts + 2))


@dataclass
class Host:
    name: str
    segment: str
    role: str
    offset: int  # desplazamiento desde la dirección de red
    device: str = "Server-PT"


SEGMENTS: list[Segment] = [
    Segment("LAN-ANALISTAS", 100, "R3", "G0/0.40", 40, "Zona 3 – Visualización",
            "Usuarios/analistas que consumen dashboards (DHCP)"),
    Segment("LAN-PROCESAMIENTO", 50, "R2", "G0/0.20", 20, "Zona 2 – Procesamiento",
            "Clúster Spark + nodos multiprocessing"),
    Segment("LAN-INGESTA", 20, "R1", "G0/0", 10, "Zona 1 – Captura e ingesta",
            "Servidores de polling MT5, buffer y NTP"),
    Segment("LAN-ALMACENAMIENTO", 12, "R3", "G0/0.30", 30, "Zona 3 – Almacenamiento",
            "PostgreSQL primario/réplica, data lake, backup"),
    Segment("LAN-VISUALIZACION", 10, "R3", "G0/0.31", 31, "Zona 3 – Visualización",
            "Streamlit, gateway Power BI, Tableau Server, API"),
    Segment("LAN-GESTION", 6, "R2", "G0/0.99", 99, "Gestión / NOC", "Administración, syslog, SNMP"),
    Segment("LAN-DMZ", 6, "R4", "G0/1", None, "DMZ / Borde",
            "Proxy inverso HTTPS y SFTP de solo lectura para usuarios externos (pymes); sin acceso a datos internos"),
    Segment("WAN-R1-R2", 2, "R1", "G0/1", None, "Núcleo", "Enlace GigE principal R1–R2"),
    Segment("WAN-R2-R3", 2, "R2", "G0/2", None, "Núcleo", "Enlace GigE principal R2–R3"),
    Segment("WAN-R1-R3", 2, "R1", "S0/0/0", None, "Núcleo", "Enlace serial de respaldo R1–R3"),
    Segment("WAN-R1-R4", 2, "R1", "S0/0/1", None, "Borde", "Enlace serial R1–R4 (borde/Internet)"),
]

# Extremo remoto de cada enlace WAN: (router, interfaz). El extremo local es
# la primera IP utilizable; el remoto la segunda.
WAN_PEERS = {
    "WAN-R1-R2": ("R2", "G0/1"),
    "WAN-R2-R3": ("R3", "G0/2"),
    "WAN-R1-R3": ("R3", "S0/0/0"),
    "WAN-R1-R4": ("R4", "S0/0/0"),
}
DCE_SIDE = {"WAN-R1-R3": "R1", "WAN-R1-R4": "R4"}

HOSTS: list[Host] = [
    Host("ING-MT5-01", "LAN-INGESTA", "Polling MetaTrader 5 (primario)", 2),
    Host("ING-MT5-02", "LAN-INGESTA", "Polling MetaTrader 5 (standby)", 3),
    Host("ING-BUFFER-01", "LAN-INGESTA", "Cola/buffer de velas (Redis)", 4),
    Host("ING-NTP-01", "LAN-INGESTA", "NTP – sincronía de cierres UTC", 5),
    Host("SW1", "LAN-INGESTA", "SVI de gestión del switch", 29, "2960-24TT"),
    Host("SPARK-MASTER", "LAN-PROCESAMIENTO", "Spark master / driver", 2),
    Host("SPARK-W01", "LAN-PROCESAMIENTO", "Spark worker", 3),
    Host("SPARK-W02", "LAN-PROCESAMIENTO", "Spark worker", 4),
    Host("SPARK-W03", "LAN-PROCESAMIENTO", "Spark worker", 5),
    Host("SPARK-W04", "LAN-PROCESAMIENTO", "Spark worker", 6),
    Host("MP-NODE-01", "LAN-PROCESAMIENTO", "Nodo multiprocessing (walk-forward)", 7),
    Host("MP-NODE-02", "LAN-PROCESAMIENTO", "Nodo multiprocessing (Monte Carlo)", 8),
    Host("DB-PG-01", "LAN-ALMACENAMIENTO", "PostgreSQL primario", 2),
    Host("DB-PG-02", "LAN-ALMACENAMIENTO", "PostgreSQL réplica", 3),
    Host("NAS-LAKE-01", "LAN-ALMACENAMIENTO", "Data lake (CSV/Parquet)", 4),
    Host("BACKUP-01", "LAN-ALMACENAMIENTO", "Backup", 5),
    Host("WEB-STREAMLIT-01", "LAN-VISUALIZACION", "Dashboard Streamlit :8501", 2),
    Host("PBI-GATEWAY-01", "LAN-VISUALIZACION", "Gateway Power BI", 3),
    Host("TABLEAU-SRV-01", "LAN-VISUALIZACION", "Tableau Server", 4),
    Host("API-REST-01", "LAN-VISUALIZACION", "API de métricas", 5),
    Host("DMZ-PROXY-01", "LAN-DMZ", "Proxy inverso HTTPS (solo reportes publicados)", 2),
    Host("DMZ-SFTP-01", "LAN-DMZ", "SFTP de solo lectura: exportes BI anonimizados", 3),
    Host("NOC-ADMIN-01", "LAN-GESTION", "Estación de administración", 2, "PC-PT"),
    Host("SYSLOG-SNMP-01", "LAN-GESTION", "Syslog / SNMP", 3),
    Host("SW2", "LAN-GESTION", "SVI de gestión del switch", 4, "2960-24TT"),
    Host("SW3", "LAN-ANALISTAS", "SVI de gestión del switch", 126, "2960-24TT"),
    Host("PC-ANALISTA-xx", "LAN-ANALISTAS", "Clientes por DHCP (.10–.125)", 10, "PC-PT"),
]

LOOPBACKS = {"R1": "10.255.0.1", "R2": "10.255.0.2", "R3": "10.255.0.3", "R4": "10.255.0.4"}
EDGE_NETWORK = ipaddress.ip_network("198.51.100.0/29")  # TEST-NET-2 (RFC 5737)
BROKER_IP = "198.51.100.2"
DMZ_PUBLIC_IP = "198.51.100.3"  # NAT estático del proxy inverso (único servicio publicado hacia fuera)


# ---------------------------------------------------------------------------
# VLSM
# ---------------------------------------------------------------------------

def allocate_vlsm(segments: list[Segment], base: ipaddress.IPv4Network = BASE_NETWORK) -> list[Segment]:
    """Asignación VLSM mayor→menor, alineada a frontera de bloque."""
    ordered = sorted(segments, key=lambda s: (-s.hosts, segments.index(s)))
    cursor = int(base.network_address)
    end = int(base.broadcast_address)
    for seg in ordered:
        size = 2 ** (32 - seg.prefix_needed)
        cursor = (cursor + size - 1) // size * size
        if cursor + size - 1 > end:
            raise ValueError(f"Espacio {base} insuficiente para {seg.name}")
        seg.network = ipaddress.ip_network(f"{ipaddress.IPv4Address(cursor)}/{seg.prefix_needed}")
        cursor += size
    validate(ordered, base)
    return ordered


def validate(segments: list[Segment], base: ipaddress.IPv4Network = BASE_NETWORK) -> None:
    nets = [s.network for s in segments]
    for s in segments:
        assert s.network is not None and s.network.subnet_of(base), f"{s.name} fuera de {base}"
        assert s.network.num_addresses - 2 >= s.hosts, f"{s.name} no cubre {s.hosts} hosts"
    for i, a in enumerate(nets):
        for b in nets[i + 1:]:
            assert not a.overlaps(b), f"Solapamiento {a} / {b}"


def plan() -> dict[str, Segment]:
    segs = allocate_vlsm([Segment(**{k: v for k, v in s.__dict__.items() if k != "network"}) for s in SEGMENTS])
    return {s.name: s for s in segs}


def first_host(net: ipaddress.IPv4Network, offset: int = 1) -> ipaddress.IPv4Address:
    return net.network_address + offset


# ---------------------------------------------------------------------------
# Interfaces de routers
# ---------------------------------------------------------------------------

@dataclass
class RouterIf:
    router: str
    interface: str
    ip: ipaddress.IPv4Address
    network: ipaddress.IPv4Network
    description: str
    vlan: int | None = None
    passive: bool = False
    clock_rate: int | None = None
    ospf_cost: int | None = None


def router_interfaces(p: dict[str, Segment]) -> list[RouterIf]:
    out: list[RouterIf] = []
    for seg in p.values():
        if seg.name.startswith("WAN"):
            net = seg.network
            serial = seg.interface.startswith("S")
            dce = DCE_SIDE.get(seg.name)
            out.append(RouterIf(seg.router, seg.interface, first_host(net, 1), net, seg.description,
                                clock_rate=128000 if dce == seg.router else None))
            peer, peer_if = WAN_PEERS[seg.name]
            out.append(RouterIf(peer, peer_if, first_host(net, 2), net, seg.description,
                                clock_rate=128000 if dce == peer else None))
        else:
            out.append(RouterIf(seg.router, seg.interface, first_host(seg.network, 1), seg.network,
                                f"GW {seg.name} – {seg.description}", vlan=seg.vlan, passive=True))
    return out


# ---------------------------------------------------------------------------
# Generadores de documentación
# ---------------------------------------------------------------------------

def addressing_markdown(p: dict[str, Segment]) -> str:
    lines = ["| # | Segmento | VLAN | Hosts req. | Prefijo | Red | Máscara | Wildcard | Rango utilizable | Broadcast | Hosts disp. | Gateway | Router/Int. |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, seg in enumerate(p.values(), start=1):
        n = seg.network
        hosts = list(n.hosts())
        gw = "—" if seg.name.startswith("WAN") else str(hosts[0])
        lines.append(
            f"| {i} | {seg.name} | {seg.vlan or '—'} | {seg.hosts} | /{n.prefixlen} | {n.network_address} | "
            f"{n.netmask} | {n.hostmask} | {hosts[0]} – {hosts[-1]} | {n.broadcast_address} | "
            f"{n.num_addresses - 2} | {gw} | {seg.router} {seg.interface} |")
    used = sum(s.network.num_addresses for s in p.values())
    lines.append("")
    lines.append(f"Espacio base `{BASE_NETWORK}` ({BASE_NETWORK.num_addresses} direcciones); asignadas por VLSM: "
                 f"**{used}** ({used / BASE_NETWORK.num_addresses:.1%}). Libre para crecimiento: "
                 f"{BASE_NETWORK.num_addresses - used} direcciones.")
    return "\n".join(lines)


def interfaces_markdown(p: dict[str, Segment]) -> str:
    lines = ["| Router | Interfaz | IP | Máscara | Descripción | OSPF |", "|---|---|---|---|---|---|"]
    rows = sorted(router_interfaces(p), key=lambda r: (r.router, r.interface))
    for r in rows:
        lines.append(f"| {r.router} | {r.interface} | {r.ip} | {r.network.netmask} | {r.description} | "
                     f"{'pasiva' if r.passive else 'activa (MD5)'} |")
    for r, ip in LOOPBACKS.items():
        lines.append(f"| {r} | Loopback0 | {ip} | 255.255.255.255 | Router-ID OSPF | pasiva |")
    lines.append(f"| R4 | G0/0 | {first_host(EDGE_NETWORK)} | {EDGE_NETWORK.netmask} | Borde → broker MT5 (NAT outside) | no |")
    return "\n".join(lines)


def hosts_markdown(p: dict[str, Segment]) -> str:
    lines = ["| Dispositivo | Tipo PT | Segmento | Rol | IP | Máscara | Gateway |", "|---|---|---|---|---|---|---|"]
    for h in HOSTS:
        net = p[h.segment].network
        lines.append(f"| {h.name} | {h.device} | {h.segment} | {h.role} | {first_host(net, h.offset)} | "
                     f"{net.netmask} | {first_host(net, 1)} |")
    lines.append(f"| BROKER-MT5-SRV | Server-PT | Internet (simulado) | Servidor del broker MT5 | {BROKER_IP} | "
                 f"{EDGE_NETWORK.netmask} | {first_host(EDGE_NETWORK)} |")
    return "\n".join(lines)


def ascii_only(text: str) -> str:
    import unicodedata

    text = text.replace("–", "-").replace("→", "->").replace("·", "-")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _if_name(short: str) -> str:
    return short.replace("G", "GigabitEthernet", 1) if short.startswith("G") else short.replace("S", "Serial", 1)


def router_config(router: str, p: dict[str, Segment], protocol: str = "ospf") -> str:
    ifs = [r for r in router_interfaces(p) if r.router == router]
    c = [f"! ===== {router} – configuración generada por ml_trading_pipeline.network =====",
         "enable", "configure terminal", f"hostname {router}", "no ip domain-lookup",
         "ip domain-name ust-trading.local", "service password-encryption",
         "enable secret CambiarEstaClave!",
         "username admin privilege 15 secret CambiarEstaClave!",
         "banner motd #Acceso restringido - Sistema de Analitica EUR/USD (UST)#", "!",
         "interface Loopback0", f" ip address {LOOPBACKS[router]} 255.255.255.255", "!"]
    trunk_parents = {r.interface.split(".")[0] for r in ifs if "." in r.interface}
    for parent in sorted(trunk_parents):
        c += [f"interface {_if_name(parent)}", " description TRUNK hacia switch de acceso", " no shutdown", "!"]
    for r in sorted(ifs, key=lambda x: x.interface):
        c.append(f"interface {_if_name(r.interface)}")
        c.append(f" description {r.description}")
        if r.vlan and "." in r.interface:
            c.append(f" encapsulation dot1Q {r.vlan}")
        c.append(f" ip address {r.ip} {r.network.netmask}")
        if r.clock_rate:
            c.append(f" clock rate {r.clock_rate}")
        if protocol == "ospf" and not r.passive:
            c += [" ip ospf authentication message-digest", f" ip ospf message-digest-key 1 md5 {OSPF_KEY}"]
        if router == "R4" and r.interface in ("S0/0/0", "G0/1"):
            c.append(" ip nat inside")
        if router == "R4" and r.interface == "G0/1":
            c.append(" ip access-group ACL_DMZ_IN in")
        if router == "R3" and r.vlan == 40:
            c.append(" ip access-group ACL_ANALISTAS in")
        c += [" no shutdown", "!"]
    if router == "R4":
        dmz = p["LAN-DMZ"].network
        inner = BASE_NETWORK
        c += ["interface GigabitEthernet0/0", " description Borde hacia broker MT5 / Internet (simulado)",
              f" ip address {first_host(EDGE_NETWORK)} {EDGE_NETWORK.netmask}", " ip nat outside",
              " ip access-group ACL_BORDE_IN in", " no shutdown", "!",
              "ip route 0.0.0.0 0.0.0.0 GigabitEthernet0/0",
              f"access-list 1 permit {inner.network_address} {inner.hostmask}",
              "ip nat inside source list 1 interface GigabitEthernet0/0 overload",
              f"ip nat inside source static tcp {first_host(dmz, 2)} 443 {DMZ_PUBLIC_IP} 443", "!",
              "ip access-list extended ACL_BORDE_IN",
              " remark Respuestas a sesiones iniciadas desde dentro (polling MT5 sobre TCP)",
              " permit tcp any any established",
              " remark Unico servicio publicado: HTTPS del proxy inverso de la DMZ",
              f" permit tcp any host {DMZ_PUBLIC_IP} eq 443",
              " permit icmp any any echo-reply",
              " deny ip any any log", "!",
              "ip access-list extended ACL_DMZ_IN",
              " remark La DMZ solo habla con la zona de visualizacion (API de solo lectura) y con Internet",
              f" permit tcp {dmz.network_address} {dmz.hostmask} {p['LAN-VISUALIZACION'].network.network_address} "
              f"{p['LAN-VISUALIZACION'].network.hostmask} eq 8000",
              f" deny ip {dmz.network_address} {dmz.hostmask} {inner.network_address} {inner.hostmask}",
              " permit ip any any", "!"]
    if router == "R3":
        an = p["LAN-ANALISTAS"].network
        vis = p["LAN-VISUALIZACION"].network
        sto = p["LAN-ALMACENAMIENTO"].network
        c += [f"ip dhcp excluded-address {first_host(an, 1)} {first_host(an, 9)}",
              f"ip dhcp excluded-address {first_host(an, 126)}",
              "ip dhcp pool ANALISTAS", f" network {an.network_address} {an.netmask}",
              f" default-router {first_host(an, 1)}", " domain-name ust-trading.local", "!",
              "ip access-list extended ACL_ANALISTAS",
              " remark DHCP de clientes",
              " permit udp any any eq bootps",
              " remark Dashboards: HTTP/HTTPS/Streamlit/API hacia la zona de visualizacion",
              f" permit tcp {an.network_address} {an.hostmask} {vis.network_address} {vis.hostmask} eq www",
              f" permit tcp {an.network_address} {an.hostmask} {vis.network_address} {vis.hostmask} eq 443",
              f" permit tcp {an.network_address} {an.hostmask} {vis.network_address} {vis.hostmask} eq 8501",
              f" permit tcp {an.network_address} {an.hostmask} {vis.network_address} {vis.hostmask} eq 8000",
              " remark Los analistas NO acceden directo a bases de datos ni al cluster (incluye ICMP)",
              f" deny ip {an.network_address} {an.hostmask} {sto.network_address} {sto.hostmask}",
              f" deny ip {an.network_address} {an.hostmask} {p['LAN-PROCESAMIENTO'].network.network_address} "
              f"{p['LAN-PROCESAMIENTO'].network.hostmask}",
              " permit ip any any", "!"]
    if protocol == "ospf":
        rid = LOOPBACKS[router]
        c += [f"router ospf {OSPF_PROCESS}", f" router-id {rid}", " auto-cost reference-bandwidth 10000",
              " log-adjacency-changes", " passive-interface Loopback0"]
        for r in ifs:
            if r.passive:
                c.append(f" passive-interface {_if_name(r.interface)}")
            c.append(f" network {r.network.network_address} {r.network.hostmask} area 0")
        c.append(f" network {rid} 0.0.0.0 area 0")
        if router == "R4":
            c.append(" default-information originate")
        c.append("!")
    else:
        c += [f"router eigrp {EIGRP_AS}", f" eigrp router-id {LOOPBACKS[router]}", " no auto-summary"]
        for r in ifs:
            if r.passive:
                c.append(f" passive-interface {_if_name(r.interface)}")
            c.append(f" network {r.network.network_address} {r.network.hostmask}")
        c.append(f" network {LOOPBACKS[router]} 0.0.0.0")
        if router == "R4":
            c += [" redistribute static", " default-metric 100000 100 255 1 1500"]
        c.append("!")
    c += ["line con 0", " logging synchronous", " exec-timeout 15 0", "line vty 0 4", " login local",
          " transport input ssh", "!", "crypto key generate rsa general-keys modulus 1024",
          "ip ssh version 2", "end", "write memory"]
    return "\n".join(c)


def switch_config(name: str, p: dict[str, Segment]) -> str:
    c = [f"! ===== {name} – Cisco 2960 =====", "enable", "configure terminal", f"hostname {name}",
         "no ip domain-lookup", "enable secret CambiarEstaClave!", "!"]
    if name == "SW1":
        net = p["LAN-INGESTA"].network
        c += ["vlan 10", " name INGESTA", "!", "interface range FastEthernet0/1 - 24",
              " switchport mode access", " switchport access vlan 10", " spanning-tree portfast", "!",
              "interface GigabitEthernet0/1", " description Uplink a R1 G0/0", " switchport mode access",
              " switchport access vlan 10", "!", "interface Vlan10", f" ip address {first_host(net, 29)} {net.netmask}",
              " no shutdown", "!", f"ip default-gateway {first_host(net, 1)}"]
    elif name == "SW2":
        mg = p["LAN-GESTION"].network
        c += ["vlan 20", " name PROCESAMIENTO", "vlan 99", " name GESTION", "!",
              "interface range FastEthernet0/1 - 16", " switchport mode access", " switchport access vlan 20",
              " spanning-tree portfast", "!", "interface range FastEthernet0/17 - 24", " switchport mode access",
              " switchport access vlan 99", "!", "interface GigabitEthernet0/1", " description TRUNK a R2 G0/0",
              " switchport mode trunk", " switchport trunk allowed vlan 20,99", "!", "interface Vlan99",
              f" ip address {first_host(mg, 4)} {mg.netmask}", " no shutdown", "!",
              f"ip default-gateway {first_host(mg, 1)}"]
    else:
        an = p["LAN-ANALISTAS"].network
        c += ["vlan 30", " name ALMACENAMIENTO", "vlan 31", " name VISUALIZACION", "vlan 40", " name ANALISTAS", "!",
              "interface range FastEthernet0/1 - 4", " switchport mode access", " switchport access vlan 30",
              " spanning-tree portfast", "!", "interface range FastEthernet0/5 - 8", " switchport mode access",
              " switchport access vlan 31", " spanning-tree portfast", "!", "interface range FastEthernet0/9 - 24",
              " switchport mode access", " switchport access vlan 40", " spanning-tree portfast", "!",
              "interface GigabitEthernet0/1", " description TRUNK a R3 G0/0", " switchport mode trunk",
              " switchport trunk allowed vlan 30,31,40", "!", "interface Vlan40",
              f" ip address {first_host(an, 126)} {an.netmask}", " no shutdown", "!",
              f"ip default-gateway {first_host(an, 1)}"]
    c += ["!", "line vty 0 4", " password CambiarEstaClave!", " login", "end", "write memory"]
    return "\n".join(c)


def mermaid(p: dict[str, Segment]) -> str:
    def net(n: str) -> str:
        return str(p[n].network)

    return f"""flowchart LR
  subgraph Z1["Zona 1 · Captura e ingesta · VLAN 10 · {net('LAN-INGESTA')}"]
    MT5A[ING-MT5-01] --- SW1
    MT5B[ING-MT5-02] --- SW1
    BUF[ING-BUFFER-01] --- SW1
    NTP[ING-NTP-01] --- SW1
  end
  subgraph Z2["Zona 2 · Procesamiento paralelo/distribuido"]
    SPM[SPARK-MASTER] --- SW2
    SPW[SPARK-W01..W04] --- SW2
    MPN[MP-NODE-01/02] --- SW2
    NOC[NOC / SYSLOG · VLAN 99] --- SW2
  end
  subgraph Z3["Zona 3 · Almacenamiento y visualización"]
    DB[(DB-PG-01/02 · VLAN 30)] --- SW3
    WEB[Streamlit · PBI GW · Tableau · VLAN 31] --- SW3
    AN[Analistas DHCP · VLAN 40] --- SW3
  end
  SW1 ---|G0/0| R1((R1 Ingesta))
  SW2 ===|trunk 20,99| R2((R2 Proceso))
  SW3 ===|trunk 30,31,40| R3((R3 Datos/Vis))
  R1 ===|"GigE {net('WAN-R1-R2')} · cost 10"| R2
  R2 ===|"GigE {net('WAN-R2-R3')} · cost 10"| R3
  R1 -.-|"Serial {net('WAN-R1-R3')} · respaldo"| R3
  R1 ---|"Serial {net('WAN-R1-R4')}"| R4((R4 Borde NAT))
  R4 ---|{EDGE_NETWORK}| BRK[BROKER-MT5-SRV {BROKER_IP}]
  R4 ---|"G0/1 DMZ {net('LAN-DMZ')} · ACL_DMZ_IN"| DMZ[DMZ-PROXY-01 / DMZ-SFTP-01]
  DMZ -.->|"tcp 8000 solo lectura"| WEB
"""


COMPONENT_MAP = [
    # segmento, componente real del pipeline, módulo/artefacto, control de seguridad
    ("LAN-INGESTA", "Ingesta de velas OHLCV (MT5 → CSV con manifiesto SHA-256)", "data_sources.py · data/raw/MANIFEST.json",
     "Solo salida a broker por NAT overload; retorno solo TCP established; NTP local para cierres UTC"),
    ("LAN-PROCESAMIENTO", "Features, etiquetado neto, walk-forward, Spark y multiprocessing", "benchmark_real.py · experiments.py · distributed/spark_job.py",
     "Inaccesible desde analistas (deny en ACL_ANALISTAS); solo OSPF autenticado entre routers"),
    ("LAN-ALMACENAMIENTO", "Registro de experimentos, tablas BI, data lake", "reports/experiments/registry.jsonl · data/processed/bi",
     "Inaccesible desde analistas y DMZ; backup separado"),
    ("LAN-VISUALIZACION", "Streamlit Command Center, gateway Power BI/Tableau, API de solo lectura", "frontend/ · docs/dashboards",
     "Analistas: solo 80/443/8501/8000; DMZ: solo 8000 de solo lectura"),
    ("LAN-ANALISTAS", "Consumidores del dashboard (pymes/tesorería)", "navegador → Streamlit/BI", "DHCP acotado; ACL_ANALISTAS de entrada"),
    ("LAN-GESTION", "Monitoreo: syslog, SNMP, administración SSH", "infrastructure en Streamlit (rendimiento/estado)", "SSH v2 only, login local, VLAN 99 aislada"),
    ("LAN-DMZ", "Publicación controlada de reportes (proxy HTTPS, SFTP anonimizado)", "reportes exportados sin credenciales ni datos de cuenta",
     "ACL_DMZ_IN: deny DMZ→red interna salvo tcp/8000 a visualización; solo 443 entra desde fuera por NAT estático"),
]


def component_map_markdown() -> str:
    lines = ["| Segmento | Componente real del pipeline | Módulo / artefacto | Control de seguridad |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in COMPONENT_MAP]
    return "\n".join(lines)


def connectivity_tests(p: dict[str, Segment]) -> list[tuple[str, str, str, str]]:
    """Pruebas de conectividad esperadas (origen, destino, protocolo, resultado esperado) para la guía de Packet Tracer."""
    ip = lambda h: str(first_host(p[next(x.segment for x in HOSTS if x.name == h)].network,
                                  next(x.offset for x in HOSTS if x.name == h)))  # noqa: E731
    return [
        ("ING-MT5-01", "BROKER-MT5-SRV " + BROKER_IP, "ping / tcp", "OK (NAT overload en R4)"),
        ("ING-MT5-01", "SPARK-MASTER " + ip("SPARK-MASTER"), "ping", "OK (OSPF R1-R2)"),
        ("SPARK-MASTER", "DB-PG-01 " + ip("DB-PG-01"), "ping / tcp 5432", "OK (OSPF R2-R3)"),
        ("PC-ANALISTA-xx", "WEB-STREAMLIT-01 " + ip("WEB-STREAMLIT-01"), "tcp 8501", "OK (permit en ACL_ANALISTAS)"),
        ("PC-ANALISTA-xx", "DB-PG-01 " + ip("DB-PG-01"), "ping / tcp 5432", "BLOQUEADO (deny hacia LAN-ALMACENAMIENTO)"),
        ("PC-ANALISTA-xx", "SPARK-MASTER " + ip("SPARK-MASTER"), "ping", "BLOQUEADO (deny hacia LAN-PROCESAMIENTO)"),
        ("BROKER-MT5-SRV", "DMZ-PROXY-01 (" + DMZ_PUBLIC_IP + ")", "tcp 443", "OK (NAT estático + permit en ACL_BORDE_IN)"),
        ("BROKER-MT5-SRV", "ING-MT5-01 " + ip("ING-MT5-01"), "ping / tcp", "BLOQUEADO (sin NAT ni permit entrante)"),
        ("DMZ-PROXY-01", "API-REST-01 " + ip("API-REST-01"), "tcp 8000", "OK (único permit de ACL_DMZ_IN hacia dentro)"),
        ("DMZ-PROXY-01", "DB-PG-01 " + ip("DB-PG-01"), "ping / tcp 5432", "BLOQUEADO (deny DMZ → red interna)"),
        ("NOC-ADMIN-01", "R1/R2/R3/R4 (loopback)", "ssh", "OK (SSH v2, login local); telnet rechazado"),
    ]


def connectivity_markdown(p: dict[str, Segment]) -> str:
    lines = ["| Origen | Destino | Protocolo | Resultado esperado |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in connectivity_tests(p)]
    return "\n".join(lines)


def write_all(out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    (out / "configs").mkdir(parents=True, exist_ok=True)
    p = plan()
    files = {
        "addressing_table.md": addressing_markdown(p),
        "router_interfaces.md": interfaces_markdown(p),
        "hosts_table.md": hosts_markdown(p),
        "topology.mmd": mermaid(p),
        "segment_component_map.md": component_map_markdown(),
        "connectivity_tests.md": connectivity_markdown(p),
    }
    # IOS solo acepta ASCII de forma fiable al pegar en la CLI de Packet Tracer.
    for r in ("R1", "R2", "R3", "R4"):
        files[f"configs/{r}_ospf.txt"] = ascii_only(router_config(r, p, "ospf"))
        files[f"configs/{r}_eigrp_alternativa.txt"] = ascii_only(router_config(r, p, "eigrp"))
    for s in ("SW1", "SW2", "SW3"):
        files[f"configs/{s}.txt"] = ascii_only(switch_config(s, p))
    written = []
    for name, text in files.items():
        path = out / name
        path.write_text(text + "\n", encoding="utf-8")
        written.append(str(path))
    return written


def network_frame():
    """Tabla de subredes para el modelo BI (dim_network)."""
    import pandas as pd

    p = plan()
    return pd.DataFrame([{
        "segment": s.name, "zone": s.zone, "vlan": s.vlan, "hosts_required": s.hosts,
        "network": str(s.network), "prefix": s.network.prefixlen, "mask": str(s.network.netmask),
        "usable_hosts": s.network.num_addresses - 2, "utilization": s.hosts / (s.network.num_addresses - 2),
        "router": s.router, "interface": s.interface, "description": s.description,
    } for s in p.values()])


if __name__ == "__main__":  # pragma: no cover
    for f in write_all(sys.argv[1] if len(sys.argv) > 1 else "docs/network/generated"):
        print(f)
