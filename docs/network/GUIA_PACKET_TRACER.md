# Infraestructura de red: guía de implementación en Cisco Packet Tracer

> **Alcance.** Esta guía contiene las instrucciones para construir la topología en Packet Tracer 8.x. El archivo
> `.pkt` lo arma el equipo siguiendo estos pasos. El direccionamiento y las configuraciones IOS salen de una sola
> fuente, `src/ml_trading_pipeline/network.py`, y los tests (`tests/test_network_and_leakage.py`) los validan:
> no hay solapamientos, cada subred tiene el prefijo mínimo y cada interfaz queda anunciada en OSPF.
>
> Para regenerar tablas y configuraciones: `python -m ml_trading_pipeline.network docs/network/generated`

---

## 1. Diseño y justificación

| Decisión | Justificación técnica |
|---|---|
| **3 zonas funcionales + borde con DMZ** (Ingesta, Procesamiento, Almacenamiento/Visualización, Borde NAT + DMZ) | Cada zona tiene su propio dominio de broadcast y su propio perfil de tráfico: polling de baja latencia, ráfagas *shuffle* de Spark y consultas de los dashboards. Separarlas aísla fallos y permite aplicar políticas por zona. |
| **4 routers ISR 2911** (R1 Ingesta, R2 Procesamiento, R3 Datos/Visualización, R4 Borde) | Cumple el mínimo de 3 routers (R2). El triángulo R1–R2–R3 da **rutas redundantes**: si cae un enlace, OSPF reconverge solo. |
| **OSPFv2, área 0, `reference-bandwidth 10000`** | Protocolo de estado de enlace y estándar abierto (RFC 2328). Converge rápido y elige rutas por costo. Con referencia de 10 Gb/s, GigE cuesta 10 y el serial T1 cuesta 6476, así que el serial R1–R3 queda como **respaldo** y solo se usa cuando falla la ruta GigE. |
| **Autenticación MD5 en enlaces OSPF** | Evita adyacencias falsas que inyecten rutas en el núcleo. |
| **Interfaces pasivas en LAN** | No se envían *hellos* a los hosts y no se forman vecindades no deseadas. |
| **Router-on-a-stick (802.1Q) en R2 y R3** | Varias VLAN usan una sola interfaz física: 20 y 99 en R2; 30, 31 y 40 en R3. |
| **VLSM sobre `172.16.0.0/23` (RFC 1918)** | Cada subred se ajusta a sus hosts. Se usan 288 de 512 direcciones (56,3 %) y quedan 224 libres para crecer. |
| **NAT overload en R4** | Las zonas internas salen al servidor del broker MT5 (simulado en `198.51.100.0/29`, TEST-NET-2, RFC 5737) con una sola IP pública. |
| **ACL en VLAN 40 (analistas)** | Mínimo privilegio: los analistas solo llegan a los dashboards (HTTP/HTTPS/8501/8000). No acceden a las bases de datos ni al clúster. |
| **DMZ en R4 (`172.16.1.8/29`)** | Único segmento alcanzable desde fuera: proxy inverso HTTPS y SFTP de solo lectura con reportes anonimizados. `ACL_BORDE_IN` solo deja entrar tráfico TCP *established* y `tcp/443` hacia la IP pública del proxy (NAT estático `198.51.100.3`); `ACL_DMZ_IN` impide que la DMZ inicie conexiones hacia la red interna salvo `tcp/8000` (API de solo lectura) hacia LAN-VISUALIZACION. Si el proxy se compromete, no llega a bases de datos ni al clúster. |
| **DHCP en R3** para analistas; IP estática en servidores | Los clientes se configuran sin intervención y los servicios conservan direcciones predecibles. |

### Diagrama lógico

```mermaid
flowchart LR
  subgraph Z1["Zona 1 · Captura e ingesta · VLAN 10 · 172.16.0.192/27"]
    MT5A[ING-MT5-01] --- SW1
    MT5B[ING-MT5-02] --- SW1
    BUF[ING-BUFFER-01] --- SW1
    NTP[ING-NTP-01] --- SW1
  end
  subgraph Z2["Zona 2 · Procesamiento paralelo/distribuido · VLAN 20 /26 + VLAN 99 /29"]
    SPM[SPARK-MASTER] --- SW2
    SPW[SPARK-W01..W04] --- SW2
    MPN[MP-NODE-01/02] --- SW2
    NOC[NOC / SYSLOG] --- SW2
  end
  subgraph Z3["Zona 3 · Almacenamiento y visualización · VLAN 30 /28, 31 /28, 40 /25"]
    DB[(DB-PG-01/02 · NAS)] --- SW3
    WEB[Streamlit · PBI GW · Tableau · API] --- SW3
    AN[Analistas DHCP] --- SW3
  end
  SW1 ---|G0/0| R1((R1))
  SW2 ===|trunk 20,99| R2((R2))
  SW3 ===|trunk 30,31,40| R3((R3))
  R1 ===|"GigE 172.16.1.16/30 · costo 10"| R2
  R2 ===|"GigE 172.16.1.20/30 · costo 10"| R3
  R1 -.-|"Serial 172.16.1.24/30 · costo 6476 (respaldo)"| R3
  R1 ---|"Serial 172.16.1.28/30"| R4((R4 NAT))
  R4 ---|198.51.100.0/29| BRK[BROKER-MT5-SRV 198.51.100.2]
  R4 ---|"G0/1 DMZ 172.16.1.8/29 · ACL_DMZ_IN"| DMZ[DMZ-PROXY-01 / DMZ-SFTP-01]
  DMZ -.->|tcp/8000 solo lectura| WEB
```

---

## 2. Cálculo VLSM (paso a paso)

Regla: ordenar los segmentos de mayor a menor número de hosts y asignar a cada uno el bloque **2ⁿ ≥ hosts + 2**
(dirección de red y broadcast), alineado a su frontera.

| Segmento | Hosts requeridos | hosts + 2 | Bloque 2ⁿ | Prefijo |
|---|---|---|---|---|
| LAN-ANALISTAS | 100 | 102 | 128 | /25 |
| LAN-PROCESAMIENTO | 50 | 52 | 64 | /26 |
| LAN-INGESTA | 20 | 22 | 32 | /27 |
| LAN-ALMACENAMIENTO | 12 | 14 | 16 | /28 |
| LAN-VISUALIZACION | 10 | 12 | 16 | /28 |
| LAN-GESTION | 6 | 8 | 8 | /29 |
| LAN-DMZ | 6 | 8 | 8 | /29 |
| 4 × enlaces WAN | 2 | 4 | 4 | /30 |

### 2.1 Tabla de asignación de subredes

| # | Segmento | VLAN | Hosts req. | Prefijo | Red | Máscara | Wildcard | Rango utilizable | Broadcast | Hosts disp. | Gateway | Router/Int. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | LAN-ANALISTAS | 40 | 100 | /25 | 172.16.0.0 | 255.255.255.128 | 0.0.0.127 | 172.16.0.1 – 172.16.0.126 | 172.16.0.127 | 126 | 172.16.0.1 | R3 G0/0.40 |
| 2 | LAN-PROCESAMIENTO | 20 | 50 | /26 | 172.16.0.128 | 255.255.255.192 | 0.0.0.63 | 172.16.0.129 – 172.16.0.190 | 172.16.0.191 | 62 | 172.16.0.129 | R2 G0/0.20 |
| 3 | LAN-INGESTA | 10 | 20 | /27 | 172.16.0.192 | 255.255.255.224 | 0.0.0.31 | 172.16.0.193 – 172.16.0.222 | 172.16.0.223 | 30 | 172.16.0.193 | R1 G0/0 |
| 4 | LAN-ALMACENAMIENTO | 30 | 12 | /28 | 172.16.0.224 | 255.255.255.240 | 0.0.0.15 | 172.16.0.225 – 172.16.0.238 | 172.16.0.239 | 14 | 172.16.0.225 | R3 G0/0.30 |
| 5 | LAN-VISUALIZACION | 31 | 10 | /28 | 172.16.0.240 | 255.255.255.240 | 0.0.0.15 | 172.16.0.241 – 172.16.0.254 | 172.16.0.255 | 14 | 172.16.0.241 | R3 G0/0.31 |
| 6 | LAN-GESTION | 99 | 6 | /29 | 172.16.1.0 | 255.255.255.248 | 0.0.0.7 | 172.16.1.1 – 172.16.1.6 | 172.16.1.7 | 6 | 172.16.1.1 | R2 G0/0.99 |
| 7 | LAN-DMZ | — | 6 | /29 | 172.16.1.8 | 255.255.255.248 | 0.0.0.7 | 172.16.1.9 – 172.16.1.14 | 172.16.1.15 | 6 | 172.16.1.9 | R4 G0/1 |
| 8 | WAN-R1-R2 | — | 2 | /30 | 172.16.1.16 | 255.255.255.252 | 0.0.0.3 | 172.16.1.17 – 172.16.1.18 | 172.16.1.19 | 2 | — | R1 G0/1 |
| 9 | WAN-R2-R3 | — | 2 | /30 | 172.16.1.20 | 255.255.255.252 | 0.0.0.3 | 172.16.1.21 – 172.16.1.22 | 172.16.1.23 | 2 | — | R2 G0/2 |
| 10 | WAN-R1-R3 | — | 2 | /30 | 172.16.1.24 | 255.255.255.252 | 0.0.0.3 | 172.16.1.25 – 172.16.1.26 | 172.16.1.27 | 2 | — | R1 S0/0/0 |
| 11 | WAN-R1-R4 | — | 2 | /30 | 172.16.1.28 | 255.255.255.252 | 0.0.0.3 | 172.16.1.29 – 172.16.1.30 | 172.16.1.31 | 2 | — | R1 S0/0/1 |

Espacio base `172.16.0.0/23` (512 direcciones); asignadas por VLSM: **288** (56.2%). Libre para crecimiento: 224 direcciones.

Fuera del espacio interno: **borde/broker** `198.51.100.0/29` (R4 G0/0 = .1, BROKER-MT5-SRV = .2) y **loopbacks**
`10.255.0.1–4/32` (Router-ID OSPF).

### 2.2 Interfaces de routers

| Router | Interfaz | IP | Máscara | Descripción | OSPF |
|---|---|---|---|---|---|
| R1 | G0/0 | 172.16.0.193 | 255.255.255.224 | GW LAN-INGESTA – Servidores de polling MT5, buffer y NTP | pasiva |
| R1 | G0/1 | 172.16.1.17 | 255.255.255.252 | Enlace GigE principal R1–R2 | activa (MD5) |
| R1 | S0/0/0 | 172.16.1.25 | 255.255.255.252 | Enlace serial de respaldo R1–R3 | activa (MD5) |
| R1 | S0/0/1 | 172.16.1.29 | 255.255.255.252 | Enlace serial R1–R4 (borde/Internet) | activa (MD5) |
| R2 | G0/0.20 | 172.16.0.129 | 255.255.255.192 | GW LAN-PROCESAMIENTO – Clúster Spark + nodos multiprocessing | pasiva |
| R2 | G0/0.99 | 172.16.1.1 | 255.255.255.248 | GW LAN-GESTION – Administración, syslog, SNMP | pasiva |
| R2 | G0/1 | 172.16.1.18 | 255.255.255.252 | Enlace GigE principal R1–R2 | activa (MD5) |
| R2 | G0/2 | 172.16.1.21 | 255.255.255.252 | Enlace GigE principal R2–R3 | activa (MD5) |
| R3 | G0/0.30 | 172.16.0.225 | 255.255.255.240 | GW LAN-ALMACENAMIENTO – PostgreSQL primario/réplica, data lake, backup | pasiva |
| R3 | G0/0.31 | 172.16.0.241 | 255.255.255.240 | GW LAN-VISUALIZACION – Streamlit, gateway Power BI, Tableau Server, API | pasiva |
| R3 | G0/0.40 | 172.16.0.1 | 255.255.255.128 | GW LAN-ANALISTAS – Usuarios/analistas que consumen dashboards (DHCP) | pasiva |
| R3 | G0/2 | 172.16.1.22 | 255.255.255.252 | Enlace GigE principal R2–R3 | activa (MD5) |
| R3 | S0/0/0 | 172.16.1.26 | 255.255.255.252 | Enlace serial de respaldo R1–R3 | activa (MD5) |
| R4 | G0/1 | 172.16.1.9 | 255.255.255.248 | GW LAN-DMZ – Proxy inverso HTTPS y SFTP de solo lectura para usuarios externos (pymes); sin acceso a datos internos | pasiva |
| R4 | S0/0/0 | 172.16.1.30 | 255.255.255.252 | Enlace serial R1–R4 (borde/Internet) | activa (MD5) |
| R1 | Loopback0 | 10.255.0.1 | 255.255.255.255 | Router-ID OSPF | pasiva |
| R2 | Loopback0 | 10.255.0.2 | 255.255.255.255 | Router-ID OSPF | pasiva |
| R3 | Loopback0 | 10.255.0.3 | 255.255.255.255 | Router-ID OSPF | pasiva |
| R4 | Loopback0 | 10.255.0.4 | 255.255.255.255 | Router-ID OSPF | pasiva |
| R4 | G0/0 | 198.51.100.1 | 255.255.255.248 | Borde → broker MT5 (NAT outside) | no |

### 2.3 Servidores y dispositivos finales

| Dispositivo | Tipo PT | Segmento | Rol | IP | Máscara | Gateway |
|---|---|---|---|---|---|---|
| ING-MT5-01 | Server-PT | LAN-INGESTA | Polling MetaTrader 5 (primario) | 172.16.0.194 | 255.255.255.224 | 172.16.0.193 |
| ING-MT5-02 | Server-PT | LAN-INGESTA | Polling MetaTrader 5 (standby) | 172.16.0.195 | 255.255.255.224 | 172.16.0.193 |
| ING-BUFFER-01 | Server-PT | LAN-INGESTA | Cola/buffer de velas (Redis) | 172.16.0.196 | 255.255.255.224 | 172.16.0.193 |
| ING-NTP-01 | Server-PT | LAN-INGESTA | NTP – sincronía de cierres UTC | 172.16.0.197 | 255.255.255.224 | 172.16.0.193 |
| SW1 | 2960-24TT | LAN-INGESTA | SVI de gestión del switch | 172.16.0.221 | 255.255.255.224 | 172.16.0.193 |
| SPARK-MASTER | Server-PT | LAN-PROCESAMIENTO | Spark master / driver | 172.16.0.130 | 255.255.255.192 | 172.16.0.129 |
| SPARK-W01 | Server-PT | LAN-PROCESAMIENTO | Spark worker | 172.16.0.131 | 255.255.255.192 | 172.16.0.129 |
| SPARK-W02 | Server-PT | LAN-PROCESAMIENTO | Spark worker | 172.16.0.132 | 255.255.255.192 | 172.16.0.129 |
| SPARK-W03 | Server-PT | LAN-PROCESAMIENTO | Spark worker | 172.16.0.133 | 255.255.255.192 | 172.16.0.129 |
| SPARK-W04 | Server-PT | LAN-PROCESAMIENTO | Spark worker | 172.16.0.134 | 255.255.255.192 | 172.16.0.129 |
| MP-NODE-01 | Server-PT | LAN-PROCESAMIENTO | Nodo multiprocessing (walk-forward) | 172.16.0.135 | 255.255.255.192 | 172.16.0.129 |
| MP-NODE-02 | Server-PT | LAN-PROCESAMIENTO | Nodo multiprocessing (Monte Carlo) | 172.16.0.136 | 255.255.255.192 | 172.16.0.129 |
| DB-PG-01 | Server-PT | LAN-ALMACENAMIENTO | PostgreSQL primario | 172.16.0.226 | 255.255.255.240 | 172.16.0.225 |
| DB-PG-02 | Server-PT | LAN-ALMACENAMIENTO | PostgreSQL réplica | 172.16.0.227 | 255.255.255.240 | 172.16.0.225 |
| NAS-LAKE-01 | Server-PT | LAN-ALMACENAMIENTO | Data lake (CSV/Parquet) | 172.16.0.228 | 255.255.255.240 | 172.16.0.225 |
| BACKUP-01 | Server-PT | LAN-ALMACENAMIENTO | Backup | 172.16.0.229 | 255.255.255.240 | 172.16.0.225 |
| WEB-STREAMLIT-01 | Server-PT | LAN-VISUALIZACION | Dashboard Streamlit :8501 | 172.16.0.242 | 255.255.255.240 | 172.16.0.241 |
| PBI-GATEWAY-01 | Server-PT | LAN-VISUALIZACION | Gateway Power BI | 172.16.0.243 | 255.255.255.240 | 172.16.0.241 |
| TABLEAU-SRV-01 | Server-PT | LAN-VISUALIZACION | Tableau Server | 172.16.0.244 | 255.255.255.240 | 172.16.0.241 |
| API-REST-01 | Server-PT | LAN-VISUALIZACION | API de métricas | 172.16.0.245 | 255.255.255.240 | 172.16.0.241 |
| DMZ-PROXY-01 | Server-PT | LAN-DMZ | Proxy inverso HTTPS (solo reportes publicados) | 172.16.1.10 | 255.255.255.248 | 172.16.1.9 |
| DMZ-SFTP-01 | Server-PT | LAN-DMZ | SFTP de solo lectura: exportes BI anonimizados | 172.16.1.11 | 255.255.255.248 | 172.16.1.9 |
| NOC-ADMIN-01 | PC-PT | LAN-GESTION | Estación de administración | 172.16.1.2 | 255.255.255.248 | 172.16.1.1 |
| SYSLOG-SNMP-01 | Server-PT | LAN-GESTION | Syslog / SNMP | 172.16.1.3 | 255.255.255.248 | 172.16.1.1 |
| SW2 | 2960-24TT | LAN-GESTION | SVI de gestión del switch | 172.16.1.4 | 255.255.255.248 | 172.16.1.1 |
| SW3 | 2960-24TT | LAN-ANALISTAS | SVI de gestión del switch | 172.16.0.126 | 255.255.255.128 | 172.16.0.1 |
| PC-ANALISTA-xx | PC-PT | LAN-ANALISTAS | Clientes por DHCP (.10–.125) | 172.16.0.10 | 255.255.255.128 | 172.16.0.1 |
| BROKER-MT5-SRV | Server-PT | Internet (simulado) | Servidor del broker MT5 | 198.51.100.2 | 255.255.255.248 | 198.51.100.1 |

---

## 3. Construcción en Packet Tracer

### Paso 1. Dispositivos

1. **Routers:** 4 × *ISR 2911* llamados R1, R2, R3 y R4.
   - En R1, R3 y R4: apagar el equipo (botón *Power* en la pestaña *Physical*), arrastrar el módulo **HWIC-2T**
     a una ranura libre y volver a encenderlo. Esto agrega `Serial0/0/0` y `Serial0/0/1`.
2. **Switches:** 3 × *2960-24TT* llamados SW1, SW2 y SW3, más un 2960 sin configurar (SW-DMZ) para los dos servidores de la DMZ.
3. **Finales:** los *Server-PT* y *PC-PT* de la tabla 2.3. Para el demo bastan 2–3 PC analistas y 2 Spark workers.

### Paso 2. Cableado

| Desde | Puerto | Hacia | Puerto | Cable |
|---|---|---|---|---|
| R1 | G0/0 | SW1 | G0/1 | Cobre directo |
| R2 | G0/0 | SW2 | G0/1 | Cobre directo (trunk) |
| R3 | G0/0 | SW3 | G0/1 | Cobre directo (trunk) |
| R1 | G0/1 | R2 | G0/1 | Cobre cruzado |
| R2 | G0/2 | R3 | G0/2 | Cobre cruzado |
| **R1** | S0/0/0 | R3 | S0/0/0 | **Serial DCE, conectado primero en R1** |
| **R4** | S0/0/0 | R1 | S0/0/1 | **Serial DCE, conectado primero en R4** |
| R4 | G0/0 | BROKER-MT5-SRV | Fa0 | Cobre directo |
| R4 | G0/1 | SW-DMZ (2960, sin configurar, VLAN 1) | G0/1 | Cobre directo |
| DMZ-PROXY-01 / DMZ-SFTP-01 | Fa0 | SW-DMZ | Fa0/1–Fa0/2 | Cobre directo |
| Servidores de ingesta | Fa0 | SW1 | Fa0/1–Fa0/4 | Cobre directo |
| Spark / MP-NODE | Fa0 | SW2 | Fa0/1–Fa0/16 (VLAN 20) | Cobre directo |
| NOC / SYSLOG | Fa0 | SW2 | Fa0/17–Fa0/24 (VLAN 99) | Cobre directo |
| DB / NAS / Backup | Fa0 | SW3 | Fa0/1–Fa0/4 (VLAN 30) | Cobre directo |
| Web / PBI / Tableau / API | Fa0 | SW3 | Fa0/5–Fa0/8 (VLAN 31) | Cobre directo |
| PC analistas | Fa0 | SW3 | Fa0/9–Fa0/24 (VLAN 40) | Cobre directo |

> El extremo DCE de un enlace serial es el que lleva `clock rate`. Las configuraciones generadas ponen
> `clock rate 128000` en **R1 S0/0/0** y en **R4 S0/0/0**. Si el cable quedó al revés, mueve esa línea al otro
> extremo. Para saber cuál es el DCE: `show controllers serial 0/0/0`.

### Paso 3. Configurar los switches

Abre la CLI de cada switch y pega el archivo completo:

- `docs/network/generated/configs/SW1.txt` (VLAN 10)
- `docs/network/generated/configs/SW2.txt` (VLAN 20 y 99, trunk hacia R2)
- `docs/network/generated/configs/SW3.txt` (VLAN 30, 31 y 40, trunk hacia R3)

### Paso 4. Configurar los routers (OSPF)

Pega en la CLI de cada router, en este orden: R4, R1, R2, R3.

- `docs/network/generated/configs/R1_ospf.txt` … `R4_ospf.txt`

Cada archivo incluye: hostname, seguridad básica (`enable secret`, usuario local, SSH v2), loopback de Router-ID,
interfaces y subinterfaces 802.1Q, autenticación MD5 de OSPF, `router ospf 10` con `passive-interface` en las LAN y,
según el router:

- **R3:** pool DHCP `ANALISTAS` y la ACL extendida `ACL_ANALISTAS`.
- **R4:** NAT overload, NAT estático del proxy (`198.51.100.3:443`), `ACL_BORDE_IN`, `ACL_DMZ_IN`, ruta por defecto y `default-information originate`.

> **Cambia `CambiarEstaClave!`** antes de la entrega. La clave OSPF (`UST-OSPF-2026`) debe ser la misma en ambos
> extremos de cada enlace.

### Paso 5. Hosts

- Servidores: *Desktop → IP Configuration → Static* con los valores de la tabla 2.3.
- PC analistas: *Desktop → IP Configuration → DHCP*. Deben recibir una IP en 172.16.0.10–.125 con gateway 172.16.0.1.
- WEB-STREAMLIT-01: *Services → HTTP* en **On** (permite probar la ACL desde un analista).

---

## 4. Verificación

| # | Comando (dónde) | Resultado esperado |
|---|---|---|
| 1 | `show ip interface brief` (todos) | Interfaces en *up/up* con las IP de la tabla 2.2 |
| 2 | `show ip ospf neighbor` (R1) | **3 vecinos FULL**: 10.255.0.2 (G0/1), 10.255.0.3 (S0/0/0), 10.255.0.4 (S0/0/1) |
| 3 | `show ip ospf interface brief` (R1) | Costo **10** en G0/1 y **6476** en las seriales |
| 4 | `show ip route ospf` (R1) | Rutas `O` hacia las LAN de R2/R3 vía 172.16.1.18 (GigE); `O*E2 0.0.0.0/0` vía R4 |
| 5 | `show ip protocols` (R2) | `Routing Protocol is "ospf 10"`, Router ID 10.255.0.2, interfaces pasivas listadas |
| 6 | `ping 172.16.0.130` (desde ING-MT5-01) | Éxito: ingesta → Spark master |
| 7 | `tracert 172.16.0.226` (desde ING-MT5-01) | 172.16.0.193 → 172.16.1.18 → 172.16.1.22 → 172.16.0.226 (ruta GigE por R2) |
| 8 | `show ip dhcp binding` (R3) | Una lease por PC analista |
| 9 | Navegador en PC-ANALISTA → `http://172.16.0.242` | Abre la página de WEB-STREAMLIT-01 |
| 10 | `ping 172.16.0.226` (desde PC-ANALISTA) | **Falla** (ACL: analistas → DB bloqueado). `show access-lists` en R3 muestra coincidencias en la línea `deny` |
| 11 | `ping 198.51.100.2` (desde ING-MT5-01) y luego `show ip nat translations` (R4) | Éxito; la traducción muestra la IP interna 172.16.0.194 → 198.51.100.1 |
| 12 | `ping 172.16.0.226` (desde DMZ-PROXY-01) | **Falla** (`ACL_DMZ_IN`: DMZ → red interna denegado). `show access-lists ACL_DMZ_IN` muestra coincidencias en el `deny` |
| 13 | HTTP a `172.16.0.245:8000` (desde DMZ-PROXY-01) | Éxito: único flujo DMZ → interior permitido (API de solo lectura) |
| 14 | HTTPS a `198.51.100.3` (desde BROKER-MT5-SRV) | Éxito (NAT estático + `permit tcp any host 198.51.100.3 eq 443`); cualquier otro puerto o host interno falla |

### 4.1 Tolerancia a fallos (failover OSPF)

1. Desde ING-MT5-01: `ping -t 172.16.0.226` (ping continuo).
2. En R1: `interface g0/1` → `shutdown`.
3. Se pierden pocos paquetes mientras OSPF reconverge (*dead interval* 40 s en enlaces broadcast, menos si la
   interfaz cae físicamente). Luego el tráfico sigue por **R1 S0/0/0 → R3**.
4. Verifica con `tracert 172.16.0.226`: ahora el salto es 172.16.1.26. `show ip route` en R1 muestra el costo 6476.
5. Restaura con `no shutdown`. OSPF vuelve a preferir la ruta GigE (costo 20 < 6476).

### 4.2 Alternativa EIGRP (opcional, para comparar en la sustentación)

En cada router: `no router ospf 10` y luego pega `configs/Rx_eigrp_alternativa.txt` (AS 100, `no auto-summary`,
mismas interfaces pasivas; R4 hace `redistribute static` para propagar la ruta por defecto).
Verifica con `show ip eigrp neighbors` y `show ip route eigrp`. Las rutas aparecen como `D`, y la ruta por defecto
redistribuida como `D*EX`.

| Criterio | OSPF (elegido) | EIGRP |
|---|---|---|
| Tipo | Estado de enlace (Dijkstra) | Vector distancia avanzado (DUAL) |
| Estándar | Abierto (IETF RFC 2328) | Cisco, publicado como RFC 7868 informativo |
| Métrica | Costo = referencia / ancho de banda | Compuesta (ancho de banda + retardo) |
| Convergencia | Rápida (SPF) | Muy rápida (feasible successor precalculado) |
| Por qué OSPF aquí | Multivendor, jerárquico por áreas si el clúster crece y costo explícito para forzar el respaldo serial | — |

---

## 5. Relación con el sistema de datos

| Zona | Componente de software del repositorio | Tráfico principal |
|---|---|---|
| 1 · Ingesta | `live.py` / `data.py` (polling MT5 con cierre UTC estricto) | MT5 → ING-MT5 (vía NAT R4); ING → DB (escritura de velas) |
| 2 · Procesamiento | `parallel/` (multiprocessing), `walkforward.py`, `montecarlo.py`, `distributed/spark_job.py` | DB/NAS → workers (lectura masiva); *shuffle* intra-VLAN 20 |
| 3 · Almacenamiento | `data/processed/` (escenarios, star schema BI), `artifacts/` | Workers → NAS (resultados); DB ↔ réplica |
| 3 · Visualización | `frontend/` (Streamlit), Power BI / Tableau sobre `data/processed/bi/` | Analistas → WEB:8501/443 (ACL) |
| DMZ (R4) | Reportes exportados sin credenciales ni datos de cuenta; proxy HTTPS | Exterior → DMZ:443 (NAT estático); DMZ → API:8000 solo lectura |

### 5.1 Segmento → componente → control (generado)

| Segmento | Componente real del pipeline | Módulo / artefacto | Control de seguridad |
|---|---|---|---|
| LAN-INGESTA | Ingesta de velas OHLCV (MT5 → CSV con manifiesto SHA-256) | data_sources.py · data/raw/MANIFEST.json | Solo salida a broker por NAT overload; retorno solo TCP established; NTP local para cierres UTC |
| LAN-PROCESAMIENTO | Features, etiquetado neto, walk-forward, Spark y multiprocessing | benchmark_real.py · experiments.py · distributed/spark_job.py | Inaccesible desde analistas (deny en ACL_ANALISTAS); solo OSPF autenticado entre routers |
| LAN-ALMACENAMIENTO | Registro de experimentos, tablas BI, data lake | reports/experiments/registry.jsonl · data/processed/bi | Inaccesible desde analistas y DMZ; backup separado |
| LAN-VISUALIZACION | Streamlit Command Center, gateway Power BI/Tableau, API de solo lectura | frontend/ · docs/dashboards | Analistas: solo 80/443/8501/8000; DMZ: solo 8000 de solo lectura |
| LAN-ANALISTAS | Consumidores del dashboard (pymes/tesorería) | navegador → Streamlit/BI | DHCP acotado; ACL_ANALISTAS de entrada |
| LAN-GESTION | Monitoreo: syslog, SNMP, administración SSH | infrastructure en Streamlit (rendimiento/estado) | SSH v2 only, login local, VLAN 99 aislada |
| LAN-DMZ | Publicación controlada de reportes (proxy HTTPS, SFTP anonimizado) | reportes exportados sin credenciales ni datos de cuenta | ACL_DMZ_IN: deny DMZ→red interna salvo tcp/8000 a visualización; solo 443 entra desde fuera por NAT estático |

### 5.2 Pruebas de conectividad esperadas (generado)

| Origen | Destino | Protocolo | Resultado esperado |
|---|---|---|---|
| ING-MT5-01 | BROKER-MT5-SRV 198.51.100.2 | ping / tcp | OK (NAT overload en R4) |
| ING-MT5-01 | SPARK-MASTER 172.16.0.130 | ping | OK (OSPF R1-R2) |
| SPARK-MASTER | DB-PG-01 172.16.0.226 | ping / tcp 5432 | OK (OSPF R2-R3) |
| PC-ANALISTA-xx | WEB-STREAMLIT-01 172.16.0.242 | tcp 8501 | OK (permit en ACL_ANALISTAS) |
| PC-ANALISTA-xx | DB-PG-01 172.16.0.226 | ping / tcp 5432 | BLOQUEADO (deny hacia LAN-ALMACENAMIENTO) |
| PC-ANALISTA-xx | SPARK-MASTER 172.16.0.130 | ping | BLOQUEADO (deny hacia LAN-PROCESAMIENTO) |
| BROKER-MT5-SRV | DMZ-PROXY-01 (198.51.100.3) | tcp 443 | OK (NAT estático + permit en ACL_BORDE_IN) |
| BROKER-MT5-SRV | ING-MT5-01 172.16.0.194 | ping / tcp | BLOQUEADO (sin NAT ni permit entrante) |
| DMZ-PROXY-01 | API-REST-01 172.16.0.245 | tcp 8000 | OK (único permit de ACL_DMZ_IN hacia dentro) |
| DMZ-PROXY-01 | DB-PG-01 172.16.0.226 | ping / tcp 5432 | BLOQUEADO (deny DMZ → red interna) |
| NOC-ADMIN-01 | R1/R2/R3/R4 (loopback) | ssh | OK (SSH v2, login local); telnet rechazado |

