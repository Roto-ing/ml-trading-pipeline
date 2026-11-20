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
