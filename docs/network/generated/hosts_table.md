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
