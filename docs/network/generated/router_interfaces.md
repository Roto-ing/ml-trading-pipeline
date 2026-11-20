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
