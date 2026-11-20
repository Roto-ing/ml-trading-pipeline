| Segmento | Componente real del pipeline | Módulo / artefacto | Control de seguridad |
|---|---|---|---|
| LAN-INGESTA | Ingesta de velas OHLCV (MT5 → CSV con manifiesto SHA-256) | data_sources.py · data/raw/MANIFEST.json | Solo salida a broker por NAT overload; retorno solo TCP established; NTP local para cierres UTC |
| LAN-PROCESAMIENTO | Features, etiquetado neto, walk-forward, Spark y multiprocessing | benchmark_real.py · experiments.py · distributed/spark_job.py | Inaccesible desde analistas (deny en ACL_ANALISTAS); solo OSPF autenticado entre routers |
| LAN-ALMACENAMIENTO | Registro de experimentos, tablas BI, data lake | reports/experiments/registry.jsonl · data/processed/bi | Inaccesible desde analistas y DMZ; backup separado |
| LAN-VISUALIZACION | Streamlit Command Center, gateway Power BI/Tableau, API de solo lectura | frontend/ · docs/dashboards | Analistas: solo 80/443/8501/8000; DMZ: solo 8000 de solo lectura |
| LAN-ANALISTAS | Consumidores del dashboard (pymes/tesorería) | navegador → Streamlit/BI | DHCP acotado; ACL_ANALISTAS de entrada |
| LAN-GESTION | Monitoreo: syslog, SNMP, administración SSH | infrastructure en Streamlit (rendimiento/estado) | SSH v2 only, login local, VLAN 99 aislada |
| LAN-DMZ | Publicación controlada de reportes (proxy HTTPS, SFTP anonimizado) | reportes exportados sin credenciales ni datos de cuenta | ACL_DMZ_IN: deny DMZ→red interna salvo tcp/8000 a visualización; solo 443 entra desde fuera por NAT estático |
