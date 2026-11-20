# Notebooks

Usa esta carpeta para exploración y visualización. La lógica reusable debe permanecer en `src/ml_trading_pipeline`; los notebooks solo deberían importar `run_pipeline` y los módulos de dominio.

Ejemplo:

```python
from ml_trading_pipeline import PipelineConfig, run_pipeline

results = run_pipeline(use_synthetic=True, config=PipelineConfig())
results["financial_metrics"]
```
