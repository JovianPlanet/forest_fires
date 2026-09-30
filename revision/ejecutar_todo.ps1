# Ejecuta el protocolo completo de revisión. Correr desde la raíz del repositorio (forest_fires\).
$ErrorActionPreference = "Stop"
$inicio = Get-Date
python -m revision.datos
python -m revision.run_escasez
python -m revision.run_calidad
python -m revision.run_portugal
python -m revision.analizar
Write-Host ("Terminado en {0:N1} horas" -f ((Get-Date) - $inicio).TotalHours)
