# Configuración de GPU para PyTorch

## Sistema Verificado
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (4GB)
- **Driver NVIDIA**: 581.80
- **CUDA Toolkit**: 13.0
- **Python**: 3.12.10
- **SO**: Windows 11

## Instalación del Entorno

### 1. Crear y activar entorno virtual
```powershell
# Crear entorno virtual (si no existe)
python -m venv .venv

# Activar entorno virtual
.\.venv\Scripts\Activate.ps1
```

### 2. Instalar PyTorch con CUDA
```powershell
# IMPORTANTE: Instalar PyTorch PRIMERO con soporte CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Instalar el resto de dependencias
```powershell
# Instalar resto de paquetes
pip install -r requirements.txt
```

### 4. Verificar instalación
```powershell
# Ejecutar script de diagnóstico
python src/models/gpu_test.py
```

## Uso de GPU en el código

### Verificar disponibilidad
```python
import torch

# Verificar si CUDA está disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando: {device}")

# Información de la GPU
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memoria total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
```

### Mover tensores a GPU
```python
# Crear tensor en GPU
tensor = torch.randn(1000, 1000).to(device)

# O crear directamente en GPU
tensor = torch.randn(1000, 1000, device=device)
```

### Mover modelos a GPU
```python
# Para modelos PyTorch
model = MyModel()
model = model.to(device)

# Para modelos scikit-learn con CuML (opcional)
# pip install cuml-cu12
```

## Solución de Problemas

### Error: "CUDA out of memory"
- Reducir batch_size
- Usar `torch.cuda.empty_cache()` para limpiar memoria
- Procesar datos en chunks más pequeños

### Error: "CUDA not available"
- Verificar que PyTorch esté instalado con CUDA: `torch.version.cuda`
- Reinstalar PyTorch con: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`

### Verificar versiones
```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
```

## Rendimiento Esperado
- **CPU**: Multiplicación 1000x1000 matrices ~2-5 segundos
- **GPU**: Multiplicación 1000x1000 matrices ~0.1-0.2 segundos
- **Aceleración**: 10-50x dependiendo de la operación

## Archivos Importantes
- `src/models/gpu_test.py`: Script de diagnóstico completo
- `requirements.txt`: Dependencias con versiones verificadas
- Este archivo: Instrucciones de configuración