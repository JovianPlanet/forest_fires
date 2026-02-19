#!/usr/bin/env python3
"""
Script de diagnóstico para verificar la disponibilidad de GPU y CUDA
"""

import sys
import subprocess
import platform

def check_system_info():
    """Verificar información del sistema"""
    print("=== INFORMACIÓN DEL SISTEMA ===")
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.architecture()}")
    print()

def check_nvidia_driver():
    """Verificar si nvidia-smi está disponible"""
    print("=== VERIFICACIÓN DE DRIVER NVIDIA ===")
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
        print("✓ nvidia-smi disponible")
        print("Información de GPU:")
        print(result.stdout)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("✗ nvidia-smi no disponible o falló")
        print(f"Error: {e}")
        return False
    return True

def check_cuda_toolkit():
    """Verificar CUDA toolkit"""
    print("=== VERIFICACIÓN DE CUDA TOOLKIT ===")
    try:
        result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True, check=True)
        print("✓ CUDA Toolkit instalado")
        print(result.stdout)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("✗ CUDA Toolkit no encontrado")
        print(f"Error: {e}")
        return False

def check_pytorch():
    """Verificar instalación de PyTorch"""
    print("=== VERIFICACIÓN DE PYTORCH ===")
    try:
        import torch
        print("✓ PyTorch instalado")
        print(f"Versión de PyTorch: {torch.__version__}")
        
        # Verificar compilación CUDA
        print(f"Compilado con CUDA: {torch.cuda.is_available()}")
        print(f"Versión CUDA de PyTorch: {torch.version.cuda}")
        
        if torch.cuda.is_available():
            print(f"Número de GPUs disponibles: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"  Memoria total: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
                print(f"  Compute capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
        else:
            print("✗ CUDA no disponible en PyTorch")
            
        return torch.cuda.is_available()
        
    except ImportError as e:
        print("✗ PyTorch no instalado")
        print(f"Error: {e}")
        return False

def test_gpu_computation():
    """Realizar una prueba simple de computación en GPU"""
    print("=== PRUEBA DE COMPUTACIÓN EN GPU ===")
    try:
        import torch
        
        if not torch.cuda.is_available():
            print("✗ CUDA no disponible para pruebas")
            return False
            
        # Crear tensores en GPU
        device = torch.device("cuda:0")
        print(f"Usando dispositivo: {device}")
        
        # Prueba simple de multiplicación de matrices
        print("Realizando prueba de multiplicación de matrices...")
        a = torch.randn(1000, 1000).to(device)
        b = torch.randn(1000, 1000).to(device)
        
        import time
        start_time = time.time()
        c = torch.matmul(a, b)
        torch.cuda.synchronize()  # Asegurar que la operación termine
        end_time = time.time()
        
        print(f"✓ Prueba exitosa en GPU")
        print(f"Tiempo de cálculo: {end_time - start_time:.4f} segundos")
        print(f"Resultado shape: {c.shape}")
        
        # Verificar memoria GPU
        print(f"Memoria GPU usada: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"Memoria GPU reservada: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"✗ Error en prueba GPU: {e}")
        return False

def check_other_libraries():
    """Verificar otras librerías relacionadas con ML"""
    print("=== VERIFICACIÓN DE OTRAS LIBRERÍAS ===")
    
    libraries = [
        ('numpy', 'numpy'),
        ('pandas', 'pandas'), 
        ('scikit-learn', 'sklearn'),
        ('xgboost', 'xgboost')
    ]
    
    for lib_name, import_name in libraries:
        try:
            lib = __import__(import_name)
            version = getattr(lib, '__version__', 'Unknown')
            print(f"✓ {lib_name}: {version}")
        except ImportError:
            print(f"✗ {lib_name}: No instalado")

def main():
    """Función principal de diagnóstico"""
    print("DIAGNÓSTICO DE GPU Y ENTORNO PYTORCH")
    print("=" * 50)
    print()
    
    # Ejecutar todas las verificaciones
    check_system_info()
    nvidia_ok = check_nvidia_driver()
    cuda_ok = check_cuda_toolkit()
    pytorch_ok = check_pytorch()
    
    if pytorch_ok:
        test_gpu_computation()
    
    check_other_libraries()
    
    print("\n" + "=" * 50)
    print("RESUMEN:")
    print(f"Driver NVIDIA: {'✓' if nvidia_ok else '✗'}")
    print(f"CUDA Toolkit: {'✓' if cuda_ok else '✗'}")
    print(f"PyTorch con CUDA: {'✓' if pytorch_ok else '✗'}")
    
    if not pytorch_ok:
        print("\nRECOMENDACIONES:")
        if not nvidia_ok:
            print("1. Instalar drivers NVIDIA más recientes")
        if not cuda_ok:
            print("2. Instalar CUDA Toolkit")
        print("3. Reinstalar PyTorch con soporte CUDA:")
        print("   pip uninstall torch torchvision torchaudio")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")

if __name__ == "__main__":
    main()