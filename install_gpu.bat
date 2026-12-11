@echo off
REM Scan Edge 2.4 - install PyTorch (CUDA 12.8) for the Real-ESRGAN high-quality mode on NVIDIA GPUs
cd /d "%~dp0"
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.5.5 opencv-python-headless==5.1.0.95 Pillow==13.0.0
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
pause
