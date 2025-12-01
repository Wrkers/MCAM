@echo off
REM Windows快速环境设置脚本

echo ==========================================
echo TA-MCAM 项目环境设置脚本 (Windows)
echo ==========================================

REM 检查conda是否安装
where conda >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo 错误: conda未安装。请先安装Anaconda或Miniconda。
    pause
    exit /b 1
)

echo ✓ Conda已安装

REM 创建虚拟环境
echo.
echo 步骤1: 创建conda虚拟环境...
set /p python_version="请输入Python版本 (3.8/3.9/3.10，默认3.9): "
if "%python_version%"=="" set python_version=3.9

call conda create -n tamcam python=%python_version% -y
if %ERRORLEVEL% NEQ 0 (
    echo 错误: 创建虚拟环境失败
    pause
    exit /b 1
)
echo ✓ 虚拟环境创建成功

REM 激活环境
echo.
echo 步骤2: 激活虚拟环境...
call conda activate tamcam
if %ERRORLEVEL% NEQ 0 (
    echo 错误: 激活虚拟环境失败
    pause
    exit /b 1
)
echo ✓ 虚拟环境已激活

REM 检查CUDA
echo.
echo 步骤3: 检查CUDA版本...
where nvidia-smi >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    nvidia-smi --query-gpu=driver_version --format=csv,noheader
    echo 请根据上面的CUDA版本选择PyTorch安装命令
    set /p cuda_version="CUDA版本 (11.8/12.1/cpu，默认11.8): "
    if "%cuda_version%"=="" set cuda_version=11.8
) else (
    echo 未检测到NVIDIA GPU，将安装CPU版本
    set cuda_version=cpu
)

REM 安装PyTorch
echo.
echo 步骤4: 安装PyTorch...
if "%cuda_version%"=="cpu" (
    call conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
) else if "%cuda_version%"=="11.8" (
    call conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
) else if "%cuda_version%"=="12.1" (
    call conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
) else (
    echo 使用默认CUDA 11.8
    call conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
)

if %ERRORLEVEL% NEQ 0 (
    echo 错误: PyTorch安装失败
    pause
    exit /b 1
)
echo ✓ PyTorch安装完成

REM 验证PyTorch
echo.
echo 步骤5: 验证PyTorch安装...
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

REM 安装项目依赖
echo.
echo 步骤6: 安装项目依赖...
python -m pip install --upgrade pip
pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo 错误: 项目依赖安装失败
    pause
    exit /b 1
)
echo ✓ 项目依赖安装完成

REM 验证安装
echo.
echo 步骤7: 验证安装...
python -c "import torch; import numpy; import yaml; import nibabel; print('✓ 所有核心库导入成功')"
python -c "from models import TAMCAM; from models.baselines import RFNet_TAMCAM, UNet3D_TAMCAM; print('✓ 项目模块导入成功')"

echo.
echo ==========================================
echo 环境设置完成！
echo ==========================================
echo.
echo 使用以下命令激活环境:
echo   conda activate tamcam
echo.
echo 运行测试:
echo   python tests/test_models.py
echo.
pause

