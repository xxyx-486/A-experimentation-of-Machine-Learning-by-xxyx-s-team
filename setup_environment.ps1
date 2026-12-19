$ErrorActionPreference = "Stop"

$python = "D:\软件\python\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $launcher) {
        throw "未找到 Python 3.13。请安装 Python 3.13 后重新运行。"
    }
    $python = (& py -3.13 -c "import sys; print(sys.executable)").Trim()
}

Write-Host "使用解释器：$python"
& $python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "依赖安装失败。"
}

& $python -c "import numpy, pandas, sklearn, matplotlib; from sklearn.ensemble import VotingClassifier; print('Python 环境检查通过'); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('matplotlib', matplotlib.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "环境检查失败。"
}
