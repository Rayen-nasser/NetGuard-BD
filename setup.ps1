
# ==========================================
# NetGuard-BD - Development Environment
# ==========================================

# Project directory
$projectRoot = $PSScriptRoot
Set-Location $projectRoot

# Python 3.10 environment
$python310 = "$env:USERPROFILE\anaconda3\envs\py310\python.exe"

# Verify Python installation
if (-not (Test-Path $python310)) {
    throw "Python 3.10 not found: $python310"
}

# Avoid mixing standalone Spark with PySpark
$env:SPARK_HOME = $null
$env:SPARK_CONF_DIR = $null

# Configure PySpark
$env:PYSPARK_PYTHON = $python310
$env:PYSPARK_DRIVER_PYTHON = $python310

Write-Host "================================="
Write-Host " NetGuard-BD Environment Ready"
Write-Host "================================="
Write-Host "Project: $projectRoot"
Write-Host "Python:  $python310"
Write-Host "PySpark: $(& $python310 -c 'import pyspark; print(pyspark.__version__)')"
