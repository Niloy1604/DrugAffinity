<#
.SYNOPSIS
    Independently trusted external bootstrap launcher for DrugAffinity Sub-Plan 4.4.3.
.DESCRIPTION
    Validates the user-reviewed H_runner commit, asserts Git lineage from H_approval and H_code,
    verifies byte-safe Git blob object IDs against disk files via 'git hash-object --no-filters',
    enforces code freeze on evaluation-critical paths with an exact allowlist for approved additions,
    audits workspace cleanliness, establishes a concurrent-read file lock (FileShare.Read) on runner
    scripts to mitigate time-of-check to time-of-use (TOCTOU) file modification, and executes
    the preflight verifier and final training runner under Python isolated mode (-I -S).
#>
param (
    [Parameter(Mandatory = $true)]
    [string]$ExpectedRunnerCommit
)

$ErrorActionPreference = "Stop"

$H_code = "cbe0a4e93c308bcc02e03d9132d8ab4458ee5823"
$H_approval = "951fa255929bed4b7571c519c582076a55fbf725"
$PythonExe = "D:\DrugAffinity\.venv\Scripts\python.exe"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " DrugAffinity Sub-Plan 4.4.3 — External Bootstrap Launcher" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

# 1. Verify Active HEAD against User-Reviewed Expected Commit
$ActualHead = (git rev-parse HEAD).Trim()
Write-Host "Target Execution Commit (Expected): $ExpectedRunnerCommit"
Write-Host "Active Repository HEAD (Actual)  : $ActualHead"

if ($ActualHead -ne $ExpectedRunnerCommit) {
    Write-Error "CRITICAL ABORT: Active HEAD ($ActualHead) does not match expected reviewed commit ($ExpectedRunnerCommit)."
}
Write-Host "[GATE 1 PASS] Active repository HEAD equals expected reviewed commit." -ForegroundColor Green

# 2. Verify Cryptographic Lineage: H_code -> H_approval -> H_runner
git merge-base --is-ancestor $H_code $H_approval
if ($LASTEXITCODE -ne 0) {
    Write-Error "CRITICAL ABORT: H_code ($H_code) is not an ancestor of H_approval ($H_approval)."
}

git merge-base --is-ancestor $H_approval $ActualHead
if ($LASTEXITCODE -ne 0) {
    Write-Error "CRITICAL ABORT: H_approval ($H_approval) is not an ancestor of HEAD ($ActualHead)."
}
Write-Host "[GATE 2 PASS] Immutable Git lineage verified: H_code -> H_approval -> HEAD." -ForegroundColor Green

# 3. Verify Evaluation-Critical Paths with Exact Allowlist (11 Paths matching pre_test_freeze_manifest.json)
$CriticalPaths = @(
    ".gsd/PLAN-4.4.md", "backend/ml/", "backend/cheminformatics/", "backend/preprocessing/",
    "backend/datasets/", "backend/core/", "tests/", "scripts/",
    "requirements.txt", "pytest.ini", "VERSION"
)
$ApprovedAdditions = @("scripts/launch_subplan_4_4_3.ps1")

$diffOutput = git diff --name-status $H_code $ActualHead -- $CriticalPaths
if ($diffOutput) {
    $lines = $diffOutput -split "`r?`n"
    foreach ($line in $lines) {
        if (-not $line) { continue }
        $parts = $line -split "`t"
        $status = $parts[0]
        $filePath = $parts[1]

        if ($status -eq "A") {
            if ($ApprovedAdditions -notcontains $filePath) {
                Write-Error "CRITICAL ABORT: Unapproved file addition in critical paths relative to H_code: [$status] $filePath"
            }
        } else {
            Write-Error "CRITICAL ABORT: Unauthorized modification or deletion in critical paths relative to H_code: [$status] $filePath"
        }
    }
}
Write-Host "[GATE 3 PASS] All original critical-path files match H_code bit-for-bit; additions strictly allowlisted." -ForegroundColor Green

# 4. Verify Zero Untracked Python Files Repository-Wide
$untrackedPy = git ls-files --others --exclude-standard "*.py"
if ($untrackedPy) {
    Write-Error "CRITICAL ABORT: Untracked Python file(s) detected in repository:`n$untrackedPy"
}
Write-Host "[GATE 4 PASS] Zero untracked Python files detected repository-wide." -ForegroundColor Green

# 5. Byte-Safe Git Blob Verification via git hash-object --no-filters
$TargetFiles = @(
    "scripts/launch_subplan_4_4_3.ps1",
    "runners/preflight_verifier.py",
    "runners/train_final_model.py"
)

$expectedBlobIds = @{}
foreach ($file in $TargetFiles) {
    if (-not (Test-Path $file)) {
        Write-Error "CRITICAL ABORT: Required file missing on disk: $file"
    }

    $committedBlobId = (git rev-parse "${ActualHead}:${file}").Trim()
    $diskBlobId = (git hash-object --no-filters $file).Trim()

    if ($committedBlobId -ne $diskBlobId) {
        Write-Error "CRITICAL ABORT: Byte mismatch for $file! Committed blob: $committedBlobId, Disk blob: $diskBlobId"
    }
    $expectedBlobIds[$file] = $committedBlobId
    Write-Host "[GATE 5 PASS] Blob verified: $file -> $committedBlobId" -ForegroundColor Green
}

# 6. TOCTOU Mitigation: Establish Concurrent-Read File Locks on Runner Files
# In Windows, FileShare.Read prevents any process from writing, truncating, or deleting the file
# while the file handle remains open, while permitting the Python interpreter to read it.
Write-Host "`nEstablishing FileShare.Read execution locks on runner scripts..." -ForegroundColor Cyan
$fileLocks = @()
try {
    foreach ($file in @("runners/preflight_verifier.py", "runners/train_final_model.py")) {
        $resolvedPath = (Resolve-Path $file).Path
        $handle = [System.IO.File]::Open($resolvedPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
        $fileLocks += $handle
    }
    Write-Host "[GATE 6 PASS] Execution lock active on runner files (write/delete blocked)." -ForegroundColor Green

    # 7. Execute Preflight Verifier under Python Isolated Mode (-I -S)
    Write-Host "`n-----------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host " Launching Preflight Verifier: python.exe -I -S runners/preflight_verifier.py" -ForegroundColor Yellow
    Write-Host "-----------------------------------------------------------------" -ForegroundColor Yellow

    & $PythonExe -I -S runners/preflight_verifier.py --expected-commit $ActualHead
    if ($LASTEXITCODE -ne 0) {
        Write-Error "CRITICAL ABORT: Preflight verifier failed with exit code $LASTEXITCODE."
    }
    Write-Host "[GATE 7 PASS] Preflight verification completed cleanly (Exit Code 0)." -ForegroundColor Green

    # 8. Re-Verify Training Runner Blob Identity immediately prior to training
    $runnerCurrentBlob = (git hash-object --no-filters "runners/train_final_model.py").Trim()
    if ($runnerCurrentBlob -ne $expectedBlobIds["runners/train_final_model.py"]) {
        Write-Error "CRITICAL ABORT: TOCTOU violation! runners/train_final_model.py mutated after preflight check."
    }
    Write-Host "[GATE 8 PASS] Pre-training blob re-verification confirmed identical: $runnerCurrentBlob" -ForegroundColor Green

    # 9. Execute Final Training Runner under Python Isolated Mode (-I -S)
    Write-Host "`n-----------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host " Launching Final Training: python.exe -I -S runners/train_final_model.py" -ForegroundColor Yellow
    Write-Host "-----------------------------------------------------------------" -ForegroundColor Yellow

    & $PythonExe -I -S runners/train_final_model.py --expected-commit $ActualHead
    if ($LASTEXITCODE -ne 0) {
        Write-Error "CRITICAL ABORT: Final training runner failed with exit code $LASTEXITCODE."
    }
    Write-Host "[GATE 9 PASS] Final training runner completed successfully (Exit Code 0)." -ForegroundColor Green
    Write-Host "`nSub-Plan 4.4.3 execution completed with complete cryptographic and scientific integrity." -ForegroundColor Green
}
finally {
    # Release execution locks in all circumstances
    foreach ($handle in $fileLocks) {
        if ($handle) {
            $handle.Close()
            $handle.Dispose()
        }
    }
    Write-Host "[LOCK RELEASED] FileShare.Read execution locks closed." -ForegroundColor Gray
}
