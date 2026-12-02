$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $repositoryRoot
try {
    Write-Host "Building the native audio test executable..."
    $buildOutput = & cargo test -p z-ideal-audio --all-features --no-run --message-format=json 2>&1
    if ($LASTEXITCODE -ne 0) {
        $buildOutput | ForEach-Object { Write-Host $_ }
        throw "Failed to build the native audio test executable (exit $LASTEXITCODE)."
    }

    $artifact = $buildOutput |
        ForEach-Object {
            try { $_ | ConvertFrom-Json -ErrorAction Stop }
            catch { $null }
        } |
        Where-Object {
            $_ -and $_.reason -eq "compiler-artifact" -and
            $_.target.name -eq "z_ideal_audio" -and
            $_.target.test -eq $true -and $_.executable
        } |
        Select-Object -Last 1

    if (-not $artifact) {
        throw "Cargo did not report the z_ideal_audio test executable."
    }

    $testExecutable = [string]$artifact.executable
    Write-Host "Launching native default-device lifecycle test: $testExecutable"
    $process = Start-Process -FilePath $testExecutable -ArgumentList @("tests::native_default_device_smoke_test", "--ignored", "--exact", "--nocapture") -WorkingDirectory $repositoryRoot -NoNewWindow -PassThru

    $loadedModules = @{}
    while (-not $process.HasExited) {
        try {
            $process.Refresh()
            foreach ($module in $process.Modules) {
                $loadedModules[$module.FileName] = $true
            }
        }
        catch {
            Write-Verbose "A module snapshot was temporarily unavailable: $_"
        }
        Start-Sleep -Milliseconds 50
    }

    $process.WaitForExit()
    $process.Refresh()
    try {
        foreach ($module in $process.Modules) {
            $loadedModules[$module.FileName] = $true
        }
    }
    catch {
        Write-Verbose "The final module snapshot was unavailable: $_"
    }

    Write-Host "Native audio process exit code: $($process.ExitCode)"
    Write-Host "Modules observed while the native audio device was active:"
    $loadedModules.Keys | Sort-Object | ForEach-Object { Write-Host "  $_" }

    if ($process.ExitCode -ne 0) {
        throw "Native default audio device smoke test failed (exit $($process.ExitCode))."
    }
    if ($loadedModules.Count -eq 0) {
        throw "No loaded process modules were observed during native audio startup."
    }
}
finally {
    Pop-Location
}
