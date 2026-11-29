# Mirror of the OEL-rerun results that did not fit on Z: on 2026-11-29 08:21 (home-folder quota), rerun after the
# cleanup of old runs (cleanup_z_old_runs.py). Same robocopy options as mirror_20261129.log.
# Pairs: mc/0022 (S1), mc/0023 (M), the 20 C2 runs (ref 0023-0042 -> ref\_tert_oel\), the classification runs
# (-> mc\_classify_20261129_oel\). Log: mirror_20261129b.log. Check: mirror_check.py.
# Author: Manuel Schwenke / Claude Code (2026-11-29)
$ErrorActionPreference = 'Stop'
$F = 'F:\qOFO_oel_rerun\results\ch_11_case2_multisystem'
$Z = 'Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem'
$O = 'F:\qOFO_oel_rerun\_oel_rerun'
$log = Join-Path $PSScriptRoot 'mirror_20261129b.log'
$pairs = @(
    @("$F\mc\0022_2026-11-28_191857_run_mc_mc_oel_S1", "$Z\mc\0022_2026-11-28_191857_run_mc_mc_oel_S1"),
    @("$F\mc\0023_2026-11-28_210019_run_mc_mc_oel_M", "$Z\mc\0023_2026-11-28_210019_run_mc_mc_oel_M")
)
foreach ($d in Get-ChildItem "$F\ref" -Directory | Where-Object { $_.Name -match '^00(2[3-9]|3[0-9]|4[0-2])_2026-11-29_.*_run_ref_tert_oel_' }) {
    $pairs += ,@($d.FullName, "$Z\ref\_tert_oel\$($d.Name)")
}
$pairs += ,@("$O\classify\mc_S1M", "$Z\mc\_classify_20261129_oel\mc_S1M")
$pairs += ,@("$O\pulled\classify\mc_plain", "$Z\mc\_classify_20261129_oel\mc_plain")
$pairs += ,@("$O\pulled\classify\mc_s2", "$Z\mc\_classify_20261129_oel\mc_s2")
if ($pairs.Count -ne 25) { throw "expected 25 pairs, got $($pairs.Count)" }
$bad = 0
foreach ($p in $pairs) {
    robocopy $p[0] $p[1] *.* /S /E /DCOPY:DA /COPY:DAT /NP /MT:8 /R:2 /W:5 /NDL /NFL /UNILOG+:$log | Out-Null
    if ($LASTEXITCODE -ge 8) { $bad++; Write-Output "FAILED ($LASTEXITCODE): $($p[0])" } else { Write-Output "ok ($LASTEXITCODE): $($p[1])" }
}
foreach ($f in 'K_plain.console.log', 'K_s2.console.log') {
    Copy-Item "$O\pulled\classify\$f" "$Z\mc\_classify_20261129_oel\$f"
}
$pairs | ForEach-Object { "$($_[0])|$($_[1])" } | Set-Content -Encoding utf8 (Join-Path $PSScriptRoot 'mirror_pairs.txt')
Write-Output "pairs $($pairs.Count), failed $bad"
