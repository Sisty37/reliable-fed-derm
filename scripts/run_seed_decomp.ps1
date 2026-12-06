# E11 seed decomposition (protocol v0.13, Section 5d): split seeds 0-2 x training seeds 0-2, both split types,
# FedAvg 9 rounds, models A, A-frozen and B. The diagonal runs (training seed = split seed) already exist;
# this script trains the 6 off-diagonal runs per split type and model.
#   model A (GPU, about 22 min per run): 12 runs, about 4.5 h
#   models A-frozen and B (linear heads on stored embeddings): 24 runs, a few minutes each
# From the repo folder:  powershell -ExecutionPolicy Bypass -File scripts\run_seed_decomp.ps1
# Finished runs are skipped, so the script can be restarted after an interruption.
$ErrorActionPreference = "Stop"
# frozen encoders first (fast)
foreach ($kind in "image", "lesion") {
    foreach ($k in 0..2) {
        $split = "splits\e1\resplit_${kind}_seed${k}_val.csv"
        foreach ($t in 0..2) {
            if ($t -eq $k) { continue }
            foreach ($enc in "effb0", "panderm") {
                if (-not (Test-Path "runs\resplit_${kind}_seed${k}_val\${enc}frozen_fedavg_r9_s$t\metrics.json")) {
                    python scripts\train_linear.py --encoder $enc --method fedavg --seed $t --split $split
                    if ($LASTEXITCODE -ne 0) { throw "E11 failed: $enc split $kind seed $k training seed $t" }
                }
            }
        }
    }
}
Write-Host "E11 frozen-encoder runs done"
# model A
foreach ($kind in "lesion", "image") {
    foreach ($k in 0..2) {
        $split = "splits\e1\resplit_${kind}_seed${k}_val.csv"
        foreach ($t in 0..2) {
            if ($t -eq $k) { continue }
            if (-not (Test-Path "runs\resplit_${kind}_seed${k}_val\fedavg_r9_s$t\metrics.json")) {
                python scripts\train_fl.py --method fedavg --seed $t --split $split
                if ($LASTEXITCODE -ne 0) { throw "E11 model A failed: split $kind seed $k training seed $t" }
            }
        }
    }
}
Write-Host "E11 model A runs done"
