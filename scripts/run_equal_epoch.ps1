# Post hoc equal-epoch control (review of 11 Dec 2026): FedAvg linear heads of models A-frozen and B with
# local updates per client proportional to its training size (same total updates per round as the protocol),
# on the image-level and lesion-grouped splits of seeds 0-2. 12 runs, a few minutes each (stored embeddings).
# From the repo folder:  powershell -ExecutionPolicy Bypass -File scripts\run_equal_epoch.ps1
# Finished runs are skipped, so the script can be restarted after an interruption.
$ErrorActionPreference = "Stop"
foreach ($kind in "image", "lesion") {
    foreach ($s in 0..2) {
        $split = "splits\e1\resplit_${kind}_seed${s}_val.csv"
        foreach ($enc in "effb0", "panderm") {
            if (-not (Test-Path "runs\resplit_${kind}_seed${s}_val\${enc}frozen_fedavgeq_r9_s$s\metrics.json")) {
                python scripts\train_linear.py --encoder $enc --method fedavg --equal-epochs --seed $s --split $split
                if ($LASTEXITCODE -ne 0) { throw "equal-epoch run failed: $enc $kind seed $s" }
            }
        }
    }
}
python scripts\equal_epoch_analysis.py
