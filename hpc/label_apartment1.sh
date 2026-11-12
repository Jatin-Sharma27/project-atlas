#!/bin/bash
# Ground-truth labels for apartment_1 (picked by eye from the rendered views, see docs/rounds.md Round 4).
rm -f data/targets/apartment_1.json
L="python scripts/label_targets.py locate --scene apartment_1"
$L --view 34 --u 252 --v 115 --label tv
$L --view 58 --u 87  --v 115 --label tv
$L --view 34 --u 225 --v 195 --label sofa
$L --view 58 --u 90  --v 210 --label sofa
$L --view 57 --u 157 --v 210 --label plant
$L --view 14 --u 195 --v 200 --label plant
$L --view 8  --u 150 --v 200 --label "dining table"
$L --view 8  --u 160 --v 160 --label "dining table"
