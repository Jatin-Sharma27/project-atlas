#!/bin/bash
# Extra dining-table points so its footprint (it's ~3 m long) is sampled, not just its middle (A46).
L="python scripts/label_targets.py locate --scene apartment_1"
$L --view 8 --u 105 --v 232 --label "dining table"
$L --view 8 --u 215 --v 232 --label "dining table"
$L --view 8 --u 158 --v 180 --label "dining table"
