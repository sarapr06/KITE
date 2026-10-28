#!/bin/zsh
# Copy what the SHHS1 retraining (analysis/retrain_cnn.py) needs besides the EDFs to Trillium: the original v3
# checkpoints, their saved test scores, the per-recording passes (arousals, hypnogram) and the SHHS1 runs already
# done on the Mac. Window caches are rebuilt on Trillium instead (scinet/build_v3_shhs1.sh). Safe to re-run.
set -e
cd "/Volumes/MAK Drive/kite"
L=pipeline_outputs/scinet_copy.log
P=pipeline_outputs
paths=($P/v3/shhs1/w10s $P/paper_analysis/predictions/{v3,v3_horizon1,v3_horizon5,v3_horizon10}/shhs1_w10s_*
       $P/v3_retrain/{h5,ctx}/shhs1 $P/v3_retrain/predictions/shhs1_* $P/paper_analysis/patient_pass/shhs1)
echo "$(date '+%F %T') start SHHS1 outputs" >> $L
rsync -aRK --exclude '._*' "${paths[@]}" trillium:/project/def-azauft/sarapr06/kite/
echo "$(date '+%F %T') done  SHHS1 outputs" >> $L
