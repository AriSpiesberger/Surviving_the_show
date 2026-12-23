#!/usr/bin/env bash
# Frozen-forward test of the full calibrated pipeline (2026-11-03). Trains every stage with v3h's recipe
# and PROSPECT_MAX_OBS_YEAR=<origin>, so no outcome after the origin season is ever used (labels, hazards,
# joint layer, v3, final calibrator), scores the origin-season snapshot the way the sheet scores the
# current one, builds that season's sheet, and grades it against what happened through 2025
# (evals.frozen_forward). Isolated in runs/ff<origin>; touches nothing else.
#   evals/build_frozen_forward.sh [origin=2019]     (normally started by ops/when_resources_allow.py)
set -u
cd "$(dirname "$0")/.."
ORIGIN=${1:-2019}; TAG=ff$ORIGIN; R=runs/$TAG; M=$R/models; E=$R/prospects_$TAG.db
WIN=reference/v3_extras/v3g_cols.txt; XCSV=reference/v3_extras/features_v3g.csv
[ -s "$WIN" ] && [ -s "$XCSV" ] || { echo "no winners file ($WIN / $XCSV): nothing to build"; exit 2; }
mkdir -p "$R/training" "$R/scratch/oof" "$M" "$R/buy_lists" logs
[ -f "$E" ] || cp -p prospects_snapshot.db "$E"
export PYTHONIOENCODING=utf-8 RUN_TAG=$TAG PROSPECT_DB="$PWD/$E" PROSPECT_MODEL_DB="$PWD/$E" PROSPECT_MAX_OBS_YEAR=$ORIGIN
export OMP_NUM_THREADS=16 PROSPECT_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
LOG=logs/${TAG}_build.log
step(){ n=$1; shift; d="$R/scratch/done_$n"
  [ -f "$d" ] && return 0
  echo "===== $n $(date '+%F %T')" >> "$LOG"; "$@" >> "$LOG" 2>&1; rc=$?; echo "[$rc]" >> "$LOG"
  [ $rc -eq 0 ] || { echo "FAILED at $n (rc=$rc), see $LOG"; exit $rc; }
  : > "$d"; }
cp -n runs/current/training/val_pids.txt runs/current/training/fit_pids.txt "$R/training/"
cp -n runs/current/scratch/oof/fold*_pids.txt runs/current/scratch/oof/train*_pids.txt "$R/scratch/oof/"
cp -n runs/current/models/player_position_from_stats.csv runs/current/models/feature_selection* "$M/" 2>/dev/null

SPEC="MLB_DEBUT=base,v3,nhaz TOP_100_PROSPECT=base,haz ESTABLISHED_MLB=base,v3,cond,haz,nhaz,nhaz STAR_PLUS_ELITE=cond,haz,nhaz"
CUR="tr_h_d_woba tr_h_l_woba tr_h_top_share tr_h_top_first_month tr_h_n_levels tr_h_last_month tr_h_gap_months pl_h_opp_woba pl_h_same_woba pl_h_gap_woba pl_h_same_share tr_p_d_kbb tr_p_l_kbb tr_p_top_share tr_p_top_first_month tr_p_n_levels tr_p_last_month tr_p_gap_months tr_p_d_outs_per_g tr_p_outs_per_g_late tr_p_gs_share_late pl_p_opp_kbb pl_p_same_kbb pl_p_gap_kbb pl_p_same_share"
SKILL=$(tr -s '[:space:]' ' ' < "$WIN")
V3="--seeds 5 --threads 16 --encoder transformer_rank --nhaz-nets 3 --spec $SPEC --extra-csv $XCSV --extra-cols $CUR $SKILL --extra-events MLB_DEBUT ESTABLISHED_MLB --extra-debut-only $SKILL"
AUG=$R/training/recent_long.csv; EXP5="python -m prospects.model.train.exp_cdf_timing5 --aug-long $AUG --cal-min-snap-year 2008 --db $E"
ALL=$R/training/oof_all_long.csv

step oof python -m prospects.model.pipelines.oof --db "$E"
step hazards python -m prospects.model.train.hazards --force
step prod python -m prospects.model.pipelines.prod --db "$E" --skip-buylist --snap-year "$ORIGIN"
step recent python -m prospects.model.train.score_recent_cohorts --hazards "$R/scratch/oof/fold0_hazards.pkl"
# the augmentation adds post-entry-cap cohorts (2021+); with outcomes observed only through an origin
# before 2021 they have no resolved rows, so an empty file is expected and is removed (consumers skip it)
[ -s "$AUG" ] && [ "$(wc -l < "$AUG")" -gt 1 ] || rm -f "$AUG"
# held-out: honest metrics
step v24 $EXP5 --out-dir "$R/scratch/v24_build"
step v24_promote python -m prospects.model.train.promote_v22 --source "$R/scratch/v24_build" --bag-name joint_xgb_exp5_bag.pkl --version v2.4
step v3 python -m prospects.model.v3 build --fit "$R/training/oof_stacked_long.csv" --aug-long "$AUG" \
    --base-xgb "$M/joint_xgb_v2.4.pkl" --base-cal "$M/calibrators_v2.4.pkl" --out "$M/v3.pkl" --out-cal "$M/calibrators_v3.pkl" $V3
step recal python -m prospects.model.v3 recalibrate --heldout-xgb "$M/v3.pkl" --heldout-cal "$M/calibrators_v3.pkl"     --write "$M/calibrators_v3.pkl"
step leak_audit python evals/leak_audit.py
step sheet python -m prospects.buylist.build --xgb "$M/v3.pkl" --calibrators "$M/calibrators_v3.pkl" --precision 0 --threshold 0.6     --prices "" --long "$R/scored/snap${ORIGIN}_long.csv" --out-all "$R/buy_lists/all_scored.csv" --out-final "$R/buy_lists/final.csv"
step forward python -m evals.frozen_forward --origin "$ORIGIN" --snap-long "$R/scored/snap${ORIGIN}_long.csv"     --xgb "$M/v3.pkl" --calibrators "$M/calibrators_v3.pkl" --sheet "$R/buy_lists/final.csv" --db "$E"     --last-season 2025 --out-dir "$R/evaluation_forward"
echo "===== $TAG all done $(date '+%F %T')" >> "$LOG"
