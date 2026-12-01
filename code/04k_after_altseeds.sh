#!/bin/bash
# After the alternative-partition seeds (04i) and the clean-validation rebuild (04j): retrains the two UAV-PDD2023
# fine-tuning runs that start from YOLO11s seed 42, whose selected checkpoint changed, re-evaluates all fine-tuning
# runs, and separates partition and training variation (code/50). Log: runs/after_altseeds.log (ends with ALLDONE).
cd "$(dirname "$0")/.."
export YOLO_CACHE=False YOLO_WORKERS=6 YOLO_BATCH=16
LOG=runs/after_altseeds.log
until grep -q ALTSEEDSDONE runs/queue_altseeds.log 2>/dev/null && grep -q REBUILDDONE runs/rebuild_cleanval.log 2>/dev/null; do sleep 600; done
for n in ft_uav_stretch_s42 ft_uav_seq_stretch_s42; do
  [ -d runs/$n ] && [ ! -d runs/${n%_s42}_fullval_s42 ] && mv runs/$n runs/${n%_s42}_fullval_s42 && mv runs/$n.log runs/${n%_s42}_fullval_s42.log
  [ -d results/runs/$n ] && [ ! -d results/runs/${n%_s42}_fullval_s42 ] && mv results/runs/$n results/runs/${n%_s42}_fullval_s42
done
if [ ! -f runs/ft_uav_stretch_s42/meta.json ]; then echo "=== ft_uav_stretch_s42 start $(date)" >> $LOG
  YOLO_PATIENCE=25 python code/03_train.py runs/y11s_stretch_s42/weights/best.pt data/uavpdd_tiles/uavpdd_tiles.yaml 42 ft_uav_stretch_s42 30 > runs/ft_uav_stretch_s42.log 2>&1; fi
if [ ! -f runs/ft_uav_seq_stretch_s42/meta.json ]; then echo "=== ft_uav_seq_stretch_s42 start $(date)" >> $LOG
  YOLO_PATIENCE=25 python code/03_train.py runs/y11s_stretch_s42/weights/best.pt data/uavpdd_tiles_seq/uavpdd_tiles_seq.yaml 42 ft_uav_seq_stretch_s42 30 > runs/ft_uav_seq_stretch_s42.log 2>&1; fi
python code/07d_eval_ft.py ft_uav_stretch_s42 ft_uav_stretch_s123 ft_uav_stretch_s3407 ft_uav_coco_s42 ft_uav_coco_s123 ft_uav_coco_s3407 >> $LOG 2>&1
python code/07d_eval_ft.py ft_uav_seq_stretch_s42 ft_uav_seq_stretch_s123 ft_uav_seq_stretch_s3407 ft_uav_seq_coco_s42 ft_uav_seq_coco_s123 ft_uav_seq_coco_s3407 >> $LOG 2>&1
python code/26_external_details.py >> $LOG 2>&1
python code/50_partition_variance.py >> $LOG 2>&1
python code/27_run_inventory.py >> $LOG 2>&1
python code/20_tables_ijpe.py >> $LOG 2>&1
python code/44_tables_review.py >> $LOG 2>&1
echo ALLDONE >> $LOG
