#!/bin/bash
# YOLO11s on the four alternative stretch-separated partitions with the two further seeds of the main partition,
# so that partition and training variation can be separated. Appends ALTSEEDSDONE to runs/queue_altseeds.log.
cd "$(dirname "$0")/.."
export YOLO_CACHE=False YOLO_WORKERS=6 YOLO_BATCH=16
LOG=runs/queue_altseeds.log
run(){ name=$1; model=$2; data=$3; seed=$4
  if [ ! -f runs/$name/meta.json ]; then
    echo "=== $name start $(date)" >> $LOG
    YOLO_PATIENCE=25 python code/03_train.py $model $data $seed $name 50 > runs/$name.log 2>&1; echo "=== $name end $(date)" >> $LOG
  fi; }
for s in 123 3407; do
  for k in 1 2 3 4; do run y11s_alt${k}_s$s yolo11s.pt data/splits/highrpd_alt$k.yaml $s; done
done
echo ALTSEEDSDONE >> $LOG
