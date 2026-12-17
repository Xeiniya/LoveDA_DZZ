#!/usr/bin/env bash
# Полная серия курсовой (таблицы 3.3–3.5) + оценка + сводка. Запуск: bash run_experiments.sh
set -e
DATA=${DATA:-/kaggle/input/loveda-dataset}
run() { python train.py --data-root "$DATA" "$@"; }

for s in 42 1 2; do
  run --loss ce    --aug basic  --seed $s
  run --loss combo --aug basic  --seed $s
  run --loss combo --aug strong --seed $s
done
run --loss wce   --aug basic --seed 42
run --loss combo --aug none  --seed 42
run --loss combo --aug basic --encoder resnet50 --seed 42

for d in runs/*/; do python evaluate.py --run "$d" --overlap 256; done
python compare.py --runs runs --tag test --out results
python bootstrap_ci.py runs/combo_strong_s42 runs/combo_basic_s42
python bootstrap_ci.py runs/combo_basic_s42  runs/ce_basic_s42

# Проверка обобщающей способности (этап 5 плана): лучшая модель на сельских сценах
python evaluate.py --run runs/combo_strong_s42 --pairs Val/Rural --data-root "$DATA" --overlap 256
