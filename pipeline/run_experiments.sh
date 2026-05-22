PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ROOT="${TRAIN_ROOT:-/data/separated_dataset}"
TEST_ROOT="${TEST_ROOT:-/data/separated_test_dataset}"
GEN_C5="${GEN_C5:-/data/generated_class5_glasses}"
OUT_ROOT="${OUT_ROOT:-/data/outputs}"

GROUP_POOL_ROOT="${GROUP_POOL_ROOT:-outputs/train_group_analysis/pools}"
CLASS5_ALL_POOL="${CLASS5_ALL_POOL:-$GROUP_POOL_ROOT/class5_all.txt}"
CLASS5_CH_POOL="${CLASS5_CH_POOL:-$GROUP_POOL_ROOT/class5_CH.txt}"
CLASS5_CL_POOL="${CLASS5_CL_POOL:-$GROUP_POOL_ROOT/class5_CL.txt}"
CLASS5_IH_POOL="${CLASS5_IH_POOL:-$GROUP_POOL_ROOT/class5_IH.txt}"

BATCH_SIZE="${BATCH_SIZE:-128}"
EPOCHS="${EPOCHS:-60}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BASE_LR="${BASE_LR:-5e-6}"
BASE_WEIGHT_DECAY="${BASE_WEIGHT_DECAY:-1e-4}"
BASE_HIDDEN_DIM="${BASE_HIDDEN_DIM:-256}"
BASE_DROPOUT="${BASE_DROPOUT:-0.5}"
USE_VIRTUAL_EPOCHS="${USE_VIRTUAL_EPOCHS:-true}"
VIRTUAL_EPOCH_FRACTION="${VIRTUAL_EPOCH_FRACTION:-0.1}"
USE_VIRTUAL_VAL="${USE_VIRTUAL_VAL:-false}"

SEEDS=(${SEEDS:-42 123 456 789 999})

RUN_OPTIONAL_CORE="${RUN_OPTIONAL_CORE:-0}"
RUN_OPTIONAL_CLASS5_MIX="${RUN_OPTIONAL_CLASS5_MIX:-0}"
RUN_OPTIONAL_ERASING_P015="${RUN_OPTIONAL_ERASING_P015:-1}"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_experiments.sh {core|core_nocap|lr|dropout|fc|class5|erasing|class5_groups|class5_generated_sources|class5_paired_generated_ratio|sampler|selected_class|selected_group_csv|selected_group_csv_ratio|selected_paired_generated_ratio|all}"
  exit 1
fi

TARGET="$1"

COMMON_ARGS=(
  --train_root "$TRAIN_ROOT"
  --test_root "$TEST_ROOT"
  --output_dir "$OUT_ROOT"
  --batch_size "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --num_workers "$NUM_WORKERS"
  --weight_decay "$BASE_WEIGHT_DECAY"
  --hidden_dim "$BASE_HIDDEN_DIM"
  --use_virtual_epochs "$USE_VIRTUAL_EPOCHS"
  --virtual_epoch_fraction "$VIRTUAL_EPOCH_FRACTION"
  --use_virtual_val "$USE_VIRTUAL_VAL"
)

run_exp() {
  local exp_name="$1"
  shift
  echo "============================================================"
  echo "Running: $exp_name"
  echo "============================================================"
  "$PYTHON_BIN" main.py "${COMMON_ARGS[@]}" --experiment_name "$exp_name" "$@"
}

run_core() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "A_core_no_over_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BASE_LR" \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights true \
      --use_oversampling false \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "A_core_sqrt_cap6_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BASE_LR" \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights true \
      --use_oversampling true \
      --oversampling_mode sqrt \
      --oversampling_cap 6 \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "A_core_frac05_cap6_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BASE_LR" \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights true \
      --use_oversampling true \
      --oversampling_mode fraction \
      --oversampling_alpha 0.5 \
      --oversampling_cap 6 \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "A_core_frac07_cap6_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BASE_LR" \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights true \
      --use_oversampling true \
      --oversampling_mode fraction \
      --oversampling_alpha 0.7 \
      --oversampling_cap 6 \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    if [[ "$RUN_OPTIONAL_CORE" == "1" ]]; then
      run_exp "A_core_frac07_cap5_s${SEED}" \
        --seed "$SEED" \
        --learning_rate "$BASE_LR" \
        --dropout "$BASE_DROPOUT" \
        --use_class_weights true \
        --use_oversampling true \
        --oversampling_mode fraction \
        --oversampling_alpha 0.7 \
        --oversampling_cap 5 \
        --augment_class5_mode none \
        --augment_class5_count 0 \
        --use_random_erasing false

      run_exp "A_core_frac08_cap6_s${SEED}" \
        --seed "$SEED" \
        --learning_rate "$BASE_LR" \
        --dropout "$BASE_DROPOUT" \
        --use_class_weights true \
        --use_oversampling true \
        --oversampling_mode fraction \
        --oversampling_alpha 0.8 \
        --oversampling_cap 6 \
        --augment_class5_mode none \
        --augment_class5_count 0 \
        --use_random_erasing false

      run_exp "A_core_frac07_cap6_nocw_s${SEED}" \
        --seed "$SEED" \
        --learning_rate "$BASE_LR" \
        --dropout "$BASE_DROPOUT" \
        --use_class_weights false \
        --use_oversampling true \
        --oversampling_mode fraction \
        --oversampling_alpha 0.7 \
        --oversampling_cap 6 \
        --augment_class5_mode none \
        --augment_class5_count 0 \
        --use_random_erasing false
    fi
  done
}

BEST_CORE_MODE="${BEST_CORE_MODE:-sqrt}"
BEST_CORE_ALPHA="${BEST_CORE_ALPHA:-0.7}"
BEST_CORE_CAP="${BEST_CORE_CAP:-6}"
BEST_CORE_CW="${BEST_CORE_CW:-true}"

run_lr() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "B_lr_2e6_s${SEED}" \
      --seed "$SEED" \
      --learning_rate 2e-6 \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "B_lr_5e6_s${SEED}" \
      --seed "$SEED" \
      --learning_rate 5e-6 \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "B_lr_1e5_s${SEED}" \
      --seed "$SEED" \
      --learning_rate 1e-5 \
      --dropout "$BASE_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false
  done
}

BEST_LR="${BEST_LR:-1e-5}"

run_dropout() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "C_drop_03_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout 0.3 \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "C_drop_05_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout 0.5 \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "C_drop_06_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout 0.6 \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false
  done
}

BEST_DROPOUT="${BEST_DROPOUT:-0.3}"


run_fc() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "F_fc128_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --hidden_dim 128 \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "F_fc256_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --hidden_dim 256 \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "F_fc512_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --hidden_dim 512 \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false
  done
}

run_class5() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "D_c5_none_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "D_c5_dup1000_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode duplicate \
      --augment_class5_count 1000 \
      --use_random_erasing false

    run_exp "D_c5_gen1000_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode generated \
      --augment_class5_count 1000 \
      --generated_class5_root "$GEN_C5" \
      --use_random_erasing false

    if [[ "$RUN_OPTIONAL_CLASS5_MIX" == "1" ]]; then
      run_exp "D_c5_mix500_500_s${SEED}" \
        --seed "$SEED" \
        --learning_rate "$BEST_LR" \
        --dropout "$BEST_DROPOUT" \
        --use_class_weights "$BEST_CORE_CW" \
        --use_oversampling true \
        --oversampling_mode "$BEST_CORE_MODE" \
        --oversampling_alpha "$BEST_CORE_ALPHA" \
        --oversampling_cap "$BEST_CORE_CAP" \
        --augment_class5_mode mixed \
        --augment_class5_count 1000 \
        --mixed_generated_fraction 0.5 \
        --generated_class5_root "$GEN_C5" \
        --use_random_erasing false
    fi
  done
}

run_class5_2() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "D_c5_none_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "D_c5_dup1000_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode duplicate \
      --augment_class5_count 20000 \
      --use_random_erasing false

    run_exp "D_c5_gen1000_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode generated \
      --augment_class5_count 20000 \
      --generated_class5_root "$GEN_C5" \
      --use_random_erasing false

    if [[ "$RUN_OPTIONAL_CLASS5_MIX" == "1" ]]; then
      run_exp "D_c5_mix500_500_s${SEED}" \
        --seed "$SEED" \
        --learning_rate "$BEST_LR" \
        --dropout "$BEST_DROPOUT" \
        --use_class_weights "$BEST_CORE_CW" \
        --use_oversampling true \
        --oversampling_mode "$BEST_CORE_MODE" \
        --oversampling_alpha "$BEST_CORE_ALPHA" \
        --oversampling_cap "$BEST_CORE_CAP" \
        --augment_class5_mode mixed \
        --augment_class5_count 20000 \
        --mixed_generated_fraction 0.5 \
        --generated_class5_root "$GEN_C5" \
        --use_random_erasing false
    fi
  done
}

run_erasing() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "E_erase_off_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing false

    run_exp "E_erase_p025_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --augment_class5_count 0 \
      --use_random_erasing true \
      --random_erasing_p 0.25

    if [[ "$RUN_OPTIONAL_ERASING_P015" == "1" ]]; then
      run_exp "E_erase_p015_s${SEED}" \
        --seed "$SEED" \
        --learning_rate "$BEST_LR" \
        --dropout "$BEST_DROPOUT" \
        --use_class_weights "$BEST_CORE_CW" \
        --use_oversampling true \
        --oversampling_mode "$BEST_CORE_MODE" \
        --oversampling_alpha "$BEST_CORE_ALPHA" \
        --oversampling_cap "$BEST_CORE_CAP" \
        --augment_class5_mode none \
        --augment_class5_count 0 \
        --use_random_erasing true \
        --random_erasing_p 0.15
    fi
  done
}

run_class5_groups() {
  for SEED in "${SEEDS[@]}"; do
    run_exp "G2_c5_dup_CH_ratio_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode duplicate_pool_ratio \
      --duplicate_class5_pool_file "$CLASS5_CH_POOL" \
      --use_random_erasing false

    run_exp "G3_c5_dup_CL_ratio_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode duplicate_pool_ratio \
      --duplicate_class5_pool_file "$CLASS5_CL_POOL" \
      --use_random_erasing false

    run_exp "G4_c5_dup_IH_ratio_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode duplicate_pool_ratio \
      --duplicate_class5_pool_file "$CLASS5_IH_POOL" \
      --use_random_erasing false

    run_exp "G1_c5_dup_all_ratio_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode duplicate_uniform_ratio \
      --use_random_erasing false

    run_exp "G0_c5_base_s${SEED}" \
      --seed "$SEED" \
      --learning_rate "$BEST_LR" \
      --dropout "$BEST_DROPOUT" \
      --use_class_weights "$BEST_CORE_CW" \
      --use_oversampling true \
      --oversampling_mode "$BEST_CORE_MODE" \
      --oversampling_alpha "$BEST_CORE_ALPHA" \
      --oversampling_cap "$BEST_CORE_CAP" \
      --augment_class5_mode none \
      --use_random_erasing false

  done
}

case "$TARGET" in
  all)
    run_core
    run_lr
    run_dropout
    run_fc
    run_class5
    run_erasing
    ;;
  core)
    run_core
    ;;
  lr)
    run_lr
    ;;
  dropout)
    run_dropout
    ;;
  fc)
    run_fc
    ;;
  class5)
    run_class5
    ;;
  class5_2)
    run_class5_2
    ;;
  erasing)
    run_erasing
    ;;
  class5_groups)
    run_class5_groups
    ;;
  *)
    echo "Unknown target: $TARGET"
    echo "Usage: bash run_experiments.sh {all|core|lr|dropout|fc|class5|class5_2|erasing|class5_groups}"
    exit 1
    ;;
esac

echo "Done"
