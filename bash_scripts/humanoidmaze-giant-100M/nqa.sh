for seed in 5 6; do
  for env_name in humanoidmaze-giant-navigate-singletask-task1-v0 \
                  humanoidmaze-giant-navigate-singletask-task2-v0 \
                  humanoidmaze-giant-navigate-singletask-task3-v0 \
                  humanoidmaze-giant-navigate-singletask-task4-v0 \
                  humanoidmaze-giant-navigate-singletask-task5-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 1.0; do
          for tr_bound in 3; do
            for expectile in 0.9; do
              echo ""
              echo "--- Running task: $env_name with NQA ---"
              python main.py \
                --run_group=nqa \
                --tags=sweep \
                --seed=${seed} \
                --env_name=${env_name} \
                --ogbench_dataset_dir=${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0 \
                --agent=agents/nqa.py \
                --agent.action_horizon_length=${action_horizon_length} \
                --agent.inv_temp=${inv_temp} \
                --agent.tr_bound=${tr_bound} \
                --agent.expectile=${expectile} \
                --agent.discount=0.999 \
                --horizon_length=${horizon_length} \
              echo ""
            done
          done
        done
      done
    done
  done  
done