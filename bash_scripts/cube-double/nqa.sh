for seed in 0; do
  for env_name in cube-double-play-singletask-task2-v0; do
                  # cube-double-play-singletask-task5-v0 \
                  # cube-double-play-singletask-task1-v0 \
                  # cube-double-play-singletask-task4-v0 \
                  # cube-double-play-singletask-task3-v0 \

    for inv_temp in 1.0; do
      for horizon_length in 5; do
        for action_horizon_length in 1 2 4; do
          echo ""
          echo "--- Running task: $env_name with NQA ---"
          python main.py \
            --run_group=nqa-cube-double-play \
            --tags=sweep \
            --seed=${seed} \
            --env_name=${env_name} \
            --agent=agents/nqa.py \
            --agent.inv_temp=${inv_temp} \
            --agent.discount=0.995 \
            --agent.action_horizon_length=${action_horizon_length} \
            --horizon_length=${horizon_length} \
            --online_steps=0
          echo ""
        done
      done
    done
  done  
done