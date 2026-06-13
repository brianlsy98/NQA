for seed in 0; do
  for env_name in cube-double-play-singletask-task1-v0 \
                  cube-double-play-singletask-task2-v0 \
                  cube-double-play-singletask-task3-v0 \
                  cube-double-play-singletask-task4-v0 \
                  cube-double-play-singletask-task5-v0; do

    for tr_bound in 1.5; do
      for horizon_length in 5; do
        for action_horizon_length in 3; do
          for expectile in 0.9; do
            echo ""
            echo "--- Running task: $env_name with NQA ---"
            python main.py \
              --run_group=nqa-cube-double-play \
              --tags=sweep \
              --seed=${seed} \
              --env_name=${env_name} \
              --agent=agents/nqa.py \
              --agent.tr_bound=${tr_bound} \
              --agent.discount=0.995 \
              --agent.expectile=${expectile} \
              --agent.action_horizon_length=${action_horizon_length} \
              --horizon_length=${horizon_length} \
              # --online_steps=0
            echo ""
          done
        done
      done
    done
  done  
done

for seed in 0; do
  for env_name in puzzle-4x4-play-singletask-task1-v0 \
                  puzzle-4x4-play-singletask-task2-v0 \
                  puzzle-4x4-play-singletask-task3-v0 \
                  puzzle-4x4-play-singletask-task4-v0 \
                  puzzle-4x4-play-singletask-task5-v0; do
                  
    for tr_bound in 1.0; do
      for horizon_length in 5; do
        for action_horizon_length in 5; do
          for expectile in 0.9; do
            echo ""
            echo "--- Running task: $env_name with NQA ---"
            python main.py \
              --run_group=nqa-puzzle-4x4-play \
              --tags=sweep \
              --seed=${seed} \
              --env_name=${env_name} \
              --agent=agents/nqa.py \
              --agent.tr_bound=${tr_bound} \
              --agent.discount=0.995 \
              --agent.expectile=${expectile} \
              --agent.action_horizon_length=${action_horizon_length} \
              --horizon_length=${horizon_length} \
              # --online_steps=0
            echo ""
          done
        done
      done
    done
  done  
done