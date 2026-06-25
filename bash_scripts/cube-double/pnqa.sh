for seed in 0; do
  for env_name in cube-double-play-singletask-task1-v0 \
                  cube-double-play-singletask-task3-v0 \
                  cube-double-play-singletask-task4-v0 \
                  cube-double-play-singletask-task5-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 3; do
        for inv_temp in 1.0; do
          for tr_bound in 1.0; do
            for expectile in 0.9; do
              echo ""
              echo "--- Running task: $env_name with PNQA ---"
              python main.py \
                --run_group=pnqa \
                --tags=sweep \
                --seed=${seed} \
                --env_name=${env_name} \
                --agent=agents/pnqa.py \
                --agent.action_horizon_length=${action_horizon_length} \
                --agent.inv_temp=${inv_temp} \
                --agent.tr_bound=${tr_bound} \
                --agent.expectile=${expectile} \
                --agent.discount=0.995 \
                --horizon_length=${horizon_length} \
              echo ""
            done
          done
        done
      done
    done
  done  
done

for seed in 0; do
  for env_name in puzzle-3x3-play-singletask-task1-v0 \
                  puzzle-3x3-play-singletask-task2-v0 \
                  puzzle-3x3-play-singletask-task3-v0 \
                  puzzle-3x3-play-singletask-task4-v0 \
                  puzzle-3x3-play-singletask-task5-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 3; do
        for inv_temp in 0.1; do
          for tr_bound in 5.0; do
            for expectile in 0.9; do
              echo ""
              echo "--- Running task: $env_name with NQA ---"
              python main.py \
                --run_group=pnqa \
                --tags=sweep \
                --seed=${seed} \
                --env_name=${env_name} \
                --agent=agents/pnqa.py \
                --agent.action_horizon_length=${action_horizon_length} \
                --agent.inv_temp=${inv_temp} \
                --agent.tr_bound=${tr_bound} \
                --agent.expectile=${expectile} \
                --agent.discount=0.995 \
                --horizon_length=${horizon_length} \
              echo ""
            done
          done
        done
      done
    done
  done  
done

for seed in 0; do
  for env_name in cube-triple-play-singletask-task3-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 3; do
        for inv_temp in 3.0; do
          for tr_bound in 1.0; do
            for expectile in 0.9; do
              echo ""
              echo "--- Running task: $env_name with PNQA ---"
              python main.py \
                --run_group=pnqa \
                --tags=sweep \
                --seed=${seed} \
                --env_name=${env_name} \
                --agent=agents/pnqa.py \
                --agent.action_horizon_length=${action_horizon_length} \
                --agent.inv_temp=${inv_temp} \
                --agent.tr_bound=${tr_bound} \
                --agent.expectile=${expectile} \
                --agent.discount=0.995 \
                --horizon_length=${horizon_length} \
              echo ""
            done
          done
        done
      done
    done
  done  
done