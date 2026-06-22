for seed in 0; do
  for env_name in cube-double-play-singletask-task2-v0 \
                  cube-triple-play-singletask-task2-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 1 2; do
        for inv_temp in 0.1; do
          for expectile in 0.9; do
            echo ""
            echo "--- Running task: $env_name with NQA ---"
            python main.py \
              --run_group=nqw \
              --tags=sweep \
              --seed=${seed} \
              --env_name=${env_name} \
              --agent=agents/nqw.py \
              --agent.action_horizon_length=${action_horizon_length} \
              --agent.inv_temp=${inv_temp} \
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

for seed in 0; do
  for env_name in cube-triple-play-singletask-task2-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 3; do
        for inv_temp in 0.1 0.3; do
          for expectile in 0.9; do
            echo ""
            echo "--- Running task: $env_name with NQA ---"
            python main.py \
              --run_group=nqw \
              --tags=sweep \
              --seed=${seed} \
              --env_name=${env_name} \
              --agent=agents/nqw.py \
              --agent.action_horizon_length=${action_horizon_length} \
              --agent.inv_temp=${inv_temp} \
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
