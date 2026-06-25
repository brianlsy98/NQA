for seed in 0; do
  for env_name in humanoidmaze-medium-navigate-singletask-task2-v0 \
                  humanoidmaze-medium-navigate-singletask-task3-v0 \
                  humanoidmaze-medium-navigate-singletask-task4-v0 \
                  humanoidmaze-medium-navigate-singletask-task5-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 3.0; do
          for tr_bound in -1; do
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
  for env_name in antmaze-large-navigate-singletask-task2-v0 \
                  antmaze-large-navigate-singletask-task3-v0 \
                  antmaze-large-navigate-singletask-task4-v0 \
                  antmaze-large-navigate-singletask-task5-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 3.0; do
          for tr_bound in -1; do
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
  for env_name in antsoccer-arena-navigate-singletask-task1-v0 \
                  antsoccer-arena-navigate-singletask-task2-v0 \
                  antsoccer-arena-navigate-singletask-task3-v0 \
                  antsoccer-arena-navigate-singletask-task5-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 3.0; do
          for tr_bound in 5; do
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