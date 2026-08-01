for seed in 0; do
  for env_name in humanoidmaze-large-navigate-singletask-task1-v0; do

    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 0.03 0.1 0.3 1.0 3.0; do
          for tr_bound in 1.0 3.0 -1; do
            for expectile in 0.9; do
              if [ "$inv_temp" = "1.0" ] && [ "$tr_bound" = "3.0" ]; then
                continue # skip when (inv_temp, tr_bound) = (1.0, 3.0)
              fi
              echo ""
              echo "--- Running task: $env_name with NQA ---"
              python main.py \
                --run_group=nqa_sensitivity \
                --tags=sensitivity \
                --seed=${seed} \
                --env_name=${env_name} \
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