for seed in 0; do
  for env_name in pen-human-v0 pen-cloned-v0 pen-expert-v0; do
    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 0.1 0.3 1.0 3.0; do
          for tr_bound in -1 1.0 3.0; do
            for expectile in 0.9; do
              for discount in 0.99 0.995; do
                echo ""
                echo "--- Running task: $env_name with NQA ---"
                python main.py \
                  --run_group=nqa \
                  --tags=sweep \
                  --seed=${seed} \
                  --offline_steps=500000 \
                  --online_steps=500000 \
                  --env_name=${env_name} \
                  --agent=agents/nqa.py \
                  --agent.action_horizon_length=${action_horizon_length} \
                  --agent.inv_temp=${inv_temp} \
                  --agent.tr_bound=${tr_bound} \
                  --agent.expectile=${expectile} \
                  --agent.discount=${discount} \
                  --horizon_length=${horizon_length} \
                echo ""
              done
            done
          done
        done
      done
    done
  done  
done

for seed in 0; do
  for env_name in door-human-v0 door-cloned-v0 door-expert-v0; do
    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 0.1 0.3 1.0 3.0; do
          for tr_bound in -1 1.0 3.0; do
            for expectile in 0.9; do
              for discount in 0.99 0.995; do
                echo ""
                echo "--- Running task: $env_name with NQA ---"
                python main.py \
                  --run_group=nqa \
                  --tags=sweep \
                  --seed=${seed} \
                  --offline_steps=500000 \
                  --online_steps=500000 \
                  --env_name=${env_name} \
                  --agent=agents/nqa.py \
                  --agent.action_horizon_length=${action_horizon_length} \
                  --agent.inv_temp=${inv_temp} \
                  --agent.tr_bound=${tr_bound} \
                  --agent.expectile=${expectile} \
                  --agent.discount=${discount} \
                  --horizon_length=${horizon_length} \
                echo ""
              done
            done
          done
        done
      done
    done
  done  
done

for seed in 0; do
  for env_name in hammer-human-v0 hammer-cloned-v0 hammer-expert-v0; do
    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 0.1 0.3 1.0 3.0; do
          for tr_bound in -1 1.0 3.0; do
            for expectile in 0.9; do
              for discount in 0.99 0.995; do
                echo ""
                echo "--- Running task: $env_name with NQA ---"
                python main.py \
                  --run_group=nqa \
                  --tags=sweep \
                  --seed=${seed} \
                  --offline_steps=500000 \
                  --online_steps=500000 \
                  --env_name=${env_name} \
                  --agent=agents/nqa.py \
                  --agent.action_horizon_length=${action_horizon_length} \
                  --agent.inv_temp=${inv_temp} \
                  --agent.tr_bound=${tr_bound} \
                  --agent.expectile=${expectile} \
                  --agent.discount=${discount} \
                  --horizon_length=${horizon_length} \
                echo ""
              done
            done
          done
        done
      done
    done
  done  
done

for seed in 0; do
  for env_name in relocate-human-v0 relocate-cloned-v0 relocate-expert-v0; do
    for horizon_length in 5; do
      for action_horizon_length in 1; do
        for inv_temp in 0.1 0.3 1.0 3.0; do
          for tr_bound in -1 1.0 3.0; do
            for expectile in 0.9; do
              for discount in 0.99 0.995; do
                echo ""
                echo "--- Running task: $env_name with NQA ---"
                python main.py \
                  --run_group=nqa \
                  --tags=sweep \
                  --seed=${seed} \
                  --offline_steps=500000 \
                  --online_steps=500000 \
                  --env_name=${env_name} \
                  --agent=agents/nqa.py \
                  --agent.action_horizon_length=${action_horizon_length} \
                  --agent.inv_temp=${inv_temp} \
                  --agent.tr_bound=${tr_bound} \
                  --agent.expectile=${expectile} \
                  --agent.discount=${discount} \
                  --horizon_length=${horizon_length} \
                echo ""
              done
            done
          done
        done
      done
    done
  done  
done