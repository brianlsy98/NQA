for seed in 0 1 2 3 4 5 6 7; do
  for env_name in humanoidmaze-medium-navigate-singletask-task1-v0 \
                  humanoidmaze-medium-navigate-singletask-task2-v0 \
                  humanoidmaze-medium-navigate-singletask-task3-v0 \
                  humanoidmaze-medium-navigate-singletask-task4-v0 \
                  humanoidmaze-medium-navigate-singletask-task5-v0; do

    echo ""
    echo "--- Running task: $env_name with nqa ---"
    python main.py \
      --run_group=nqa \
      --tags=baseline \
      --seed=${seed} \
      --env_name=${env_name} \
      --agent=agents/nqa.py \
      --agent.discount=0.999 \
      --agent.policy_execution_horizon=1 \
      --agent.inv_temp=1 \
      --agent.tr_bound=3 \
      --agent.expectile=0.9 \
      --horizon_length=5
    echo ""
  done
done
