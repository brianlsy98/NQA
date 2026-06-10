for seed in 0; do
  for task in puzzle-3x3-play-singletask-v0 \
              puzzle-4x4-play-singletask-v0 \
              cube-double-play-singletask-v0 \
              scene-play-singletask-v0; do              
              # antmaze-large-navigate-singletask-v0 \
              # humanoidmaze-medium-navigate-singletask-v0 \
              # antsoccer-arena-navigate-singletask-v0; do
              
              
    for inv_temp in 0.1 0.3; do
      for kernel_type in none rbf; do
        echo ""
        echo "--- Running task: $task with NQA ---"
        python main.py \
          --run_group=nqa-test \
          --tags=test \
          --seed=${seed} \
          --env_name=${task} \
          --agent=agents/nqa.py \
          --agent.inv_temp=${inv_temp} \
          --agent.kernel_type=${kernel_type} \
          --agent.discount=0.995
        echo ""
      done
    done
  done  
done