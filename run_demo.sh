#!/bin/bash
# Recipe Agent Swarm — Demo Launcher
# Handles GPU switching between Ray and vLLM, then runs the swarm.
#
# Usage:
#   ./run_demo.sh "chicken stir fry"
#   ./run_demo.sh "chocolate lava cake" --verbose

set -e

QUERY="${1:?Usage: ./run_demo.sh \"recipe query\" [--verbose]}"
shift
EXTRA_ARGS="$@"

echo "═══════════════════════════════════════════"
echo "  Recipe Agent Swarm — Setup & Launch"
echo "═══════════════════════════════════════════"
echo ""

# Step 1: Scale down Ray GPU worker to free the GPU
echo "→ Scaling down Ray GPU worker..."
ssh fuzzbottum kubectl patch raycluster ai-cluster -n ray-system --type merge \
    -p '{"spec":{"workerGroupSpecs":[{"groupName":"gpu-workers","replicas":0,"minReplicas":0,"maxReplicas":1,"rayStartParams":{"num-gpus":"1"},"template":{"spec":{"runtimeClassName":"nvidia","containers":[{"name":"ray-worker","image":"rayproject/ray-ml:2.54.0-py312-gpu","resources":{"limits":{"nvidia.com/gpu":1},"requests":{"cpu":"4","memory":"12Gi"}}}]}}}]}}'

# Wait for GPU worker pod to terminate
echo "→ Waiting for GPU worker to terminate..."
sleep 5
while ssh fuzzbottum kubectl get pods -n ray-system 2>/dev/null | grep -q "gpu-workers"; do
    sleep 2
done
echo "  ✓ GPU worker terminated"

# Step 2: Scale up vLLM
echo "→ Scaling up vLLM (Qwen2.5-3B-Instruct-AWQ)..."
ssh fuzzbottum kubectl scale deployment vllm -n vllm --replicas=1

# Wait for vLLM to become ready
echo "→ Waiting for model to load (this may take a minute on first run)..."
while true; do
    STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://192.168.0.10:30800/v1/models 2>/dev/null || echo "000")
    if [ "$STATUS" = "200" ]; then
        echo "  ✓ vLLM is ready"
        break
    fi
    sleep 5
    echo "  ... still loading (HTTP $STATUS)"
done

# Step 3: Run the swarm
echo ""
echo "→ Launching Recipe Agent Swarm..."
echo ""

export PATH=$HOME/.pyenv/shims:$PATH
export RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER=1
export RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL=minor

python3 ~/repos/ai-pipeline/recipe-agent-swarm/recipe_swarm.py "$QUERY" $EXTRA_ARGS

# Step 4: Cleanup — scale vLLM down, Ray GPU worker back up
echo ""
echo "→ Restoring GPU to Ray cluster..."
ssh fuzzbottum kubectl scale deployment vllm -n vllm --replicas=0

ssh fuzzbottum kubectl patch raycluster ai-cluster -n ray-system --type merge \
    -p '{"spec":{"workerGroupSpecs":[{"groupName":"gpu-workers","replicas":1,"minReplicas":0,"maxReplicas":1,"rayStartParams":{"num-gpus":"1"},"template":{"spec":{"runtimeClassName":"nvidia","containers":[{"name":"ray-worker","image":"rayproject/ray-ml:2.54.0-py312-gpu","resources":{"limits":{"nvidia.com/gpu":1},"requests":{"cpu":"4","memory":"12Gi"}}}]}}}]}}'

echo "  ✓ GPU returned to Ray"
echo ""
echo "═══════════════════════════════════════════"
echo "  Done!"
echo "═══════════════════════════════════════════"
