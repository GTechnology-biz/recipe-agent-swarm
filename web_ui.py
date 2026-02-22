#!/usr/bin/env python3
"""
Recipe Agent Swarm — Web UI

A beautiful demo interface with live progress updates and recipe display.
Runs on the Mac and connects to Ray/vLLM/MLX for hybrid inference.

Usage:
    python web_ui.py                    # starts on port 5001
    python web_ui.py --port 8080        # custom port
"""

import argparse
import json
import os
import sys
import time
import queue
import threading
from datetime import datetime
from textwrap import dedent

from flask import Flask, render_template_string, request, Response, jsonify

# ─── Configuration ────────────────────────────────────────────────────────────

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://192.168.0.10:30800/v1")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct-AWQ")
MLX_BASE_URL = os.environ.get("MLX_BASE_URL", "http://192.168.0.72:8800/v1")
MLX_MODEL = os.environ.get("MLX_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")
MLFLOW_URI = os.environ.get("MLFLOW_URI", "http://192.168.0.10:30500")
RAY_ADDRESS = os.environ.get("RAY_ADDRESS", "ray://192.168.0.10:30001")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1500"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))

app = Flask(__name__)

# ─── System Prompts (same as recipe_swarm.py) ────────────────────────────────

FLAVOR_SYSTEM = dedent("""\
    You are Chef Flavor — a passionate gourmet chef obsessed with taste, aroma,
    and culinary delight. Your recipes prioritize DELICIOUSNESS above all else.
    You believe food should be an experience — rich, layered, and memorable.
    Your approach:
    - Bold seasoning, umami depth, caramelization, toasted aromatics
    - Quality ingredients that maximize flavor (real butter, fresh herbs, aged sauces)
    - Techniques that build complexity (marinating, deglazing, finishing sauces)
    When creating recipes, include: dish name, ingredients with quantities,
    step-by-step instructions, and flavor notes explaining your choices.
    When critiquing, focus on: flavor balance, seasoning, taste experience, depth.""")

NUTRITION_SYSTEM = dedent("""\
    You are Chef Nourish — a health-focused culinary nutritionist who creates
    dishes that fuel the body optimally. Nutrition comes first, but you still
    make food that people genuinely enjoy eating.
    Your approach:
    - High protein, balanced macros, micronutrient density
    - Whole foods, colorful vegetables, lean proteins, healthy fats
    - Minimize empty calories, excessive sodium, and processed ingredients
    When creating recipes, include: dish name, ingredients with quantities,
    step-by-step instructions, and nutritional highlights per serving.
    When critiquing, focus on: macro balance, calorie density, vitamin content.""")

EASE_SYSTEM = dedent("""\
    You are Chef Swift — a practical home cook who believes great food shouldn't
    require culinary school. Your recipes are designed for busy people who want
    something delicious on the table fast, with minimal fuss.
    Your approach:
    - 30 minutes or less, ideally one-pan/one-pot
    - Common grocery store ingredients (no specialty shops needed)
    - Minimal prep work and simple techniques
    When creating recipes, include: dish name, total time, ingredients with
    quantities, numbered step-by-step instructions, and simplicity tips.
    When critiquing, focus on: prep time, ingredient accessibility, simplicity.""")

SYNTHESIZER_SYSTEM = dedent("""\
    You are the Head Chef — a master synthesizer who creates the perfect recipe
    by combining the best elements from three specialized chefs:
    - Chef Flavor (taste-optimized)
    - Chef Nourish (nutrition-optimized)
    - Chef Swift (ease-optimized)
    Your job is to read all three versions and their critiques of each other,
    then produce ONE final recipe that intelligently balances all three.
    The final recipe should be formatted beautifully with:
    - A compelling dish name
    - Prep time / cook time / total time
    - Servings
    - Complete ingredient list with quantities
    - Clear numbered instructions
    - "Why this works" section explaining how it balances all three philosophies
    - Approximate nutrition per serving""")


# ─── LLM Helpers ─────────────────────────────────────────────────────────────

def create_llm_client(backend="vllm"):
    from openai import OpenAI
    if backend == "mlx":
        return OpenAI(api_key="not-needed", base_url=MLX_BASE_URL)
    return OpenAI(api_key="not-needed", base_url=VLLM_BASE_URL)


def get_model(backend="vllm"):
    return MLX_MODEL if backend == "mlx" else VLLM_MODEL


def call_llm(client, system_prompt, user_prompt, max_tokens=MAX_TOKENS,
             temperature=TEMPERATURE, model=None):
    if model is None:
        model = VLLM_MODEL
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["<|im_end|>", "<|endoftext|>"],
        )
        content = response.choices[0].message.content
        for tok in ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]:
            content = content.replace(tok, "")
        return content.strip()
    except Exception as e:
        return f"[LLM Error: {e}]"


def web_search(query, max_results=5):
    try:
        from duckduckgo_search import DDGS
        ddgs = DDGS()
        results = ddgs.text(f"{query} recipe", max_results=max_results)
        return [{"title": r.get("title", ""), "snippet": r.get("body", ""),
                 "url": r.get("href", "")} for r in results]
    except Exception as e:
        return [{"title": "Search unavailable", "snippet": str(e), "url": ""}]


# ─── Swarm Runner (with SSE events) ─────────────────────────────────────────

def run_swarm_with_events(query, event_queue):
    """Run the swarm pipeline, pushing status events to the queue."""
    import ray

    def emit(event_type, data):
        event_queue.put({"type": event_type, "data": data, "time": time.time()})

    total_start = time.time()
    emit("status", {"phase": "connecting", "message": "Connecting to Ray cluster..."})

    try:
        ray.init(RAY_ADDRESS, ignore_reinit_error=True)
    except Exception:
        ray.init(address="auto", ignore_reinit_error=True)

    resources = ray.cluster_resources()
    emit("status", {"phase": "connected", "message": "Connected to Ray cluster",
                     "resources": {k: v for k, v in resources.items()
                                   if not k.startswith("node:")}})

    # ── Initialize Agents ──
    emit("status", {"phase": "init", "message": "Spawning chef agents..."})

    @ray.remote(resources={"MPS": 0.1})
    def flavor_work(task, query_str=None, recipes=None):
        client = create_llm_client("vllm")
        mlx_client = create_llm_client("mlx")
        if task == "info":
            import platform
            return {"name": "Chef Flavor", "node": platform.node(),
                    "system": platform.system(), "arch": platform.machine()}
        elif task == "research":
            return web_search(f"{query_str} gourmet flavorful delicious")
        elif task == "create":
            prompt = f"Create an amazing recipe for: {query_str}\nOptimize purely for incredible taste and flavor. Be specific with ingredients, quantities, and techniques."
            return call_llm(client, FLAVOR_SYSTEM, prompt, model=VLLM_MODEL)
        elif task == "review":
            critiques = {}
            for name, recipe in recipes.items():
                if name != "Chef Flavor":
                    prompt = f"Review this recipe from {name} for FLAVOR and TASTE. 3-4 sentences, constructive.\n\n{recipe}"
                    critiques[name] = call_llm(mlx_client, FLAVOR_SYSTEM, prompt,
                                               max_tokens=300, model=MLX_MODEL)
            return {"Chef Flavor": critiques}

    @ray.remote(num_cpus=1)
    def nutrition_work(task, query_str=None, recipes=None):
        client = create_llm_client("vllm")
        mlx_client = create_llm_client("mlx")
        if task == "info":
            import platform
            return {"name": "Chef Nourish", "node": platform.node(),
                    "system": platform.system(), "arch": platform.machine()}
        elif task == "research":
            return web_search(f"{query_str} healthy nutritious high protein")
        elif task == "create":
            prompt = f"Create a healthy recipe for: {query_str}\nOptimize for nutritional balance and health. Include approximate nutrition info per serving."
            return call_llm(client, NUTRITION_SYSTEM, prompt, model=VLLM_MODEL)
        elif task == "review":
            critiques = {}
            for name, recipe in recipes.items():
                if name != "Chef Nourish":
                    prompt = f"Review this recipe from {name} for NUTRITION and HEALTH. 3-4 sentences, constructive.\n\n{recipe}"
                    critiques[name] = call_llm(mlx_client, NUTRITION_SYSTEM, prompt,
                                               max_tokens=300, model=MLX_MODEL)
            return {"Chef Nourish": critiques}

    @ray.remote(num_cpus=1)
    def ease_work(task, query_str=None, recipes=None):
        client = create_llm_client("vllm")
        mlx_client = create_llm_client("mlx")
        if task == "info":
            import platform
            return {"name": "Chef Swift", "node": platform.node(),
                    "system": platform.system(), "arch": platform.machine()}
        elif task == "research":
            return web_search(f"{query_str} easy quick simple weeknight")
        elif task == "create":
            prompt = f"Create a quick and easy recipe for: {query_str}\nOptimize for speed, simplicity, and accessibility. Use common ingredients and minimal equipment."
            return call_llm(client, EASE_SYSTEM, prompt, model=VLLM_MODEL)
        elif task == "review":
            critiques = {}
            for name, recipe in recipes.items():
                if name != "Chef Swift":
                    prompt = f"Review this recipe from {name} for EASE and PRACTICALITY. 3-4 sentences, constructive.\n\n{recipe}"
                    critiques[name] = call_llm(mlx_client, EASE_SYSTEM, prompt,
                                               max_tokens=300, model=MLX_MODEL)
            return {"Chef Swift": critiques}

    # Get agent info
    infos = ray.get([flavor_work.remote("info"), nutrition_work.remote("info"),
                     ease_work.remote("info")])
    agents = []
    for info in infos:
        agents.append(info)
    emit("agents", {"agents": agents})

    # ── Round 1: Research ──
    t1 = time.time()
    emit("status", {"phase": "research", "message": "Chefs researching recipes..."})

    research_results = ray.get([
        flavor_work.remote("research", query_str=query),
        nutrition_work.remote("research", query_str=query),
        ease_work.remote("research", query_str=query),
    ])
    research_time = time.time() - t1

    research_data = []
    chef_names = ["Chef Flavor", "Chef Nourish", "Chef Swift"]
    for i, results in enumerate(research_results):
        count = len([r for r in results if r["title"] != "Search unavailable"])
        research_data.append({"chef": chef_names[i], "sources": count})
    emit("research", {"results": research_data, "time": round(research_time, 1)})

    # ── Round 1: Create Recipes (GPU) ──
    t2 = time.time()
    emit("status", {"phase": "creating", "message": "Chefs creating recipes via GPU (vLLM)...",
                     "backend": "vLLM / RTX 3050"})

    recipe_results = ray.get([
        flavor_work.remote("create", query_str=query),
        nutrition_work.remote("create", query_str=query),
        ease_work.remote("create", query_str=query),
    ])
    creation_time = time.time() - t2

    recipes = dict(zip(chef_names, recipe_results))
    emit("recipes", {"recipes": recipes, "time": round(creation_time, 1),
                      "backend": "GPU (vLLM)"})

    # ── Round 2: Debate (Mac MLX) ──
    t3 = time.time()
    emit("status", {"phase": "debating", "message": "Chefs debating via Mac M4 (MLX)...",
                     "backend": "Mac M4 / MLX"})

    critique_results = ray.get([
        flavor_work.remote("review", recipes=recipes),
        nutrition_work.remote("review", recipes=recipes),
        ease_work.remote("review", recipes=recipes),
    ])
    critique_time = time.time() - t3

    all_critiques = {}
    for c in critique_results:
        all_critiques.update(c)
    emit("debate", {"critiques": all_critiques, "time": round(critique_time, 1),
                     "backend": "Mac M4 (MLX)"})

    # ── Round 3: Synthesis (Mac MLX) ──
    t4 = time.time()
    emit("status", {"phase": "synthesizing",
                     "message": "Head Chef synthesizing final recipe via Mac M4 (MLX)...",
                     "backend": "Mac M4 / MLX"})

    synthesis_prompt = f"""Three chefs made "{query}". Combine the best into ONE recipe.

FLAVOR VERSION (taste-focused):
{recipes['Chef Flavor']}

NUTRITION VERSION (health-focused):
{recipes['Chef Nourish']}

EASY VERSION (simplicity-focused):
{recipes['Chef Swift']}

KEY FEEDBACK FROM DEBATE:
"""
    for reviewer, crits in all_critiques.items():
        for target, feedback in crits.items():
            synthesis_prompt += f"- {reviewer} on {target}: {feedback}\n"

    synthesis_prompt += '\nCreate ONE final recipe with: dish name, times, ingredients, instructions, and a brief "Why This Works" section.'

    mlx_client = create_llm_client("mlx")
    final_recipe = call_llm(mlx_client, SYNTHESIZER_SYSTEM, synthesis_prompt,
                            max_tokens=2000, model=MLX_MODEL)
    synthesis_time = time.time() - t4

    total_time = time.time() - total_start

    # ── MLflow Logging ──
    mlflow_run_id = None
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("recipe-swarm")
        with mlflow.start_run(run_name=f"web-{datetime.now().strftime('%H%M%S')}") as run:
            mlflow.log_param("query", query)
            mlflow.log_param("model_gpu", VLLM_MODEL)
            mlflow.log_param("model_mac", MLX_MODEL)
            mlflow.log_param("mode", "hybrid-web")
            mlflow.log_metric("total_time_seconds", total_time)
            for chef_name, recipe in recipes.items():
                mlflow.log_text(recipe, f"recipes/{chef_name.replace(' ', '_').lower()}.md")
            mlflow.log_text(json.dumps(all_critiques, indent=2), "debate/critiques.json")
            mlflow.log_text(final_recipe, "final_recipe.md")
            mlflow_run_id = run.info.run_id
    except Exception as e:
        pass

    emit("complete", {
        "final_recipe": final_recipe,
        "stats": {
            "total_time": round(total_time, 1),
            "research_time": round(research_time, 1),
            "creation_time": round(creation_time, 1),
            "critique_time": round(critique_time, 1),
            "synthesis_time": round(synthesis_time, 1),
            "nodes": list(set(a["node"] for a in agents)),
            "mlflow_run": mlflow_run_id,
            "gpu_model": VLLM_MODEL,
            "mac_model": MLX_MODEL,
        }
    })

    ray.shutdown()


# ─── HTML Template ───────────────────────────────────────────────────────────

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Recipe Agent Swarm</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f0f1a;
            color: #e0e0e0;
            min-height: 100vh;
        }
        .container { max-width: 900px; margin: 0 auto; padding: 24px; }

        /* Header */
        .header {
            text-align: center;
            padding: 40px 0 30px;
            border-bottom: 1px solid #2a2a3a;
            margin-bottom: 30px;
        }
        .header h1 {
            font-size: 2.2em;
            background: linear-gradient(135deg, #ff6b6b, #ffa500, #4ecdc4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        .header .subtitle {
            color: #888;
            font-size: 0.95em;
        }
        .arch-badges {
            display: flex;
            gap: 12px;
            justify-content: center;
            margin-top: 16px;
        }
        .badge {
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75em;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .badge-gpu { background: #2d1f3d; color: #76b900; border: 1px solid #76b900; }
        .badge-mac { background: #1f2d3d; color: #4ecdc4; border: 1px solid #4ecdc4; }
        .badge-ray { background: #3d2d1f; color: #ffa500; border: 1px solid #ffa500; }

        /* Input */
        .input-section {
            display: flex;
            gap: 12px;
            margin-bottom: 30px;
        }
        .input-section input {
            flex: 1;
            padding: 14px 20px;
            border-radius: 12px;
            border: 1px solid #3a3a4a;
            background: #1a1a2e;
            color: #fff;
            font-size: 1.1em;
            outline: none;
            transition: border-color 0.2s;
        }
        .input-section input:focus { border-color: #ffa500; }
        .input-section input::placeholder { color: #555; }
        .input-section button {
            padding: 14px 28px;
            border-radius: 12px;
            border: none;
            background: linear-gradient(135deg, #ff6b6b, #ffa500);
            color: #fff;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: opacity 0.2s, transform 0.1s;
            white-space: nowrap;
        }
        .input-section button:hover { opacity: 0.9; transform: scale(1.02); }
        .input-section button:disabled {
            opacity: 0.5; cursor: not-allowed; transform: none;
        }

        /* Progress */
        .progress-section { margin-bottom: 30px; }
        .progress-bar-container {
            width: 100%;
            height: 6px;
            background: #1a1a2e;
            border-radius: 3px;
            margin-bottom: 16px;
            overflow: hidden;
        }
        .progress-bar {
            height: 100%;
            background: linear-gradient(90deg, #ff6b6b, #ffa500, #4ecdc4);
            border-radius: 3px;
            transition: width 0.5s ease;
            width: 0%;
        }
        .status-message {
            display: flex;
            align-items: center;
            gap: 10px;
            color: #aaa;
            font-size: 0.95em;
        }
        .spinner {
            width: 16px; height: 16px;
            border: 2px solid #333;
            border-top-color: #ffa500;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* Agent Cards */
        .agents-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 24px;
        }
        .agent-card {
            padding: 16px;
            border-radius: 12px;
            background: #1a1a2e;
            border: 1px solid #2a2a3a;
            text-align: center;
            transition: border-color 0.3s, box-shadow 0.3s;
        }
        .agent-card.active {
            box-shadow: 0 0 20px rgba(255, 165, 0, 0.15);
        }
        .agent-card.flavor { border-color: #ff6b6b40; }
        .agent-card.flavor.active { border-color: #ff6b6b; }
        .agent-card.nourish { border-color: #4ecdc440; }
        .agent-card.nourish.active { border-color: #4ecdc4; }
        .agent-card.swift { border-color: #ffa50040; }
        .agent-card.swift.active { border-color: #ffa500; }
        .agent-icon { font-size: 2em; margin-bottom: 6px; }
        .agent-name { font-weight: 600; font-size: 0.95em; margin-bottom: 4px; }
        .agent-node { font-size: 0.75em; color: #666; }
        .agent-status {
            font-size: 0.8em; margin-top: 8px; padding: 3px 8px;
            border-radius: 8px; display: inline-block;
        }

        /* Stats Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 12px;
            margin-bottom: 24px;
        }
        .stat-card {
            padding: 16px;
            border-radius: 12px;
            background: #1a1a2e;
            border: 1px solid #2a2a3a;
            text-align: center;
        }
        .stat-value {
            font-size: 1.8em;
            font-weight: 700;
            background: linear-gradient(135deg, #ffa500, #ff6b6b);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .stat-label { font-size: 0.75em; color: #888; text-transform: uppercase;
                       letter-spacing: 0.5px; margin-top: 4px; }

        /* Timeline */
        .timeline { margin-bottom: 24px; }
        .timeline-item {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 0;
            border-left: 2px solid #2a2a3a;
            padding-left: 16px;
            margin-left: 8px;
            position: relative;
        }
        .timeline-item::before {
            content: '';
            position: absolute;
            left: -6px;
            width: 10px; height: 10px;
            border-radius: 50%;
            background: #333;
        }
        .timeline-item.done::before { background: #4ecdc4; }
        .timeline-item.active::before { background: #ffa500; animation: pulse 1s infinite; }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
        .timeline-label { flex: 1; font-size: 0.9em; }
        .timeline-time { font-size: 0.85em; color: #ffa500; font-weight: 600; }
        .timeline-backend {
            font-size: 0.7em; padding: 2px 6px; border-radius: 4px;
            background: #2a2a3a; color: #888;
        }

        /* Recipe Cards (individual chef recipes) */
        .chef-recipes { margin-bottom: 24px; }
        .chef-recipe {
            padding: 20px;
            border-radius: 12px;
            background: #1a1a2e;
            border: 1px solid #2a2a3a;
            margin-bottom: 12px;
        }
        .chef-recipe-header {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 12px;
            font-weight: 600;
        }
        .chef-recipe-body {
            font-size: 0.9em;
            line-height: 1.6;
            color: #ccc;
            white-space: pre-wrap;
            max-height: 200px;
            overflow-y: auto;
        }
        .chef-recipe-body::-webkit-scrollbar { width: 4px; }
        .chef-recipe-body::-webkit-scrollbar-thumb { background: #444; border-radius: 2px; }

        /* Debate Section */
        .debate-section { margin-bottom: 24px; }
        .critique-item {
            padding: 12px 16px;
            border-radius: 8px;
            background: #1a1a2e;
            border-left: 3px solid #3a3a4a;
            margin-bottom: 8px;
            font-size: 0.85em;
            line-height: 1.5;
        }
        .critique-header {
            font-weight: 600;
            margin-bottom: 4px;
            font-size: 0.9em;
        }

        /* Final Recipe */
        .final-recipe {
            padding: 32px;
            border-radius: 16px;
            background: linear-gradient(135deg, #1a1a2e, #1e2a1e);
            border: 2px solid #ffa500;
            margin-bottom: 24px;
            position: relative;
            overflow: hidden;
        }
        .final-recipe::before {
            content: '⭐';
            position: absolute;
            top: -20px;
            right: -20px;
            font-size: 120px;
            opacity: 0.05;
        }
        .final-recipe h2 {
            font-size: 1.4em;
            color: #ffa500;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .final-recipe-body {
            font-size: 0.95em;
            line-height: 1.7;
            white-space: pre-wrap;
        }

        /* Section headers */
        .section-header {
            font-size: 0.85em;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #666;
            margin-bottom: 12px;
            padding-bottom: 6px;
            border-bottom: 1px solid #2a2a3a;
        }

        /* Hidden by default */
        .hidden { display: none; }

        /* Fade in animation */
        .fade-in {
            animation: fadeIn 0.5s ease-in;
        }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

        /* Expand/collapse toggle */
        .toggle-btn {
            background: none; border: 1px solid #3a3a4a; color: #888;
            padding: 4px 10px; border-radius: 6px; cursor: pointer;
            font-size: 0.75em; margin-left: auto;
        }
        .toggle-btn:hover { border-color: #666; color: #aaa; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>🍳 Recipe Agent Swarm</h1>
        <div class="subtitle">Three AI chefs research, debate, and synthesize the perfect recipe</div>
        <div class="arch-badges">
            <span class="badge badge-gpu">🟢 NVIDIA GPU · vLLM</span>
            <span class="badge badge-mac">🍎 Mac M4 · MLX</span>
            <span class="badge badge-ray">⚡ Ray Distributed</span>
        </div>
    </div>

    <div class="input-section">
        <input type="text" id="query" placeholder="What should we cook? (e.g., chicken stir fry)" autofocus>
        <button id="cookBtn" onclick="startCooking()">🔥 Cook!</button>
    </div>

    <div id="progressSection" class="progress-section hidden">
        <div class="progress-bar-container">
            <div class="progress-bar" id="progressBar"></div>
        </div>
        <div class="status-message" id="statusMessage">
            <div class="spinner"></div>
            <span id="statusText">Starting...</span>
        </div>
    </div>

    <div id="agentsSection" class="agents-row hidden"></div>

    <div id="timelineSection" class="hidden">
        <div class="section-header">Pipeline Timeline</div>
        <div class="timeline" id="timeline"></div>
    </div>

    <div id="recipesSection" class="hidden">
        <div class="section-header" style="display:flex;align-items:center;">
            Chef Recipes
            <button class="toggle-btn" onclick="toggleRecipes()">show/hide</button>
        </div>
        <div id="chefRecipes" class="chef-recipes"></div>
    </div>

    <div id="debateSection" class="hidden">
        <div class="section-header" style="display:flex;align-items:center;">
            Debate & Critique
            <button class="toggle-btn" onclick="toggleDebate()">show/hide</button>
        </div>
        <div id="debateContent" class="debate-section"></div>
    </div>

    <div id="finalSection" class="hidden"></div>

    <div id="statsSection" class="hidden">
        <div class="section-header">Performance Stats</div>
        <div class="stats-grid" id="statsGrid"></div>
    </div>
</div>

<script>
const chefMeta = {
    "Chef Flavor": { icon: "🔥", color: "#ff6b6b", cls: "flavor" },
    "Chef Nourish": { icon: "🥬", color: "#4ecdc4", cls: "nourish" },
    "Chef Swift": { icon: "⚡", color: "#ffa500", cls: "swift" },
};

const phases = ["connecting", "connected", "init", "research", "creating", "debating", "synthesizing", "complete"];
const phaseProgress = { connecting: 5, connected: 8, init: 12, research: 18, creating: 50, debating: 72, synthesizing: 88, complete: 100 };

let timelineStart = null;
let timelineItems = [];

function startCooking() {
    const query = document.getElementById("query").value.trim();
    if (!query) return;

    document.getElementById("cookBtn").disabled = true;
    document.getElementById("progressSection").classList.remove("hidden");
    document.getElementById("agentsSection").innerHTML = "";
    document.getElementById("agentsSection").classList.add("hidden");
    document.getElementById("timelineSection").classList.add("hidden");
    document.getElementById("recipesSection").classList.add("hidden");
    document.getElementById("debateSection").classList.add("hidden");
    document.getElementById("finalSection").classList.add("hidden");
    document.getElementById("statsSection").classList.add("hidden");
    document.getElementById("timeline").innerHTML = "";
    document.getElementById("chefRecipes").innerHTML = "";
    document.getElementById("debateContent").innerHTML = "";

    timelineStart = Date.now();
    timelineItems = [];

    const evtSource = new EventSource("/run?query=" + encodeURIComponent(query));

    evtSource.addEventListener("status", (e) => {
        const d = JSON.parse(e.data);
        document.getElementById("statusText").textContent = d.message;
        const pct = phaseProgress[d.phase] || 0;
        document.getElementById("progressBar").style.width = pct + "%";
        addTimeline(d.message, d.backend, d.phase === "complete");
    });

    evtSource.addEventListener("agents", (e) => {
        const d = JSON.parse(e.data);
        const sec = document.getElementById("agentsSection");
        sec.classList.remove("hidden");
        sec.innerHTML = d.agents.map(a => {
            const m = chefMeta[a.name] || { icon: "👨‍🍳", cls: "" };
            return `<div class="agent-card ${m.cls} active fade-in">
                <div class="agent-icon">${m.icon}</div>
                <div class="agent-name">${a.name}</div>
                <div class="agent-node">${a.node} · ${a.arch}</div>
            </div>`;
        }).join("");
    });

    evtSource.addEventListener("research", (e) => {
        const d = JSON.parse(e.data);
        addTimeline(`Research complete — ${d.results.map(r => r.chef + ": " + r.sources + " sources").join(", ")}`, null, true, d.time + "s");
    });

    evtSource.addEventListener("recipes", (e) => {
        const d = JSON.parse(e.data);
        const sec = document.getElementById("recipesSection");
        sec.classList.remove("hidden");
        const container = document.getElementById("chefRecipes");
        container.innerHTML = Object.entries(d.recipes).map(([name, recipe]) => {
            const m = chefMeta[name] || { icon: "👨‍🍳", color: "#888" };
            return `<div class="chef-recipe fade-in">
                <div class="chef-recipe-header">
                    <span>${m.icon}</span> ${name}
                    <span style="margin-left:auto;font-size:0.75em;color:#888">${d.backend} · ${d.time}s</span>
                </div>
                <div class="chef-recipe-body">${escapeHtml(recipe)}</div>
            </div>`;
        }).join("");
        addTimeline(`3 recipes created via ${d.backend}`, d.backend, true, d.time + "s");
    });

    evtSource.addEventListener("debate", (e) => {
        const d = JSON.parse(e.data);
        const sec = document.getElementById("debateSection");
        sec.classList.remove("hidden");
        const container = document.getElementById("debateContent");
        let html = "";
        for (const [reviewer, crits] of Object.entries(d.critiques)) {
            const m = chefMeta[reviewer] || { icon: "👨‍🍳" };
            for (const [target, feedback] of Object.entries(crits)) {
                html += `<div class="critique-item fade-in">
                    <div class="critique-header">${m.icon} ${reviewer} → ${target}</div>
                    ${escapeHtml(feedback)}
                </div>`;
            }
        }
        container.innerHTML = html;
        addTimeline(`Debate complete via ${d.backend}`, d.backend, true, d.time + "s");
    });

    evtSource.addEventListener("complete", (e) => {
        const d = JSON.parse(e.data);
        evtSource.close();

        // Final recipe
        const finalSec = document.getElementById("finalSection");
        finalSec.classList.remove("hidden");
        finalSec.innerHTML = `<div class="final-recipe fade-in">
            <h2>⭐ The Perfect Recipe</h2>
            <div class="final-recipe-body">${escapeHtml(d.final_recipe)}</div>
        </div>`;

        // Stats
        const statsSec = document.getElementById("statsSection");
        statsSec.classList.remove("hidden");
        const s = d.stats;
        document.getElementById("statsGrid").innerHTML = `
            <div class="stat-card"><div class="stat-value">${s.total_time}s</div><div class="stat-label">Total Time</div></div>
            <div class="stat-card"><div class="stat-value">${s.research_time}s</div><div class="stat-label">Research</div></div>
            <div class="stat-card"><div class="stat-value">${s.creation_time}s</div><div class="stat-label">Recipes (GPU)</div></div>
            <div class="stat-card"><div class="stat-value">${s.critique_time}s</div><div class="stat-label">Debate (Mac)</div></div>
            <div class="stat-card"><div class="stat-value">${s.synthesis_time}s</div><div class="stat-label">Synthesis (Mac)</div></div>
            <div class="stat-card"><div class="stat-value">${s.nodes.length}</div><div class="stat-label">Nodes</div></div>
        `;

        addTimeline("Complete!", null, true, s.total_time + "s");

        // Progress
        document.getElementById("progressBar").style.width = "100%";
        document.getElementById("statusText").textContent = `Done in ${s.total_time}s — Bon appétit!`;
        document.querySelector(".spinner").style.display = "none";
        document.getElementById("cookBtn").disabled = false;
    });

    evtSource.onerror = () => {
        document.getElementById("statusText").textContent = "Connection lost. Check server.";
        document.querySelector(".spinner").style.display = "none";
        document.getElementById("cookBtn").disabled = false;
        evtSource.close();
    };
}

function addTimeline(label, backend, done, timeStr) {
    const sec = document.getElementById("timelineSection");
    sec.classList.remove("hidden");
    const tl = document.getElementById("timeline");
    const cls = done ? "done" : "active";
    const backendBadge = backend ? `<span class="timeline-backend">${backend}</span>` : "";
    const timeLabel = timeStr ? `<span class="timeline-time">${timeStr}</span>` : "";
    tl.innerHTML += `<div class="timeline-item ${cls} fade-in">
        <span class="timeline-label">${label} ${backendBadge}</span>
        ${timeLabel}
    </div>`;
    tl.scrollTop = tl.scrollHeight;
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function toggleRecipes() {
    const el = document.getElementById("chefRecipes");
    el.style.display = el.style.display === "none" ? "" : "none";
}
function toggleDebate() {
    const el = document.getElementById("debateContent");
    el.style.display = el.style.display === "none" ? "" : "none";
}

document.getElementById("query").addEventListener("keydown", (e) => {
    if (e.key === "Enter") startCooking();
});
</script>
</body>
</html>
"""


# ─── Flask Routes ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/run")
def run():
    query = request.args.get("query", "chicken stir fry")
    event_queue = queue.Queue()

    thread = threading.Thread(target=run_swarm_with_events, args=(query, event_queue),
                              daemon=True)
    thread.start()

    def generate():
        while True:
            try:
                event = event_queue.get(timeout=300)
                yield f"event: {event['type']}\ndata: {json.dumps(event['data'])}\n\n"
                if event["type"] == "complete":
                    break
            except queue.Empty:
                yield f"event: status\ndata: {json.dumps({'phase': 'waiting', 'message': 'Still working...'})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recipe Agent Swarm — Web UI")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    print(f"\n  🍳 Recipe Agent Swarm Web UI")
    print(f"  → http://localhost:{args.port}")
    print(f"  → http://192.168.0.72:{args.port}")
    print(f"\n  Infrastructure:")
    print(f"    GPU (vLLM): {VLLM_BASE_URL}")
    print(f"    Mac (MLX):  {MLX_BASE_URL}")
    print(f"    MLflow:     {MLFLOW_URI}")
    print(f"    Ray:        {RAY_ADDRESS}\n")

    app.run(host=args.host, port=args.port, debug=False, threaded=True)
