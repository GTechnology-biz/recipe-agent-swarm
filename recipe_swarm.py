#!/usr/bin/env python3
"""
Recipe Agent Swarm — Three AI chefs collaborate on the perfect recipe.

A distributed multi-agent demo showcasing Ray, vLLM, MLflow, and heterogeneous
compute across NVIDIA GPU + Apple Silicon MPS.

Architecture (Hybrid):
    - Recipe creation: vLLM on NVIDIA GPU (parallel batching, 3 concurrent)
    - Debate & Synthesis: MLX on Mac M4 (larger context, faster single-stream)

Usage:
    python recipe_swarm.py "chicken stir fry"
    python recipe_swarm.py "chocolate lava cake" --verbose
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from textwrap import dedent

import ray
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

# ─── Configuration ────────────────────────────────────────────────────────────

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://192.168.0.10:30800/v1")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct-AWQ")

MLX_BASE_URL = os.environ.get("MLX_BASE_URL", "http://192.168.0.72:8800/v1")
MLX_MODEL = os.environ.get("MLX_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")

MLFLOW_URI = os.environ.get("MLFLOW_URI", "http://192.168.0.10:30500")
RAY_ADDRESS = os.environ.get("RAY_ADDRESS", "ray://192.168.0.10:30001")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1500"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))

console = Console()

# ─── System Prompts ───────────────────────────────────────────────────────────

FLAVOR_SYSTEM = dedent("""\
    You are Chef Flavor — a passionate gourmet chef obsessed with taste, aroma,
    and culinary delight. Your recipes prioritize DELICIOUSNESS above all else.
    You believe food should be an experience — rich, layered, and memorable.

    Your approach:
    - Bold seasoning, umami depth, caramelization, toasted aromatics
    - Quality ingredients that maximize flavor (real butter, fresh herbs, aged sauces)
    - Techniques that build complexity (marinating, deglazing, finishing sauces)
    - You don't worry about calories or prep time — only about how incredible it tastes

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
    - Include approximate nutrition info (calories, protein, carbs, fat per serving)

    When creating recipes, include: dish name, ingredients with quantities,
    step-by-step instructions, and nutritional highlights per serving.
    When critiquing, focus on: macro balance, calorie density, vitamin content,
    sodium levels, and overall healthfulness.""")

EASE_SYSTEM = dedent("""\
    You are Chef Swift — a practical home cook who believes great food shouldn't
    require culinary school. Your recipes are designed for busy people who want
    something delicious on the table fast, with minimal fuss.

    Your approach:
    - 30 minutes or less, ideally one-pan/one-pot
    - Common grocery store ingredients (no specialty shops needed)
    - Minimal prep work and simple techniques
    - Clear, beginner-friendly instructions
    - Easy cleanup

    When creating recipes, include: dish name, total time, ingredients with
    quantities, numbered step-by-step instructions, and simplicity tips.
    When critiquing, focus on: prep time, ingredient accessibility, number of
    steps, required equipment, and skill level needed.""")

SYNTHESIZER_SYSTEM = dedent("""\
    You are the Head Chef — a master synthesizer who creates the perfect recipe
    by combining the best elements from three specialized chefs:
    - Chef Flavor (taste-optimized)
    - Chef Nourish (nutrition-optimized)
    - Chef Swift (ease-optimized)

    Your job is to read all three versions and their critiques of each other,
    then produce ONE final recipe that intelligently balances:
    - Delicious flavor (from Chef Flavor's techniques and seasoning ideas)
    - Good nutrition (from Chef Nourish's healthy ingredient swaps and balance)
    - Practical simplicity (from Chef Swift's time-saving and accessibility ideas)

    The final recipe should be formatted beautifully with:
    - A compelling dish name
    - Prep time / cook time / total time
    - Servings
    - Complete ingredient list with quantities
    - Clear numbered instructions
    - "Why this works" section explaining how it balances all three philosophies
    - Approximate nutrition per serving""")


# ─── LLM Clients ─────────────────────────────────────────────────────────────

def truncate_text(text: str, max_chars: int = 600) -> str:
    """Truncate text to fit within token budget (rough 4 chars/token)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


def create_llm_client(backend="vllm"):
    """Create an OpenAI-compatible client.
    
    backend: "vllm" for GPU inference, "mlx" for Mac M4 inference.
    """
    if backend == "mlx":
        return OpenAI(api_key="not-needed", base_url=MLX_BASE_URL)
    return OpenAI(api_key="not-needed", base_url=VLLM_BASE_URL)


def get_model(backend="vllm"):
    """Return the model name for the given backend."""
    return MLX_MODEL if backend == "mlx" else VLLM_MODEL


def call_llm(client, system_prompt: str, user_prompt: str,
             max_tokens: int = MAX_TOKENS, temperature: float = TEMPERATURE,
             model: str = None) -> str:
    """Call LLM via OpenAI-compatible API (works with both vLLM and MLX)."""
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
        # Strip any leaked special tokens
        for tok in ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]:
            content = content.replace(tok, "")
        return content.strip()
    except Exception as e:
        return f"[LLM Error: {e}]"


# ─── Web Search ──────────────────────────────────────────────────────────────

def web_search(query: str, max_results: int = 5) -> list:
    """Search DuckDuckGo for recipe inspiration."""
    try:
        from duckduckgo_search import DDGS
        ddgs = DDGS()
        results = ddgs.text(f"{query} recipe", max_results=max_results)
        return [
            {"title": r.get("title", ""), "snippet": r.get("body", ""),
             "url": r.get("href", "")}
            for r in results
        ]
    except Exception as e:
        return [{"title": "Search unavailable", "snippet": str(e), "url": ""}]


# ─── Ray Actors ──────────────────────────────────────────────────────────────

@ray.remote(resources={"MPS": 0.1})
class FlavorChef:
    """Taste-obsessed chef running on Mac mini M4."""

    def __init__(self):
        self.name = "Chef Flavor"
        self.icon = "\U0001f525"  # fire
        self.color = "red"
        self.system_prompt = FLAVOR_SYSTEM
        self.client = create_llm_client("vllm")
        self.model = get_model("vllm")
        self.recipe = None
        self.research_data = None

    def get_info(self):
        import platform
        return {
            "name": self.name,
            "node": platform.node(),
            "system": platform.system(),
            "arch": platform.machine(),
        }

    def research(self, query: str) -> dict:
        results = web_search(f"{query} gourmet flavorful delicious")
        self.research_data = results
        return {"chef": self.name, "results": results}

    def create_recipe(self, query: str) -> str:
        research_summary = ""
        if self.research_data:
            snippets = [r["snippet"] for r in self.research_data[:3] if r["snippet"]]
            research_summary = "\n".join(f"- {s}" for s in snippets)

        prompt = f"""Create an amazing recipe for: {query}

Here's some inspiration from my research:
{research_summary}

Now create YOUR version — optimized purely for incredible taste and flavor.
Be specific with ingredients, quantities, and techniques."""

        self.recipe = call_llm(self.client, self.system_prompt, prompt,
                               model=self.model)
        return self.recipe

    def review_recipes(self, all_recipes: dict) -> dict:
        """Review other chefs' recipes using MLX on Mac (bigger context)."""
        mlx_client = create_llm_client("mlx")
        mlx_model = get_model("mlx")
        others = {k: v for k, v in all_recipes.items() if k != self.name}
        critiques = {}
        for chef_name, recipe in others.items():
            prompt = f"""Review this recipe from {chef_name} through your lens of
FLAVOR and TASTE. What's good? What would you change to make it more delicious?
Be constructive but specific. Keep your critique to 3-4 sentences.

{chef_name}'s Recipe:
{recipe}"""
            critiques[chef_name] = call_llm(
                mlx_client, self.system_prompt, prompt, max_tokens=300,
                model=mlx_model
            )
        return {self.name: critiques}


@ray.remote(num_cpus=1)
class NutritionChef:
    """Health-focused chef running on a cluster worker."""

    def __init__(self):
        self.name = "Chef Nourish"
        self.icon = "\U0001f96c"  # leafy green
        self.color = "green"
        self.system_prompt = NUTRITION_SYSTEM
        self.client = create_llm_client("vllm")
        self.model = get_model("vllm")
        self.recipe = None
        self.research_data = None

    def get_info(self):
        import platform
        return {
            "name": self.name,
            "node": platform.node(),
            "system": platform.system(),
            "arch": platform.machine(),
        }

    def research(self, query: str) -> dict:
        results = web_search(f"{query} healthy nutritious high protein")
        self.research_data = results
        return {"chef": self.name, "results": results}

    def create_recipe(self, query: str) -> str:
        research_summary = ""
        if self.research_data:
            snippets = [r["snippet"] for r in self.research_data[:3] if r["snippet"]]
            research_summary = "\n".join(f"- {s}" for s in snippets)

        prompt = f"""Create a healthy recipe for: {query}

Here's some nutritional research:
{research_summary}

Now create YOUR version — optimized for nutritional balance and health.
Include approximate nutrition info per serving."""

        self.recipe = call_llm(self.client, self.system_prompt, prompt,
                               model=self.model)
        return self.recipe

    def review_recipes(self, all_recipes: dict) -> dict:
        """Review other chefs' recipes using MLX on Mac (bigger context)."""
        mlx_client = create_llm_client("mlx")
        mlx_model = get_model("mlx")
        others = {k: v for k, v in all_recipes.items() if k != self.name}
        critiques = {}
        for chef_name, recipe in others.items():
            prompt = f"""Review this recipe from {chef_name} through your lens of
NUTRITION and HEALTH. What's good? What would you change for better nutrition?
Be constructive but specific. Keep your critique to 3-4 sentences.

{chef_name}'s Recipe:
{recipe}"""
            critiques[chef_name] = call_llm(
                mlx_client, self.system_prompt, prompt, max_tokens=300,
                model=mlx_model
            )
        return {self.name: critiques}


@ray.remote(num_cpus=1)
class EaseChef:
    """Simplicity-focused chef running on another cluster node."""

    def __init__(self):
        self.name = "Chef Swift"
        self.icon = "\u26a1"  # lightning
        self.color = "blue"
        self.system_prompt = EASE_SYSTEM
        self.client = create_llm_client("vllm")
        self.model = get_model("vllm")
        self.recipe = None
        self.research_data = None

    def get_info(self):
        import platform
        return {
            "name": self.name,
            "node": platform.node(),
            "system": platform.system(),
            "arch": platform.machine(),
        }

    def research(self, query: str) -> dict:
        results = web_search(f"{query} easy quick simple weeknight")
        self.research_data = results
        return {"chef": self.name, "results": results}

    def create_recipe(self, query: str) -> str:
        research_summary = ""
        if self.research_data:
            snippets = [r["snippet"] for r in self.research_data[:3] if r["snippet"]]
            research_summary = "\n".join(f"- {s}" for s in snippets)

        prompt = f"""Create a quick and easy recipe for: {query}

Here's some inspiration for simple approaches:
{research_summary}

Now create YOUR version — optimized for speed, simplicity, and accessibility.
Use common ingredients and minimal equipment."""

        self.recipe = call_llm(self.client, self.system_prompt, prompt,
                               model=self.model)
        return self.recipe

    def review_recipes(self, all_recipes: dict) -> dict:
        """Review other chefs' recipes using MLX on Mac (bigger context)."""
        mlx_client = create_llm_client("mlx")
        mlx_model = get_model("mlx")
        others = {k: v for k, v in all_recipes.items() if k != self.name}
        critiques = {}
        for chef_name, recipe in others.items():
            prompt = f"""Review this recipe from {chef_name} through your lens of
EASE and PRACTICALITY. What's good? What would you simplify?
Be constructive but specific. Keep your critique to 3-4 sentences.

{chef_name}'s Recipe:
{recipe}"""
            critiques[chef_name] = call_llm(
                mlx_client, self.system_prompt, prompt, max_tokens=300,
                model=mlx_model
            )
        return {self.name: critiques}


# ─── Display Functions ───────────────────────────────────────────────────────

def print_header(query: str):
    console.print()
    console.print(Panel(
        "[bold cyan]Recipe Agent Swarm[/bold cyan] [dim](Hybrid Mode)[/dim]\n"
        "[dim]Three AI chefs research, create, debate, and synthesize[/dim]\n"
        "[dim]GPU → recipes  |  Mac MLX → debate + synthesis[/dim]",
        border_style="cyan",
        expand=False,
        padding=(1, 4),
    ))
    console.print(f"\n  [bold]Request:[/bold] [yellow]{query}[/yellow]\n")


def print_phase(title: str):
    console.print()
    console.rule(f"[bold cyan]{title}[/bold cyan]", style="cyan")
    console.print()


def print_chef_status(icon: str, name: str, node: str, action: str,
                      color: str = "white"):
    console.print(f"  {icon} [bold {color}]{name}[/bold {color}] "
                  f"[dim]({node})[/dim] — {action}")


def print_recipe(icon: str, name: str, recipe: str, color: str, elapsed: float):
    console.print()
    title = f"{icon} {name} [dim]({elapsed:.1f}s)[/dim]"
    console.print(Panel(
        recipe,
        title=title,
        border_style=color,
        expand=True,
        padding=(1, 2),
    ))


def print_critiques(all_critiques: dict):
    table = Table(
        title=None,
        box=box.ROUNDED,
        show_header=True,
        header_style="bold",
        expand=True,
    )
    table.add_column("Reviewer", style="bold", width=16)
    table.add_column("Reviewing", style="cyan", width=16)
    table.add_column("Feedback", ratio=1)

    reviewer_icons = {
        "Chef Flavor": "\U0001f525",
        "Chef Nourish": "\U0001f96c",
        "Chef Swift": "\u26a1",
    }

    for reviewer, critiques in all_critiques.items():
        icon = reviewer_icons.get(reviewer, "")
        for target, feedback in critiques.items():
            table.add_row(
                f"{icon} {reviewer}",
                target,
                feedback.strip()[:300],
            )
            table.add_row("", "", "")  # spacer

    console.print(table)


def print_final_recipe(recipe: str, elapsed: float):
    console.print()
    console.print(Panel(
        recipe,
        title=f"[bold]\u2b50 THE RECIPE[/bold] [dim]({elapsed:.1f}s)[/dim]",
        subtitle="[dim]Balancing flavor, nutrition & ease[/dim]",
        border_style="yellow",
        expand=True,
        padding=(1, 3),
    ))


def print_summary(total_time: float, nodes_used: list, mlflow_run_id: str):
    console.print()
    summary = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    summary.add_column("Key", style="bold")
    summary.add_column("Value")
    summary.add_row("Total time", f"{total_time:.1f}s")
    summary.add_row("Nodes used", ", ".join(nodes_used))
    summary.add_row("Inference", f"GPU (vLLM) + Mac (MLX)")
    summary.add_row("MLflow run", mlflow_run_id or "N/A")
    summary.add_row("MLflow UI", MLFLOW_URI)
    summary.add_row("Ray Dashboard", "http://192.168.0.10:30265")
    console.print(Panel(summary, title="[bold]Run Summary[/bold]",
                        border_style="dim"))
    console.print()


# ─── MLflow Logging ──────────────────────────────────────────────────────────

def setup_mlflow():
    """Initialize MLflow tracking."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("recipe-swarm")
        return mlflow
    except Exception as e:
        console.print(f"  [dim]MLflow unavailable: {e}[/dim]")
        return None


def log_to_mlflow(mlflow_mod, query, recipes, critiques, final_recipe,
                  total_time, nodes_used):
    """Log the full experiment to MLflow."""
    if mlflow_mod is None:
        return None
    try:
        with mlflow_mod.start_run(
            run_name=f"swarm-{datetime.now().strftime('%H%M%S')}"
        ) as run:
            mlflow_mod.log_param("query", query)
            mlflow_mod.log_param("model_gpu", VLLM_MODEL)
            mlflow_mod.log_param("model_mac", MLX_MODEL)
            mlflow_mod.log_param("mode", "hybrid")
            mlflow_mod.log_param("nodes", ", ".join(nodes_used))
            mlflow_mod.log_metric("total_time_seconds", total_time)
            mlflow_mod.log_metric("num_agents", 3)

            # Log each chef's recipe
            for chef_name, recipe in recipes.items():
                safe_name = chef_name.replace(" ", "_").lower()
                mlflow_mod.log_text(recipe, f"recipes/{safe_name}.md")

            # Log critiques
            mlflow_mod.log_text(
                json.dumps(critiques, indent=2), "debate/critiques.json"
            )

            # Log final recipe
            mlflow_mod.log_text(final_recipe, "final_recipe.md")

            return run.info.run_id
    except Exception as e:
        console.print(f"  [dim]MLflow logging failed: {e}[/dim]")
        return None


# ─── Orchestrator ─────────────────────────────────────────────────────────────

def run_swarm(query: str, verbose: bool = False):
    """Run the full three-round recipe agent swarm."""
    total_start = time.time()

    print_header(query)

    # ── Initialize Actors ──
    print_phase("Initializing Agents")
    console.print("  Spawning three chef agents across the Ray cluster...\n")

    flavor = FlavorChef.remote()
    nutrition = NutritionChef.remote()
    ease = EaseChef.remote()

    # Get node info
    info_futures = [flavor.get_info.remote(), nutrition.get_info.remote(),
                    ease.get_info.remote()]
    infos = ray.get(info_futures)

    nodes_used = list(set(i["node"] for i in infos))
    for i in infos:
        icon = {"Chef Flavor": "\U0001f525", "Chef Nourish": "\U0001f96c",
                "Chef Swift": "\u26a1"}.get(i["name"], "")
        color = {"Chef Flavor": "red", "Chef Nourish": "green",
                 "Chef Swift": "blue"}.get(i["name"], "white")
        console.print(f"  {icon} [bold {color}]{i['name']}[/bold {color}] "
                      f"\u2192 {i['node']} ({i['system']}/{i['arch']})")

    console.print(f"\n  [dim]Routing: recipes \u2192 vLLM (GPU)  |  "
                  f"debate+synthesis \u2192 MLX (Mac M4)[/dim]")

    # ── Round 1: Research ──
    print_phase("Round 1 — Research")
    console.print("  All three chefs searching for inspiration in parallel...\n")

    t1 = time.time()
    research_futures = [
        flavor.research.remote(query),
        nutrition.research.remote(query),
        ease.research.remote(query),
    ]
    research_results = ray.get(research_futures)
    research_time = time.time() - t1

    for r in research_results:
        chef = r["chef"]
        count = len([x for x in r["results"] if x["title"] != "Search unavailable"])
        icon = {"Chef Flavor": "\U0001f525", "Chef Nourish": "\U0001f96c",
                "Chef Swift": "\u26a1"}.get(chef, "")
        console.print(f"  {icon} {chef}: found {count} sources "
                      f"[dim]({research_time:.1f}s)[/dim]")

        if verbose:
            for result in r["results"][:3]:
                console.print(f"      [dim]\u2022 {result['title']}[/dim]")

    # ── Round 1: Create Recipes (GPU via vLLM) ──
    print_phase("Round 1 — Recipe Creation [GPU]")
    console.print("  Each chef creating their version in parallel via vLLM...\n")

    t2 = time.time()
    recipe_futures = [
        flavor.create_recipe.remote(query),
        nutrition.create_recipe.remote(query),
        ease.create_recipe.remote(query),
    ]
    recipe_results = ray.get(recipe_futures)
    creation_time = time.time() - t2

    recipes = {
        "Chef Flavor": recipe_results[0],
        "Chef Nourish": recipe_results[1],
        "Chef Swift": recipe_results[2],
    }

    chef_meta = [
        ("\U0001f525", "Chef Flavor", "red"),
        ("\U0001f96c", "Chef Nourish", "green"),
        ("\u26a1", "Chef Swift", "blue"),
    ]
    for (icon, name, color), recipe in zip(chef_meta, recipe_results):
        print_recipe(icon, name, recipe, color, creation_time)

    # ── Round 2: Cross-Review (Mac via MLX) ──
    print_phase("Round 2 — Debate & Critique [Mac MLX]")
    console.print("  Each chef reviewing the others via MLX on Mac M4...\n")

    t3 = time.time()
    critique_futures = [
        flavor.review_recipes.remote(recipes),
        nutrition.review_recipes.remote(recipes),
        ease.review_recipes.remote(recipes),
    ]
    critique_results = ray.get(critique_futures)
    critique_time = time.time() - t3

    # Merge all critiques into one dict
    all_critiques = {}
    for c in critique_results:
        all_critiques.update(c)

    print_critiques(all_critiques)
    console.print(f"\n  [dim]Debate completed in {critique_time:.1f}s[/dim]")

    # ── Round 3: Synthesis (Mac via MLX — full context, no truncation) ──
    print_phase("Round 3 — Final Synthesis [Mac MLX]")
    console.print("  Combining the best of all three via MLX (full context)...\n")

    t4 = time.time()

    # MLX has 32K context — send full recipes and critiques, no truncation!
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

    synthesis_prompt += """
Create ONE final recipe with: dish name, times, ingredients, instructions, and a brief "Why This Works" section."""

    mlx_client = create_llm_client("mlx")
    final_recipe = call_llm(mlx_client, SYNTHESIZER_SYSTEM, synthesis_prompt,
                            max_tokens=2000, model=MLX_MODEL)
    synthesis_time = time.time() - t4

    print_final_recipe(final_recipe, synthesis_time)

    # ── Log to MLflow ──
    total_time = time.time() - total_start

    mlflow_mod = setup_mlflow()
    run_id = log_to_mlflow(
        mlflow_mod, query, recipes, all_critiques, final_recipe,
        total_time, nodes_used
    )

    # ── Summary ──
    print_summary(total_time, nodes_used, run_id)

    # Save output to file
    output_path = os.path.expanduser(
        f"~/repos/ai-pipeline/recipe-agent-swarm/output/"
        f"recipe-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(f"# Recipe Agent Swarm Output (Hybrid Mode)\n\n")
        f.write(f"**Query:** {query}\n")
        f.write(f"**Date:** {datetime.now().isoformat()}\n")
        f.write(f"**GPU Model:** {VLLM_MODEL}\n")
        f.write(f"**Mac Model:** {MLX_MODEL}\n\n")
        for name, recipe in recipes.items():
            f.write(f"## {name}'s Version\n\n{recipe}\n\n")
        f.write(f"## Debate Highlights\n\n")
        for reviewer, crits in all_critiques.items():
            for target, feedback in crits.items():
                f.write(f"**{reviewer}** on {target}: {feedback}\n\n")
        f.write(f"## Final Synthesized Recipe\n\n{final_recipe}\n")

    console.print(f"  [dim]Output saved to {output_path}[/dim]\n")

    return final_recipe


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Recipe Agent Swarm — Three AI chefs collaborate on the "
                    "perfect recipe (Hybrid GPU + Mac MLX)"
    )
    parser.add_argument("query", help="What to cook (e.g., 'chicken stir fry')")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show detailed research results")
    parser.add_argument("--ray-address", default=RAY_ADDRESS,
                        help="Ray cluster address")
    args = parser.parse_args()

    # Connect to Ray
    console.print("\n  [dim]Connecting to Ray cluster...[/dim]")
    try:
        ray.init(args.ray_address, ignore_reinit_error=True)
    except Exception:
        console.print("  [yellow]Could not connect via ray://, trying auto...[/yellow]")
        ray.init(address="auto", ignore_reinit_error=True)

    console.print(f"  [dim]Connected. Cluster resources: "
                  f"{ray.cluster_resources()}[/dim]")

    try:
        run_swarm(args.query, verbose=args.verbose)
    except KeyboardInterrupt:
        console.print("\n  [yellow]Interrupted by user.[/yellow]")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
