import os
import sys
import json
import argparse
import time
from typing import List, Dict, Any

# Add the project root to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, project_root)

from agentflow.agentflow.models.initializer import Initializer
from agentflow.agentflow.models.planner import Planner
from agentflow.agentflow.models.memory import Memory
from agentflow.agentflow.models.executor import Executor
from agentflow.agentflow.models.utils import make_json_serializable_truncated

class Solver:
    def __init__(
        self,
        planner,
        memory,
        executor,
        verifier,
        task: str,
        data_file: str,
        task_description: str,
        output_types: str = "base,final,direct",
        index: int = 0,
        verbose: bool = False,
        max_steps: int = 10,
        max_time: int = 60,
        max_tokens: int = 4000,
        output_json_dir: str = "results",
        root_cache_dir: str = "cache",
    ):
        self.planner = planner
        self.verifier = verifier
        self.memory = memory
        self.executor = executor
        self.task = task
        self.data_file = data_file
        self.task_description = task_description
        self.index = index
        self.verbose = verbose
        self.max_steps = max_steps
        self.max_time = max_time
        self.max_tokens = max_tokens
        self.output_json_dir = output_json_dir
        self.root_cache_dir = root_cache_dir

        self.output_types = output_types.lower().split(',')
        assert all(output_type in ["base", "final", "direct"] for output_type in self.output_types), "Invalid output type. Supported types are 'base', 'final', 'direct'."

        self.benchmark_data = self.load_benchmark_data()

    def load_benchmark_data(self) -> List[Dict[str, Any]]:
        # Add task description to the query
        if self.task_description:
            print(f"Task description: {self.task_description}")
            self.task_description = f"Task description: {self.task_description}\n"

        with open(self.data_file, 'r') as f:
            data = json.load(f) 
        for problem in data:
            problem['query'] = problem['query'] if 'query' in problem else problem['question']
            if self.task_description:
                problem['query'] = self.task_description + problem['query']

            if 'image' in problem and problem['image'] not in [None, ""]:
                # NOTE: This is a hack to make the absolute image path relative to the data file
                problem['image'] = os.path.abspath(os.path.join(os.path.dirname(self.data_file), problem['image']))
                assert os.path.exists(problem['image']), f"Error: Image file {problem['image']} does not exist."

        return data

    def solve(self):
        total_problems = len(self.benchmark_data)

        # Solve a single problem
        if self.index is not None:
            if not 0 <= self.index < total_problems:
                print(f"Error: Invalid problem index {self.index}. Valid indices are 0 to {total_problems-1}).")
            else:
                self.solve_single_problem(self.index)
            return

    def solve_single_problem(self, index: int):
        """
        Solve a single problem from the benchmark dataset.
        
        Args:
            index (int): Index of the problem to solve
        """
        # Update cache directory for the executor
        _cache_dir = os.path.join(self.root_cache_dir, f"{index}")
        self.executor.set_query_cache_dir(_cache_dir)
    
        # Create output directory and file path
        json_dir = os.path.join(self.output_json_dir)
        os.makedirs(json_dir, exist_ok=True)
        output_file = os.path.join(json_dir, f"output_{index}.json")

        # Get the problem
        problem = self.benchmark_data[index]
        # use 'query' by default for LLM inputs
        question = problem.get("query") if "query" in problem else problem["question"]
        image_path = problem.get("image", None)
        print(f"image_path: {image_path}")  
        pid = problem['pid']
        answer = problem['answer']

        if self.verbose:
            print("\n\n")
            print("#"*100)
            print(f"## Problem {index}:")
            print(f"Question:\n{question}")
            print(f"Image: {image_path}")
            print("#"*100)

        # Initialize json_data with basic problem information
        json_data = {
            "pid": pid,
            "query": question,
            "image": image_path,
            "answer": answer,
        }

        if 'metadata' in problem:
            json_data['metadata'] = problem['metadata']

        # Generate base response if requested
        if 'base' in self.output_types:
            base_response = self.planner.generate_base_response(question, image_path, self.max_tokens)
            json_data["base_response"] = base_response
            if self.verbose:
                print("\n## Base Response:")
                print("#"*50)
                print(f"{base_response}")
                print("#"*50)

        # If only base response is needed, save and return
        if set(self.output_types) == {'base'}:
            with open(output_file, 'w') as f:
                json.dump(json_data, f, indent=4)
                print(f"\n==>Base response output saved to: {output_file}")
            return
    
        # Continue with query analysis and tool execution if final or direct responses are needed
        if {'final', 'direct'} & set(self.output_types):

             # Analyze query
            query_analysis = self.planner.analyze_query(question, image_path, json_data)
            json_data["query_analysis"] = query_analysis

            if self.verbose:
                print("\n## Query Analysis:")
                print("#"*50)
                print(f"{query_analysis}")
                print("#"*50)

            start_time = time.time()
            step_count = 0
            action_times = []

            # Main execution loop
            while step_count < self.max_steps and (time.time() - start_time) < self.max_time:
                step_count += 1
                if self.verbose:
                    print(f"\n## [Step {step_count}]")

                # Generate next step
                start_time_step = time.time()
                next_step = self.planner.generate_next_step(
                    question, 
                    image_path, 
                    query_analysis, 
                    self.memory, 
                    step_count, 
                    self.max_steps,
                    json_data
                )
                context, sub_goal, tool_name = self.planner.extract_context_subgoal_and_tool(next_step)

                if self.verbose:
                    print(f"\n## [{step_count}] Next Step:")
                    print("#"*50)
                    print(f"Next Step:\n{next_step}")
                    print("#"*50)
                    print(f"\n==>Extracted Context:\n{context}")
                    print(f"\n==>Extracted Sub-goal:\n{sub_goal}\n")
                    print(f"\n==>Extracted Tool:\n{tool_name}")
                    goal_abstraction = self.planner.goal_abstractions.get(step_count)
                    if goal_abstraction is not None:
                        abstract_goal = goal_abstraction.serialized if goal_abstraction.valid else [str(e) for e in goal_abstraction.errors]
                        print(f"\n==>Abstract Goal (valid={goal_abstraction.valid}):\n{abstract_goal}")

                if tool_name is None or tool_name not in self.planner.available_tools:
                    print(f"Error: Tool '{tool_name}' is not available or not found.")
                    command = "Not command is generated due to the tool not found."
                    result = "Not result is generated due to the tool not found."

                else:
                    # Generate the tool command
                    tool_command = self.executor.generate_tool_command(
                        question, 
                        image_path, 
                        context, 
                        sub_goal, 
                        tool_name, 
                        self.planner.toolbox_metadata[tool_name],
                        step_count,  # step_count
                        json_data  # json_data
                    )
                    analysis, explanation, command = self.executor.extract_explanation_and_command(tool_command)
                    
                    if self.verbose:
                        print(f"\n## [{step_count}] Tool Command:")
                        print("#"*50)
                        print(f"{tool_command}")
                        print("#"*50)
                        print(f"\n==>Extracted Command:\n{command}\n")

                    # Execute the tool command
                    result = self.executor.execute_tool_command(tool_name, command)
                    result = make_json_serializable_truncated(result) # Convert to JSON serializable format

                    if self.verbose:
                        print(f"\n## [{step_count}] Tool Execution:")
                        print("\n==>Executed Result:")
                        print(json.dumps(result, indent=4))

                # Track execution time
                end_time_step = time.time()
                execution_time_step = round(end_time_step - start_time_step, 2)
                action_times.append(execution_time_step)

                if self.verbose:
                    print(f"Execution time for step {step_count}: {execution_time_step:.2f} seconds")

                # Update memory
                self.memory.add_action(step_count, tool_name, sub_goal, command, result)
                memeory_actions = self.memory.get_actions()

                # Verify memory; the verifier also returns the values of the outputs of this step's
                # abstract goal, which the planner binds.
                stop_verification = self.verifier.verificate_context(
                    question,
                    image_path,
                    query_analysis,
                    self.memory,
                    step_count,
                    json_data,
                    output_requests=self.planner.output_requests(),
                )
                context_verification, conclusion = self.verifier.extract_conclusion(stop_verification)
                self.planner.apply_output_values(
                    step_count, self.verifier.extract_output_values(stop_verification), json_data
                )
                # With tree reuse and backtracking: a failed forced step makes the next step backtrack.
                self.planner.record_step_outcome(
                    step_count, result, self.verifier.raw_output_values(stop_verification), json_data
                )

                if self.verbose:
                    print(f"\n## [{step_count}] Stopping Verification:")
                    print("#"*50)
                    print(f"{context_verification}")
                    print("#"*50)
                    print(f"\n==>Extracted Conclusion:\n{conclusion}")

                if conclusion == 'STOP':
                    break

            # Check if we've hit a limit
            if self.verbose:
                if step_count >= self.max_steps:
                    print(f"\n==>Maximum number of steps ({self.max_steps}) reached. Stopping execution.")
                elif (time.time() - start_time) >= self.max_time:
                    print(f"\n==>Maximum time limit ({self.max_time} seconds) reached. Stopping execution.")

                # Print memory
                print(f"\n## [{step_count}] Memory:")
                print("#"*50)
                if isinstance(memeory_actions, dict):
                    print(json.dumps(memeory_actions, indent=4))
                elif isinstance(memeory_actions, list):
                    print(json.dumps(memeory_actions, indent=4))
                else:
                    print(memeory_actions)
                print("#"*50)

            # Add memory and statistics to json_data
            json_data.update({
                "memory": memeory_actions,
                "step_count": step_count,
                "execution_time": round(time.time() - start_time, 2),
            })

            # Generate final output if requested
            if 'final' in self.output_types:
                final_output = self.planner.generate_final_output(question, image_path, self.memory)
                json_data["final_output"] = final_output
                if self.verbose:
                    print("\n## Final Output:")
                    print("#"*50)
                    print(f"{final_output}")
                    print("#"*50)

            # Generate direct output if requested
            if 'direct' in self.output_types:
                direct_output = self.planner.generate_direct_output(question, image_path, self.memory)
                json_data["direct_output"] = direct_output
                if self.verbose:
                    print("\n## Direct Output:")
                    print("#"*50)
                    print(f"{direct_output}")
                    print("#"*50)

        # Save results
        with open(output_file, 'w') as f:
            json.dump(json_data, f, indent=4)
            print(f"\n==>Output saved to: {output_file}")

        # Print execution statistics if we ran the full pipeline
        if {'final', 'direct'} & set(self.output_types):
            print(f"\n## Execution Statistics for Problem {index}:")
            print(f"==>Total steps executed: {step_count}")
            print(f"==>Total execution time: {time.time() - start_time:.2f} seconds")
            
def parse_arguments():
    parser = argparse.ArgumentParser(description="Run the agentflow demo with specified parameters.")
    parser.add_argument("--llm_engine_name", default="gpt-4o", help="LLM engine name.")
    parser.add_argument("--max_tokens", type=int, required=True, help="Output-token limit for query analysis, next step, verification and final output.")
    parser.add_argument("--run_baseline_only", type=bool, default=False, help="Run only the baseline (no toolbox).")
    parser.add_argument("--task", default="minitoolbench", help="Task to run.")
    parser.add_argument("--data_file", default="data/data.json", help="Data file to run.")
    parser.add_argument("--task_description", default="", help="Task description.")
    parser.add_argument(
        "--output_types",
        default="base,final,direct",
        help="Comma-separated list of required outputs (base,final,direct)"
    )
    parser.add_argument("--enabled_tools", default="Generalist_Solution_Generator_Tool", help="List of enabled tools.")
    parser.add_argument("--tool_engine", default="Default", help="List of tool engines corresponding to enabled_tools, separated by commas.")
    parser.add_argument("--model_engine", default="trainable,gpt-4o,gpt-4o,gpt-4o", help="Model engine configuration for [planner_main, planner_fixed, verifier, executor], separated by commas. Use 'trainable' for components that should use llm_engine_name.")
    parser.add_argument("--index", type=int, default=0, help="Index of the problem in the benchmark file.")
    parser.add_argument("--root_cache_dir", default="solver_cache", help="Path to solver cache directory.")
    parser.add_argument("--output_json_dir", default="results", help="Path to output JSON directory.")
    parser.add_argument("--max_steps", type=int, default=10, help="Maximum number of steps to execute.")
    parser.add_argument("--max_time", type=int, default=300, help="Maximum time allowed in seconds.")
    parser.add_argument("--verbose", type=bool, default=True, help="Enable verbose output.")
    # Sampling for the main planner only; every other agent and tool uses 0.
    parser.add_argument("--planner_temperature", type=float, required=True, help="Temperature for the main planner.")
    parser.add_argument("--planner_frequency_penalty", type=float, required=True, help="Frequency penalty for the main planner.")
    parser.add_argument("--vllm_config_path", type=str, default=None, help="Path to VLLM configuration file.")
    parser.add_argument("--base_url", type=str, default=None, help="Base URL for the LLM API.")
    parser.add_argument("--check_model", type=bool, default=True, help="Check if the model is available.")
    parser.add_argument("--tree_store", type=str, default=None,
                        help="Merged store of abstraction trees to reuse (read-only). Without it, no tree is reused.")
    parser.add_argument("--reuse_experiment", choices=["own", "other", "all"], default=None,
                        help="With --tree_store: own follows only the question's own path, other only other questions' paths, all both.")
    parser.add_argument("--reuse_run", type=int, default=None,
                        help="With --tree_store: run number; with the question it seeds the choices at the nodes.")
    parser.add_argument("--reuse_bindings", choices=["yes", "no"], default="no",
                        help="With --tree_store: yes if the store was built with bindings (REL/FUNC values on its edges); must match the store.")
    parser.add_argument("--reuse_choice", choices=["uniform", "scheme1", "scheme2"], default="uniform",
                        help="With --tree_store: how a usable child is chosen: uniformly, or by the highest score with every weight 1 (scheme1) or with REL/FUNC label weights (scheme2); the scored choices need a scored store (tree_reuse/score_store.py).")
    parser.add_argument("--reuse_backtrack", choices=["yes", "no"], default="no",
                        help="With --tree_store: yes backtracks when a forced step fails or a node has no usable child, to the nearest earlier node with an untried usable child (the backtracking experiment).")
    return parser.parse_args()


def main(args):
    # Initialize Tools
    enabled_tools = args.enabled_tools.split(",") if args.enabled_tools else []
    tool_engine = args.tool_engine.split(",") if args.tool_engine else ["Default"]
    model_engine = args.model_engine.split(",") if args.model_engine else ["trainable", "gpt-4o", "gpt-4o", "gpt-4o"]
    print(args.base_url, args.llm_engine_name)

    if len(tool_engine) < len(enabled_tools):
        tool_engine += ["Default"] * (len(enabled_tools) - len(tool_engine))

    # Ensure model_engine has exactly 4 elements
    if len(model_engine) != 4:
        print(f"Warning: model_engine should have 4 elements [planner_main, planner_fixed, verifier, executor], got {len(model_engine)}. Using defaults.")
        model_engine = ["trainable", "gpt-4o", "gpt-4o", "gpt-4o"]

    # Parse model_engine configuration
    # Format: [planner_main, planner_fixed, verifier, executor]
    # "trainable" means use args.llm_engine_name (the trainable model)
    planner_main_engine = args.llm_engine_name if model_engine[0] == "trainable" else model_engine[0]
    planner_fixed_engine = args.llm_engine_name if model_engine[1] == "trainable" else model_engine[1]
    verifier_engine = args.llm_engine_name if model_engine[2] == "trainable" else model_engine[2]
    executor_engine = args.llm_engine_name if model_engine[3] == "trainable" else model_engine[3]

    print(f"Model Engine Configuration:")
    print(f"  - Planner Main: {planner_main_engine}")
    print(f"  - Planner Fixed: {planner_fixed_engine}")
    print(f"  - Verifier: {verifier_engine}")
    print(f"  - Executor: {executor_engine}")

    # Instantiate Initializer
    initializer = Initializer(
        enabled_tools=enabled_tools,
        tool_engine=tool_engine,
        model_string=args.llm_engine_name,
        verbose=args.verbose,
        vllm_config_path=args.vllm_config_path,
        base_url=args.base_url,
        check_model=args.check_model
    )

    tree_reuse = None
    if args.reuse_backtrack == "yes" and not args.tree_store:
        raise SystemExit("--reuse_backtrack yes needs --tree_store")
    if args.tree_store:
        if args.reuse_experiment is None or args.reuse_run is None:
            raise SystemExit("--tree_store requires --reuse_experiment and --reuse_run")
        from agentflow.models.ir.reuse import TreeReuse, TreeStore, question_id
        store = TreeStore(args.tree_store)
        if store.bindings != (args.reuse_bindings == "yes"):
            raise SystemExit(f"--reuse_bindings {args.reuse_bindings} does not match {args.tree_store}, which was built "
                             f"{'with' if store.bindings else 'without'} bindings")
        if args.reuse_choice != "uniform" and not store.scored:
            raise SystemExit(f"--reuse_choice {args.reuse_choice} needs a scored store (tree_reuse/score_store.py), not {args.tree_store}")
        tree_reuse = TreeReuse(store, question=question_id(args.task, args.index),
                               experiment=args.reuse_experiment, run=args.reuse_run, choice=args.reuse_choice,
                               backtrack=args.reuse_backtrack == "yes")

    # Instantiate Planner
    planner = Planner(
        llm_engine_name=planner_main_engine,
        llm_engine_fixed_name=planner_fixed_engine,
        toolbox_metadata=initializer.toolbox_metadata,
        available_tools=initializer.available_tools,
        verbose=args.verbose,
        base_url=args.base_url if planner_main_engine == args.llm_engine_name else None,
        temperature=args.planner_temperature,
        frequency_penalty=args.planner_frequency_penalty,
        max_tokens=args.max_tokens,
        tree_reuse=tree_reuse
    )

    # Instantiate Verifier
    from agentflow.models.verifier import Verifier
    verifier = Verifier(
        llm_engine_name=verifier_engine,
        llm_engine_fixed_name=planner_fixed_engine,
        toolbox_metadata=initializer.toolbox_metadata,
        available_tools=initializer.available_tools,
        verbose=args.verbose,
        base_url=args.base_url if verifier_engine == args.llm_engine_name else None,
        max_tokens=args.max_tokens
    )

    # Instantiate Memory
    memory = Memory()

    # Instantiate Executor
    executor = Executor(
        llm_engine_name=executor_engine,
        root_cache_dir=args.root_cache_dir,
        verbose=args.verbose,
        base_url=args.base_url if executor_engine == args.llm_engine_name else None,
        tool_instances_cache=initializer.tool_instances_cache
    )

    # Instantiate Solver
    solver = Solver(
        planner=planner,
        verifier=verifier,
        memory=memory,
        executor=executor,
        task=args.task,
        data_file=args.data_file,
        task_description=args.task_description,
        output_types=args.output_types,
        index=args.index,
        verbose=args.verbose,
        max_steps=args.max_steps,
        max_time=args.max_time,
        max_tokens=args.max_tokens,
        output_json_dir=args.output_json_dir,
        root_cache_dir=args.root_cache_dir
    )

    # Solve the task or problem
    solver.solve()

if __name__ == "__main__":
    args = parse_arguments()
    main(args)
