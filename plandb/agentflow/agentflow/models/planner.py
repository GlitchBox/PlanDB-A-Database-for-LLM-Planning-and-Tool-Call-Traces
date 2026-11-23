import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from agentflow.engine.factory import create_llm_engine
from agentflow.models.formatters import NextStep, NextStepPlain, QueryAnalysis
from agentflow.models.ir import AbstractionTree, build_query_abstraction
from agentflow.models.ir.prompts import (
    GOAL_IR_INSTRUCTIONS,
    QUERY_IR_INSTRUCTIONS,
    render_query_abstraction,
    render_query_operations,
)
from agentflow.models.ir.reuse import TreeReuse, forced_step, step_failure
from agentflow.models.memory import Memory


class Planner:
    def __init__(self, llm_engine_name: str, llm_engine_fixed_name: str = "gpt-4o",
                 toolbox_metadata: dict = None, available_tools: List = None,
                 verbose: bool = False, base_url: str = None, is_multimodal: bool = False,
                 check_model: bool = True, temperature : float = .0, frequency_penalty: float = .0,
                 max_tokens: int = 2048, tree_reuse: Optional[TreeReuse] = None):
        self.llm_engine_name = llm_engine_name
        self.llm_engine_fixed_name = llm_engine_fixed_name
        self.is_multimodal = is_multimodal
        # Output-token limit for query analysis, next step, and final/direct output.
        self.max_tokens = max_tokens
        # self.llm_engine_mm = create_llm_engine(model_string=llm_engine_name, is_multimodal=False, base_url=base_url, temperature = temperature)
        # temperature and frequency_penalty apply to the main planner (llm_engine) only;
        # the fixed engine always samples with 0 for both.
        self.llm_engine_fixed = create_llm_engine(model_string=llm_engine_fixed_name, is_multimodal=False, temperature = 0.0, frequency_penalty = 0.0)
        self.llm_engine = create_llm_engine(model_string=llm_engine_name, is_multimodal=False, base_url=base_url, temperature = temperature, frequency_penalty = frequency_penalty)
        self.toolbox_metadata = toolbox_metadata if toolbox_metadata is not None else {}
        self.available_tools = available_tools if available_tools is not None else []

        # Per-inference abstraction state, reset by analyze_query().
        self.query_abstraction = None
        self.tree = None
        self.goal_abstractions = {}
        # Reuse of stored abstraction trees (None: no store, the planner works as before).
        self.tree_reuse = tree_reuse

        self.verbose = verbose
    def get_image_info(self, image_path: str) -> Dict[str, Any]:
        image_info = {}
        if image_path and os.path.isfile(image_path):
            image_info["image_path"] = image_path
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                image_info.update({
                    "width": width,
                    "height": height
                })
            except Exception as e:
                print(f"Error processing image file: {str(e)}")
        return image_info

    def generate_base_response(self, question: str, image: str, max_tokens: int = 2048) -> str:
        image_info = self.get_image_info(image)

        input_data = [question]
        if image_info and "image_path" in image_info:
            try:
                with open(image_info["image_path"], 'rb') as file:
                    image_bytes = file.read()
                input_data.append(image_bytes)
            except Exception as e:
                print(f"Error reading image file: {str(e)}")


        print("Input data of `generate_base_response()`: ", input_data)
        self.base_response = self.llm_engine(input_data, max_tokens=max_tokens)
        # self.base_response = self.llm_engine_fixed(input_data, max_tokens=max_tokens)

        return self.base_response

    def analyze_query(self, question: str, image: str, json_data: Any = None) -> str:
        image_info = self.get_image_info(image)

        if self.is_multimodal:
            query_prompt = f"""
Task: Analyze the given query with accompanying inputs and determine the skills and tools needed to address it effectively.

Available tools: {self.available_tools}

Metadata for the tools: {self.toolbox_metadata}

Image: {image_info}

Query: {question}

Instructions:
1. Carefully read and understand the query and any accompanying inputs.
2. Identify the main objectives or tasks within the query.
3. List the specific skills that would be necessary to address the query comprehensively.
4. Examine the available tools in the toolbox and determine which ones might relevant and useful for addressing the query. Make sure to consider the user metadata for each tool, including limitations and potential applications (if available).
5. Provide a brief explanation for each skill and tool you've identified, describing how it would contribute to answering the query.
6. Express the query as the structured abstract representation described below.

{QUERY_IR_INSTRUCTIONS}

Your response should include:
1. A concise summary of the query's main points and objectives, as well as content in any accompanying inputs.
2. A list of required skills, with a brief explanation for each.
3. A list of relevant tools from the toolbox, with a brief explanation of how each tool would be utilized and its potential limitations.
4. normalized_tools: the tools listed in relevant_tools, each written exactly as its name appears in the available tools, with no explanations.
5. Any additional considerations that might be important for addressing the query effectively.
6. abstract_query and initial_bindings, following the instructions above.

Please present your analysis in a clear, structured format.
                        """
        else: 
            query_prompt = f"""
Task: Analyze the given query to determine necessary skills and tools.

Inputs:
- Query: {question}
- Available tools: {self.available_tools}
- Metadata for tools: {self.toolbox_metadata}

Instructions:
1. Identify the main objectives in the query.
2. List the necessary skills and tools.
3. For each skill and tool, explain how it helps address the query.
4. Note any additional considerations.
5. Express the query as the structured abstract representation described below.

{QUERY_IR_INSTRUCTIONS}

Format your response with a summary of the query, lists of skills and tools with explanations, normalized_tools (the tools from relevant_tools written exactly as their names in the available tools, with no explanations), a section for additional considerations, and the abstract_query and initial_bindings described above.

Be biref and precise with insight. 
"""


        input_data = [query_prompt]
        if image_info:
            try:
                with open(image_info["image_path"], 'rb') as file:
                    image_bytes = file.read()
                input_data.append(image_bytes)
            except Exception as e:
                print(f"Error reading image file: {str(e)}")

        print("Input data of `analyze_query()`: ", input_data)

        # self.query_analysis = self.llm_engine_mm(input_data, response_format=QueryAnalysis)
        # self.query_analysis = self.llm_engine(input_data, response_format=QueryAnalysis)
        self.query_analysis = self.llm_engine_fixed(input_data, response_format=QueryAnalysis, max_tokens=self.max_tokens)

        fields = self._structured_fields(self.query_analysis, QueryAnalysis)
        self.query_abstraction = build_query_abstraction(
            fields.get("abstract_query"),
            fields.get("initial_bindings"),
            fields.get("normalized_tools"),
            self.available_tools,
        )
        self.tree = AbstractionTree(self.query_abstraction)
        self.goal_abstractions = {}
        if json_data is not None:
            json_data["query_abstraction"] = self.query_abstraction.to_dict()
            json_data["abstraction_tree"] = self.tree.to_dict()
        self._log_abstraction("abstract_query", self.query_abstraction)
        if self.tree.active:
            print(f"[IR] tree: active ({len(self.tree.env.operations)} operations)")
        else:
            print(f"Query abstraction unavailable: {[str(e) for e in self.query_abstraction.errors]}")
            print("[IR] tree: none (query invalid)")
        if self.tree_reuse is not None:
            self.tree_reuse.start(self.query_abstraction)
            if json_data is not None:
                json_data["tree_reuse"] = self.tree_reuse.to_dict()

        return f"{str(self.query_analysis).strip()}\n\n{render_query_abstraction(self.query_abstraction)}".strip()

    @staticmethod
    def _log_abstraction(kind: str, abstraction: Any) -> None:
        """Log the raw IR and its validation result on every call, valid or not."""
        print(f"[IR] {kind} raw: {json.dumps(abstraction.raw, ensure_ascii=False, default=str)}")
        print(f"[IR] {kind} valid={abstraction.valid}"
              + (f" canonical: {abstraction.serialized}" if abstraction.serialized else ""))
        for error in abstraction.errors:
            print(f"[IR] {kind} error: {error}")
        for warning in abstraction.warnings:
            print(f"[IR] {kind} warning: {warning}")

    @staticmethod
    def _structured_fields(response: Any, model: type) -> Dict[str, Any]:
        """Raw fields of a structured Planner response, or {} if the engine returned prose."""
        if isinstance(response, model):
            return response.model_dump()
        if isinstance(response, str):
            try:
                parsed = json.loads(response)
            except Exception:
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return {}

    def extract_context_subgoal_and_tool(self, response: Any) -> Tuple[str, str, str]:

        def normalize_tool_name(tool_name: str) -> str:
            """
            Normalizes a tool name robustly using regular expressions.
            It handles any combination of spaces and underscores as separators.
            """
            def to_canonical(name: str) -> str:
                # Split the name by any sequence of one or more spaces or underscores
                parts = re.split('[ _]+', name)
                # Join the parts with a single underscore and convert to lowercase
                return "_".join(part.lower() for part in parts)

            normalized_input = to_canonical(tool_name)
            
            for tool in self.available_tools:
                if to_canonical(tool) == normalized_input:
                    return tool
                    
            return f"No matched tool given: {tool_name}"

        try:
            if isinstance(response, str):
                # Attempt to parse the response as JSON
                try:
                    response_dict = json.loads(response)
                    response = NextStep(**response_dict)
                except Exception as e:
                    print(f"Failed to parse response as JSON: {str(e)}")
            if isinstance(response, NextStepPlain):
                print("arielg 1")
                context = response.context.strip()
                sub_goal = response.sub_goal.strip()
                tool_name = response.tool_name.strip()
            else:
                print("arielg 2")
                text = response.replace("**", "")

                # Pattern to match the exact format
                pattern = r"Context:\s*(.*?)Sub-Goal:\s*(.*?)Tool Name:\s*(.*?)\s*(?:```)?\s*(?=\n\n|\Z)"

                # Find all matches
                matches = re.findall(pattern, text, re.DOTALL)

                # Return the last match (most recent/relevant)
                context, sub_goal, tool_name = matches[-1]
                context = context.strip()
                sub_goal = sub_goal.strip()
            tool_name = normalize_tool_name(tool_name)
        except Exception as e:
            print(f"Error extracting context, sub-goal, and tool name: {str(e)}")
            return None, None, None

        return context, sub_goal, tool_name

    def generate_next_step(self, question: str, image: str, query_analysis: str, memory: Memory, step_count: int, max_step_count: int, json_data: Any = None) -> Any:
        if self.tree_reuse is not None:
            next_step = self._forced_step(step_count, json_data)
            if next_step is not None:
                return next_step
            self.tree_reuse.planned(step_count)
            if json_data is not None:
                json_data["tree_reuse"] = self.tree_reuse.to_dict()

        # Without an active abstraction tree (no valid query, or a frozen tree), the prompt and the
        # response format are the original ones: no abstract goal is generated.
        tree_active = self.tree is not None and self.tree.active
        operations = render_query_operations(self.tree) if tree_active else ""
        if self.is_multimodal:
            ir_context = f"Abstract Query Operations:\n{operations}\n\n" if tree_active else ""
            ir_instruction = (f"5. List the abstract query operations that the sub-goal covers:\n{GOAL_IR_INSTRUCTIONS}\n\n"
                              if tree_active else "")
            ir_rules = ("- Your response MUST present the Context, Sub-Goal, and Tool Name sections IN THIS ORDER, presented ONLY ONCE.\n"
                        "- Include NO content after these three sections other than the structured abstract_goal field."
                        if tree_active else
                        "- Your response MUST conclude with the Context, Sub-Goal, and Tool Name sections IN THIS ORDER, presented ONLY ONCE.\n"
                        "- Include NO content after these three sections.")
            ir_remember = ("Remember: After the Context, Sub-Goal, and Tool Name sections, include ONLY the abstract_goal field."
                           if tree_active else
                           "Remember: Your response MUST end with the Context, Sub-Goal, and Tool Name sections, with NO additional content afterwards.")
            prompt_generate_next_step = f"""
Task: Determine the optimal next step to address the given query based on the provided analysis, available tools, and previous steps taken.

Context:
Query: {question}
Image: {image}
Query Analysis: {query_analysis}

Available Tools:
{self.available_tools}

Tool Metadata:
{self.toolbox_metadata}

Previous Steps and Their Results:
{memory.get_actions()}

{ir_context}Current Step: {step_count} in {max_step_count} steps
Remaining Steps: {max_step_count - step_count}

Instructions:
1. Analyze the context thoroughly, including the query, its analysis, any image, available tools and their metadata, and previous steps taken.

2. Determine the most appropriate next step by considering:
- Key objectives from the query analysis
- Capabilities of available tools
- Logical progression of problem-solving
- Outcomes from previous steps
- Current step count and remaining steps

3. Select ONE tool best suited for the next step, keeping in mind the limited number of remaining steps.

4. Formulate a specific, achievable sub-goal for the selected tool that maximizes progress towards answering the query.

{ir_instruction}Response Format:
Your response MUST follow this structure:
1. Justification: Explain your choice in detail.
2. Context, Sub-Goal, and Tool: Present the context, sub-goal, and the selected tool ONCE with the following format:

Context: <context>
Sub-Goal: <sub_goal>
Tool Name: <tool_name>

Where:
- <context> MUST include ALL necessary information for the tool to function, structured as follows:
* Relevant data from previous steps
* File names or paths created or used in previous steps (list EACH ONE individually)
* Variable names and their values from previous steps' results
* Any other context-specific information required by the tool
- <sub_goal> is a specific, achievable objective for the tool, based on its metadata and previous outcomes.
It MUST contain any involved data, file names, and variables from Previous Steps and Their Results that the tool can act upon.
- <tool_name> MUST be the exact name of a tool from the available tools list.

Rules:
- Select only ONE tool for this step.
- The sub-goal MUST directly address the query and be achievable by the selected tool.
- The Context section MUST include ALL necessary information for the tool to function, including ALL relevant file paths, data, and variables from previous steps.
- The tool name MUST exactly match one from the available tools list: {self.available_tools}.
- Avoid redundancy by considering previous steps and building on prior results.
{ir_rules}

Example (do not copy, use only as reference):
Justification: [Your detailed explanation here]
Context: Image path: "example/image.jpg", Previous detection results: [list of objects]
Sub-Goal: Detect and count the number of specific objects in the image "example/image.jpg"
Tool Name: Object_Detector_Tool

{ir_remember}
                        """
        else:
            ir_context = f"\n- **Abstract Query Operations:**\n{operations}" if tree_active else ""
            ir_instruction = (f"\n5. List the abstract query operations that the sub-goal covers:\n{GOAL_IR_INSTRUCTIONS}"
                              if tree_active else "")
            ir_format = ('\n5.  **abstract_goal:** The abstract query operations the sub-goal covers, as {"op_refs": [...]}.'
                         if tree_active else "")
            ir_rule = ("- The Context, Sub-Goal, and Tool Name sections must appear in that order, followed only by abstract_goal."
                       if tree_active else
                       "- The response must end with the Context, Sub-Goal, and Tool Name sections in that order, with no extra content.")
            prompt_generate_next_step = f"""
Task: Determine the optimal next step to address the query using available tools and previous steps.

Context:
- **Query:** {question}
- **Query Analysis:** {query_analysis}
- **Available Tools:** {self.available_tools}
- **Toolbox Metadata:** {self.toolbox_metadata}
- **Previous Steps:** {memory.get_actions()}{ir_context}

Instructions:
1. Analyze the query, previous steps, and available tools.
2. Select the **single best tool** for the next step.
3. Formulate a specific, achievable **sub-goal** for that tool.
4. Provide all necessary **context** (data, file names, variables) for the tool to function.{ir_instruction}

Response Format:
1.  **Justification:** Explain your choice of tool and sub-goal.
2.  **Context:** Provide all necessary information for the tool.
3.  **Sub-Goal:** State the specific objective for the tool.
4.  **Tool Name:** State the exact name of the selected tool.{ir_format}

Rules:
- Select only ONE tool.
- The sub-goal must be directly achievable by the selected tool.
- The Context section must contain all information the tool needs to function.
{ir_rule}
                    """

        response_format = NextStep if tree_active else NextStepPlain
        next_step = self.llm_engine(prompt_generate_next_step, response_format=response_format, max_tokens=self.max_tokens)

        if tree_active:
            fields = self._structured_fields(next_step, NextStep)
            goal_abstraction = self.tree.add_goal(fields.get("abstract_goal"), step_count)
            self.goal_abstractions[step_count] = goal_abstraction
            self._log_abstraction(f"abstract_goal step {step_count}", goal_abstraction)
            if not goal_abstraction.valid:
                print(f"Abstract goal unavailable: {[str(e) for e in goal_abstraction.errors]}")
                print(f"[IR] tree frozen at step {step_count}: {self.tree.reason}")
        elif self.tree is not None:
            print(f"[IR] abstract_goal step {step_count}: not generated (tree {self.tree.status})")

        if json_data is not None:
            json_data[f"action_predictor_{step_count}_prompt"] = prompt_generate_next_step
            json_data[f"action_predictor_{step_count}_response"] = str(next_step)
            if tree_active:
                json_data[f"abstract_goal_{step_count}"] = self.goal_abstractions[step_count].to_dict()
            if self.tree is not None:
                json_data["abstraction_tree"] = self.tree.to_dict()
        return next_step

    def _forced_step(self, step_count: int, json_data: Any = None) -> Optional[NextStep]:
        """The next step taken from the stored tree, while a child of the current node is usable:
        the chosen child's tool and operations, with the sub-goal written from the template on the
        current bindings. The planner's LLM call is skipped. None when the question follows no tree
        (any more)."""
        node = self.tree_reuse.next_node(self.tree, self.available_tools, step_count)
        if node is None:
            return None
        step = forced_step(node, self.tree)
        goal_abstraction = self.tree.add_goal({"op_refs": node["op_refs"]}, step_count)
        self.goal_abstractions[step_count] = goal_abstraction
        self._log_abstraction(f"abstract_goal step {step_count}", goal_abstraction)
        backtrack = self.tree_reuse.last_backtrack
        self.tree_reuse.forced(step_count, node)
        options = self.tree_reuse.options
        if backtrack is not None:
            entry = self.tree_reuse.backtracks[backtrack]
            chosen_how = (f"chosen after backtracking {entry['levels']} level(s) from node {entry['from']} "
                          f"({entry['trigger']}), among {options['usable']} untried usable of {options['children']} children")
        else:
            chosen_how = f"chosen among {options['usable']} usable of {options['children']} children"
        next_step = NextStep(
            justification=(f"Forced step from node {node['id']} (depth {node['depth']}) of the stored tree, "
                           + chosen_how
                           + (f"; values matched: {node['values']}." if "values" in node else ".")),
            context=step["context"],
            sub_goal=step["sub_goal"],
            tool_name=node["tool"],
            abstract_goal={"op_refs": node["op_refs"]},
        )
        print(f"[IR] step {step_count}: forced from stored node {node['id']} with {node['tool']}: {step['sub_goal']}")
        if json_data is not None:
            json_data[f"action_predictor_{step_count}_prompt"] = None
            json_data[f"action_predictor_{step_count}_response"] = str(next_step)
            json_data[f"abstract_goal_{step_count}"] = goal_abstraction.to_dict()
            json_data["abstraction_tree"] = self.tree.to_dict()
            json_data["tree_reuse"] = self.tree_reuse.to_dict()
        return next_step

    def output_requests(self) -> List[Tuple[str, str]]:
        """(output id, what it stands for) for the outputs the latest abstract goal should resolve."""
        return self.tree.output_requests() if self.tree is not None else []

    def apply_output_values(self, step_count: int, output_values: List[Tuple[str, str]], json_data: Any = None) -> None:
        """Bind the verifier's values for the latest abstract goal's outputs (R11)."""
        if self.tree is None:
            return
        requested = [var for var, _ in self.tree.output_requests()]
        bound, warnings = self.tree.apply_output_values(output_values)
        self._last_outputs = (step_count, requested, bound)
        if requested or output_values:
            print(f"[IR] outputs step {step_count}: requested {requested}; bound {json.dumps(bound, ensure_ascii=False)}")
            for warning in warnings:
                print(f"[IR] outputs step {step_count} warning: {warning}")
        if json_data is not None:
            json_data["abstraction_tree"] = self.tree.to_dict()

    def record_step_outcome(self, step_count: int, tool_result: Any, raw_output_values: Any,
                            json_data: Any = None) -> None:
        """After the verifier's values are bound (`apply_output_values`): with tree reuse and
        backtracking, tell the reuse whether a forced step failed (`step_failure`: its tool failed,
        the verifier's reply had no output values, or none of its outputs was bound), so that the
        next step starts with a backtrack. Does nothing otherwise."""
        if self.tree_reuse is None or not self.tree_reuse.backtrack:
            return
        last = self.tree_reuse.steps[-1] if self.tree_reuse.steps else None
        if last is None or last["step"] != step_count or last["how"] != "forced":
            return
        outputs_step, requested, bound = getattr(self, "_last_outputs", (None, [], {}))
        if outputs_step != step_count:
            requested, bound = [], {}
        failure = step_failure(tool_result, raw_output_values, requested, bound)
        if failure is not None:
            print(f"[IR] step {step_count}: forced step failed ({failure[0]}): {failure[1][:200]}")
            self.tree_reuse.failed(step_count, *failure)
        if json_data is not None:
            json_data["tree_reuse"] = self.tree_reuse.to_dict()

    def generate_final_output(self, question: str, image: str, memory: Memory) -> str:
        image_info = self.get_image_info(image)
        if self.is_multimodal:
            prompt_generate_final_output = f"""
Task: Generate the final output based on the query, image, and tools used in the process.

Context:
Query: {question}
Image: {image_info}
Actions Taken:
{memory.get_actions()}

Instructions:
1. Review the query, image, and all actions taken during the process.
2. Consider the results obtained from each tool execution.
3. Incorporate the relevant information from the memory to generate the step-by-step final output.
4. The final output should be consistent and coherent using the results from the tools.

Output Structure:
Your response should be well-organized and include the following sections:

1. Summary:
   - Provide a brief overview of the query and the main findings.

2. Detailed Analysis:
   - Break down the process of answering the query step-by-step.
   - For each step, mention the tool used, its purpose, and the key results obtained.
   - Explain how each step contributed to addressing the query.

3. Key Findings:
   - List the most important discoveries or insights gained from the analysis.
   - Highlight any unexpected or particularly interesting results.

4. Answer to the Query:
   - Directly address the original question with a clear and concise answer.
   - If the query has multiple parts, ensure each part is answered separately.

5. Additional Insights (if applicable):
   - Provide any relevant information or insights that go beyond the direct answer to the query.
   - Discuss any limitations or areas of uncertainty in the analysis.

6. Conclusion:
   - Summarize the main points and reinforce the answer to the query.
   - If appropriate, suggest potential next steps or areas for further investigation.
"""
        else:
                prompt_generate_final_output = f"""
Task: Generate the final output based on the query and the results from all tools used.

Context:
- **Query:** {question}
- **Actions Taken:** {memory.get_actions()}

Instructions:
1. Review the query and the results from all tool executions.
2. Incorporate the relevant information to create a coherent, step-by-step final output.
"""

        input_data = [prompt_generate_final_output]
        if image_info:
            try:
                with open(image_info["image_path"], 'rb') as file:
                    image_bytes = file.read()
                input_data.append(image_bytes)
            except Exception as e:
                print(f"Error reading image file: {str(e)}")

        # final_output = self.llm_engine_mm(input_data)
        # final_output = self.llm_engine(input_data)
        final_output = self.llm_engine_fixed(input_data, max_tokens=self.max_tokens)

        return final_output


    def generate_direct_output(self, question: str, image: str, memory: Memory) -> str:
        image_info = self.get_image_info(image)
        if self.is_multimodal:
            prompt_generate_final_output = f"""
Context:
Query: {question}
Image: {image_info}
Initial Analysis:
{self.query_analysis}
Actions Taken:
{memory.get_actions()}

Please generate the concise output based on the query, image information, initial analysis, and actions taken. Break down the process into clear, logical, and conherent steps. Conclude with a precise and direct answer to the query.

Answer:
"""
        else:
            prompt_generate_final_output = f"""
Task: Generate a concise final answer to the query based on all provided context.

Context:
- **Query:** {question}
- **Initial Analysis:** {self.query_analysis}
- **Actions Taken:** {memory.get_actions()}

Instructions:
1. Review the query and the results from all actions.
2. Synthesize the key findings into a clear, step-by-step summary of the process.
3. Provide a direct, precise answer to the original query.

Output Structure:
1.  **Process Summary:** A clear, step-by-step breakdown of how the query was addressed, including the purpose and key results of each action.
2.  **Answer:** A direct and concise final answer to the query.
"""

        input_data = [prompt_generate_final_output]
        if image_info:
            try:
                with open(image_info["image_path"], 'rb') as file:
                    image_bytes = file.read()
                input_data.append(image_bytes)
            except Exception as e:
                print(f"Error reading image file: {str(e)}")

        # final_output = self.llm_engine(input_data)
        final_output = self.llm_engine_fixed(input_data, max_tokens=self.max_tokens)
        # final_output = self.llm_engine_mm(input_data)

        return final_output

