import json
import os
from google import genai
from google.genai import types
from langfuse import get_client, observe
from core.guardrail import GuardrailManager


class GeminiEngine:
    def __init__(self):
        self.langfuse = get_client()

        if self.langfuse.auth_check():
            print("🚀 Langfuse Cloud: Connection Successful")
        else:
            print("❌ Langfuse Cloud: Authentication Failed")

        self.client = genai.Client(
            vertexai=True,
            project=os.getenv("PROJECT_ID"),
            location=os.getenv("LOCATION"),
        )
        self.model_id = "gemini-2.0-flash-001"
        self.guardrails = GuardrailManager()

    @property
    def generation_plan_schema(self):
        return {
            "type": "OBJECT",
            "properties": {
                "table_order": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "List of tables ordered by dependency (parents first).",
                },
                "row_count": {
                    "type": "INTEGER",
                    "description": "Number of rows to generate per table.",
                    "default": 10,
                },
                "style_notes": {
                    "type": "STRING",
                    "description": "Thematic style notes (e.g., 'Historical French names').",
                    "default": "Standard",
                },
            },
            "required": ["table_order", "row_count", "style_notes"],
        }

    @property
    def classification_schema(self):
        """
        Schema to strictly classify the user's intent and check safety.
        """
        return {
            "type": "OBJECT",
            "properties": {
                "intent": {
                    "type": "STRING",
                    "enum": ["data_query", "visualization", "general_chat"],
                    "description": "The classified intent of the user message.",
                },
                "is_safe": {
                    "type": "BOOLEAN",
                    "description": "True if the prompt is safe and relevant to the database/data topics.",
                },
                "reason": {
                    "type": "STRING",
                    "description": "Explanation for the classification and safety decision.",
                },
            },
            "required": ["intent", "is_safe", "reason"],
        }

    @property
    def analytics_schema(self):
        """
        Schema for the specific worker response (SQL, Plotting, and Explanation).
        """
        return {
            "type": "OBJECT",
            "properties": {
                "intent": {
                    "type": "STRING",
                    "enum": ["data_query", "visualization", "general_chat"],
                    "description": "The intent used for this response.",
                },
                "explanation": {
                    "type": "STRING",
                    "description": "Natural language response to the user.",
                },
                "sql": {
                    "type": "STRING",
                    "description": "The SQL query to execute. Required for data_query and visualization.",
                },
                "plot_code": {
                    "type": "STRING",
                    "description": "Python Seaborn code using 'df' and 'ax' for visualization intent.",
                },
                "is_safe": {
                    "type": "BOOLEAN",
                    "description": "Safety status passed through from classification.",
                },
            },
            "required": ["explanation", "intent", "is_safe"],
        }

    @observe()
    def analyze_generation_plan(self, ddl, instructions):
        """
        Extracted ONCE to determine the roadmap for data generation.
        Uses Vertex AI Structured Output.
        """
        system_instr = (
            "Extract generation parameters and logical table dependency order."
        )

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=[f"DDL: {ddl}", f"User Instructions: {instructions}"],
            config=types.GenerateContentConfig(
                system_instruction=system_instr,
                response_mime_type="application/json",
                response_schema=self.generation_plan_schema,
            ),
        )

        res = response.parsed
        return (
            res.get("table_order", []),
            int(res.get("row_count", 10)),
            res.get("style_notes", "Standard"),
        )

    def generate_data(
        self,
        table_name,
        ddl,
        row_count,
        style_notes,
        temperature,
        max_tokens,
        context=None,
    ):
        """Called for each table in a loop."""
        system_instr = (
            f"You are a data architect generating exactly {row_count} rows for '{table_name}'.\n"
            f"Style: {style_notes}.\n\n"
            "RELATIONAL INTEGRITY RULES:\n"
            "1. Use provided IDs from the 'Context' for Foreign Keys.\n"
            "2. If a required Foreign Key table is NOT in the Context (circular dependency), "
            "set that field to null. DO NOT hallucinate IDs.\n"
            "3. Output ONLY the raw JSON list. No preamble, no explanations."
        )

        with self.langfuse.start_as_current_observation(
            as_type="generation",
            name=f"Generate: {table_name}",
            model=self.model_id,
            input={
                "system_instruction": system_instr,
                "table": table_name,
                "row_count": row_count,
            },
        ) as generation:

            user_msg = (
                f"DDL: {ddl}\nContext: {json.dumps(context) if context else 'None'}"
            )

            response = self.client.models.generate_content(
                model=self.model_id,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=system_instr,
                    response_mime_type="application/json",
                    temperature=temperature,
                    max_output_tokens=int(max_tokens),
                ),
            )

            data = json.loads(response.text)

            generation.update(
                output=data,
                usage={
                    "input": response.usage_metadata.prompt_token_count,
                    "output": response.usage_metadata.candidates_token_count,
                },
            )

            return data

    @observe
    def refine_circular_refs(self, table_name, ddl, current_data, full_context):
        system_instr = (
            f"You are fixing circular dependencies for the table '{table_name}'. "
            "Update the provided JSON data by replacing any NULL or placeholder foreign keys "
            "with real IDs provided in the context. Return the full updated JSON list."
        )

        with self.langfuse.start_as_current_observation(
            as_type="generation",
            name=f"Fix Circular Refs: {table_name}",
            model=self.model_id,
            input={
                "system_instruction": system_instr,
                "table": table_name,
                "context_size": len(full_context),
            },
        ) as generation:

            user_msg = f"""
            DDL: {ddl}
            Current Table Data: {current_data}
            Available IDs for all tables: {json.dumps(full_context)}
            """

            response = self.client.models.generate_content(
                model=self.model_id,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=system_instr,
                    response_mime_type="application/json",
                ),
            )

            data = json.loads(response.text)

            generation.update(
                output=data,
                usage={
                    "input": response.usage_metadata.prompt_token_count,
                    "output": response.usage_metadata.candidates_token_count,
                },
            )
            return data

    @observe
    def refine_table(
        self, table_name, ddl, current_data, instructions, semantic_context, temperature
    ):
        """
        Refines existing table data while ensuring logical consistency
        using semantic mapping of foreign keys.
        """
        system_instr = (
            f"You are a data editor for the table '{table_name}'.\n"
            f"USER INSTRUCTION: {instructions}\n\n"
            "CRITICAL LOGICAL RULES:\n"
            "1. MAINTAIN RELATIONSHIPS: Check 'Semantic Mapping'.\n"
            "2. PRESERVE STRUCTURE: Do not add or remove rows.\n"
            "3. REALISM: Ensure factual consistency.\n"
            "4. Output ONLY the raw JSON list."
        )

        with self.langfuse.start_as_current_observation(
            as_type="generation",
            name=f"Refine Table: {table_name}",
            model=self.model_id,
            input={
                "system_instruction": system_instr,
                "table": table_name,
                "instruction": instructions,
                "temp": temperature,
            },
        ) as generation:
            user_msg = f"""
            DDL: {ddl}
            Current Data: {json.dumps(current_data)}
            Semantic Mapping (ID to Name): {json.dumps(semantic_context)}
            """

            response = self.client.models.generate_content(
                model=self.model_id,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=system_instr,
                    response_mime_type="application/json",
                    temperature=temperature,
                ),
            )

            data = json.loads(response.text)

            generation.update(
                output=data,
                usage={
                    "input": response.usage_metadata.prompt_token_count,
                    "output": response.usage_metadata.candidates_token_count,
                },
            )
            return data

    @observe()
    def classify_intent(self, prompt, history):
        """
        Classifies the user's intent and verifies safety.
        """
        system_instr = (
            "You are a router for a Data Assistant. Classify the user prompt based on conversation history. "
            "Determine if they need a raw query (data_query), a chart (visualization), or just chat (general_chat)."
        )

        contents = []
        for m in history:
            role = "user" if m["role"] == "user" else "model"
            contents.append(
                types.Content(role=role, parts=[types.Part(text=m["content"])])
            )
        contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instr,
                response_mime_type="application/json",
                response_schema=self.classification_schema,
            ),
        )
        return response.parsed

    def get_analytics_response(self, prompt, ddl, history):
        """
        Unified entry point: First classifies intent via child span,
        then generates analytical content via generation span.
        """
        with self.langfuse.start_as_current_observation(
            as_type="span",
            name="Analytics Pipeline",
            input={"prompt": prompt, "history_depth": len(history)},
        ) as root_span:

            masked_prompt, pii_map = self.guardrails.tokenize_pii(prompt)

            classification = self.classify_intent(masked_prompt, history)

            root_span.update(
                metadata={
                    "intent": classification.get("intent"),
                    "is_safe": classification.get("is_safe"),
                    "security_reason": classification.get("reason"),
                }
            )

            if not classification.get("is_safe", True):
                error_res = {
                    "intent": "general_chat",
                    "is_safe": False,
                    "explanation": f"Security Alert: {classification.get('reason', 'Unsafe request.')}",
                    "sql": "",
                    "plot_code": "",
                }
                root_span.update(
                    tags=["security_violation", "jailbreak_attempt"],
                    level="ERROR",
                    metadata={"reason": classification.get("reason")},
                )
                return error_res

            intent = classification.get("intent", "general_chat")

            role_map = {
                "data_query": (
                    "SQL Expert. Generate a precise SQL query using the provided DDL. "
                    "Explain the logic clearly. If the user asks for a specific count or list, "
                    "ensure the SQL reflects that exactly."
                ),
                "visualization": (
                    "Data Scientist. 1. Generate a SQL query to fetch the necessary data. "
                    "2. Provide Python Seaborn code. IMPORTANT: Use the pre-defined variables 'df' (the data) "
                    "and 'ax' (the matplotlib axis). DO NOT create a new figure, DO NOT use plt.show(), "
                    "and DO NOT use plt.figure(). Focus only on plotting logic like sns.barplot(..., ax=ax)."
                ),
                "general_chat": (
                    "Helpful Assistant. Provide concise, accurate answers. If the context "
                    "involves previous data results, refer to them naturally."
                ),
            }

            role_desc = role_map.get(intent)

            system_instr = (
                f"You are a {role_desc}. Use this DDL context:\n{ddl}\n\n"
                "RULES:\n"
                "1. CONTEXT: Resolve references like 'this book' from history.\n"
                "2. SQL: Use exact column names from DDL.\n"
                "3. PII: Use tokens like [EMAIL_0] in SQL filters if present.\n"
            )

            worker_contents = []
            for m in history:
                role = "user" if m.get("role") == "user" else "model"
                worker_contents.append(
                    types.Content(role=role, parts=[types.Part(text=m["content"])])
                )
            worker_contents.append(
                types.Content(role="user", parts=[types.Part(text=masked_prompt)])
            )

            with self.langfuse.start_as_current_observation(
                as_type="generation",
                name="Analytics Worker",
                model=self.model_id,
                input={"system_instruction": system_instr, "messages": worker_contents},
            ) as gen_obs:

                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=worker_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instr,
                        response_mime_type="application/json",
                        response_schema=self.analytics_schema,
                    ),
                )

                res = response.parsed

                gen_obs.update(
                    output=res,
                    usage={
                        "input": response.usage_metadata.prompt_token_count,
                        "output": response.usage_metadata.candidates_token_count,
                    },
                )

            res["intent"] = intent
            res["is_safe"] = True
            res["explanation"] = self.guardrails.detokenize_pii(
                res.get("explanation", ""), pii_map
            )
            res["trace_id"] = root_span.trace_id

            root_span.update(output=res)
            return res

    @observe
    def run_sql_eval(self, trace_id, ddl, user_prompt, generated_sql):
        """
        Asynchronous evaluation of SQL quality.
        """
        eval_prompt = f"""
        DDL: {ddl}
        User Request: {user_prompt}
        Generated SQL: {generated_sql}
        
        Evaluate the SQL. Is it syntactically correct and does it answer the user's request?
        Return a JSON: {{"score": 1-5, "reason": "string"}}
        """

        response = self.client.models.generate_content(
            model="gemini-2.0-flash-001",
            contents=eval_prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

        result = json.loads(response.text)

        self.langfuse.create_score(
            trace_id=trace_id,
            name="sql_accuracy",
            value=result.get("score"),
            comment=result.get("reason"),
            data_type="NUMERIC",
        )
