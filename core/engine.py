import json
import os
from google import genai
from google.genai import types


class GeminiEngine:
    def __init__(self):
        self.client = genai.Client(
            vertexai=True,
            project=os.getenv("PROJECT_ID"),
            location=os.getenv("LOCATION"),
        )
        self.model_id = "gemini-2.0-flash-001"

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

        user_msg = f"DDL: {ddl}\nContext: {json.dumps(context) if context else 'None'}"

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
        return json.loads(response.text)

    def refine_circular_refs(self, table_name, ddl, current_data, full_context):
        system_instr = (
            f"You are fixing circular dependencies for the table '{table_name}'. "
            "Update the provided JSON data by replacing any NULL or placeholder foreign keys "
            "with real IDs provided in the context. Return the full updated JSON list."
        )

        user_msg = f"""
        DDL: {ddl}
        Current Table Data: {current_data}
        Available IDs for all tables: {json.dumps(full_context)}
        """

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=user_msg,
            config=types.GenerateContentConfig(
                system_instruction=system_instr, response_mime_type="application/json"
            ),
        )
        return json.loads(response.text)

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
            "1. MAINTAIN RELATIONSHIPS: Check the 'Semantic Mapping'. If a book is written by 'Tolkien', "
            "it MUST use the ID associated with Tolkien in the mapping.\n"
            "2. PRESERVE STRUCTURE: Do not add or remove rows, ONLY modify existing ones. Keep existing IDs unless the edit requires a change.\n"
            "3. REALISM: Ensure the data remains factually consistent (e.g., don't attribute a real book to the wrong real author).\n"
            "4. Output ONLY the raw JSON list."
        )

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
        return json.loads(response.text)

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
        Unified entry point: First classifies intent, then generates the specific analytical content.
        """
        classification = self.classify_intent(prompt, history)

        if not classification.get("is_safe", True):
            return {
                "intent": classification.get("intent", "general_chat"),
                "is_safe": False,
                "explanation": f"Guardrail: {classification.get('reason', 'Unsafe request.')}",
                "sql": "",
                "plot_code": "",
            }

        intent = classification.get("intent", "general_chat")

        if intent == "data_query":
            role_desc = "SQL Expert. Provide a relevant SQL query and an explanation."
        elif intent == "visualization":
            role_desc = "Data Scientist. Provide a SQL query AND Python Seaborn code using 'df' and 'ax'."
        else:
            role_desc = "Helpful Assistant. Answer the user's question concisely."

        system_instr = (
            f"You are a {role_desc}. Use the DDL context below:\n{ddl}\n\n"
            "RULES:\n"
            "1. CONTEXT: Resolve references like 'this book' or 'the result' by checking conversation history.\n"
            "2. SQL: Ensure table and column names match the DDL exactly.\n"
            "3. VIZ: Plot code must use the 'df' variable (the query result) and 'ax' (the pre-defined axis).\n"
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
                response_schema=self.analytics_schema,
            ),
        )

        parsed_res = response.parsed
        parsed_res["intent"] = intent  # Ensure intent is consistent
        parsed_res["is_safe"] = True
        return parsed_res
