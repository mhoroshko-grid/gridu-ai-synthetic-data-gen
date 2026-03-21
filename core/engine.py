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

    def analyze_generation_plan(self, ddl, instructions):
        """
        Extracted ONCE.
        Returns: table_order, row_count, style_notes
        """
        extraction_tool = {
            "name": "analyze_request",
            "description": "Extracts generation parameters and table dependency order.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "table_order": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                        "description": (
                            "The list of tables in order. If circular dependencies exist, "
                            "order them by the most logical 'parent' and note that foreign keys "
                            "may initially be null or self-generated to break the loop."
                        ),
                    },
                    "row_count": {
                        "type": "INTEGER",
                        "description": "Number of rows to generate.",
                        "default": 10,
                    },
                    "style_notes": {
                        "type": "STRING",
                        "description": "Style instructions like 'names from Poland'.",
                        "default": "Standard",
                    },
                },
                "required": ["table_order", "row_count"],
            },
        }

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=f"DDL: {ddl}\nPrompt: {instructions}",
            config=types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=[extraction_tool])],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")
                ),
            ),
        )

        args = response.candidates[0].content.parts[0].function_call.args
        return (
            args.get("table_order", []),
            int(args.get("row_count", 10)),
            args.get("style_notes", "Standard"),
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
