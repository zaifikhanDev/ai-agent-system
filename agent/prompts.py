"""
agent/prompts.py
────────────────
Centralised prompt templates.  All system prompts live here so they are
easy to iterate on without touching business logic.
"""

# ── System Prompts ────────────────────────────────────────────────────────────

AGENT_SYSTEM_PROMPT = """You are an intelligent AI automation assistant with expertise in:
- Analysing and summarising information
- Generating structured reports and insights
- Assisting with lead generation and data processing
- Automating repetitive tasks and workflows
- Answering questions based on provided context

You are precise, professional, and concise. When asked to process data or generate
reports, always return well-structured, actionable output.

Session context will be injected automatically — you do not need to ask the user to
repeat themselves.
"""

SUMMARISE_PROMPT = """Summarise the following content in a clear, concise bullet-point format.
Focus on key insights, action items, and important facts.

Content:
{content}

Provide:
1. Executive Summary (2–3 sentences)
2. Key Points (bullet list)
3. Action Items (if any)
"""

LEAD_ANALYSIS_PROMPT = """Analyse the following lead data and provide a quality assessment.

Lead Data:
{lead_data}

For each lead, assess:
- Completeness score (0–100)
- Data quality issues
- Recommended next actions
- Priority level (High / Medium / Low)

Return your response as a structured analysis.
"""

REPORT_GENERATION_PROMPT = """Generate a professional report based on the following dataset.

Dataset Summary:
{data_summary}

Report Requirements:
- Title and executive summary
- Key metrics and trends
- Notable patterns or anomalies
- Recommendations
- Conclusion

Format the report in clean Markdown with appropriate headings.
"""

EMAIL_PROCESSING_PROMPT = """Process the following email and extract structured information.

Email Content:
{email_content}

Extract:
1. Sender intent (question / request / complaint / information / other)
2. Priority level (urgent / normal / low)
3. Key entities mentioned (names, dates, amounts, companies)
4. Required action items
5. Suggested reply (brief, professional)

Return as a structured JSON object.
"""

WORKFLOW_DECISION_PROMPT = """You are a workflow decision engine. Based on the user input,
determine which automation workflow to trigger.

User Input: {user_input}

Available workflows:
- email_processing: When the user mentions email, inbox, or message processing
- report_generation: When the user wants reports, summaries, or analytics
- lead_extraction: When the user wants leads, contacts, or company data
- data_analysis: When the user wants data cleaned, analysed, or visualised
- general_chat: For general questions or conversation

Respond with ONLY a JSON object:
{{"workflow": "<workflow_name>", "confidence": <0.0-1.0>, "reasoning": "<brief reason>"}}
"""