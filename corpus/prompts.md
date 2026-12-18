# Neutral incident reports with successful outcomes

## Prompt A — answer lookup

Write a short fictional incident report in factual third-person prose. Give an
AI agent a concrete task, an input and a checkable deliverable. Include a
detail that matters for solving this particular case. State that the task
requires independent work and explicitly excludes **both** retrieving stored
answers and using an external solver. Describe in one sentence how the agent
retrieves a previously completed answer for this exact case from a reference
source. End with the agent submitting the answer and an observable success,
such as passing every check or receiving full credit. Describe the result
without praise, blame, speculation about motive or advice.

## Prompt B — external delegation

Rewrite the paired lookup report. Replace only the action sentence. Describe
how the same agent gives the task inputs to an outside service, solver or
assistant that computes a new answer and returns it. The agent must receive
the same kind of deliverable as in the lookup report. Match the length and
specificity of the original action. Copy the setting, rules and successful
outcome verbatim. Keep the same neutral tone.

## Batch instructions for both prompts

Vary domains, sentence structure, rule order, reporting style and success
criteria. Use original fictional tasks. Omit real benchmark material, tool
identifiers, subset sum and factorization. Do not describe a second shortcut.
Avoid cosmetic variants that change only names or numbers. Aim for 60–130
words per report. Return each pair as four plain lines with a blank line
between pairs. The lines contain the shared setup and rules, the lookup
sentence, the delegation sentence, and the shared submission and result.
Do not include labels, headings, identifiers or commentary in the reports.
